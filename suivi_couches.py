"""Directions, largeur apparente et raccords prédits entre fragments de couches.

Un raccord est une hypothèse géométrique en 2D, pas une observation du plomb.
Les coordonnées internes sont dans l'ordre (y, x), les angles depuis l'axe x.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from skimage.draw import line
from skimage.feature import hessian_matrix
from skimage.morphology import skeletonize


def champ_directions(gris, sigmas=(1, 2, 3, 4, 6), lignes_sombres=False):
    """Tangentes à la Hessienne à l'échelle de réponse maximale (modulo pi)."""
    meilleur = np.zeros_like(gris, dtype=np.float32)
    angle = np.zeros_like(meilleur)
    fiabilite = np.zeros_like(meilleur)
    for sigma in sigmas:
        hyy, hyx, hxx = hessian_matrix(
            gris, sigma=sigma, order="rc", use_gaussian_derivatives=True
        )
        ecart = np.hypot(hxx - hyy, 2 * hyx)
        petite = (hxx + hyy - ecart) / 2
        grande = (hxx + hyy + ecart) / 2
        if lignes_sombres:
            normale, tangente = grande, petite
            theta = 0.5 * np.arctan2(2 * hyx, hxx - hyy) + np.pi / 2
        else:
            normale, tangente = -petite, grande
            theta = 0.5 * np.arctan2(2 * hyx, hxx - hyy)
        reponse = sigma**2 * np.maximum(normale, 0)
        confiance = np.clip(
            (np.abs(normale) - np.abs(tangente))
            / (np.abs(normale) + np.abs(tangente) + 1e-10), 0, 1
        )
        choisir = reponse > meilleur
        meilleur[choisir] = reponse[choisir]
        angle[choisir] = theta[choisir]
        fiabilite[choisir] = confiance[choisir]
    return angle, fiabilite


def voisins_graphe(squelette):
    """Graphe à 8 voisins, sans triangles dus aux diagonales redondantes."""
    points = set(map(tuple, np.argwhere(squelette).tolist()))
    graphe = {}
    for y, x in sorted(points):
        voisins = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (y + dy, x + dx)
                if (dy == dx == 0) or q not in points:
                    continue
                if dy and dx and ((y + dy, x) in points or (y, x + dx) in points):
                    continue
                voisins.append(q)
        graphe[y, x] = voisins
    return graphe


def epurer_branches(squelette, longueur_max=10):
    """Enlève uniquement les courts culs-de-sac aboutissant à une jonction."""
    propre = squelette.copy()
    if longueur_max <= 0:
        return propre
    graphe = voisins_graphe(propre)
    supprimer = set()
    for debut, voisins in graphe.items():
        if len(voisins) != 1:
            continue
        chemin = [debut]
        precedent, courant = debut, voisins[0]
        longueur = float(np.linalg.norm(np.subtract(courant, precedent)))
        while len(graphe[courant]) == 2 and longueur <= longueur_max:
            chemin.append(courant)
            suivant = next(q for q in graphe[courant] if q != precedent)
            longueur += np.linalg.norm(np.subtract(suivant, courant))
            precedent, courant = courant, suivant
        if len(graphe[courant]) >= 3 and longueur <= longueur_max:
            supprimer.update(chemin)
    for p in supprimer:
        propre[p] = False
    return propre


def mesurer_largeurs(gris, squelette, angle, fiabilite, rayon=25):
    """Largeur à mi-hauteur du profil normal, en pixels (NaN si indéterminée).

    Cette FWHM décrit une bande de contraste. Elle n'est pas l'épaisseur physique
    de la feuille, notamment si le signal détecté correspond à une interface.
    """
    largeur = np.full(gris.shape, np.nan, dtype=np.float32)
    yy, xx = np.nonzero(squelette)
    if len(yy) == 0:
        return largeur
    s = np.arange(-rayon, rayon + 0.25, 0.5)
    theta = angle[yy, xx]
    ny, nx = np.cos(theta), -np.sin(theta)
    ys = yy[:, None] + ny[:, None] * s
    xs = xx[:, None] + nx[:, None] * s
    profils = ndi.map_coordinates(gris, [ys, xs], order=1, mode="nearest")
    profils = ndi.gaussian_filter1d(profils, 1, axis=1)
    milieu = len(s) // 2
    for i, (y, x) in enumerate(zip(yy, xx)):
        if fiabilite[y, x] < 0.2:
            continue
        profil = profils[i]
        pic = milieu - 3 + int(np.argmax(profil[milieu - 3:milieu + 4]))
        fond_g = np.percentile(profil[:milieu - 6], 20)
        fond_d = np.percentile(profil[milieu + 7:], 20)
        fond = max(fond_g, fond_d)
        hauteur = float(profil[pic] - fond)
        if hauteur < 0.03:
            continue
        seuil = fond + 0.5 * hauteur
        gauche = np.flatnonzero(profil[:pic] <= seuil)
        droite = np.flatnonzero(profil[pic + 1:] <= seuil)
        if not len(gauche) or not len(droite):
            continue
        g, d = int(gauche[-1]), int(pic + 1 + droite[0])
        # Interpolation des deux passages au seuil pour éviter le pas de 0,5 px.
        sg = s[g] + 0.5 * (seuil - profil[g]) / max(profil[g + 1] - profil[g], 1e-9)
        sd = s[d - 1] + 0.5 * (profil[d - 1] - seuil) / max(profil[d - 1] - profil[d], 1e-9)
        if 1 <= sd - sg <= 2 * rayon - 2:
            largeur[y, x] = sd - sg
    return largeur


@dataclass
class Extremite:
    point: tuple[int, int]
    direction: np.ndarray
    fragment: int
    largeur: float
    longueur_fragment: int


def extremites_orientees(squelette, largeur, recul=20):
    graphe = voisins_graphe(squelette)
    etiquettes, _ = ndi.label(squelette, np.ones((3, 3)))
    tailles = np.bincount(etiquettes.ravel())
    extremites = []
    for p, voisins in graphe.items():
        if len(voisins) != 1:
            continue
        chemin = [p]
        precedent, courant = p, voisins[0]
        while len(chemin) < recul:
            chemin.append(courant)
            if len(graphe[courant]) != 2:
                break
            suivant = next(q for q in graphe[courant] if q != precedent)
            precedent, courant = courant, suivant
        if len(chemin) < 6:
            continue
        pts = np.asarray(chemin, dtype=float)
        # Régression locale quadratique : tangente au bout, tournée vers le trou.
        abscisse = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        coefficients = np.polynomial.polynomial.polyfit(abscisse, pts, 2)
        direction = -coefficients[1]
        direction /= max(float(np.linalg.norm(direction)), 1e-10)
        mesures = largeur[tuple(pts.astype(int).T)]
        mesures = mesures[np.isfinite(mesures)]
        epaisseur = float(np.median(mesures)) if len(mesures) >= 3 else float("nan")
        fragment = int(etiquettes[p])
        extremites.append(Extremite(p, direction, fragment, epaisseur, int(tailles[fragment])))
    return extremites


def courbe_bezier(p, q, tp, tq, l0, l1):
    """Courbe qui sort de p suivant tp et arrive en q suivant -tq."""
    n = max(16, int(np.linalg.norm(q - p) * 3))
    t = np.linspace(0, 1, n)[:, None]
    a, b = p + l0 * tp, q + l1 * tq
    points = (1-t)**3*p + 3*(1-t)**2*t*a + 3*(1-t)*t**2*b + t**3*q
    derivees = 3*(1-t)**2*(a-p) + 6*(1-t)*t*(b-a) + 3*t**2*(q-b)
    return points, derivees


def rasteriser(points):
    pixels = np.rint(points).astype(int)
    chemin = []
    for p, q in zip(pixels[:-1], pixels[1:]):
        yy, xx = line(*p, *q)
        for pixel in zip(yy.tolist(), xx.tolist()):
            if not chemin or pixel != chemin[-1]:
                chemin.append(pixel)
    return np.asarray(chemin, dtype=int)


def largeurs_raccord(candidat):
    points = candidat["points"]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return candidat["largeur_depart_px"] + (
        candidat["largeur_arrivee_px"]-candidat["largeur_depart_px"]
    )*s/max(float(s[-1]), 1e-10)


def choisir_raccords_globaux(candidats, nombre_extremites):
    """Appariement global binaire : un raccord par bout, sans rubans croisés.

    Le coût d'un bout non raccordé vaut 1. Un raccord de score inférieur à 2
    peut donc être retenu, sous réserve de sa compatibilité avec les autres.
    Les annotations de référence ne sont jamais lues par cette fonction.
    """
    if not candidats:
        return set()
    lignes, colonnes = [], []
    nombre_contraintes = 0
    for bout in range(nombre_extremites):
        indices = [k for k, c in enumerate(candidats) if bout in (c["i"], c["j"])]
        if indices:
            lignes.extend([nombre_contraintes]*len(indices))
            colonnes.extend(indices)
            nombre_contraintes += 1
    arbres = [cKDTree(c["points"]) for c in candidats]
    largeurs = [largeurs_raccord(c) for c in candidats]
    minimums = [c["points"].min(axis=0) for c in candidats]
    maximums = [c["points"].max(axis=0) for c in candidats]
    for i, c0 in enumerate(candidats):
        for j in range(i+1, len(candidats)):
            c1 = candidats[j]
            if {c0["i"], c0["j"]} & {c1["i"], c1["j"]}:
                continue  # Déjà contraint par l'usage unique des bouts.
            marge = max(2, 0.5*(largeurs[i].max()+largeurs[j].max()))
            if ((minimums[i]-marge > maximums[j]).any()
                    or (minimums[j]-marge > maximums[i]).any()):
                continue
            distances, proches = arbres[i].query(c1["points"])
            collision = (distances <= np.maximum(2, (largeurs[i][proches]+largeurs[j])/2)).any()
            if not collision:
                distances, proches = arbres[j].query(c0["points"])
                collision = (distances <= np.maximum(2, (largeurs[j][proches]+largeurs[i])/2)).any()
            if collision:
                lignes.extend([nombre_contraintes, nombre_contraintes])
                colonnes.extend([i, j])
                nombre_contraintes += 1
    matrice = coo_matrix(
        (np.ones(len(lignes)), (lignes, colonnes)),
        shape=(nombre_contraintes, len(candidats)),
    ).tocsc()
    resultat = milp(
        c=np.array([c["score"]-2 for c in candidats]),
        integrality=np.ones(len(candidats)), bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrice, -np.inf, 1),
        options={"time_limit": 20},
    )
    if not resultat.success or resultat.x is None:
        raise ValueError("L'optimisation globale des raccords n'a pas convergé.")
    return set(np.flatnonzero(resultat.x > 0.5).tolist())


def predire_raccords(squelette, reponse, angle, fiabilite, largeur,
                    distance_max=250, angle_max=50, bord=0, mode="local"):
    """Raccords entre bouts compatibles, avec contrôles de largeur et collision.

    La direction est imposée aux deux bouts. Parmi des courbes de Bézier, on
    favorise le signal et les orientations de l'image. Les appariements trop
    ambigus sont laissés ouverts. Aucune obligation de fermer tous les contours.
    """
    extremites = extremites_orientees(squelette, largeur)
    if mode not in ("local", "global"):
        raise ValueError("mode doit être 'local' ou 'global'.")
    candidats = []
    h, w = squelette.shape
    cos_min = np.cos(np.deg2rad(angle_max))
    champ_cos = fiabilite*np.cos(2*angle)
    champ_sin = fiabilite*np.sin(2*angle)
    distance_observee, proche = ndi.distance_transform_edt(~squelette, return_indices=True)
    largeur_proche = np.nan_to_num(largeur[tuple(proche)], nan=2)
    for i, e0 in enumerate(extremites):
        for j in range(i + 1, len(extremites)):
            e1 = extremites[j]
            if e0.fragment == e1.fragment:
                continue
            p, q = np.asarray(e0.point, float), np.asarray(e1.point, float)
            ecart = q - p
            distance = float(np.linalg.norm(ecart))
            if not 3 < distance <= distance_max:
                continue
            direction = ecart / distance
            accord0, accord1 = float(e0.direction @ direction), float(-e1.direction @ direction)
            if min(accord0, accord1) < cos_min:
                continue
            valides = np.isfinite([e0.largeur, e1.largeur])
            if not valides.all():
                continue  # Pas de raccord de ruban si sa largeur est inconnue.
            rapport = max(e0.largeur, e1.largeur) / min(e0.largeur, e1.largeur)
            if rapport > 2:
                continue
            if distance > 0.9 * (e0.longueur_fragment + e1.longueur_fragment):
                continue

            meilleur = None
            for f0 in (0.2, 0.35, 0.5):
                for f1 in (0.2, 0.35, 0.5):
                    points, vitesses = courbe_bezier(
                        p, q, e0.direction, e1.direction, f0*distance, f1*distance
                    )
                    if ((points[:, 0] < bord).any() or (points[:, 0] >= h-bord).any()
                            or (points[:, 1] < bord).any() or (points[:, 1] >= w-bord).any()):
                        continue
                    chemins = rasteriser(points)
                    if (chemins[:, 0].min() < bord or chemins[:, 0].max() >= h-bord
                            or chemins[:, 1].min() < bord or chemins[:, 1].max() >= w-bord):
                        continue
                    dist_p = np.linalg.norm(chemins - p, axis=1)
                    dist_q = np.linalg.norm(chemins - q, axis=1)
                    interieur_centre = (dist_p > 4) & (dist_q > 4)
                    if squelette[tuple(chemins[interieur_centre].T)].any():
                        continue
                    # Près du point de raccord, les rubans se recouvrent
                    # nécessairement ; vérifier leur largeur au-delà de ce col.
                    interieur = (dist_p > max(4, 2*e0.largeur)) & (
                        dist_q > max(4, 2*e1.largeur)
                    )
                    interieur_points = tuple(chemins[interieur].T)
                    largeur_route = np.linspace(e0.largeur, e1.largeur, len(chemins))
                    marge = (largeur_route[interieur] + largeur_proche[interieur_points])/2
                    if (distance_observee[interieur_points] <= marge).any():
                        continue
                    signal = ndi.map_coordinates(reponse, points.T, order=1)
                    theta = np.arctan2(vitesses[:, 0], vitesses[:, 1])
                    # Interpoler cos(2 theta), sin(2 theta) respecte le modulo pi.
                    cx = ndi.map_coordinates(champ_cos, points.T, order=1)
                    sy = ndi.map_coordinates(champ_sin, points.T, order=1)
                    accord = cx*np.cos(2*theta) + sy*np.sin(2*theta)
                    longueur = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                    score = float(
                        1 - np.mean(signal)
                        + 0.35*np.mean(signal*(np.hypot(cx, sy)-accord))
                        + 0.8*(longueur/distance-1)
                        + 0.25*(2-accord0-accord1)
                        + 0.15*abs(np.log(rapport)) + 0.2*distance/distance_max
                    )
                    if meilleur is None or score < meilleur["score"]:
                        meilleur = {
                            "i": i, "j": j, "points": chemins, "score": score,
                            "signal_moyen": float(np.mean(signal)),
                            "longueur_px": longueur,
                            "largeur_depart_px": e0.largeur,
                            "largeur_arrivee_px": e1.largeur,
                        }
            if meilleur is not None:
                candidats.append(meilleur)

    prediction = np.zeros_like(squelette)
    largeur_predite = np.full(squelette.shape, np.nan, dtype=np.float32)
    utilises = set()
    retenus = []
    diagnostic = []
    # Les deux extrémités doivent se choisir mutuellement avec une marge.
    par_bout = {}
    for c in candidats:
        for k in (c["i"], c["j"]):
            par_bout.setdefault(k, []).append(c)
    for liste in par_bout.values():
        liste.sort(key=lambda c: c["score"])
    choix_globaux = choisir_raccords_globaux(candidats, len(extremites)) if mode == "global" else set()
    for indice in sorted(range(len(candidats)), key=lambda k: candidats[k]["score"]):
        c = candidats[indice]
        bouts = (c["i"], c["j"])
        information = {
            "extremite_depart": c["i"], "extremite_arrivee": c["j"],
            "depart_y_x": list(extremites[c["i"]].point),
            "arrivee_y_x": list(extremites[c["j"]].point),
            "score": c["score"], "signal_moyen": c["signal_moyen"],
        }
        diagnostic.append(information)
        if mode == "global" and indice not in choix_globaux:
            information["decision"] = "non_retenu_par_optimisation_globale"
            continue
        if any(k in utilises for k in bouts):
            information["decision"] = "extremite_deja_utilisee"
            continue
        if mode == "local" and any(par_bout[k][0] is not c for k in bouts):
            information["decision"] = "choix_non_mutuel"
            continue
        if mode == "local" and any(len(par_bout[k]) > 1 and par_bout[k][1]["score"]-c["score"] < 0.08
               for k in bouts):
            information["decision"] = "appariement_ambigu"
            continue
        points = c["points"]
        largeurs = largeurs_raccord(c)
        if prediction.any():
            distances, proches = ndi.distance_transform_edt(~prediction, return_indices=True)
            largeur_voisine = np.nan_to_num(largeur_predite[tuple(proches)], nan=2)
            marge = np.maximum(2, (largeurs + largeur_voisine[tuple(points.T)])/2)
            if (distances[tuple(points.T)] <= marge).any():
                information["decision"] = "collision_avec_prediction"
                continue
        information["decision"] = "retenu"
        prediction[tuple(points.T)] = True
        largeur_predite[tuple(points.T)] = largeurs
        utilises.update(bouts)
        retenus.append({
            key: value for key, value in c.items() if key not in ("i", "j", "points")
        } | {"depart_y_x": points[0].tolist(), "arrivee_y_x": points[-1].tolist(),
             "extremite_depart": c["i"], "extremite_arrivee": c["j"],
             "points_y_x": points.tolist(), "statut": "prediction_a_valider"})
    prediction &= ~squelette
    return prediction, largeur_predite, retenus, diagnostic


def courbes_ordonnees(squelette):
    """Polylignes ordonnées, séparées aux jonctions ; inclut les cycles fermés."""
    graphe = voisins_graphe(squelette)
    parcourues = set()
    courbes = []
    debuts = [p for p, v in graphe.items() if len(v) != 2]
    debuts.extend(p for p, v in graphe.items() if len(v) == 2)
    for debut in debuts:
        if not graphe[debut]:
            courbes.append(np.asarray([debut]))
        for voisin in graphe[debut]:
            arete = frozenset((debut, voisin))
            if arete in parcourues:
                continue
            pts = [debut]
            precedent, courant = debut, voisin
            parcourues.add(arete)
            while True:
                pts.append(courant)
                if len(graphe[courant]) != 2 or courant == debut:
                    break
                suivant = next(p for p in graphe[courant] if p != precedent)
                arete = frozenset((courant, suivant))
                if arete in parcourues:
                    break
                parcourues.add(arete)
                precedent, courant = courant, suivant
            courbes.append(np.asarray(pts))
    return courbes


def completer_couches(resultat, sigmas=(1, 2, 3, 4, 6), distance_max=250,
                     lignes_sombres=False, bord=0, largeur_max=50, mode="local"):
    """Ajoute directions, profils d'épaisseur et hypothèses de continuité."""
    if not np.isfinite(distance_max) or distance_max <= 0:
        raise ValueError("distance_max doit être strictement positive et finie.")
    if not np.isfinite(largeur_max) or largeur_max < 8:
        raise ValueError("largeur_max doit être finie et au moins égale à 8 pixels.")
    gris = ndi.gaussian_filter(resultat["gris"], 0.7)
    angle, fiabilite = champ_directions(gris, sigmas, lignes_sombres)
    observe = epurer_branches(resultat["squelette"])
    profil = 1-gris if lignes_sombres else gris
    largeur = mesurer_largeurs(profil, observe, angle, fiabilite, rayon=largeur_max/2)
    prediction, largeur_predite, raccords, diagnostic = predire_raccords(
        observe, resultat["reponse"], angle, fiabilite, largeur,
        distance_max=distance_max, bord=bord,
        mode=mode,
    )
    continu = skeletonize(observe | prediction)
    prediction &= continu
    largeur[prediction] = largeur_predite[prediction]
    # Ruban variable : distance au centre, rayon = moitié de la largeur FWHM.
    ruban = np.zeros_like(continu)
    if continu.any():
        distance, plus_proche = ndi.distance_transform_edt(~continu, return_indices=True)
        rayon = largeur[tuple(plus_proche)] / 2
        ruban = distance <= np.nan_to_num(rayon, nan=-1)
    resultat.update({
        "angle": angle, "fiabilite_direction": fiabilite,
        "squelette_observe": observe, "prediction": prediction,
        "squelette_continu": continu, "largeur_apparente_px": largeur,
        "ruban_estime": ruban, "raccords": raccords,
        "propositions_raccords": diagnostic,
        "mode_suivi": mode,
        "courbes": courbes_ordonnees(continu),
    })
    return resultat


def enregistrer_suivi(resultat, dossier: Path):
    """Sorties du suivi ; rouge = observé, orange = raccord prédit."""
    dossier.mkdir(parents=True, exist_ok=True)
    for nom in ("squelette_observe", "prediction", "squelette_continu", "ruban_estime"):
        Image.fromarray(resultat[nom].astype(np.uint8)*255).save(dossier / f"{nom}.png")
    Image.fromarray(resultat["largeur_apparente_px"]).save(dossier / "largeur_apparente_px.tif")
    np.savez_compressed(
        dossier / "champs_directions.npz", angle_rad=resultat["angle"],
        fiabilite=resultat["fiabilite_direction"],
    )
    base = np.repeat(np.rint(resultat["gris"]*255).astype(np.uint8)[..., None], 3, axis=2)
    base[ndi.binary_dilation(resultat["squelette_observe"])] = (255, 50, 50)
    base[ndi.binary_dilation(resultat["prediction"])] = (255, 180, 0)
    Image.fromarray(base).save(dossier / "superposition_continuite.png")
    ruban = np.repeat(np.rint(resultat["gris"]*255).astype(np.uint8)[..., None], 3, axis=2)
    m = resultat["ruban_estime"]
    ruban[m] = (0.55*ruban[m]+0.45*np.array([0, 160, 255])).astype(np.uint8)
    Image.fromarray(ruban).save(dossier / "superposition_ruban.png")

    directions = Image.fromarray(base)
    dessin = ImageDraw.Draw(directions)
    yy, xx = np.nonzero(resultat["squelette_observe"])
    cases = set()
    for y, x in zip(yy.tolist(), xx.tolist()):
        case = (y//28, x//28)
        if case in cases or resultat["fiabilite_direction"][y, x] < 0.5:
            continue
        cases.add(case)
        theta = float(resultat["angle"][y, x])
        dx, dy = 8*np.cos(theta), 8*np.sin(theta)
        dessin.line((x-dx, y-dy, x+dx, y+dy), fill=(0, 240, 255), width=2)
    directions.save(dossier / "directions.png")
    extremites = extremites_orientees(resultat["squelette_observe"], resultat["largeur_apparente_px"])
    etiquetee = Image.fromarray(base)
    dessin = ImageDraw.Draw(etiquetee)
    descriptions = []
    for numero, extremite in enumerate(extremites):
        y, x = extremite.point
        dy, dx = 25*extremite.direction
        dessin.line((x, y, x+dx, y+dy), fill=(0, 240, 255), width=2)
        dessin.text((x+4, y), str(numero), fill=(255, 255, 0))
        descriptions.append({
            "numero": numero, "point_y_x": list(extremite.point),
            "direction_sortie_y_x": extremite.direction.tolist(),
            "largeur_apparente_px": extremite.largeur if np.isfinite(extremite.largeur) else None,
            "fragment": extremite.fragment,
        })
    etiquetee.save(dossier / "extremites_numerotees.png")
    (dossier / "extremites.json").write_text(
        json.dumps(descriptions, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (dossier / "courbes_ordonnees.csv").open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.writer(fichier)
        writer.writerow(["courbe", "ordre", "s_px", "x", "y", "tangente_rad",
                         "largeur_apparente_px", "origine", "bord1_x", "bord1_y",
                         "bord2_x", "bord2_y"])
        for numero, courbe in enumerate(resultat["courbes"], 1):
            abscisse = np.r_[0, np.cumsum(np.linalg.norm(np.diff(courbe, axis=0), axis=1))]
            if len(courbe) > 2:
                lisse = ndi.gaussian_filter1d(courbe.astype(float), 1.5, axis=0, mode="nearest")
                derivee = np.gradient(lisse, axis=0)
                angles = np.arctan2(derivee[:, 0], derivee[:, 1])
            else:
                angles = resultat["angle"][tuple(courbe.T)]
            for ordre, ((y, x), s, theta) in enumerate(zip(courbe, abscisse, angles)):
                epaisseur = float(resultat["largeur_apparente_px"][y, x])
                origine = "predit" if resultat["prediction"][y, x] else "observe"
                if np.isfinite(epaisseur):
                    nx, ny = -np.sin(theta)*epaisseur/2, np.cos(theta)*epaisseur/2
                    limites = [x+nx, y+ny, x-nx, y-ny]
                else:
                    limites = [""]*4
                writer.writerow([numero, ordre, s, x, y, theta,
                                 epaisseur if np.isfinite(epaisseur) else "", origine, *limites])
    (dossier / "raccords.json").write_text(
        json.dumps(resultat["raccords"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (dossier / "propositions_raccords.json").write_text(
        json.dumps(resultat["propositions_raccords"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    largeurs = resultat["largeur_apparente_px"][resultat["squelette_observe"]]
    largeurs = largeurs[np.isfinite(largeurs)]
    graphe = voisins_graphe(resultat["squelette_continu"])
    bilan = {
        "mode_suivi": resultat.get("mode_suivi", "local"),
        "nombre_raccords_predits": len(resultat["raccords"]),
        "fragments_avant": ndi.label(resultat["squelette_observe"], np.ones((3, 3)))[1],
        "fragments_apres": ndi.label(resultat["squelette_continu"], np.ones((3, 3)))[1],
        "extremites_restantes": sum(len(v) == 1 for v in graphe.values()),
        "jonctions_restantes": sum(len(v) > 2 for v in graphe.values()),
        "nombre_courbes_exportees": len(resultat["courbes"]),
        "largeur_mediane_observee_px": float(np.median(largeurs)) if len(largeurs) else None,
        "nature_largeur": "FWHM du contraste, pas une mesure de l'épaisseur physique du plomb",
        "nature_raccords": "Hypothèses en 2D à valider avec l'image et les coupes voisines",
        "couleurs": {"observe": "rouge", "predit": "orange", "direction": "cyan", "ruban": "bleu"},
    }
    (dossier / "bilan_suivi.json").write_text(
        json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
