"""Moyenne glissante et raccords entre polylignes compatibles, sans référence."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from segmentation_guidee import echantillonner
from suivi_couches import choisir_raccords_globaux, courbe_bezier, rasteriser


def moyenne_directionnelle(reponse, gris, rayon=18.):
    """Moyenne la réponse le long des bandes estimées sur le fond gris."""
    carte, gris = np.asarray(reponse, np.float32), np.asarray(gris, np.float32)
    if (carte.ndim != 2 or gris.shape != carte.shape or not np.isfinite(carte).all()
            or not np.isfinite(gris).all() or (carte < 0).any()
            or not np.isfinite(rayon) or not 0 <= rayon <= 100):
        raise ValueError("Fond et réponse 2D finis de même taille, rayon entre 0 et 100 px attendus.")
    if rayon == 0:
        return carte.copy()
    dx = ndi.gaussian_filter(gris, 1.5, order=(0, 1))
    dy = ndi.gaussian_filter(gris, 1.5, order=(1, 0))
    jxx, jxy, jyy = [ndi.gaussian_filter(v, 5) for v in (dx*dx, dx*dy, dy*dy)]
    angle = .5*np.arctan2(2*jxy, jxx-jyy)+np.pi/2
    coherence = np.hypot(jxx-jyy, 2*jxy)/(jxx+jyy+1e-8)
    y, x = np.indices(carte.shape, dtype=np.float32)
    sy, sx = np.sin(angle), np.cos(angle)
    c2, s2 = np.cos(2*angle), np.sin(2*angle)
    abscisses = np.linspace(-rayon, rayon, 13)
    poids = np.exp(-.5*(abscisses/(rayon*.55))**2)
    poids /= poids.sum()
    moyenne = np.zeros_like(carte)
    for delta, poids_delta in zip(abscisses, poids):
        milieu = [y+.5*delta*sy, x+.5*delta*sx]
        theta = .5*np.arctan2(ndi.map_coordinates(s2, milieu, order=1, mode="nearest"),
                             ndi.map_coordinates(c2, milieu, order=1, mode="nearest"))
        tx, ty = np.cos(theta), np.sin(theta)
        signe = np.where(sx*tx+sy*ty >= 0, 1., -1.).astype(np.float32)
        moyenne += poids_delta*ndi.map_coordinates(carte, [y+delta*ty*signe, x+delta*tx*signe],
                                                   order=1, mode="nearest")
    alpha = .85*coherence
    return carte*(1-alpha)+moyenne*alpha


def moyenne_glissante(points, observes=None, rayon=5., deplacement_max=2.):
    """Moyenne X,Y le long de l'arc à pas de 1 px, sans mélanger les plis."""
    points = np.asarray(points, float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError("Une polyligne finie d'au moins deux points X,Y est nécessaire.")
    if not np.isfinite([rayon, deplacement_max]).all() or not 0 <= rayon <= 100 or deplacement_max < 0:
        raise ValueError("Rayon de moyenne entre 0 et 100 px et déplacement maximal positif ou nul attendus.")
    observes = np.ones(len(points), bool) if observes is None else np.asarray(observes, bool)
    if observes.shape != (len(points),):
        raise ValueError("Un indicateur d'observation est nécessaire par point.")
    garder = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]
    points, observes = points[garder], observes[garder]
    if len(points) < 2:
        raise ValueError("La polyligne est de longueur nulle.")
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    abscisse = np.linspace(0, s[-1], int(np.ceil(s[-1]))+1)
    base = np.column_stack([np.interp(abscisse, s, coord) for coord in points.T])
    vu = np.interp(abscisse, s, observes.astype(float)) >= 1-1e-9
    ferme = np.linalg.norm(points[0]-points[-1]) < 1e-6
    taille = 2*int(round(rayon))+1
    if ferme:
        lisse = np.vstack([ndi.uniform_filter1d(base[:-1], taille, axis=0, mode="wrap"), base[0]])
        lisse[-1] = lisse[0]
    else:
        demi = taille//2
        prolonge = np.pad(base, ((demi, demi), (0, 0)), mode="reflect", reflect_type="odd")
        lisse = ndi.uniform_filter1d(prolonge, taille, axis=0)[demi:demi+len(base)]
    delta = lisse-base
    norme = np.linalg.norm(delta, axis=1)
    delta *= np.minimum(1., deplacement_max/np.maximum(norme, 1e-12))[:, None]
    if not ferme:
        delta *= np.minimum(1., np.minimum(abscisse, s[-1]-abscisse)/max(rayon, 1))[:, None]
    return base+delta, vu


def _tangente_sortante(points, cote):
    depuis_bout = points if cote == 0 else points[::-1]
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(depuis_bout, axis=0), axis=1))]
    indices = np.flatnonzero(s <= min(20., s[-1]))
    vecteur = -np.polynomial.polynomial.polyfit(s[indices], depuis_bout[indices], 1)[1]
    return vecteur/max(np.linalg.norm(vecteur), 1e-12)


def construire_contours(traces, reponse, rayon=5., distance_max=100., separation=4.):
    """Lisse chaque fragment, puis choisit ensemble des raccords sans croisement.

    Une extrémité ne reçoit qu'un raccord. Les cycles fabriqués par les raccords
    sont écartés : la feuille peut rester ouverte. Chaque intervalle ajouté est
    explicitement prédit. Le nombre final de contours n'est pas imposé.
    """
    reponse = np.asarray(reponse, np.float32)
    if (reponse.ndim != 2 or not np.isfinite(reponse).all() or (reponse < 0).any()
            or not np.isfinite([rayon, distance_max, separation]).all()
            or not 0 <= rayon <= 100 or distance_max <= 0 or separation < 1):
        raise ValueError("Réponse 2D positive, distance maximale > 0 et séparation >= 1 nécessaires.")
    normalisee = reponse/max(float(reponse.max()), 1e-12)
    lignes, observations = [], []
    for trace in traces:
        points, vu = moyenne_glissante(trace["points_xy"], trace.get("observes"), rayon)
        lignes.append(points)
        observations.append(vu)
    extremites = [(i, cote) for i, ligne in enumerate(lignes)
                  if np.linalg.norm(ligne[0]-ligne[-1]) > 1e-6 for cote in (0, 1)]
    candidats = []
    h, w = reponse.shape
    for i, (a, cote_a) in enumerate(extremites):
        p = lignes[a][0 if cote_a == 0 else -1]
        ta = _tangente_sortante(lignes[a], cote_a)
        for j in range(i+1, len(extremites)):
            b, cote_b = extremites[j]
            if a == b:
                continue
            q = lignes[b][0 if cote_b == 0 else -1]
            distance = float(np.linalg.norm(q-p))
            if not 1 < distance <= distance_max:
                continue
            tb = _tangente_sortante(lignes[b], cote_b)
            direction = (q-p)/distance
            accord0, accord1 = float(ta@direction), float(-tb@direction)
            if min(accord0, accord1) < np.cos(np.deg2rad(55)):
                continue
            obstacles = []
            for k, ligne in enumerate(lignes):
                if k in (a, b):
                    cote = cote_a if k == a else cote_b
                    # Seul le voisinage immédiat du bout raccordé est autorisé.
                    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ligne, axis=0), axis=1))]
                    local = arc if cote == 0 else arc[-1]-arc
                    obstacles.append(ligne[local > max(12., 3*separation)])
                else:
                    obstacles.append(ligne)
            obstacle = cKDTree(np.vstack(obstacles))
            meilleur = None
            for facteur in (.25, .4, .6):
                pont, _ = courbe_bezier(p, q, ta, tb, facteur*distance, facteur*distance)
                if ((pont < 0).any() or (pont[:, 0] > w-1).any() or (pont[:, 1] > h-1).any()
                        or (obstacle.query(pont)[0] < separation).any()):
                    continue
                longueur = float(np.linalg.norm(np.diff(pont, axis=0), axis=1).sum())
                signal = float(echantillonner(normalisee, pont).mean())
                score = (.6*distance/distance_max + .5*(2-accord0-accord1)
                         + .5*(longueur/distance-1)-.2*signal)
                if score > 1.:
                    continue
                if meilleur is None or score < meilleur["score"]:
                    meilleur = {"i": i, "j": j, "points": rasteriser(pont[:, ::-1]),
                                "pont_xy": pont, "score": score, "signal_moyen": signal,
                                "longueur_px": longueur, "largeur_depart_px": separation,
                                "largeur_arrivee_px": separation}
            if meilleur is not None:
                candidats.append(meilleur)
    choisis = choisir_raccords_globaux(candidats, len(extremites))
    parents = list(range(len(lignes)))
    def racine(i):
        while parents[i] != i:
            i = parents[i]
        return i
    retenus, jonctions = [], {}
    for indice in sorted(choisis, key=lambda k: candidats[k]["score"]):
        candidat = candidats[indice]
        a, ca = extremites[candidat["i"]]
        b, cb = extremites[candidat["j"]]
        ra, rb = racine(a), racine(b)
        if ra == rb:
            continue
        parents[ra] = rb
        retenus.append(candidat)
        jonctions[(a, ca)] = (b, cb, candidat["pont_xy"])
        jonctions[(b, cb)] = (a, ca, candidat["pont_xy"][::-1])
    contours, utilises = [], set()
    for depart in range(len(lignes)):
        if depart in utilises:
            continue
        # Trouver un bout libre du chemin, même si le premier fragment est au milieu.
        courant, entree = depart, 0
        while (courant, entree) in jonctions:
            courant, cote, _ = jonctions[(courant, entree)]
            entree = 1-cote
        morceaux, vus, origines = [], [], []
        while True:
            utilises.add(courant)
            origines.append(traces[courant].get("id", courant+1))
            morceaux.append(lignes[courant] if entree == 0 else lignes[courant][::-1])
            vus.append(observations[courant] if entree == 0 else observations[courant][::-1])
            sortie = (courant, 1-entree)
            if sortie not in jonctions:
                break
            courant, entree, pont = jonctions[sortie]
            morceaux.append(pont[1:-1])
            vus.append(np.zeros(len(pont)-2, bool))
        xy, vu = np.vstack(morceaux), np.concatenate(vus)
        contours.append({"points_xy": xy, "observes": vu, "fragments_source": origines,
                         "longueur_px": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                         "jonctions_squelette": 0})
    contours.sort(key=lambda t: -t["longueur_px"])
    for i, contour in enumerate(contours, 1):
        contour["id"] = i
    raccords = [{k: c[k] for k in ("score", "signal_moyen", "longueur_px")} |
                {"depart_fragment": traces[extremites[c["i"]][0]].get("id", extremites[c["i"]][0]+1),
                 "arrivee_fragment": traces[extremites[c["j"]][0]].get("id", extremites[c["j"]][0]+1),
                 "points_xy": c["pont_xy"].tolist(), "statut": "prediction"} for c in retenus]
    return {"contours": contours, "raccords": raccords, "nombre_fragments_entree": len(traces),
            "nombre_candidats": len(candidats), "rayon_moyenne_px": rayon,
            "distance_raccord_max_px": distance_max, "separation_px": separation,
            "note": "La moyenne porte sur chaque arc ; les raccords restent des prédictions à contrôler."}


def enregistrer_continuite(resultat, gris, dossier):
    dossier = Path(dossier)
    image = Image.fromarray(np.uint8(np.rint(np.clip(gris, 0, 1)*255))).convert("RGB")
    dessin = ImageDraw.Draw(image)
    principal = image.copy()
    dessin_principal = ImageDraw.Draw(principal)
    centre = np.zeros(gris.shape, bool)
    predictions = np.zeros(gris.shape, bool)
    with ((dossier/"contours_continus.csv").open("w", newline="", encoding="utf-8") as fichier,
          (dossier/"contour_principal.csv").open("w", newline="", encoding="utf-8") as fichier_principal):
        table = csv.writer(fichier)
        table_principal = csv.writer(fichier_principal)
        entete = ["contour", "ordre", "x", "y", "s_px", "observe"]
        table.writerow(entete)
        table_principal.writerow(entete)
        for contour in resultat["contours"]:
            xy, vu = contour["points_xy"], contour["observes"]
            s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            for i, ((x, y), arc, observe) in enumerate(zip(xy, s, vu)):
                ligne = [contour["id"], i, f"{x:.3f}", f"{y:.3f}", f"{arc:.3f}", int(observe)]
                table.writerow(ligne)
                if contour["id"] == 1:
                    table_principal.writerow(ligne)
            for i, (a, b) in enumerate(zip(xy[:-1], xy[1:])):
                observe = bool(vu[i] and vu[i+1])
                couleur = (255, 55, 55) if observe else (255, 170, 30)
                dessin.line([tuple(a), tuple(b)], fill=couleur, width=2)
                if contour["id"] == 1:
                    dessin_principal.line([tuple(a), tuple(b)], fill=couleur, width=2)
                pixels = rasteriser(np.array([a, b])[:, ::-1])
                centre[tuple(pixels.T)] = True
                if not observe:
                    predictions[tuple(pixels.T)] = True
    image.save(dossier/"superposition_continuite.png")
    principal.save(dossier/"superposition_contour_principal.png")
    Image.fromarray(np.uint8(centre)*255).save(dossier/"centre_continu.png")
    Image.fromarray(np.uint8(predictions)*255).save(dossier/"raccords_predits.png")
    bilan = {k: v for k, v in resultat.items() if k != "contours"}
    bilan["nombre_contours"] = len(resultat["contours"])
    bilan["contours"] = [{k: c[k] for k in ("id", "fragments_source", "longueur_px")}
                         for c in resultat["contours"]]
    (dossier/"bilan_continuite.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
