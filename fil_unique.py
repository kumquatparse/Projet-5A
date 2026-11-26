"""Un profil ouvert en spirale, estimé sur la coupe sans repères manuels."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu
from skimage.morphology import convex_hull_image, isotropic_closing, skeletonize

from continuite_contours import moyenne_glissante
from profil_spirale import cartes_reponse, chemin_dp, controle_geometrie, densifier_simple
from segmentation_guidee import ChampSegmentation, echantillonner
from suivi_couches import rasteriser, voisins_graphe


def _squelette(points, forme):
    masque = np.zeros(forme, bool)
    pixels = rasteriser(points[:, ::-1])
    masque[tuple(pixels.T)] = True
    masque = skeletonize(masque)
    graphe = voisins_graphe(masque)
    _, composantes = ndi.label(masque, np.ones((3, 3)))
    return masque, {"composantes_squelette": int(composantes),
                    "extremites_squelette": sum(len(v) == 1 for v in graphe.values()),
                    "jonctions_squelette": sum(len(v) > 2 for v in graphe.values())}


def _estimer_axe(reponse):
    ys, xs = np.nonzero(reponse > max(.025, .05*float(reponse.max())))
    if len(xs) < 100:
        raise ValueError("Pas assez de bandes visibles pour estimer un profil en spirale.")
    points = np.column_stack([xs, ys])
    poids = reponse[ys, xs]
    centre = np.average(points, axis=0, weights=poids)
    delta = points-centre
    valeurs, vecteurs = np.linalg.eigh((delta.T*poids)@delta/poids.sum())
    if valeurs[-1] < 1.5*max(valeurs[0], 1e-8):
        raise ValueError("La coupe ne présente pas un rouleau suffisamment allongé.")
    tangente = vecteurs[:, -1]
    tangente *= np.sign(tangente[np.argmax(abs(tangente))])
    normale = np.array([tangente[1], -tangente[0]])
    limites = np.percentile(delta@tangente, [25, 75])
    demi_longueur = float(np.diff(limites)[0]/2)
    centre += np.mean(limites)*tangente
    champ = ChampSegmentation(reponse)
    demi_fenetre = float(np.clip(demi_longueur*.32, 12, 90))
    central = abs((points-centre)@tangente) < demi_fenetre
    angles = champ.angle[ys[central], xs[central]]
    fiabilite = champ.fiabilite[ys[central], xs[central]]
    z = np.sum(poids[central]*fiabilite*np.exp(2j*angles))
    direction_bandes = np.array([np.cos(np.angle(z)/2), np.sin(np.angle(z)/2)])
    if direction_bandes@tangente < 0:
        direction_bandes *= -1
    projection = (points-centre)@normale
    rayons_profil = np.arange(np.percentile(projection, 1)-12,
                              np.percentile(projection, 99)+12)
    return centre, tangente, normale, demi_longueur, demi_fenetre, direction_bandes, rayons_profil


def _estimer_geometrie(reponse, separation, carte_contraste=None):
    centre, tangente, normale, demi_longueur, demi_fenetre, direction_bandes, rayons_profil = _estimer_axe(reponse)
    grille = (centre + np.linspace(-demi_fenetre, demi_fenetre, 41)[:, None, None]*direction_bandes
              + rayons_profil[None, :, None]*normale)
    profil = ndi.gaussian_filter1d(echantillonner(reponse, grille).mean(axis=0), 1)
    if carte_contraste is not None:
        # Les couches d'une feuille déformée ne sont pas toujours parallèles.
        # Rechercher une pente locale par traversée conserve les bandes faibles
        # qui disparaissent dans la moyenne prise suivant une direction unique.
        profils = []
        abscisses = np.linspace(-demi_fenetre, demi_fenetre, len(grille))
        for pente in np.linspace(-.23, .23, 13):
            grid = grille + pente * abscisses[:, None, None] * normale
            sato = echantillonner(reponse, grid).mean(axis=0)
            contraste = echantillonner(carte_contraste, grid).mean(axis=0)
            profils.append(ndi.gaussian_filter1d(sato + .27*contraste, 1))
        profil = np.max(profils, axis=0)
        # Le niveau de fond du contraste varie dans l'enveloppe et ne doit
        # pas déterminer à lui seul le seuil de proéminence.
        proeminence = .13*float(np.ptp(profil))
    else:
        proeminence = .2*float(profil.max())
    pics, infos = find_peaks(profil, distance=max(6, round(1.2*separation)),
                            prominence=proeminence)
    if len(pics) % 2:
        pics = np.delete(pics, int(np.argmin(infos["prominences"])))
    if not 2 <= len(pics) <= 16:
        raise ValueError(f"Nombre de traversées insuffisant ou ambigu : {len(pics)}.")
    bandes = rayons_profil[pics]
    milieu = .5*(bandes[len(bandes)//2-1]+bandes[len(bandes)//2])
    centre += milieu*normale
    bandes -= milieu
    return centre, tangente, normale, demi_longueur, bandes


def _grille_demi_tour(centre, tangente, normale, demi_longueur, rayons, cote):
    u = np.linspace(0, demi_longueur, max(3, round(demi_longueur/4)))
    angles = np.linspace(0, np.pi, 97)
    if cote == "droite":
        centres = np.vstack([centre+u[:-1, None]*tangente,
                             np.tile(centre+demi_longueur*tangente, (len(angles), 1)),
                             centre+u[-2::-1, None]*tangente])
        directions = np.vstack([np.tile(normale, (len(u)-1, 1)),
                                np.cos(angles)[:, None]*normale+np.sin(angles)[:, None]*tangente,
                                np.tile(-normale, (len(u)-1, 1))])
    else:
        centres = np.vstack([centre-u[:-1, None]*tangente,
                             np.tile(centre-demi_longueur*tangente, (len(angles), 1)),
                             centre-u[-2::-1, None]*tangente])
        directions = np.vstack([np.tile(-normale, (len(u)-1, 1)),
                                -np.cos(angles)[:, None]*normale-np.sin(angles)[:, None]*tangente,
                                np.tile(normale, (len(u)-1, 1))])
    return centres[:, None]+directions[:, None]*rayons[None, :, None]


def _enveloppe(gris):
    masque = isotropic_closing(ndi.gaussian_filter(gris, 2) > threshold_otsu(gris), radius=8)
    labels, nombre = ndi.label(masque)
    if not nombre:
        return np.zeros_like(gris)
    tailles = np.bincount(labels.ravel())
    tailles[0] = 0
    return ndi.binary_fill_holes(labels == int(tailles.argmax())).astype(np.float32)


def _domaine_rouleau(corps):
    """Autorise les interstices de la feuille dans l'enveloppe de la matière."""
    points = np.column_stack(np.nonzero(corps))
    if len(points) < 100:
        raise ValueError("La matière visible est insuffisante pour localiser le rouleau.")
    valeurs = np.linalg.eigvalsh(np.cov(points.T))
    if valeurs[-1] < 1.55*max(valeurs[0], 1e-8):
        raise ValueError("L'enveloppe de matière ne correspond pas à un rouleau allongé.")
    coque = convex_hull_image(corps > .5)
    distance = ndi.distance_transform_edt(~coque)
    marge = float(np.clip(.22*np.sqrt(valeurs[0]), 6, 18))
    return distance <= marge


def _couverture_crete(reponse, points, domaine):
    """Fraction pondérée de crêtes proches du fil, sans annotation externe."""
    champ = ChampSegmentation(reponse)
    seuil = max(.025, .10*float(reponse.max()))
    cretes = champ.cretes & (reponse >= seuil) & domaine
    if not cretes.any():
        return None
    indices = rasteriser(points[:, ::-1])
    centres = np.zeros_like(domaine)
    centres[tuple(indices.T)] = True
    distances = ndi.distance_transform_edt(~centres)[cretes]
    return float(np.average(distances <= 10, weights=reponse[cretes]))


def _prior_exterieur(corps, grille, rayons):
    occupe = echantillonner(corps, grille) > .5
    bord = np.max(np.where(occupe, rayons, 0), axis=1)
    cible = ndi.gaussian_filter1d(ndi.median_filter(bord, 7), 3)-6
    poids = np.zeros(len(bord))
    base = (len(bord)-97)//2
    poids[base:base+97] = np.sin(np.linspace(0, np.pi, 97))**1.5
    poids *= bord > 20
    return 1.2*poids[:, None]*np.exp(-.5*((rayons-cible[:, None])/17)**2)


def _prolonger_bout(centre, tangente, normale, demi_longueur, rayon_depart,
                    carte, reponse, obstacles, separation, rayon_max):
    rayons = np.arange(-50., rayon_max, 1.5)
    abscisses = np.linspace(0, -demi_longueur, max(3, round(demi_longueur/3)))
    grille = (centre+abscisses[:, None, None]*tangente
              + rayons[None, :, None]*normale)
    gain = echantillonner(carte, grille)-.08*((rayons[None]-rayon_depart)/70)**2
    valide = np.all((grille >= 1) & (grille < np.asarray(carte.shape[::-1])-2), axis=-1)
    if len(obstacles):
        valide &= cKDTree(obstacles).query(grille.reshape(-1, 2))[0].reshape(grille.shape[:2]) >= separation
    gain[~valide] = -np.inf
    depart = int(np.argmin(abs(rayons-rayon_depart)))
    # Le germe est le même point que le début du demi-tour, sans arrondi radial.
    grille[0, depart] = centre+rayon_depart*normale
    etat = np.full(len(rayons), -np.inf)
    etat[depart] = gain[0, depart]
    deltas = np.arange(-4, 5)
    provenance = np.arange(len(rayons))[:, None]-deltas
    autorise = (provenance >= 0) & (provenance < len(rayons))
    provenance = provenance.clip(0, len(rayons)-1)
    historique = []
    for signal in gain[1:]:
        candidats = etat[provenance]-.055*deltas[None]**2
        candidats[~autorise] = -np.inf
        choix = candidats.argmax(axis=1)
        historique.append(provenance[np.arange(len(rayons)), choix])
        etat = candidats[np.arange(len(rayons)), choix]+signal
    if not np.isfinite(etat).any():
        return grille[0, depart][None]
    indice = int(etat.argmax())
    chemin = [indice]
    for historique_ligne in historique[::-1]:
        indice = int(historique_ligne[indice])
        chemin.append(indice)
    points = grille[np.arange(len(grille)), chemin[::-1]]
    dense = densifier_simple(points)
    signal = echantillonner(reponse, dense)
    fiables = np.flatnonzero(signal >= max(.015, .1*float(np.percentile(signal, 90))))
    return dense[:max(1, int(fiables[-1])+1)] if len(fiables) else dense[:1]


def construire_fil_unique(reponse, gris, separation=10., carte_apprise=None, *, strategie="historique"):
    """Estime axe et bandes, puis optimise une unique spirale ordonnée.

    Quatre sens de parcours sont comparés sur le signal de la coupe. Le poster,
    les anciennes coordonnées et les fragments précédents ne sont pas utilisés.
    Un cas incompatible avec ce modèle est signalé au lieu de renvoyer plusieurs fils.
    """
    reponse, gris = np.asarray(reponse, np.float32), np.asarray(gris, np.float32)
    if (reponse.ndim != 2 or gris.shape != reponse.shape or min(reponse.shape) < 20
            or not np.isfinite(reponse).all() or not np.isfinite(gris).all()
            or (reponse < 0).any() or not np.isfinite(separation) or separation < 3):
        raise ValueError("Réponse positive et fond 2D finis de même taille, séparation >= 3 px attendus.")
    if strategie not in ("historique", "robuste", "multifenetre"):
        raise ValueError("Stratégie de fil inconnue.")
    reponse = reponse/max(float(reponse.max()), 1e-12)
    carte = cartes_reponse(gris)["intensite_fusion"]
    corps = _enveloppe(gris)
    domaine = None
    if strategie != "historique":
        domaine = _domaine_rouleau(corps)
        reponse = np.where(domaine, reponse, 0.)
        reponse /= max(float(reponse.max()), 1.e-12)
        estimateur = _estimer_geometrie
        if strategie == "multifenetre":
            from fil_candidats_projet import estimer_geometrie_multifenetre
            estimateur = estimer_geometrie_multifenetre
        centre, t, n, demi_longueur, bandes = estimateur(
            reponse, separation, np.where(domaine, carte, 0.))
    else:
        centre, t, n, demi_longueur, bandes = _estimer_geometrie(reponse, separation)
    rayons = np.arange(2., max(abs(bandes))*1.9+30, 1.5)
    if carte_apprise is not None:
        carte_apprise = np.asarray(carte_apprise, np.float32)
        if (carte_apprise.shape != gris.shape or not np.isfinite(carte_apprise).all()
                or (carte_apprise < 0).any() or (carte_apprise > 1).any()):
            raise ValueError("La carte apprise doit être une probabilité 2D de même taille.")
        carte = .75*carte+.25*carte_apprise
    candidats, diagnostics = [], []
    for sens in (1, -1):
        for phase in (1, -1):
            tangente, normale = t*sens, n*phase
            bas = np.sort(abs(bandes[bandes*phase > 0]))
            haut = np.sort(abs(bandes[bandes*phase < 0]))
            indices_bas = np.array([np.argmin(abs(rayons-r)) for r in bas])
            indices_haut = np.array([np.argmin(abs(rayons-r)) for r in haut])
            precedent = {"gauche": None, "droite": None}
            grilles = {cote: _grille_demi_tour(centre, tangente, normale, demi_longueur, rayons, cote)
                       for cote in precedent}
            interdits = {cote: echantillonner(domaine.astype(np.float32), grille) < .5
                         for cote, grille in grilles.items()} if domaine is not None else {}
            arcs = []
            try:
                for i in range(len(bas)):
                    for cote, depart, arrivee in (
                        ("droite", indices_bas[i], indices_haut[i]),
                        ("gauche", indices_haut[i], indices_bas[i+1] if i+1 < len(bas) else None)):
                        if arrivee is None:
                            continue
                        prior = (_prior_exterieur(corps, grilles[cote], rayons)
                                 if cote == "gauche" and i == len(bas)-2 else None)
                        arc, radial = chemin_dp(grilles[cote], carte, depart, arrivee, precedent[cote],
                                               3., separation, 2., rayons=rayons, prior=prior,
                                               interdit=interdits.get(cote))
                        arcs.append(arc)
                        precedent[cote] = densifier_simple(arc), radial
                interne = _prolonger_bout(centre, tangente, normale, demi_longueur, rayons[indices_bas[0]],
                                         carte, reponse, densifier_simple(np.vstack(arcs[1:]))
                                         if len(arcs) > 1 else np.empty((0, 2)), separation/2, rayons[-1]+30)
                externe = _prolonger_bout(centre, tangente, -normale, demi_longueur, rayons[indices_haut[-1]],
                                         carte, reponse, densifier_simple(np.vstack(arcs[:-1]))
                                         if len(arcs) > 1 else np.empty((0, 2)), separation/2, rayons[-1]+30)
                points = np.vstack([externe[::-1], *[a[::-1] for a in arcs[::-1]], interne])
                garder = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-7]
                points, _ = moyenne_glissante(points[garder], rayon=8, deplacement_max=2)
                geometrie = controle_geometrie(points)
                if geometrie["intersections"] or (geometrie["distance_bras_eloignes_px"] or 0) < 3:
                    raise ValueError("Le parcours touche ou croise un autre passage.")
                _, topologie = _squelette(points, gris.shape)
                if tuple(topologie.values()) != (1, 2, 0):
                    raise ValueError("Le squelette ne constitue pas un seul fil à deux extrémités.")
                score = float(echantillonner(carte, points).mean())
                couverture = None
                classement = score
                if domaine is not None:
                    dans_domaine = echantillonner(domaine.astype(np.float32), points) >= .5
                    if float(dans_domaine.mean()) < .98:
                        raise ValueError("Le fil quitte l'enveloppe de matière.")
                    couverture = _couverture_crete(reponse, points, domaine)
                    classement = score + .35*(couverture or 0.)
                diagnostics.append({"sens": sens, "phase": phase, "score_image": score,
                                    "couverture_cretes_10px": couverture, **geometrie})
                candidats.append((classement, points, sens, phase, geometrie, score, couverture))
            except ValueError as erreur:
                diagnostics.append({"sens": sens, "phase": phase, "erreur": str(erreur)})
    if not candidats:
        raise ValueError("Aucune spirale unique sans croisement n'a pu être ajustée à cette coupe.")
    _, points, sens, phase, geometrie, score, couverture = max(candidats, key=lambda c: c[0])
    signal = echantillonner(reponse, points)
    seuil = max(.015, .1*float(np.percentile(signal, 90)))
    observes = signal >= seuil
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return {"points_xy": points, "observes": observes, "signaux": signal,
            "nombre_fils": 1, "nombre_traversees": len(bandes), "nombre_demi_tours": len(bandes)-1,
            "longueur_px": float(s[-1]), "geometrie": geometrie,
            "fraction_longueur_estimee": float(np.diff(s)[~(observes[:-1] & observes[1:])].sum()/s[-1]),
            "axe_centre_xy": centre.tolist(), "axe_tangente_xy": t.tolist(),
            "demi_longueur_axe_px": demi_longueur, "bandes_transversales_px": bandes.tolist(),
            "sens": sens, "phase": phase, "score_image": score, "seuil_observation": seuil,
            "guidage_appris": carte_apprise is not None,
            "strategie": strategie,
            "couverture_cretes_10px": couverture,
            "hypotheses": diagnostics,
            "limite": "Spirale 2D estimée sous contrainte d'un fil ; les passages peu soutenus restent incertains."}


def enregistrer_fil_unique(resultat, gris, dossier, source=None):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=False)
    image = Image.fromarray(np.uint8(np.rint(np.clip(gris, 0, 1)*255))).convert("RGB")
    fiable = image.copy()
    points, observes = resultat["points_xy"], resultat["observes"]
    ImageDraw.Draw(image).line([tuple(p) for p in points], fill=(255, 50, 50), width=2)
    dessin = ImageDraw.Draw(fiable)
    for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
        dessin.line([tuple(a), tuple(b)], fill=(255, 50, 50) if observes[i] and observes[i+1]
                    else (255, 170, 30), width=2)
    masque, topologie = _squelette(points, gris.shape)
    if tuple(topologie.values()) != (1, 2, 0):
        raise ValueError("L'export nécessite un fil connecté à deux extrémités et sans branche.")
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    with (dossier/"fil_unique.csv").open("w", newline="", encoding="utf-8") as fichier:
        table = csv.writer(fichier)
        table.writerow(["fil", "ordre", "x", "y", "s_px", "observe", "reponse"])
        for i, ((x, y), arc, vu, signal) in enumerate(zip(points, s, observes, resultat["signaux"])):
            table.writerow([1, i, f"{x:.3f}", f"{y:.3f}", f"{arc:.3f}", int(vu), f"{signal:.6f}"])
    image.save(dossier/"fil_unique.png")
    fiable.save(dossier/"fiabilite_fil_unique.png")
    Image.fromarray(np.uint8(masque)*255).save(dossier/"squelette_fil_unique.png")
    bilan = {k: v for k, v in resultat.items() if k not in ("points_xy", "observes", "signaux")}
    bilan.update(source=source, **topologie,
                 legende_fiabilite={"rouge": "réponse filtrée suffisante", "orange": "passage estimé, signal faible"})
    (dossier/"bilan_fil_unique.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
