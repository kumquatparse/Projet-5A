"""Extraction de courbes sans ramifications dans un squelette de couches.

Le filtrage privilégie la continuité tangentielle aux jonctions. Il peut créer
des coupures là où la couche est ambiguë ; il ne valide pas son identité physique.
"""

from __future__ import annotations

from heapq import heappop, heappush
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi

from suivi_couches import voisins_graphe, courbes_ordonnees


def decrire_squelette(squelette):
    g = voisins_graphe(squelette)
    return {"pixels": int(squelette.sum()),
            "jonctions": sum(len(v) >= 3 for v in g.values()),
            "extremites": sum(len(v) == 1 for v in g.values()),
            "fragments": int(ndi.label(squelette, np.ones((3, 3)))[1])}


def _bras(port, zone, graphe, reponse, recul):
    points = [port]
    precedent = next((q for q in graphe[port] if q in zone), None)
    courant = port
    while len(points) < recul:
        candidats = [q for q in graphe[courant] if q != precedent and q not in zone]
        if len(candidats) != 1:
            break
        suivant = candidats[0]
        points.append(suivant)
        precedent, courant = courant, suivant
        if len(graphe[courant]) != 2:
            break
    pts = np.asarray(points, float)
    contacts = [q for q in graphe[port] if q in zone]
    origine = np.mean(contacts, axis=0)
    # Une moyenne locale résiste mieux aux marches d'escalier du squelette.
    direction = np.mean(pts[-min(4, len(pts)):], axis=0)-origine
    norme = float(np.linalg.norm(direction))
    direction /= max(norme, 1e-10)
    qualite = float(np.mean(reponse[tuple(pts.astype(int).T)]))
    return direction, len(points), qualite


def _chemin_interne(debut, fin, zone, graphe, reponse):
    permis = zone | {debut, fin}
    tas = [(0., debut)]
    distances, parents = {debut: 0.}, {}
    while tas:
        cout, p = heappop(tas)
        if cout > distances[p]:
            continue
        if p == fin:
            chemin = [fin]
            while chemin[-1] != debut:
                chemin.append(parents[chemin[-1]])
            return set(chemin)
        for q in graphe[p]:
            if q not in permis:
                continue
            pas = float(np.linalg.norm(np.subtract(q, p)))
            nouveau = cout + pas/(.15+.5*(float(reponse[p])+float(reponse[q])))
            if nouveau < distances.get(q, float("inf")):
                distances[q], parents[q] = nouveau, p
                heappush(tas, (nouveau, q))
    return set()


def _couper_depart(port, zone, graphe, longueur=6):
    """Laisse une séparation visible, même après épaississement d'affichage."""
    supprimer = {port}
    precedent = next(q for q in graphe[port] if q in zone)
    courant = port
    distance = 0.
    while len(graphe[courant]) == 2 and distance < longueur:
        suivant = next(q for q in graphe[courant] if q != precedent)
        if suivant in zone or len(graphe[suivant]) >= 3:
            break
        distance += float(np.linalg.norm(np.subtract(suivant, courant)))
        supprimer.add(suivant)
        precedent, courant = courant, suivant
    return supprimer


def reduire_ramifications(squelette, reponse=None, longueur_min=45,
                         recul=15, variation_max=.035):
    """Conserve des courbes de longueur suffisante, de degré au plus deux.

    Aux jonctions, sélectionne deux bras selon alignement, signal et support.
    Les courbes trop courtes ou très sinueuses sont ensuite rejetées. Aucune
    nouvelle liaison n'est inventée : le résultat est un sous-ensemble de l'entrée.
    """
    s = np.asarray(squelette, bool).copy()
    if s.ndim != 2:
        raise ValueError("Le squelette doit être une image 2D.")
    if (not np.isfinite(longueur_min) or longueur_min < 0
            or not isinstance(recul, int) or recul < 3
            or not np.isfinite(variation_max) or variation_max <= 0):
        raise ValueError("Paramètres de filtrage de courbes invalides.")
    r = np.ones(s.shape, np.float32) if reponse is None else np.asarray(reponse, np.float32)
    if r.shape != s.shape or not np.isfinite(r).all() or (r < 0).any() or (r > 1).any():
        raise ValueError("La réponse doit être finie, entre 0 et 1 et de même forme que le squelette.")
    avant = decrire_squelette(s)
    iterations = 0
    for iterations in range(1, 25):
        g = voisins_graphe(s)
        jonctions = [p for p, voisins in g.items() if len(voisins) >= 3]
        if not jonctions:
            break
        masque_j = np.zeros(s.shape, bool)
        masque_j[tuple(np.asarray(jonctions).T)] = True
        voisinage = s & ndi.binary_dilation(masque_j)
        labels, nombre = ndi.label(voisinage, np.ones((3, 3)))
        supprimer = set()
        for numero, limites in enumerate(ndi.find_objects(labels), 1):
            if limites is None:
                continue
            yy, xx = np.nonzero(labels[limites] == numero)
            zone = set(zip((yy+limites[0].start).tolist(), (xx+limites[1].start).tolist()))
            ports = sorted({q for p in zone for q in g[p] if q not in zone})
            bras = {q: _bras(q, zone, g, r, recul) for q in ports}
            meilleur = None
            for a, b in combinations(ports, 2):
                da, la, qa = bras[a]
                db, lb, qb = bras[b]
                # Les bras trop courts sont surtout des ponts entre jonctions
                # rapprochées ; leur support est pénalisé, sans changer l'angle.
                alignement = (1-float(da@db))/2
                score = 3*alignement+2*(qa+qb)/2+.5*min(la, lb)/recul
                chemin = _chemin_interne(a, b, zone, g, r)
                if chemin and (meilleur is None or score > meilleur[0]):
                    meilleur = (score, a, b, chemin)
            if meilleur is None:
                supprimer.update(zone)
            else:
                _, a, b, chemin = meilleur
                supprimer.update(zone-chemin)
                for port in set(ports)-{a, b}:
                    supprimer.update(_couper_depart(port, zone, g))
        if not supprimer:
            supprimer.update(jonctions)
        s[tuple(np.asarray(sorted(supprimer)).T)] = False

    # Un changement de voisinage peut faire apparaître une diagonale auparavant
    # redondante. Ouvrir les rares jonctions résiduelles garantit des courbes simples.
    residuelles = [p for p, v in voisins_graphe(s).items() if len(v) >= 3]
    if residuelles:
        s[tuple(np.asarray(residuelles).T)] = False
    # Répéter au besoin : supprimer un pixel peut révéler une nouvelle diagonale.
    for _ in range(8):
        residuelles = [p for p, v in voisins_graphe(s).items() if len(v) >= 3]
        if not residuelles:
            break
        s[tuple(np.asarray(residuelles).T)] = False

    retenu = np.zeros(s.shape, bool)
    rejet_courtes = rejet_sinueuses = 0
    for courbe in courbes_ordonnees(s):
        pas = np.linalg.norm(np.diff(courbe, axis=0), axis=1)
        longueur = float(pas.sum())
        if longueur < longueur_min:
            rejet_courtes += 1
            continue
        fermee = len(courbe) > 2 and np.array_equal(courbe[0], courbe[-1])
        if len(courbe) >= 8 and not fermee:
            lisse = ndi.gaussian_filter1d(courbe.astype(float), 2.5, axis=0, mode="nearest")
            derivee = np.gradient(lisse, axis=0)
            angles = np.unwrap(np.arctan2(derivee[:, 0], derivee[:, 1]))
            variation = float(np.abs(np.diff(angles)).sum())/max(longueur, 1)
            if variation > variation_max:
                rejet_sinueuses += 1
                continue
        retenu[tuple(courbe.T)] = True
    # Aucun nœud supprimé n'est réintroduit dans la sortie.
    apres = decrire_squelette(retenu)
    if apres["jonctions"]:
        raise RuntimeError("Des ramifications subsistent après le filtrage.")
    bilan = {"avant": avant, "apres": apres, "longueur_min_px": longueur_min,
             "variation_angulaire_max_rad_par_px": variation_max,
             "courbes_courtes_rejetees": rejet_courtes,
             "courbes_sinueuses_rejetees": rejet_sinueuses,
             "iterations": iterations,
             "fraction_pixels_conserves": float(retenu.sum()/max(avant["pixels"], 1))}
    return retenu, bilan


def filtrer_resultat(resultat, longueur_min=45):
    """Filtre les tracés et la bande associée avant une propagation vers n+1."""
    original = resultat["squelette"].copy()
    propre, bilan = reduire_ramifications(original, resultat["reponse"], longueur_min=longueur_min)
    masque = np.zeros(original.shape, bool)
    if original.any() and propre.any():
        _, proches = ndi.distance_transform_edt(~original, return_indices=True)
        masque = resultat["masque"] & propre[tuple(proches)]
        masque |= propre
    resultat.update({"squelette_avant_filtrage": original,
                     "squelette": propre, "masque": masque,
                     "bilan_filtrage_branches": bilan})
    return bilan


def filtrer_etat_suivi(resultat, etat, longueur_min=80):
    """Applique aussi le nettoyage à l'état qui sera propagé vers la coupe n+1."""
    bilan = filtrer_resultat(resultat, longueur_min)
    propre = resultat["squelette"]
    etat.squelette &= propre
    etat.confiance[~etat.squelette] = 0
    etat.age[~etat.squelette] = 0
    resultat["squelette_suivi_z"] = propre.copy()
    resultat["squelette_recupere_z"] = propre & ~resultat["masque_independant"]
    resultat["squelette_observe_affichage_z"] = propre & resultat["masque_independant"]
    resultat["bilan_suivi_z"].update({
        "pixels_squelette_suivi": int(propre.sum()),
        "pixels_squelette_recuperes": int(resultat["squelette_recupere_z"].sum()),
        "pixels_masque_ajoutes": int((resultat["masque"] & ~resultat["masque_independant"]).sum()),
        "fragments_suivis": bilan["apres"]["fragments"],
        "jonctions_apres_filtrage": bilan["apres"]["jonctions"],
        "age_max_propage": int(etat.age.max()),
    })
    return bilan


def filtrer_continuite(resultat, longueur_min=80):
    """Garde aussi les exports de raccords spatiaux sans ramifications."""
    propre, bilan = reduire_ramifications(resultat["squelette_continu"],
                                         resultat["reponse"], longueur_min)
    resultat["squelette_continu"] = propre
    resultat["squelette_observe"] &= propre
    resultat["prediction"] &= propre
    resultat["courbes"] = courbes_ordonnees(propre)
    ruban = np.zeros(propre.shape, bool)
    if propre.any():
        distances, proches = ndi.distance_transform_edt(~propre, return_indices=True)
        rayon = resultat["largeur_apparente_px"][tuple(proches)]/2
        ruban = distances <= np.nan_to_num(rayon, nan=-1)
    resultat["ruban_estime"] = ruban
    return bilan
