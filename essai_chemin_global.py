"""Suivi continu d'une feuille roulée à partir de repères et de crêtes 2D.

Le guide est donné dans la vue du RAW transposé et recadré. Le poster d'Andrew
intervient seulement au calcul des mesures après génération de chaque tracé.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from shutil import disk_usage

import numpy as np
from PIL import ImageDraw
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from comparer_pretraitements import (
    VolumeRaw, barres_orientees, contraste_local, detecter_couches, difference_gaussiennes,
    evaluer, image_grise, normaliser, planche, reference_poster, superposer, vue,
)
from essai_comparaison_andrew import DEBUT_CROP


SORTIE = Path("resultats_andrew_1800/optimisation_chemin_global")
RESERVE = 12 * 1024**3
BUDGET = 12 * 1024**2
INDEX = 1800
BRANCHES = [167, 408, 214, 370, 247, 339, 279, 315]
DEMI_TOURS = [(838, 243), (23, 456), (786, 244), (135, 380), (734, 258), (175, 341), (714, 260)]
EXTREMITES = [(227, 169), (254, 321)]
X_TRANSECT = 500
PENTES_GAUCHE = [-.02, -.24, -.04, -.18, -.03, -.145, -.04, -.025]
PENTES_DROITE = [-.055, -.13, -.13, -.11, -.16, -.10, -.19, -.12]


def place_disponible(sortie):
    parent = sortie
    while not parent.exists():
        parent = parent.parent
    libre = disk_usage(parent).free
    if libre < RESERVE + BUDGET:
        raise OSError(f"Espace disponible {libre/1024**3:.2f} Gio. Export annulé.")
    return libre


def parametrer(points, pas):
    points = np.asarray(points, float)
    longueur = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    nouveau = np.linspace(0, longueur[-1], int(np.ceil(longueur[-1]/pas))+1)
    return np.column_stack([np.interp(nouveau, longueur, p) for p in points.T]), nouveau


def inferer_transect(carte, x_centre, nombre, y_min, y_max):
    """Cherche les pics d'une moyenne intégrée le long de plusieurs inclinaisons."""
    x0, x1 = max(0, x_centre-180), min(carte.shape[1], x_centre+130)
    y_min, y_max = max(0, y_min), min(carte.shape[0], y_max)
    xx, yy = np.meshgrid(np.arange(x0, x1), np.arange(y_min, y_max))
    profils = []
    for pente in np.linspace(-.15, .02, 18):
        signaux = ndi.map_coordinates(carte, [yy+pente*(xx-x_centre), xx], order=1)
        profils.append(signaux.mean(axis=1))
    profil = np.max(profils, axis=0)
    pics, info = find_peaks(profil, distance=17, prominence=.03*np.ptp(profil))
    if len(pics) < nombre:
        raise ValueError(f"Seulement {len(pics)} pics séparés pour {nombre} traversées attendues.")
    bandes = np.sort(pics[np.argsort(info["prominences"])[-nombre:]]+y_min)
    ordre = [i//2 if i % 2 == 0 else nombre-1-i//2 for i in range(nombre)]
    return bandes[ordre].astype(int).tolist()


def inferer_pentes(carte, x_centre, branches, tournants):
    """Ajuste les inclinaisons dans les flancs sans échanger l'ordre des bandes."""
    pentes = np.linspace(-.28, .04, 65)
    ordre = np.argsort(branches)
    bandes = np.asarray(branches)[ordre]
    n = len(branches)
    reponses = []
    for cote in (-1, 1):
        limite = min(abs(x-x_centre) for x, _ in tournants if np.sign(x-x_centre) == cote)-45
        xxx = np.arange(40, limite+1)*cote
        if len(xxx) < 20:
            raise ValueError("Les plis sont trop près du transect pour estimer la pente.")
        positions = bandes[:, None, None]+pentes[None, :, None]*xxx
        xs = np.broadcast_to(x_centre+xxx, positions.shape)
        valeurs = ndi.map_coordinates(carte, [positions, xs], order=1)
        score = valeurs.mean(axis=-1)+.35*np.percentile(valeurs, 20, axis=-1)
        score -= .02*((pentes[None, :]+.08)/.2)**2
        terminus = bandes[:, None]+pentes[None, :]*xxx[-1]
        etat = score[0]
        predecesseurs = []
        for i in range(1, n):
            admissible = terminus[i, :, None] >= terminus[i-1, None, :]+8
            cumul = np.where(admissible, etat[None, :], -np.inf)
            predecesseurs.append(np.argmax(cumul, axis=-1))
            etat = score[i]+np.max(cumul, axis=-1)
        position = np.argmax(etat)
        if not np.isfinite(etat[position]):
            raise ValueError("Impossible d'estimer des pentes assez séparées.")
        cotes = np.empty(n, float)
        for i in range(n-1, -1, -1):
            cotes[ordre[i]] = pentes[position]
            if i > 0:
                position = predecesseurs[i-1][position]
        reponses.append(cotes.tolist())
    return reponses


def construire_guide(branches, demi_tours, extremites, x_transect, pentes_gauche, pentes_droite,
                     asymetrique=True):
    """Alterne segments autour d'un transect et deux quarts d'ellipse par pli."""
    if len(branches) != len(demi_tours)+1 or len(extremites) != 2:
        raise ValueError("Prévoir un demi-tour entre deux traversées et deux extrémités.")
    points = [extremites[0], (x_transect, branches[0])]
    angles = np.linspace(-np.pi/2, np.pi/2, 100)
    for i, (x, y) in enumerate(demi_tours):
        cote = 1 if x > x_transect else -1
        pentes = pentes_droite if cote == 1 else pentes_gauche
        rayon = np.clip(.43*abs(branches[i+1]-branches[i]), 16, 100)
        rayon_sortie = rayon
        if asymetrique and cote == -1:
            rayon_sortie = np.clip(.88*abs(branches[i+1]-y), rayon, .95*abs(x-x_transect))
        entree_x = x-cote*rayon
        sortie_x = x-cote*rayon_sortie
        entree_y = branches[i]+pentes[i]*(entree_x-x_transect)
        sortie_y = branches[i+1]+pentes[i+1]*(sortie_x-x_transect)
        if asymetrique and cote == -1:
            # Les extrémités gauches sont aplaties et leurs branches basses
            # infléchies. Une pente centrale prolongée jusque-là écraserait le pli.
            entree_y = max(entree_y, y+max(27, .5*rayon))
        rayons_x = np.where(angles < 0, rayon, rayon_sortie)
        rayons_y = np.where(angles < 0, y-entree_y, sortie_y-y)
        passage = np.column_stack([x+cote*rayons_x*(np.cos(angles)-1),
                                   y+rayons_y*np.sin(angles)])
        passage[0], passage[-1] = (entree_x, entree_y), (sortie_x, sortie_y)
        points.extend(passage)
        points.append((x_transect, branches[i+1]))
    points.append(extremites[1])
    points, s = parametrer(points, 2.)
    return ndi.gaussian_filter1d(points, 2.5, axis=0, mode="nearest"), s


def distance_non_locale(points, s, gap=36., k=70):
    distances, proches = cKDTree(points).query(points, k=min(k, len(points)))
    non_local = np.abs(s[proches]-s[:, None]) > gap
    return np.min(np.where(non_local, distances, np.inf), axis=1)


def reponse_relative(reponse, guide):
    """Ramène les variantes à une échelle comparable, dans la zone de la feuille."""
    centre = np.rint(guide).astype(int)
    stats = reponse[centre[:, 1], centre[:, 0]]
    return np.clip(reponse/max(float(np.percentile(stats, 90)), 1e-6), 0, 1.5)


def suivi_dans_couloir(reponse, guide, s, largeur, rappel, lissage):
    """Programmation dynamique avec déplacement normal et vitesse en états."""
    tangent = np.gradient(guide, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normale = tangent[:, ::-1]*[-1, 1]
    offsets = np.arange(-largeur, largeur+1)
    candidats = guide[:, None, :]+offsets[None, :, None]*normale[:, None, :]
    xx, yy = np.moveaxis(candidats, -1, 0)
    local = ndi.map_coordinates(reponse, [yy, xx], order=1, mode="constant")
    distance = distance_non_locale(guide, s)
    # Garde deux rubans disjoints entre portions éloignées le long de la feuille.
    demi = np.minimum(largeur, np.maximum(0, (distance-9)/2))
    demi[:2] = demi[-2:] = 0
    penalite = rappel*(offsets[None, :]/np.maximum(demi[:, None], 3))**2 - local
    penalite[np.abs(offsets[None, :]) > demi[:, None]] = np.inf

    vitesses = np.arange(-2, 3)
    amplitude = len(offsets)
    etat = np.full((amplitude, len(vitesses)), np.inf)
    etat[largeur, 2] = penalite[0, largeur]
    prec = np.zeros((len(guide), amplitude, len(vitesses)), np.uint8)
    for i, cout in enumerate(penalite[1:], 1):
        suivant = np.full_like(etat, np.inf)
        for j, vitesse in enumerate(vitesses):
            depart = slice(max(-vitesse, 0), min(amplitude-vitesse, amplitude))
            arrivee = slice(max(vitesse, 0), min(amplitude+vitesse, amplitude))
            essais = etat[depart]+lissage*(.18*vitesse**2+.42*(vitesses-vitesse)**2)
            prec[i, arrivee, j] = np.argmin(essais, axis=1)
            suivant[arrivee, j] = np.min(essais, axis=1)+cout[arrivee]
        etat = suivant

    position, vitesse = np.unravel_index(np.argmin(etat), etat.shape)
    if not np.isfinite(etat[position, vitesse]):
        raise ValueError("Aucun chemin complet dans le couloir.")
    decalage = np.zeros(len(guide), float)
    for i in range(len(guide)-1, 0, -1):
        decalage[i] = offsets[position]
        ancienne_vitesse = prec[i, position, vitesse]
        position -= vitesses[vitesse]
        vitesse = ancienne_vitesse
    decalage = ndi.gaussian_filter1d(decalage, 1.4, mode="nearest")
    decalage = np.clip(decalage, -demi, demi)
    return guide+decalage[:, None]*normale


def analyser_geometrie(points, pas=.5):
    echantillons, s = parametrer(points, pas)
    dist = float(distance_non_locale(echantillons, s, gap=30, k=int(np.ceil(75/pas))).min())
    milieux = .5*(points[:-1]+points[1:])
    vecteurs = np.diff(points, axis=0)
    rayons = np.linalg.norm(vecteurs, axis=1)/2
    croisements = 0
    for i, voisins in enumerate(cKDTree(milieux).query_ball_point(milieux, rayons+rayons.max())):
        a, v = points[i], vecteurs[i]
        js = np.array([j for j in voisins if j > i+1], dtype=int)
        b, u = points[js], vecteurs[js]
        delta = b-a
        det = v[0]*u[:, 1]-v[1]*u[:, 0]
        normal = np.abs(det) > 1e-8
        t = (delta[normal, 0]*u[normal, 1]-delta[normal, 1]*u[normal, 0])/det[normal]
        z = (delta[normal, 0]*v[1]-delta[normal, 1]*v[0])/det[normal]
        croisements += int(np.sum((0 <= t) & (t <= 1) & (0 <= z) & (z <= 1)))
        # Les segments quasi parallèles sont également couverts par le seuil de proximité.
    return {"croisements": croisements, "distance_non_locale_px": dist, "longueur_px": float(s[-1])}


def vues_en_raw(points):
    return points[:, ::-1]+[DEBUT_CROP, 0]


def trace_dict(points):
    raw = vues_en_raw(points)
    return {"points_xy": raw, "id": 1, "germe_xy": raw[0],
            "jonctions_squelette": 0, "longueur_px": np.linalg.norm(np.diff(raw, axis=0), axis=1).sum()}


def mesure_apres_tracage(points, reference):
    bilan = evaluer([trace_dict(points)], reference)
    return {**bilan, **analyser_geometrie(points, pas=1.)}


def dessiner(gris, points, reperes=()):
    im = image_grise(gris).convert("RGB")
    d = ImageDraw.Draw(im)
    d.line([tuple(p) for p in points], fill="#58efac", width=3)
    for x, y in reperes:
        d.ellipse((x-4, y-4, x+4, y+4), fill="#e97548", outline="white")
    return im


def cartes_raw(raw, gris, noms):
    traitements = {
        "contraste_6": lambda: contraste_local(gris, 6),
        "contraste_16": lambda: contraste_local(gris, 16),
        "dog_1_4": lambda: difference_gaussiennes(gris, 1, 4),
        "barres_2_8": lambda: barres_orientees(gris, 2, 8),
        "barres_4_18": lambda: barres_orientees(gris, 4, 18),
        "sato": lambda: detecter_couches(raw)["reponse"],
    }
    if noms is None:
        noms = traitements
    return {nom: calculer() for nom, calculer in traitements.items() if nom in noms}


def cartes_normalisees(cartes, guide):
    cartes = {nom: reponse_relative(vue(ndi.gaussian_filter(carte, .7)), guide)
              for nom, carte in cartes.items()}
    if {"contraste_6", "barres_4_18", "sato"}.issubset(cartes):
        cartes["contraste_barres_sato"] = .34*cartes["contraste_6"]+.33*cartes["barres_4_18"]+.33*cartes["sato"]
    return cartes


def preparer_guide(cartes, guidage):
    branches = guidage["bandes_y"]
    gauches, droites = guidage["pentes_gauche"], guidage["pentes_droite"]
    demi_tours, extremites = guidage["demi_tours_xy"], guidage["extremites_xy"]
    x = guidage["transect_x"]
    if guidage["transect_automatique"]:
        y_min = min(p[1] for p in extremites)-24
        y_max = max(p[1] for p in demi_tours)-10
        branches = inferer_transect(vue(cartes["sato"]), x, len(demi_tours)+1, y_min, y_max)
    if guidage["pentes_automatiques"]:
        gauches, droites = inferer_pentes(vue(cartes["sato"]), x, branches, demi_tours)
    guide, s = construire_guide(branches, demi_tours, extremites, x, gauches, droites,
                               not guidage["ellipses_symetriques"])
    return guide, s, {**guidage, "bandes_y": branches, "pentes_gauche": gauches, "pentes_droite": droites}


def comparer_voisinage(raw_path, bilan_path, sortie, figer_guide=False):
    """Transfère des repères et paramètres fixes sur les deux coupes adjacentes."""
    libre_initial = place_disponible(sortie)
    bilan = json.loads(bilan_path.read_text(encoding="utf-8"))
    guidage = {"ellipses_symetriques": True, "transect_automatique": False, "pentes_automatiques": False,
               **bilan["guidage"]}
    if figer_guide:
        guidage.update(transect_automatique=False, pentes_automatiques=False)
    reglage = bilan["meilleur"]
    carte_voulue = reglage["carte"]
    if carte_voulue == "contraste_barres_sato":
        cartes_requises = {"contraste_6", "barres_4_18", "sato"}
    else:
        cartes_requises = {carte_voulue}
    if guidage["transect_automatique"] or guidage["pentes_automatiques"]:
        cartes_requises.add("sato")
    pts_cible = np.loadtxt(bilan_path.parent/"profil.csv", delimiter=",", skiprows=1)
    pts_cible = (pts_cible-[DEBUT_CROP, 0])[:, ::-1]
    cible, _ = parametrer(pts_cible, .5)
    arbre_cible = cKDTree(cible)
    index = bilan["index_raw"]
    essais, panneaux, validites = [], [], []
    with VolumeRaw(raw_path, ordre="little") as volume:
        raw_cible = volume.coupe(index)
        for z in (index-1, index+1):
            place_disponible(sortie)
            raw = volume.coupe(z)
            gris = normaliser(raw)
            cartes = cartes_raw(raw, gris, cartes_requises)
            guide, s, guidage_coupe = preparer_guide(cartes, guidage)
            carte = cartes_normalisees(cartes, guide)[carte_voulue]
            pts = suivi_dans_couloir(carte, guide, s, reglage["demi_largeur_px"],
                                      reglage["rappel"], reglage["lissage"])
            geometrie = analyser_geometrie(pts)
            valide = geometrie["croisements"] == 0 and geometrie["distance_non_locale_px"] >= 8.5
            validites.append(valide)
            dense, _ = parametrer(pts, .5)
            distances = np.r_[arbre_cible.query(dense)[0], cKDTree(dense).query(cible)[0]]
            ecarts = np.percentile(distances, [50, 90])
            essai = {"coupe_fiji": z+1, "index_raw": z, **geometrie, "valide": valide,
                     "ecart_fiji_1801_median_px": float(ecarts[0]),
                     "ecart_fiji_1801_p90_px": float(ecarts[1]), "bandes_y": guidage_coupe["bandes_y"]}
            essais.append(essai)
            rendu = dessiner(gris, pts) if valide else image_grise(gris).convert("RGB")
            panneaux.append((rendu, f"Fiji {z+1} · {'trajet accepté' if valide else 'trajet rejeté'}",
                             f"Écart médian à Fiji 1801 : {ecarts[0]:.1f} px"))
            if valide:
                place_disponible(sortie)
                sortie.mkdir(parents=True, exist_ok=True)
                np.savetxt(sortie/f"profil_fiji_{z+1}.csv", vues_en_raw(pts), delimiter=",", fmt="%.3f",
                           header="x_raw,y_raw", comments="")
    panneaux.insert(1, (dessiner(normaliser(raw_cible), pts_cible), f"Fiji {index+1} · trajet de départ",
                        "Repères et paramètres transférés aux deux voisines"))
    place_disponible(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    planche(sortie/"voisinage.png", "Chemin global sur les coupes voisines", panneaux)
    resultat = {"reglage": reglage, "guide_fige": figer_guide, "essais": essais, "valides": sum(validites),
                "espace_initial_octets": libre_initial, "espace_final_octets": place_disponible(sortie)}
    (sortie/"bilan.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultat, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("0030_9-0569/0030_9-0569.raw"))
    parser.add_argument("--poster", type=Path, default=Path("resultats_andrew_1800/reference_andrew_fig19.jpg"))
    parser.add_argument("--sortie", type=Path, default=SORTIE)
    parser.add_argument("--ellipses-symetriques", action="store_true",
                        help="Interpole avec un rayon horizontal commun à chaque demi-tour.")
    parser.add_argument("--transect-auto", action="store_true",
                        help="Estime les traversées centrales à partir des pics de Sato.")
    parser.add_argument("--pentes-auto", action="store_true",
                        help="Estime les pentes des bandes à partir des flancs.")
    parser.add_argument("--rapide", action="store_true", help="Explore 14 réglages au lieu de 63.")
    parser.add_argument("--voisinage", type=Path,
                        help="Applique aux coupes adjacentes une configuration lue depuis ce bilan.json.")
    parser.add_argument("--figer-guide", action="store_true",
                        help="Réutilise aussi le transect et ses pentes sur les coupes adjacentes.")
    args = parser.parse_args()
    if args.voisinage:
        sous_dossier = "voisinage_guide_fixe" if args.figer_guide else "voisinage"
        comparer_voisinage(args.raw, args.voisinage, args.sortie/sous_dossier, args.figer_guide)
        return
    if args.figer_guide:
        parser.error("--figer-guide nécessite --voisinage")
    espace_initial = place_disponible(args.sortie)
    with VolumeRaw(args.raw, ordre="little") as v:
        raw = v.coupe(INDEX)
    gris = normaliser(raw)
    cartes = cartes_raw(raw, gris, None)
    guidage = {"transect_x": X_TRANSECT, "bandes_y": BRANCHES,
               "demi_tours_xy": DEMI_TOURS, "extremites_xy": EXTREMITES,
               "ellipses_symetriques": args.ellipses_symetriques,
               "transect_automatique": args.transect_auto, "pentes_automatiques": args.pentes_auto,
               "pentes_gauche": PENTES_GAUCHE, "pentes_droite": PENTES_DROITE}
    guide, s, guidage = preparer_guide(cartes, guidage)
    cartes = cartes_normalisees(cartes, guide)

    # Faire d'abord le calcul depuis le RAW, puis mesurer avec le poster.
    essais, chemins = [{"carte": "guide_seul", "demi_largeur_px": 0, "rappel": 0., "lissage": 0.}], [guide]
    largeurs = (14, 22) if args.rapide else (8, 14, 22)
    penalites = ((.25, .65),) if args.rapide else ((.10, .65), (.25, .65), (.25, 1.8))
    for nom, carte in cartes.items():
        for largeur in largeurs:
            for rappel, lissage in penalites:
                points = suivi_dans_couloir(carte, guide, s, largeur, rappel, lissage)
                essais.append({"carte": nom, "demi_largeur_px": largeur, "rappel": rappel, "lissage": lissage})
                chemins.append(points)
    reference = reference_poster(args.poster, raw.shape[0])
    bilans = [{**e, **mesure_apres_tracage(p, reference)} for e, p in zip(essais, chemins)]
    valides = [i for i in range(1, len(bilans)) if bilans[i]["croisements"] == 0
               and bilans[i]["distance_non_locale_px"] >= 9.]
    if not valides:
        raise ValueError("Aucun tracé continu ne satisfait la distance minimale de 8 px.")
    meilleur = max(valides, key=lambda i: bilans[i]["f_12px_pct"])
    bilans[meilleur].update(analyser_geometrie(chemins[meilleur]))
    bilans[0].update(analyser_geometrie(guide))
    place_disponible(args.sortie)
    args.sortie.mkdir(parents=True, exist_ok=True)
    with (args.sortie/"variantes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(bilans[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(bilans)
    for nom, points in [("guide", guide), ("profil", chemins[meilleur])]:
        np.savetxt(args.sortie/f"{nom}.csv", vues_en_raw(points), delimiter=",", fmt="%.3f",
                   header="x_raw,y_raw", comments="")
    reperes = [*EXTREMITES, *DEMI_TOURS]
    if not args.transect_auto:
        reperes.extend((X_TRANSECT, y) for y in guidage["bandes_y"])
    panneau_guide = dessiner(gris, guide, reperes)
    panneau_guide.save(args.sortie/"guide.png")
    panneau_profil = dessiner(gris, chemins[meilleur])
    panneau_profil.save(args.sortie/"profil.png")
    comparaison = [(superposer(gris, [], reference), "Tracé du poster sur le RAW", "Référence visuelle approximative"),
                   (panneau_guide, "Guide géométrique avec repères orange", f"F12 = {bilans[0]['f_12px_pct']:.1f} %"),
                   (panneau_profil, "Spirale ajustée aux crêtes du RAW", f"F12 = {bilans[meilleur]['f_12px_pct']:.1f} %")]
    planche(args.sortie/"comparaison.png", "Chemin global de la feuille ouverte · Fiji 1801", comparaison)
    bilan = {"coupe_fiji": INDEX+1, "index_raw": INDEX, "nombre_essais": len(bilans)-1,
             "guidage": guidage,
             "guide_seul": bilans[0], "meilleur": bilans[meilleur],
             "espace_initial_octets": espace_initial, "espace_final_octets": place_disponible(args.sortie)}
    (args.sortie/"bilan.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(bilan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
