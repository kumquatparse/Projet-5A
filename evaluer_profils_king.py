"""Comparer des squelettes Sato/Frangi aux coordonnées de King ou à sa figure 19."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy import ndimage as ndi, optimize, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.exposure import equalize_adapthist
from skimage.filters import sobel
from skimage.morphology import skeletonize

from detection_tablette import normaliser
from protocole_filtres import detecter_entree_commune, preparer_entree_commune
from suivi_couches import voisins_graphe
from volume_raw import VolumeRaw


RECADRAGE = (120, 720)
PANNEAU_PX = (81, 4, 576, 334)
INDEX_POSTER = 1800
SEUILS_PX = (3, 6, 12, 20)


def chemin_principal(squelette):
    """Extrait le plus long chemin entre les bouts du tracé numérisé."""
    graphe = voisins_graphe(squelette)
    points = list(graphe)
    identifiants = {point: i for i, point in enumerate(points)}
    bouts = [identifiants[point] for point, voisins in graphe.items() if len(voisins) == 1]
    if len(bouts) < 2:
        raise ValueError("Le tracé rouge de la figure ne possède pas deux bouts détectables.")
    lignes, colonnes, valeurs = [], [], []
    for debut, voisins in graphe.items():
        for fin in voisins:
            lignes.append(identifiants[debut])
            colonnes.append(identifiants[fin])
            valeurs.append(np.hypot(fin[0]-debut[0], fin[1]-debut[1]))
    cout = sparse.csr_matrix((valeurs, (lignes, colonnes)), shape=(len(points), len(points)))
    distances, predecesseurs = dijkstra(cout, indices=bouts, return_predecessors=True)
    distances_bouts = np.where(np.isfinite(distances[:, bouts]), distances[:, bouts], -1.)
    depart, arrivee = np.unravel_index(np.argmax(distances_bouts), distances_bouts.shape)
    dernier = bouts[arrivee]
    chemin = [dernier]
    while dernier != bouts[depart]:
        dernier = int(predecesseurs[depart, dernier])
        chemin.append(dernier)
    return np.asarray([points[n] for n in chemin])


def densifier(points, pas_px=1.):
    """Échantillonne le chemin en longueur et conserve les extrémités."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Chaque profil doit fournir au moins deux points x, y valides.")
    longueurs = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    garde = np.r_[True, np.diff(longueurs) > 0]
    if longueurs[-1] <= 0:
        raise ValueError("Un profil ne peut pas se réduire à un seul point.")
    s = np.linspace(0., longueurs[-1], int(np.ceil(longueurs[-1]/pas_px))+1)
    dense = np.column_stack([np.interp(s, longueurs[garde], axe[garde]) for axe in points.T])
    return dense, s


def lire_profils(chemin, repere):
    """Lit un NPZ non exécutable slice_#### ou un CSV à ordre explicite."""
    profils = defaultdict(dict)
    if chemin.suffix.lower() == ".npz":
        with np.load(chemin, allow_pickle=False) as archive:
            for cle in archive.files:
                identifiant = re.fullmatch(r"slice_(\d+)", cle)
                if identifiant:
                    profils[int(identifiant[1])+1]["king"] = archive[cle]
    elif chemin.suffix.lower() == ".csv":
        groupes = defaultdict(list)
        with chemin.open(encoding="utf-8-sig", newline="") as fichier:
            tableau = csv.DictReader(fichier)
            champs = set(tableau.fieldnames or ())
            axes = ("x", "y") if {"x", "y"} <= champs else ("x_raw", "y_raw")
            if not {"coupe_fiji", "profil", "ordre", *axes} <= champs:
                raise ValueError("Colonnes CSV attendues : coupe_fiji, profil, ordre, x, y.")
            for ligne in tableau:
                groupes[int(ligne["coupe_fiji"]), ligne["profil"]].append((int(ligne["ordre"]),
                                                                            float(ligne[axes[0]]), float(ligne[axes[1]])))
        for (coupe, nom), points in groupes.items():
            if len({point[0] for point in points}) != len(points):
                raise ValueError(f"Ordre de points dupliqué dans le profil {nom}, coupe Fiji {coupe}.")
            profils[coupe][nom] = np.array([p[1:] for p in sorted(points)])
    else:
        raise ValueError("Fichier de profils attendu en CSV ou NPZ sans objets Python.")
    if not profils:
        raise ValueError("Aucun profil n’a été lu.")
    for groupes in profils.values():
        for nom, points in groupes.items():
            points = np.asarray(points, float)
            if points.ndim != 2 or points.shape[1] != 2:
                raise ValueError(f"Forme de profil invalide dans {nom}, tableau Nx2 attendu.")
            if repere == "vue_king":
                points = points[:, ::-1]+[RECADRAGE[0], 0]
            groupes[nom] = points
    return dict(profils)


def carte_contraste_king(image):
    vue = image.T[slice(*RECADRAGE)].astype(float)
    vue -= vue.min()
    vue /= max(float(vue.max()), 1e-12)
    deriv = sobel(vue)
    deriv -= deriv.min()
    deriv /= max(float(deriv.max()), 1e-12)
    return .8*equalize_adapthist(vue, 6)+.2*deriv


def passe_haut(image):
    return image-ndi.gaussian_filter(image, 3)


def correlation(a, b):
    a, b = a-a.mean(), b-b.mean()
    denominateur = np.sqrt(np.sum(a*a)*np.sum(b*b))
    if denominateur == 0:
        raise ValueError("Signal insuffisant pour contrôler le recalage.")
    return float(np.sum(a*b)/denominateur)


def numeriser_poster(chemin, volume):
    """Recalage sur le fond, puis projection du rouge en coordonnées RAW."""
    with Image.open(chemin) as image:
        panneau = np.asarray(image.convert("RGB").crop(PANNEAU_PX), float)/255
    r, g, b = np.moveaxis(panneau, -1, 0)
    rouge = (r > .45) & (r > 1.45*g) & (r > 1.35*b) & (g < .51) & (b < .51)
    if rouge.sum() < 500:
        raise ValueError("Le tracé de King est absent du panneau attendu de la figure 19.")
    pixels = chemin_principal(skeletonize(ndi.binary_closing(rouge)))
    gris = passe_haut(panneau.mean(axis=2))
    # Exclure la ligne colorée et ses alentours avant d’optimiser la translation.
    domaine = ~ndi.binary_dilation(rouge, iterations=7)
    domaine[:7] = domaine[-7:] = domaine[:, :7] = domaine[:, -7:] = False
    yy, xx = np.indices(rouge.shape, dtype=float)
    facteur_y = (RECADRAGE[1]-RECADRAGE[0])/panneau.shape[0]
    facteur_x = volume.forme[1]/panneau.shape[1]
    yy = (yy+.5)*facteur_y-.5
    xx = (xx+.5)*facteur_x-.5
    fit = []
    for index in (INDEX_POSTER-1, INDEX_POSTER, INDEX_POSTER+1):
        modele = carte_contraste_king(volume.coupe(index))
        def objectif(deplacement, zone=domaine):
            y, x = deplacement
            projete = ndi.map_coordinates(modele, [yy+y, xx+x], order=1, mode="nearest")
            return -correlation(gris[zone], passe_haut(projete)[zone])
        borne_px = 4.
        resultat = optimize.minimize(objectif, (0., 0.), method="Powell",
                                    bounds=[(-borne_px, borne_px)]*2, options={"xtol": .01})
        if not resultat.success:
            raise ValueError(f"Recalage non convergent sur l’index RAW {index}.")
        fit.append({"index_raw": index, "coupe_fiji": index+1, "translation_raw_xy_px": resultat.x.tolist(),
                    "correlation_avant": -objectif((0., 0.)), "correlation_apres": -float(resultat.fun)})
    meilleur = max(fit, key=lambda x: x["correlation_apres"])
    if meilleur["index_raw"] != INDEX_POSTER or meilleur["correlation_apres"] < .6:
        raise ValueError("La concordance du fond ne confirme pas la coupe 1801 attendue.")
    deplacement = np.array(meilleur["translation_raw_xy_px"])
    points = (pixels+.5)*[facteur_y, facteur_x]-.5+[RECADRAGE[0], 0]+deplacement
    return points, panneau, {"panneau_image_xyxy": list(PANNEAU_PX),
                             "echantillonnage_px_raw_par_pixel_du_panneau": [facteur_y, facteur_x],
                             "recadrage_x_raw": list(RECADRAGE), "axe_horizontal_panneau": "Y du RAW",
                             "avec_translation_residuelle": meilleur, "verification_coupes_voisines": fit,
                             "pixels_rouges": int(rouge.sum()), "pixels_chemin_digital": len(pixels),
                             "pixels_fond_utilises": int(domaine.sum())}


def mesurer(squelette, profils, recadrer):
    yy, xx = np.nonzero(squelette)
    candidats = np.column_stack([xx, yy])
    if recadrer:
        candidats = candidats[(candidats[:, 0] >= RECADRAGE[0]) & (candidats[:, 0] < RECADRAGE[1])]
    references = np.concatenate(list(profils.values()))
    proches = cKDTree(candidats).query(references)[0] if len(candidats) else np.full(len(references), np.inf)
    inverses = cKDTree(references).query(candidats)[0] if len(candidats) else np.empty(0)
    def statistic(tableau, f):
        return float(f(tableau)) if len(tableau) and np.isfinite(tableau).all() else None
    mesures = {"points_reference": len(references), "pixels_squelette_mesures": len(candidats),
               "distance_moyenne_profil_vers_squelette_px": statistic(proches, np.mean),
               "distance_mediane_profil_vers_squelette_px": statistic(proches, np.median),
               "p95_profil_vers_squelette_px": statistic(proches, lambda x: np.percentile(x, 95)),
               "distance_moyenne_squelette_vers_profil_px": statistic(inverses, np.mean)}
    for n in SEUILS_PX:
        mesures[f"profil_retrouve_a_{n}px_pct"] = 100*float(np.mean(proches <= n))
        mesures[f"squelette_proche_a_{n}px_pct"] = 100*float(np.mean(inverses <= n)) if len(inverses) else 0.
    return mesures, proches, candidats


def figure(destination, image, profils, sorties, numero, origine, panneau, recadrer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gris = normaliser(image).T
    if recadrer:
        gris = gris[slice(*RECADRAGE)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7), layout="constrained")
    fig.suptitle(f"Comparaison avec le tracé de A. King · coupe Fiji {numero}", fontsize=16)
    axes[0, 0].imshow(panneau if panneau is not None else gris, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Tracé publié dans la figure 19" if panneau is not None else "Coordonnées numériques sur la coupe RAW")
    offset = RECADRAGE[0] if recadrer else 0
    if panneau is None:
        for points in profils.values():
            axes[0, 0].plot(points[:, 1], points[:, 0]-offset, color="#ff5050", linewidth=1)
    axes[0, 0].axis("off")
    for ax, (methode, mesures, _, points_filtre) in zip((axes[0, 1], axes[1, 0]), sorties):
        ax.imshow(gris, cmap="gray", vmin=0, vmax=1)
        ax.scatter(points_filtre[:, 1], points_filtre[:, 0]-offset, color="#4ddcff", s=1.3, label="Squelette", alpha=.85)
        for i, points in enumerate(profils.values()):
            ax.plot(points[:, 1], points[:, 0]-offset, color="#ff554e", lw=.9, label="Tracé King" if i == 0 else None)
        ax.set_xlim(-.5, gris.shape[1]-.5)
        ax.set_ylim(gris.shape[0]-.5, -.5)
        ecart = mesures["distance_moyenne_profil_vers_squelette_px"]
        distance = f"{ecart:.1f} px" if ecart is not None else "squelette vide"
        ax.set_title(f"{methode.capitalize()} · couverture à 12 px {mesures['profil_retrouve_a_12px_pct']:.2f} %\n"
                     f"Distance moyenne du profil {distance}")
        ax.legend(loc="lower right", fontsize=8)
        ax.axis("off")
    ax = axes[1, 1]
    for (methode, _, distances, _), couleur in zip(sorties, ("#17638e", "#d25c33")):
        d = np.sort(distances)
        ax.step(d, np.arange(1, len(d)+1)/len(d)*100, label=methode.capitalize(), color=couleur, where="post")
    ax.axvline(12., color="#999999", ls="--", lw=.8)
    ax.set(xlabel="Distance au squelette le plus proche (pixels RAW)", ylabel="Part du profil retrouvée (%)", xlim=(0, 50), ylim=(0, 102))
    ax.grid(alpha=.22)
    ax.legend(loc="lower right")
    ax.set_title("Profil de référence vers squelette")
    fig.text(.02, .005, "Référence raster numérisée et recalée. Une seule coupe." if origine == "poster" else "Coordonnées numériques dans le repère RAW.", fontsize=8)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def preuve_sources(racine):
    explicatif = []
    for nom in ("analysis_notes.py", "make_images.py"):
        chemin = racine/"Données"/nom
        lignes = chemin.read_text(encoding="utf-8-sig").splitlines()
        with chemin.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        extraits = [{"ligne": i, "contenu": ligne.strip()} for i, ligne in enumerate(lignes, 1)
                    if any(motif in ligne for motif in ("120:720", "for myz in np.arange", "output.update({'slice_%04d'%myz", "a['slice_1800']", "plt.plot(path[:,0], path[:,1], 'ro-'"))]
        explicatif.append({"source": str(chemin.relative_to(racine)), "sha256": digest, "extraits": extraits})
    return {"scripts_locaux": explicatif,
            "constat": "Les clics et corrections remplissent output pendant la session. Les tracés ne sont pas présents comme tableaux sérialisés dans ces deux scripts.",
            "variable_non_fournie": "a['slice_1800'] dans les deux scripts",
            "archives": "L’inventaire des fichiers livrés n’a pas trouvé de fichier de profils natifs King.",
            "fichier_a_obtenir": "Export du dictionnaire des tracés, par exemple NPZ avec clés slice_####, ou CSV coupe_fiji,profil,ordre,x,y."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", required=True, choices=("little", "big"))
    parser.add_argument("--sortie", required=True, type=Path)
    parser.add_argument("--profils", type=Path, help="Export numérique original en CSV ou NPZ")
    parser.add_argument("--repere", choices=("raw", "vue_king"), default="vue_king",
                        help="Les CSV x_raw,y_raw doivent être lus avec --repere raw.")
    parser.add_argument("--poster", type=Path, default=Path("resultats_andrew_1800/reference_andrew_fig19.jpg"))
    parser.add_argument("--analyses-complementaires", action="store_true",
                        help="Évaluer aussi des échelles Sato 2,5 et l’ouverture/remplissage des deux masques.")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=False)
    lignes, profils_exportes, analyses = [], [], []
    recadrer = not args.profils or args.repere == "vue_king"
    provenance = preuve_sources(Path(__file__).resolve().parent)
    with VolumeRaw(args.raw, ordre=args.ordre) as volume:
        panneau, recalage = None, None
        if args.profils:
            origine = "fichier_de_coordonnees_fourni"
            groupes = lire_profils(args.profils, args.repere)
            ref = args.profils
        else:
            origine = "poster"
            points, panneau, recalage = numeriser_poster(args.poster, volume)
            groupes = {INDEX_POSTER+1: {"king_figure19": points}}
            ref = args.poster
        for numero, profils in sorted(groupes.items()):
            image = volume.coupe(numero-1)
            entree = preparer_entree_commune(image)
            dict_denses = {}
            for nom, points in profils.items():
                if ((points < -1) | (points > np.array(image.shape[::-1]))).any():
                    raise ValueError(f"Profil {nom} en dehors de l’image RAW de la coupe {numero}.")
                dense, s = densifier(points)
                dict_denses[nom] = dense
                profils_exportes.extend((numero, nom, n, float(x), float(y), float(arc))
                                         for n, ((x, y), arc) in enumerate(zip(dense, s)))
            sorties = []
            for nom in ("sato", "frangi"):
                resultat = detecter_entree_commune(entree, nom)
                mesures, distances, candidats = mesurer(resultat["squelette"], dict_denses, recadrer)
                Image.fromarray(resultat["squelette"].astype(np.uint8)*255).save(args.sortie/f"squelette_{nom}_{numero}.png")
                ligne = {"coupe_fiji": numero, "index_raw": numero-1, "methode": nom, "source_reference": origine,
                         "entree_commune_sha256": sha256(entree.tobytes()).hexdigest(), **mesures,
                         "configuration_filtre": json.dumps(resultat["configuration_filtre"], ensure_ascii=False)}
                if origine == "poster":
                    # Sensibilité à une incertitude spatiale modeste de la numérisation.
                    alternatives = [mesurer(resultat["squelette"], {k: p+[dx, dy] for k,p in dict_denses.items()}, True)[0]
                                   for dx in (-2, 0, 2) for dy in (-2, 0, 2)]
                    noms = ("profil_retrouve_a_12px_pct", "distance_moyenne_profil_vers_squelette_px")
                    for indicateur in noms:
                        valeurs = [x[indicateur] for x in alternatives if x[indicateur] is not None]
                        ligne[f"{indicateur}_min_decalage_2px"] = min(valeurs) if valeurs else None
                        ligne[f"{indicateur}_max_decalage_2px"] = max(valeurs) if valeurs else None
                lignes.append(ligne)
                sorties.append((nom, mesures, distances, candidats))
                if args.analyses_complementaires:
                    from evaluer_morphologie_protocole import ouverture_remplissage
                    apres = skeletonize(ouverture_remplissage(resultat["masque"]))
                    analyses.append({"methode": nom, "coupe_fiji": numero, "variante": "apres_ouverture_remplissage",
                                     **mesurer(apres, dict_denses, recadrer)[0]})
            if args.analyses_complementaires:
                apparie = detecter_entree_commune(entree, "sato", sigmas=(2., 5.))
                analyses.append({"methode": "sato", "coupe_fiji": numero, "variante": "avant_echelles_2_et_5",
                                 **mesurer(apparie["squelette"], dict_denses, recadrer)[0]})
            figure(args.sortie/f"comparaison_king_fiji_{numero}.png", image, dict_denses, sorties, numero, origine, panneau, recadrer)
    with (args.sortie/"distances_king.csv").open("w", encoding="utf-8-sig", newline="") as fichier:
        table = csv.DictWriter(fichier, fieldnames=list(lignes[0]), delimiter=";")
        table.writeheader()
        table.writerows(lignes)
    if analyses:
        with (args.sortie/"distances_complementaires_king.csv").open("w", encoding="utf-8-sig", newline="") as fichier:
            table = csv.DictWriter(fichier, fieldnames=list(analyses[0]), delimiter=";")
            table.writeheader()
            table.writerows(analyses)
    with (args.sortie/"coordonnees_reference_xy_raw.csv").open("w", encoding="utf-8", newline="") as fichier:
        table = csv.writer(fichier)
        table.writerow(("coupe_fiji", "profil", "ordre", "x_raw", "y_raw", "s_px"))
        table.writerows(profils_exportes)
    with ref.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    meta = {"origine": origine, "fichier_reference": str(ref), "fichier_reference_sha256": digest,
            "source_raw": str(args.raw), "numerotation": "Fiji commence à 1, index RAW à 0",
            "recalage": recalage, "region_comparaison": "X RAW de 120 à 719, Y entier" if recadrer else "RAW entier",
            "distance": "Distance euclidienne au point du squelette le plus proche, en pixels RAW",
            "pas_reference_px": 1., "seuils_px": SEUILS_PX,
            "preuve_sources": provenance, "resultats": lignes, "analyses_complementaires": analyses}
    (args.sortie/"bilan_king.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
