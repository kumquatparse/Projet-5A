"""Mesure les mêmes post-traitements morphologiques sur Sato et Frangi."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize
import tifffile

from detection_tablette import normaliser
from protocole_filtres import detecter_entree_commune, preparer_entree_commune
from suivi_couches import voisins_graphe
from volume_raw import VolumeRaw


CARRE = np.ones((3, 3), dtype=bool)
TITRES = {
    "avant": "Avant · chaîne commune",
    "apres": "Après · ouverture + remplissage",
    "otsu": "Otsu seul",
    "ouverture_otsu": "Otsu + ouverture + remplissage",
    "lissage_otsu": "Lissage ×3 + Otsu",
    "pipeline_fort": "Après · chaîne historique forte",
}


def ouverture_remplissage(masque):
    return ndi.binary_fill_holes(ndi.binary_opening(masque, structure=CARRE))


def comparer_operations(reponse, masque_initial):
    """Isole l'ouverture/remplissage puis rejoue les variantes du rapport initial."""
    seuil_otsu = float(threshold_otsu(reponse))
    brut_otsu = reponse > seuil_otsu
    lissee = reponse.astype(np.float32, copy=True)
    for _ in range(3):
        lissee = ndi.uniform_filter(lissee, size=3)
    seuil_lisse = float(threshold_otsu(lissee))
    masque_lisse = lissee > seuil_lisse
    fort = masque_lisse
    for _ in range(2):
        fort = ndi.binary_closing(fort, structure=CARRE)
    fort = ndi.binary_fill_holes(fort)
    fort = ndi.binary_fill_holes(ndi.binary_dilation(fort, structure=CARRE))
    fort = ndi.binary_erosion(fort, structure=CARRE)
    return {
        "avant": masque_initial,
        "apres": ouverture_remplissage(masque_initial),
        "otsu": brut_otsu,
        "ouverture_otsu": ouverture_remplissage(brut_otsu),
        "lissage_otsu": masque_lisse,
        "pipeline_fort": fort,
    }, {"seuil_otsu": seuil_otsu, "seuil_otsu_sur_lissage": seuil_lisse}


def mesurer(masque, squelette, reference, squelette_reference):
    etiquettes, composantes = ndi.label(masque, structure=CARRE)
    degres = [len(voisins) for voisins in voisins_graphe(squelette).values()]
    rapport = {
        "aire_px": int(masque.sum()),
        "composantes_masque_8": composantes,
        "pixels_squelette": int(squelette.sum()),
        "composantes_squelette_8": int(ndi.label(squelette, structure=CARRE)[1]),
        "extremites": sum(degre == 1 for degre in degres),
        "jonctions": sum(degre >= 3 for degre in degres),
        "pixels_masque_ajoutes": int(np.count_nonzero(masque & ~reference)),
        "pixels_masque_retires": int(np.count_nonzero(reference & ~masque)),
    }
    if reference is masque:
        rapport.update(composantes_apres_joignant_plusieurs_avant=0,
                       squelette_avant_a_3px_pct=100. if squelette.any() else None)
        return rapport
    labels_reference, _ = ndi.label(reference, structure=CARRE)
    commun = masque & reference
    couples = np.unique(np.column_stack([etiquettes[commun], labels_reference[commun]]), axis=0)
    _, effectifs = np.unique(couples[:, 0], return_counts=True)
    rapport["composantes_apres_joignant_plusieurs_avant"] = int(np.count_nonzero(effectifs >= 2))
    voisins = None
    if squelette_reference.any():
        voisins = (float(100*np.mean(ndi.distance_transform_edt(~squelette)[squelette_reference] <= 3))
                   if squelette.any() else 0.)
    rapport["squelette_avant_a_3px_pct"] = voisins
    return rapport


def sauver_binaire(chemin, pixels):
    Image.fromarray(pixels.astype(np.uint8)*255).save(chemin)


def overlay(gris, squelette):
    fond = np.repeat(gris.T[..., None], repeats=3, axis=-1)
    resultat = np.uint8(np.rint(fond*255))
    resultat[ndi.binary_dilation(squelette.T)] = (255, 95, 61)
    return resultat


def dessiner(cible, numero, gris, squelettes, mesures, variantes):
    fig, axes = plt.subplots(2, len(variantes), figsize=(3.6*len(variantes), 7.5), layout="constrained")
    for filtre, ligne in zip(("sato", "frangi"), axes):
        for ax, etape in zip(ligne, variantes):
            indicateurs = mesures[filtre, etape]
            ax.imshow(overlay(gris, squelettes[filtre, etape]), interpolation="nearest")
            ax.set_title(f"{filtre.capitalize()} · {TITRES[etape]}\n"
                         f"{indicateurs['pixels_squelette']:,} pixels · "
                         f"{indicateurs['composantes_squelette_8']} compos. · "
                         f"{indicateurs['jonctions']} jonct.".replace(",", " "), fontsize=9)
            ax.set_axis_off()
    fig.suptitle(f"Post-traitement des squelettes · coupe RAW Fiji {numero}\n"
                 "Même entrée numérique pour Sato et Frangi", fontsize=13, fontweight="semibold")
    fig.savefig(cible, dpi=145)
    plt.close(fig)


def traiter_coupe(volume, numero, sortie):
    dossier = sortie/f"coupe_{numero:05d}"
    dossier.mkdir(exist_ok=False)
    raw = volume.coupe(numero-1)
    gris = normaliser(raw)
    entree = preparer_entree_commune(raw, sigma=.7)
    empreinte = sha256(entree.tobytes()).hexdigest()
    tifffile.imwrite(dossier/"entree_commune.tif", entree, compression="zlib")
    squelettes, mesures = {}, {}
    for filtre in ("sato", "frangi"):
        sous_dossier = dossier/filtre
        sous_dossier.mkdir()
        resultat = detecter_entree_commune(entree, filtre=filtre)
        if sha256(entree.tobytes()).hexdigest() != empreinte:
            raise RuntimeError(f"{filtre} a modifié l’entrée commune.")
        tifffile.imwrite(sous_dossier/"reponse_filtre.tif", resultat["reponse"], compression="zlib")
        debut = perf_counter()
        masques, seuils = comparer_operations(resultat["reponse"], resultat["masque"])
        temps_morphologie = perf_counter()-debut
        squelettes_variantes = {etape: skeletonize(masque) for etape, masque in masques.items()}
        for etape, masque in masques.items():
            reference = "avant" if etape in ("avant", "apres") else "otsu"
            squelette = squelettes_variantes[etape]
            squelettes[filtre, etape] = squelette
            sauver_binaire(sous_dossier/f"masque_{etape}.png", masque)
            sauver_binaire(sous_dossier/f"squelette_{etape}.png", squelette)
            mesures[filtre, etape] = {
                "coupe_fiji": numero, "indice_raw": numero-1, "filtre": filtre,
                "etape": etape, "reference_morphologie": reference, "entree_sha256": empreinte,
                **mesurer(masque, squelette, masques[reference], squelettes_variantes[reference]),
                "seuil_haut_hysterese": resultat["seuil_haut"], "seuil_bas_hysterese": resultat["seuil_bas"],
                **seuils,
            }
        (sous_dossier/"temps.json").write_text(json.dumps({
            "temps_filtre_s": resultat.get("temps_filtre_s"),
            "temps_segmentation_s": resultat.get("temps_segmentation_s"),
            "temps_variantes_morphologiques_s": temps_morphologie,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    dessiner(dossier/"avant_apres.png", numero, gris, squelettes, mesures, ("avant", "apres"))
    dessiner(dossier/"variantes_historiques.png", numero, gris, squelettes, mesures,
             ("otsu", "ouverture_otsu", "lissage_otsu", "pipeline_fort"))
    return list(mesures.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", choices=("little", "big"), required=True)
    parser.add_argument("--coupes", type=int, nargs="+", default=[1324, 400, 1000, 1600, 2200])
    parser.add_argument("--sortie", type=Path, default=Path("resultats_protocole/morphologie"))
    args = parser.parse_args()
    with VolumeRaw(args.raw, ordre=args.ordre) as volume:
        if any(not 1 <= n <= volume.forme[0] for n in args.coupes):
            parser.error(f"Numéros Fiji attendus entre 1 et {volume.forme[0]}.")
        args.sortie.mkdir(parents=True, exist_ok=False)
        lignes = []
        for numero in dict.fromkeys(args.coupes):
            lignes.extend(traiter_coupe(volume, numero, args.sortie))
            print(f"Fiji {numero} · deux filtres, six états", flush=True)
    with (args.sortie/"mesures_morphologie.csv").open("w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(lignes[0]))
        table.writeheader()
        table.writerows(lignes)
    (args.sortie/"bilan_morphologie.json").write_text(json.dumps({
        "raw": str(args.raw.resolve()), "ordre_raw": args.ordre,
        "pretraitement": "normalisation commune et gaussien sigma 0,7 px",
        "distance_maintien_squelette_px": 3, "connectivite": 8,
        "variantes": TITRES,
        "comparaison_directe": "Même masque commun. Ouverture carrée 3×3 et remplissage des trous.",
        "reprise_historique": "Otsu seul, ouverture 3×3 et remplissage. Autre branche avec trois lissages "
                               "uniformes 3×3, nouveau seuil Otsu, deux fermetures, remplissage, "
                               "dilatation, remplissage et érosion 3×3. Le masque juste après lissage "
                               "et Otsu permet de distinguer le changement de seuillage de la morphologie.",
        "limites": "Les comptages et recouvrements ne mesurent pas l’exactitude du tracé. Un remplissage "
                   "peut fermer un espace réel et une jonction supprimée peut appartenir à un pli.",
        "mesures": lignes,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
