"""Mesures séquentielles Sato–Frangi sur entrée commune, hors export des résultats."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter

from numpy import ndarray

from protocole_filtres import ECHELLES_FRANGI, detecter_entree_commune, preparer_entree_commune
from reproductibilite_fil import empreinte_fichier
from volume_raw import VolumeRaw


COUPES_EVALUATION = (400, 1000, 1600, 2200)
CONFIGURATIONS = {"Sato 1,2,3,4,6": ("sato", {}), "Frangi 2,5": ("frangi", {}),
                  "Sato 2,5 (contrôle)": ("sato", {"sigmas": ECHELLES_FRANGI})}


def mesurer(volume, numeros, repetitions):
    noms = list(CONFIGURATIONS)
    image = preparer_entree_commune(volume.coupe(numeros[0]-1))
    for filtre, options in CONFIGURATIONS.values():
        detecter_entree_commune(image, filtre, **options)
    lignes = []
    for numero in numeros:
        for repetition in range(repetitions):
            depart = perf_counter()
            originale = volume.coupe(numero-1)
            lecture = perf_counter()-depart
            depart = perf_counter()
            entree: ndarray = preparer_entree_commune(originale)
            preparation = perf_counter()-depart
            entree.flags.writeable = False
            decalage = repetition % len(noms)
            for nom in noms[decalage:]+noms[:decalage]:
                filtre, options = CONFIGURATIONS[nom]
                depart = perf_counter()
                resultat = detecter_entree_commune(entree, filtre, **options)
                calcul = perf_counter()-depart
                lignes.append({"coupe_fiji": numero, "repetition": repetition+1, "configuration": nom,
                               "lecture_s": lecture, "preparation_s": preparation,
                               "filtrage_s": resultat["temps_filtre_s"],
                               "segmentation_s": resultat["temps_segmentation_s"],
                               "total_s": lecture+preparation+calcul})
    return lignes


def resumer(lignes, nombre_total):
    numeros = sorted({ligne["coupe_fiji"] for ligne in lignes})
    colonnes = ("lecture_s", "preparation_s", "filtrage_s", "segmentation_s", "total_s")
    synthese = {}
    for nom in CONFIGURATIONS:
        par_coupe = {}
        for numero in numeros:
            groupe = [ligne for ligne in lignes if ligne["configuration"] == nom and ligne["coupe_fiji"] == numero]
            par_coupe[numero] = {colonne: median(ligne[colonne] for ligne in groupe) for colonne in colonnes}
        med_coupes = [ligne["total_s"] for ligne in par_coupe.values()]
        synthese[nom] = {"mediane_par_coupe": par_coupe,
                         "moyenne_mediane_quatre_coupes_s": mean(med_coupes),
                         "minimum_mediane_s": min(med_coupes), "maximum_mediane_s": max(med_coupes),
                         "projection_sequentielle_minutes": mean(med_coupes)*nombre_total/60,
                         "mediane_filtre_s": median(ligne["filtrage_s"] for ligne in par_coupe.values())}
    return synthese


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", default="little", choices=("little", "big"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--sortie", type=Path, default=Path("resultats_protocole/temps"))
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("Nombre de répétitions strictement positif requis.")
    args.sortie.mkdir(parents=True, exist_ok=False)
    with VolumeRaw(args.raw, ordre=args.ordre) as volume:
        lignes = mesurer(volume, COUPES_EVALUATION, args.repetitions)
        total = volume.forme[0]
    with (args.sortie/"temps_bruts.csv").open("w", encoding="utf-8", newline="") as fichier:
        table = csv.DictWriter(fichier, fieldnames=list(lignes[0]))
        table.writeheader()
        table.writerows(lignes)
    bilan = {"volume_coupes": total, "coupes_fiji": list(COUPES_EVALUATION), "repetitions": args.repetitions,
             "plateforme": platform.platform(), "processeur": platform.processor(), "python": platform.python_version(),
             "modules_sha256": {nom: empreinte_fichier(Path(__file__).with_name(nom))
                                for nom in (Path(__file__).name, "protocole_filtres.py", "frangi_imagej.py", "volume_raw.py")},
             "perimetre": "Lecture locale du RAW, préparation, filtre, seuillage et squelette après échauffement. Sans export, morphologie ou suivi en Z.",
             "statistiques": resumer(lignes, total)}
    (args.sortie/"bilan_temps.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
    for nom, mesure in bilan["statistiques"].items():
        print(f"{nom} | {mesure['moyenne_mediane_quatre_coupes_s']:.3f} s/coupe | "
              f"{mesure['projection_sequentielle_minutes']:.1f} min projetées", flush=True)


if __name__ == "__main__":
    main()
