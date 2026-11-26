"""Mesurer les squelettes des fils exportés contre des profils de la même coupe."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluer_profils_king import INDEX_POSTER, RECADRAGE, SEUILS_PX, densifier, lire_profils, mesurer
from reproductibilite_fil import empreinte_fichier, enregistrer_json
from volume_raw import VolumeRaw


def evaluer(volume, groupes, dossiers, recadrer=False):
    lignes, preuves = [], []
    taille = volume.forme[1:]
    for numero, profils in sorted(groupes.items()):
        if not 1 <= numero <= volume.forme[0]:
            raise ValueError(f"Numéro Fiji hors du volume : {numero}.")
        denses = {}
        for nom, points in profils.items():
            if ((points < 0) | (points > np.array(taille[::-1])-1)).any():
                raise ValueError(f"Profil {nom} hors du RAW, Fiji {numero}.")
            denses[nom], _ = densifier(points)
        for dossier in dossiers:
            trace = dossier/f"coupe_{numero:05d}"
            fichier_image = trace/"squelette_fil_unique.png"
            fichier_bilan = trace/"bilan_fil_unique.json"
            ligne = {"coupe_fiji": numero, "configuration": dossier.name, "statut": "export_absent"}
            lignes.append(ligne)
            if not fichier_image.is_file() or not fichier_bilan.is_file():
                continue
            bilan = json.loads(fichier_bilan.read_text(encoding="utf-8"))
            source = bilan.get("source") or {}
            if (source.get("coupe_fiji") != numero or
                    tuple(bilan.get(champ) for champ in ("composantes_squelette", "extremites_squelette",
                                                         "jonctions_squelette")) != (1, 2, 0)):
                raise ValueError(f"Export incohérent avec la coupe Fiji {numero} ou le fil unique : {trace}.")
            with Image.open(fichier_image) as image:
                squelette = np.asarray(image.convert("L")) > 0
            if squelette.shape != taille or not squelette.any():
                raise ValueError(f"Squelette vide ou incompatible avec le volume : {fichier_image}.")
            if recadrer and not squelette[:, slice(*RECADRAGE)].any():
                raise ValueError(f"Aucun pixel du fil dans la zone couverte par le poster : {fichier_image}.")
            mesures, _, _ = mesurer(squelette, denses, recadrer)
            ligne.update(statut="mesure", **mesures)
            preuves.append({"coupe_fiji": numero, "configuration": dossier.name, "source_export": source,
                            "squelette_sha256": empreinte_fichier(fichier_image),
                            "bilan_sha256": empreinte_fichier(fichier_bilan)})
    return lignes, preuves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", required=True, choices=("little", "big"))
    parser.add_argument("--profils", required=True, type=Path, help="Coordonnées X,Y natives du RAW")
    parser.add_argument("--fils", required=True, type=Path, nargs="+", help="Dossiers de segmentation")
    parser.add_argument("--origine-reference", required=True, choices=("manuelle", "poster_king"))
    parser.add_argument("--sortie", required=True, type=Path)
    args = parser.parse_args()
    if len({dossier.name for dossier in args.fils}) != len(args.fils):
        parser.error("Les dossiers de segmentation doivent avoir des noms distincts.")
    if any(not dossier.is_dir() for dossier in args.fils):
        parser.error("Chaque dossier de segmentation doit exister.")
    groupes = lire_profils(args.profils, "raw")
    recadrer = args.origine_reference == "poster_king"
    if recadrer and set(groupes) != {INDEX_POSTER+1}:
        parser.error(f"Le profil du poster correspond à la coupe Fiji {INDEX_POSTER+1}.")
    with VolumeRaw(args.raw, ordre=args.ordre) as volume:
        lignes, preuves = evaluer(volume, groupes, args.fils, recadrer)
    if not preuves:
        parser.error("Aucun fil exporté ne correspond aux coupes des profils.")
    args.sortie.mkdir(parents=True, exist_ok=False)
    champs = list(dict.fromkeys(champ for ligne in lignes for champ in ligne))
    with (args.sortie/"distances_fils.csv").open("w", encoding="utf-8-sig", newline="") as fichier:
        table = csv.DictWriter(fichier, fieldnames=champs, delimiter=";")
        table.writeheader()
        table.writerows(lignes)
    enregistrer_json(args.sortie/"bilan_fils.json", {
        "volume_raw": str(args.raw), "ordre": args.ordre,
        "fichier_reference": str(args.profils), "reference_sha256": empreinte_fichier(args.profils),
        "origine_reference": args.origine_reference, "pas_reference_px": 1., "seuils_px": SEUILS_PX,
        "region": f"X RAW de {RECADRAGE[0]} à {RECADRAGE[1]-1}, Y entier" if recadrer else "RAW entier",
        "resultats": lignes, "provenance_fils": preuves,
    })
    print(f"{len(preuves)} mesures sur {len(lignes)} paires coupe–configuration.")


if __name__ == "__main__":
    main()
