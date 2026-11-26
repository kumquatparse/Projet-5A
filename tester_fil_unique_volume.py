"""Campagne sur des coupes réparties en Z ; contrôle géométrique et préannotations.

Les sorties acceptées sont des propositions à vérifier, jamais des annotations
humaines ni une mesure de précision. Les échecs sont conservés dans le bilan.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
import tifffile

from continuite_contours import moyenne_directionnelle
from detection_tablette import detecter_couches, normaliser
from fil_unique import construire_fil_unique, enregistrer_fil_unique
from reproductibilite_fil import (empreinte_fichier, enregistrer_json, ecriture_atomique,
                                  identifiant, provenance_campagne, verrou_campagne)
from volume_raw import VolumeRaw


def echantillonner_coupes(nombre_total, nombre, supplementaires=()):
    if nombre_total < 1 or not 1 <= nombre <= nombre_total:
        raise ValueError("Nombre d'échantillons attendu entre 1 et le nombre de coupes.")
    if any(not 1 <= n <= nombre_total for n in supplementaires):
        raise ValueError("Coupe supplémentaire hors du volume.")
    return sorted(set(np.rint(np.linspace(1, nombre_total, nombre)).astype(int).tolist())
                  | set(supplementaires))


def split_par_zone(numero, total, marge=7):
    """Blocs Z disjoints avec garde autour des frontières de la future étude DL."""
    frontieres = [round(.6*total), round(.8*total)]
    if any(abs(numero-b) <= marge for b in frontieres):
        return "garde"
    return "train" if numero < frontieres[0] else ("validation" if numero < frontieres[1] else "test")


def traiter_coupe(configuration, numero, racine):
    destination = Path(racine)/f"coupe_{numero:05d}"
    with TemporaryDirectory(dir=racine, prefix=f".calcul_{numero:05d}_") as temporaire:
        dossier = Path(temporaire)/destination.name
        dossier.mkdir()
        entree = calculer_coupe(configuration, numero, dossier)
        enregistrer_json(dossier/"resultat_campagne.json", entree)
        dossier.rename(destination)
    return entree


def calculer_coupe(configuration, numero, dossier):
    raw, ordre = configuration["raw"], configuration["ordre"]
    total, rayon_z = configuration["nombre_total"], configuration["moyenne_z"]
    rayon_tangente = configuration["moyenne_tangente"]
    debut = perf_counter()
    entree = {"coupe_fiji": numero, "annotation_humaine_validee": False,
              "split_z": split_par_zone(numero, total, marge=max(7, rayon_z)), "dossier": dossier.name,
              "identifiant_calcul": configuration["identifiant_calcul"]}
    try:
        with VolumeRaw(raw, ordre=ordre) as volume:
            original = volume.coupe(numero-1)
            moyenne, voisines = volume.moyenne_coupes(numero-1, rayon_z)
        tifffile.imwrite(dossier/"original_uint16.tif", original, compression="zlib")
        gris = normaliser(moyenne)
        fond = normaliser(original)
        Image.fromarray(np.uint8(np.rint(fond*255))).save(dossier/"original.png")
        reponse = detecter_couches(moyenne)["reponse"]
        if rayon_tangente:
            reponse = moyenne_directionnelle(reponse, gris, rayon_tangente)
        tifffile.imwrite(dossier/"reponse_filtre.tif", reponse, compression="zlib")
        source = {"fichier": str(Path(raw).resolve()), "coupe_fiji": numero,
                  "coupes_moyenne_fiji": voisines, "strategie_fil": configuration["strategie_fil"],
                  "rayon_moyenne_tangente_px": rayon_tangente, "filtre": "sato",
                  "identifiant_calcul": configuration["identifiant_calcul"]}
        options = {"strategie": configuration["strategie_fil"]} if configuration["strategie_fil"] != "historique" else {}
        try:
            resultat = construire_fil_unique(reponse, gris, separation=configuration["separation_fil_px"], **options)
        except ValueError as erreur:
            entree.update(statut="rejete_par_modele", erreur=str(erreur))
        else:
            enregistrer_fil_unique(resultat, fond, dossier/"fil", source)
            with Image.open(dossier/"fil/squelette_fil_unique.png") as image:
                masque = np.asarray(image) > 0
            proposition = ndi.distance_transform_edt(~masque) <= 2
            Image.fromarray(np.uint8(proposition)*255).save(dossier/"masque_propose_a_corriger.png")
            entree.update(statut="proposition_a_verifier", nombre_traversees=resultat["nombre_traversees"],
                          longueur_px=resultat["longueur_px"],
                          fraction_estimee=resultat["fraction_longueur_estimee"],
                          score_image=resultat["score_image"],
                          intersections=resultat["geometrie"]["intersections"])
    except Exception as erreur:
        entree.update(statut="erreur_technique", erreur=f"{type(erreur).__name__}: {erreur}")
    entree["temps_s"] = perf_counter()-debut
    fichiers = ["original_uint16.tif", "reponse_filtre.tif"]
    if entree["statut"] == "proposition_a_verifier":
        fichiers += ["fil/fil_unique.csv", "fil/squelette_fil_unique.png", "masque_propose_a_corriger.png"]
    entree["fichiers_sha256"] = {nom: empreinte_fichier(dossier/nom) for nom in fichiers if (dossier/nom).is_file()}
    return entree


def vignette(dossier, accepte, taille=(300, 200)):
    chemin = dossier/("fil/fiabilite_fil_unique.png" if accepte else "original.png")
    if chemin.is_file():
        with Image.open(chemin) as im:
            pixels = np.asarray(im.convert("RGB"))
        # Vue du poster pour ce volume, uniquement à l'affichage ; CSV et TIFF natifs.
        pixels = pixels.transpose(1, 0, 2)
        if pixels.shape[:2] == (900, 900):
            pixels = pixels[120:720]
        return Image.fromarray(pixels).resize(taille, Image.Resampling.LANCZOS)
    return Image.new("RGB", taille, "#e0e4e8")


def ecrire_bilan(racine, lignes, configuration, *, annotations=True):
    racine = Path(racine)
    lignes = sorted(lignes, key=lambda x: x["coupe_fiji"])
    acceptes = {x["coupe_fiji"] for x in lignes if x["statut"] == "proposition_a_verifier"}
    annotations_path = racine/"annotations_a_corriger.csv"
    anciennes, colonnes_anciennes = {}, []
    if annotations_path.is_file():
        with annotations_path.open(encoding="utf-8", newline="") as f:
            table = csv.DictReader(f)
            colonnes_anciennes = table.fieldnames or []
            anciennes = {int(x["coupe_fiji"]): x for x in table}
    bilan = {"configuration": configuration, "nombre_coupes": len(lignes),
             "campagne_terminee": len(lignes) == len(configuration.get("numeros_fiji", lignes)),
             "propositions_topologie_valide": len(acceptes),
             "rejets_modele": sum(x["statut"] == "rejete_par_modele" for x in lignes),
             "erreurs_techniques": sum(x["statut"] == "erreur_technique" for x in lignes),
             "annotation_humaine_validee": sum(x.get("validation_humaine", "").lower() in ("oui", "true", "1")
                                                for x in anciennes.values()),
             "avertissement": "Topologie contrôlée ; précision anatomique non mesurée sans annotations corrigées.",
             "coupes": lignes}
    enregistrer_json(racine/"bilan_campagne.json", bilan)
    champs = ["coupe_fiji", "statut", "nombre_traversees", "longueur_px", "fraction_estimee",
              "score_image", "intersections", "split_z", "temps_s", "erreur"]
    with ecriture_atomique(racine/"bilan_campagne.csv", newline="") as f:
        table = csv.DictWriter(f, fieldnames=champs, extrasaction="ignore")
        table.writeheader()
        table.writerows(lignes)
    if not annotations:
        return bilan
    with ecriture_atomique(annotations_path, newline="") as f:
        champs = ["coupe_fiji", "image", "masque_propose", "masque_corrige", "validation_humaine", "split_z", "statut"]
        champs += [c for c in colonnes_anciennes if c not in champs]
        table = csv.DictWriter(f, fieldnames=champs)
        table.writeheader()
        for x in lignes:
            d = x["dossier"]
            ancienne = anciennes.pop(x["coupe_fiji"], {})
            ligne = {c: ancienne.get(c, "") for c in champs}
            ligne.update(coupe_fiji=x["coupe_fiji"], image=d+"/original_uint16.tif",
                         masque_propose=d+"/masque_propose_a_corriger.png" if x["coupe_fiji"] in acceptes else "",
                         masque_corrige=ancienne.get("masque_corrige", ""),
                         validation_humaine=ancienne.get("validation_humaine", "non"),
                         split_z=x["split_z"], statut=x["statut"])
            table.writerow(ligne)
        table.writerows(anciennes.values())
    return bilan


def composer_planches(racine, lignes):
    racine = Path(racine)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for page in range((len(lignes)+15)//16):
        selection = lignes[page*16:(page+1)*16]
        plan = Image.new("RGB", (1296, 1040), "white")
        dessin = ImageDraw.Draw(plan)
        dessin.text((16, 10), "Fil unique — propositions à contrôler ; orange : signal faible", font=font, fill="#16354b")
        for i, entree in enumerate(selection):
            accepte = entree["statut"] == "proposition_a_verifier"
            x, y = 16+(i%4)*320, 42+(i//4)*248
            plan.paste(vignette(racine/entree["dossier"], accepte), (x, y))
            label = f"Fiji {entree['coupe_fiji']} — "
            label += f"{entree['nombre_traversees']} bandes" if accepte else "rejet du modèle"
            dessin.text((x, y+204), label, font=font, fill="#16354b" if accepte else "#ad2929")
            if accepte:
                dessin.text((x, y+225), f"Signal faible : {100*entree['fraction_estimee']:.0f} % du fil", font=font, fill="#53636e")
        plan.save(racine/f"planche_{page+1:02d}.png")


def executer_campagne(configuration, sortie, travailleurs):
    numeros = configuration["numeros_fiji"]
    enregistre = sortie/"configuration_campagne.json"
    if enregistre.is_file():
        precedent = json.loads(enregistre.read_text(encoding="utf-8"))
        if precedent["identifiant_calcul"] != configuration["identifiant_calcul"]:
            raise ValueError("Le RAW, le code, l'environnement ou les réglages diffèrent de la campagne enregistrée. Choisir un nouveau dossier.")
    elif (sortie/"bilan_campagne.json").is_file() or any(sortie.glob("coupe_*")):
        raise ValueError("Cette campagne antérieure n'a pas de provenance vérifiable pour une reprise. Choisir un nouveau dossier.")
    else:
        enregistrer_json(enregistre, configuration)

    lignes, restantes = [], []
    for numero in numeros:
        dossier = sortie/f"coupe_{numero:05d}"
        resultat = dossier/"resultat_campagne.json"
        if not dossier.exists():
            restantes.append(numero)
            continue
        if not resultat.is_file():
            raise ValueError(f"Export incomplet dans {dossier}. Choisir un nouveau dossier.")
        ligne = json.loads(resultat.read_text(encoding="utf-8"))
        if ligne.get("identifiant_calcul") != configuration["identifiant_calcul"] or ligne.get("coupe_fiji") != numero:
            raise ValueError(f"Provenance incohérente pour Fiji {numero}.")
        for nom, sha in ligne["fichiers_sha256"].items():
            fichier = dossier/nom
            if not fichier.is_file() or empreinte_fichier(fichier) != sha:
                raise ValueError(f"Le fichier {fichier} a changé depuis le calcul. Enregistrer les masques corrigés séparément.")
        lignes.append(ligne)

    if restantes:
        with ProcessPoolExecutor(max_workers=travailleurs) as pool:
            futures = [pool.submit(traiter_coupe, configuration, numero, str(sortie.resolve()))
                       for numero in restantes]
            for future in as_completed(futures):
                ligne = future.result()
                lignes.append(ligne)
                ecrire_bilan(sortie, lignes, configuration, annotations=False)
                print(f"{len(lignes)}/{len(numeros)} — Fiji {ligne['coupe_fiji']} : {ligne['statut']} "
                      f"({ligne['temps_s']:.1f} s)", flush=True)
    lignes.sort(key=lambda x: x["coupe_fiji"])
    bilan = ecrire_bilan(sortie, lignes, configuration)
    composer_planches(sortie, lignes)
    return bilan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", choices=("little", "big"), required=True)
    parser.add_argument("--nombre", type=int, default=60)
    parser.add_argument("--ajouter", type=int, nargs="*", default=[400, 1000, 1600, 1801, 2200])
    parser.add_argument("--coupes", type=int, nargs="+", help="Liste FIJI explicite qui remplace l'échantillonnage")
    parser.add_argument("--travailleurs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--moyenne-z", type=int, default=3)
    parser.add_argument("--moyenne-tangente", type=float, default=18.)
    parser.add_argument("--strategie-fil", choices=("historique", "robuste"), default="historique")
    parser.add_argument("--sortie", type=Path, default=Path("resultats_campagne_fil_unique"))
    parser.add_argument("--reprendre", action="store_true")
    args = parser.parse_args()
    if args.moyenne_z < 0 or not 0 <= args.moyenne_tangente <= 100:
        parser.error("Rayon Z positif ou nul, rayon tangent entre 0 et 100 px attendus.")
    with VolumeRaw(args.raw, ordre=args.ordre) as volume:
        total = volume.forme[0]
    numeros = sorted(set(args.coupes)) if args.coupes else echantillonner_coupes(total, args.nombre, args.ajouter)
    if not all(1 <= n <= total for n in numeros):
        parser.error(f"Numéros FIJI attendus entre 1 et {total}.")
    args.sortie.mkdir(parents=True, exist_ok=args.reprendre)
    threads = {nom: "1" for nom in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update(threads)  # Hérité avant l'import de NumPy dans les travailleurs Windows.
    configuration = {"raw": str(args.raw.resolve()), "ordre": args.ordre, "nombre_total": total,
                     "moyenne_z": args.moyenne_z, "moyenne_tangente": args.moyenne_tangente,
                     "numeros_fiji": numeros, "separation_fil_px": 10., "strategie_fil": args.strategie_fil,
                     "threads_numeriques_par_travailleur": threads,
                     "provenance": provenance_campagne(args.raw)}
    configuration["identifiant_calcul"] = identifiant({k: v for k, v in configuration.items() if k != "raw"})
    try:
        with verrou_campagne(args.sortie):
            bilan = executer_campagne(configuration, args.sortie, args.travailleurs)
    except ValueError as erreur:
        parser.error(str(erreur))
    print(f"Terminé : {bilan['propositions_topologie_valide']}/{bilan['nombre_coupes']} propositions, "
          f"{bilan['erreurs_techniques']} erreurs techniques.", flush=True)
    if bilan["erreurs_techniques"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
