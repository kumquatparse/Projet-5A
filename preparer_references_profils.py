"""Prépare des coupes RAW à annoter dans Fiji et assemble les tracés validés."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from PIL import Image

from volume_raw import VolumeRaw


COUPES = (400, 1000, 1324, 1578, 1600, 1801, 2200)
CHAMPS_VALIDATION = ("coupe_fiji", "statut", "annotateur", "remarque")
STATUTS = {"a_tracer", "a_revoir", "valide", "illisible"}
CHAMPS_FIJI = ("image", "largeur", "hauteur", "ordre", "x", "y")
CHAMPS_EVALUATION = ("coupe_fiji", "profil", "ordre", "x", "y")


@contextmanager
def dossier_nouveau(destination):
    """Publie un dossier complet sans écraser une préparation précédente."""
    if destination.exists():
        raise FileExistsError(f"Le dossier existe déjà : {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporaire:
        dossier = Path(temporaire) / "export"
        dossier.mkdir()
        yield dossier
        dossier.rename(destination)


def empreinte(chemin):
    with chemin.open("rb") as fichier:
        return file_digest(fichier, "sha256").hexdigest()


def ecrire_json(chemin, contenu):
    chemin.write_text(json.dumps(contenu, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def exporter(raw, ordre, numeros, sortie):
    numeros = sorted(set(numeros))
    with VolumeRaw(raw, ordre=ordre) as volume, dossier_nouveau(sortie) as dossier:
        if volume.metadonnees["type_pixels"] != "uint16":
            raise ValueError("Cet export Fiji conserve les niveaux RAW uint16 à l'identique.")
        (dossier / "coupes").mkdir()
        (dossier / "traces_fiji").mkdir()
        for nom in ("exporter_fil_fiji.ijm", "GUIDE_ANNOTATION_FIJI.md"):
            shutil.copyfile(Path(__file__).with_name(nom), dossier / nom)
        coupes = []
        for numero in numeros:
            image = volume.coupe(numero - 1)
            hauteur, largeur = image.shape
            relatif = Path("coupes") / f"fiji_{numero:05d}.tif"
            tiff = dossier / relatif
            Image.fromarray(image).save(tiff)
            coupes.append({"coupe_fiji": numero, "index_raw": numero - 1, "image": relatif.as_posix(),
                           "trace_fiji": f"traces_fiji/{tiff.stem}_points.csv", "largeur": largeur,
                           "hauteur": hauteur, "tiff_sha256": empreinte(tiff)})
        manifeste = {"version": 1, "source_raw": raw.as_posix(), "ordre_octets": ordre,
                     "forme_z_y_x": list(volume.forme), "type_pixels": "uint16", "coupes": coupes}
        ecrire_json(dossier / "manifeste.json", manifeste)
        with (dossier / "validation.csv").open("w", encoding="utf-8-sig", newline="") as fichier:
            table = csv.writer(fichier, delimiter=";")
            table.writerow(CHAMPS_VALIDATION)
            table.writerows((numero, "a_tracer", "", "") for numero in numeros)
    return len(numeros)


def lire_csv(chemin, champs, delimiteur=","):
    with chemin.open(encoding="utf-8-sig", newline="") as fichier:
        table = csv.DictReader(fichier, delimiter=delimiteur)
        if tuple(table.fieldnames or ()) != champs:
            raise ValueError(f"{chemin.name} : colonnes attendues {delimiteur.join(champs)}.")
        lignes = list(table)
    if any(None in ligne or None in ligne.values() for ligne in lignes):
        raise ValueError(f"{chemin.name} : ligne CSV incomplète ou avec trop de champs.")
    return lignes


def lire_trace(chemin, coupe):
    lignes = lire_csv(chemin, CHAMPS_FIJI)
    largeur, hauteur = coupe["largeur"], coupe["hauteur"]
    titre = Path(coupe["image"]).name
    points = []
    for ligne in lignes:
        if (ligne["image"], int(ligne["largeur"]), int(ligne["hauteur"])) != (titre, largeur, hauteur):
            raise ValueError(f"{chemin.name} : titre ou dimensions différents du TIFF fourni.")
        x, y = float(ligne["x"]), float(ligne["y"])
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < largeur and 0 <= y < hauteur):
            raise ValueError(f"{chemin.name} : coordonnée hors image ou non finie ({x}, {y}).")
        points.append((int(ligne["ordre"]), x, y))
    points.sort()
    if [ordre for ordre, *_ in points] != list(range(len(points))):
        raise ValueError(f"{chemin.name} : l'ordre des points doit commencer à 0, sans trous ni doublons.")
    if len({(x, y) for _, x, y in points}) < 3 or points[0][1:] == points[-1][1:]:
        raise ValueError(f"{chemin.name} : un fil ouvert d'au moins trois points distincts est attendu.")
    return points


def assembler(paquet, sortie):
    chemin_manifeste = paquet / "manifeste.json"
    manifeste = json.loads(chemin_manifeste.read_text(encoding="utf-8"))
    if manifeste.get("version") != 1:
        raise ValueError("Version du manifeste Fiji non reconnue.")
    coupes = {coupe["coupe_fiji"]: coupe for coupe in manifeste["coupes"]}
    chemin_validation = paquet / "validation.csv"
    validation = lire_csv(chemin_validation, CHAMPS_VALIDATION, ";")
    numeros = [int(ligne["coupe_fiji"]) for ligne in validation]
    if sorted(numeros) != sorted(coupes):
        raise ValueError("validation.csv doit contenir exactement une ligne pour chaque coupe du manifeste.")
    provenance, coordonnees = [], []
    for numero, ligne in sorted(zip(numeros, validation)):
        statut = ligne["statut"].strip()
        if statut not in STATUTS:
            raise ValueError(f"Coupe Fiji {numero} : statut inconnu {statut!r}.")
        bilan = {**ligne, "coupe_fiji": numero, "statut": statut}
        provenance.append(bilan)
        if statut != "valide":
            continue
        if not ligne["annotateur"].strip():
            raise ValueError(f"Coupe Fiji {numero} : renseigner l'annotateur qui a réalisé le tracé manuel.")
        coupe = coupes[numero]
        tiff = paquet / coupe["image"]
        if empreinte(tiff) != coupe["tiff_sha256"]:
            raise ValueError(f"{tiff.name} : le TIFF a changé depuis son export RAW.")
        trace = paquet / coupe["trace_fiji"]
        points = lire_trace(trace, coupe)
        coordonnees.extend((numero, "fil_manuel_independant", ordre, x, y) for ordre, x, y in points)
        bilan.update({"image": coupe["image"], "tiff_sha256": coupe["tiff_sha256"],
                      "trace_fiji": coupe["trace_fiji"], "trace_fiji_sha256": empreinte(trace),
                      "nombre_points": len(points)})
    if not coordonnees:
        raise ValueError("Aucun tracé manuel validé dans validation.csv.")
    with dossier_nouveau(sortie) as dossier:
        csv_sortie = dossier / "profils_manuels_raw.csv"
        with csv_sortie.open("w", encoding="utf-8", newline="") as fichier:
            table = csv.writer(fichier)
            table.writerow(CHAMPS_EVALUATION)
            table.writerows(coordonnees)
        ecrire_json(dossier / "provenance.json", {
            "origine": "tracés manuels indépendants déclarés par les annotateurs",
            "repere": "RAW : X vers la droite, Y vers le bas, origine haute gauche (0, 0)",
            "source_raw": manifeste["source_raw"], "ordre_octets": manifeste["ordre_octets"],
            "manifeste_sha256": empreinte(chemin_manifeste),
            "validation_sha256": empreinte(chemin_validation),
            "csv_sha256": empreinte(csv_sortie), "coupes": provenance,
        })
    return sum(ligne["statut"] == "valide" for ligne in provenance), len(coordonnees)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commandes = parser.add_subparsers(dest="commande", required=True)
    extraction = commandes.add_parser("exporter", help="Extraire des TIFF 16 bits sans prétraitement.")
    extraction.add_argument("raw", type=Path)
    extraction.add_argument("--ordre", required=True, choices=("little", "big"))
    extraction.add_argument("--coupes", nargs="+", type=int, default=COUPES, metavar="FIJI")
    assemblage = commandes.add_parser("assembler", help="Convertir les tracés manuels validés en CSV RAW.")
    assemblage.add_argument("paquet", type=Path)
    for commande in (extraction, assemblage):
        commande.add_argument("--sortie", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.commande == "exporter":
            nombre = exporter(args.raw, args.ordre, args.coupes, args.sortie)
            print(f"{nombre} TIFF bruts et un guide Fiji exportés dans {args.sortie}.")
        else:
            nombre, points = assembler(args.paquet, args.sortie)
            print(f"{nombre} tracés manuels validés, {points} points dans {args.sortie}.")
    except (OSError, ValueError) as erreur:
        parser.exit(1, f"{erreur}\n")


if __name__ == "__main__":
    main()
