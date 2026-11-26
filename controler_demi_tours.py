"""Contrôle du fil par les crêtes visibles autour des deux bouts du rouleau."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
import tifffile

from detection_tablette import normaliser
from fil_unique import _domaine_rouleau, _enveloppe
from reproductibilite_fil import empreinte_fichier, enregistrer_json
from segmentation_guidee import echantillonner


def controler_coupe(carte, gris, points, axe):
    """Compte des indices de demi-tours, à partir de secteurs isolés du transect central."""
    centre = np.asarray(axe["axe_centre_xy"])
    tangente = np.asarray(axe["axe_tangente_xy"])
    normale = np.array([tangente[1], -tangente[0]])
    longueur = axe["demi_longueur_axe_px"]
    domaine = _domaine_rouleau(_enveloppe(gris))
    carte = np.where(domaine, carte, 0)
    carte /= max(float(carte.max()), 1e-8)
    image_domaine = domaine.astype(np.float32)
    arbre = cKDTree(points)
    rayons = np.arange(5., np.hypot(*carte.shape))
    angles = np.deg2rad(np.linspace(-12, 12, 13))
    bouts = []
    for sens in (-1, 1):
        directions = np.cos(angles)[:, None]*sens*tangente+np.sin(angles)[:, None]*normale
        grille = centre+sens*longueur*tangente+rayons[None, :, None]*directions[:, None, :]
        profil = gaussian_filter1d(echantillonner(carte, grille).mean(axis=0), 1.5)
        pics, _ = find_peaks(profil, distance=15, prominence=max(.045, .12*float(profil.max())))
        pics = pics[echantillonner(image_domaine, grille[:, pics]).mean(axis=0) >= .75]
        indices = []
        for pic in pics:
            distances = arbre.query(grille[:, pic])[0]
            indices.append({"rayon_px": float(rayons[pic]), "signal": float(profil[pic]),
                            "distance_au_fil_px": float(np.median(distances)),
                            "proche_du_fil": bool(np.median(distances) <= 12.)})
        bouts.append({"sens_axe": sens, "indices": indices})
    indices = [indice for bout in bouts for indice in bout["indices"]]
    eloignes = sum(not indice["proche_du_fil"] for indice in indices)
    nombre_attendu = axe["nombre_demi_tours"]
    if not indices:
        alerte = "aucune_crete_de_retour_detectee"
    elif len(indices) >= nombre_attendu+2:
        alerte = "demi_tours_possiblement_omis"
    elif eloignes >= 2:
        alerte = "retours_visibles_eloignes_du_fil"
    else:
        alerte = None
    return {"demi_tours_du_fil": nombre_attendu, "indices_visibles": len(indices),
            "indices_eloignes": eloignes, "alerte": alerte, "secteurs": bouts}


def controler_campagne(campagne):
    bilan = json.loads((campagne/"bilan_campagne.json").read_text(encoding="utf-8"))
    lignes = []
    for entree in bilan["coupes"]:
        if entree["statut"] != "proposition_a_verifier":
            continue
        dossier = campagne/entree["dossier"]
        with (dossier/"fil/fil_unique.csv").open(encoding="utf-8", newline="") as f:
            points = np.asarray([(float(p["x"]), float(p["y"])) for p in csv.DictReader(f)])
        axe = json.loads((dossier/"fil/bilan_fil_unique.json").read_text(encoding="utf-8"))
        try:
            resultat = controler_coupe(tifffile.imread(dossier/"reponse_filtre.tif"),
                                       normaliser(tifffile.imread(dossier/"original_uint16.tif")), points, axe)
        except ValueError as erreur:
            resultat = {"alerte": "enveloppe_de_matiere_non_localisee", "motif": str(erreur)}
        lignes.append({"coupe_fiji": entree["coupe_fiji"], **resultat})
    return {"campagne_sha256": empreinte_fichier(campagne/"bilan_campagne.json"),
            "script_sha256": empreinte_fichier(__file__), "nombre_examinees": len(lignes),
            "nombre_alertes": sum(x["alerte"] is not None for x in lignes),
            "interpretation": "Indices de contrôle issus des crêtes de l’image. Une alerte appelle une revue visuelle. Une absence d’alerte ne valide pas le fil.",
            "coupes": lignes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campagne", type=Path)
    parser.add_argument("--sortie", required=True, type=Path)
    args = parser.parse_args()
    if args.sortie.exists():
        parser.error("Choisir un fichier de sortie neuf.")
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    bilan = controler_campagne(args.campagne)
    enregistrer_json(args.sortie, bilan)
    print(f"{bilan['nombre_alertes']} alertes sur {bilan['nombre_examinees']} fils examinés.")


if __name__ == "__main__":
    main()
