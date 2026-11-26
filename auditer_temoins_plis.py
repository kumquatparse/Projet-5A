"""Mesure la présence de demi-tours visibles près du fil d'une feuille roulée.

Un témoin est un pic de réponse dans un faisceau étroit centré sur l'axe du
rouleau, au-delà d'un bout du rayon central. Plusieurs pics séparés au même
bout signalent des retours imbriqués. Le calcul des témoins ignore le fil
évalué. Il ne valide pas l'identité des bandes entre les demi-tours.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
import tifffile

from detection_tablette import normaliser
from fil_unique import _domaine_rouleau, _enveloppe, _estimer_geometrie
from profil_spirale import cartes_reponse
from segmentation_guidee import echantillonner


def detecter_temoins(reponse, gris, separation=10.):
    """Détecte les retours de la feuille aux deux bouts avec un axe commun."""
    domaine = _domaine_rouleau(_enveloppe(gris))
    reponse = np.where(domaine, reponse, 0.)
    reponse /= max(float(reponse.max()), 1e-12)
    contraste = cartes_reponse(gris)["intensite_fusion"]
    centre, tangente, normale, demi_longueur, _ = _estimer_geometrie(
        reponse, separation, np.where(domaine, contraste, 0.))
    rayons = np.arange(5., np.linalg.norm(reponse.shape)/2)
    angles = np.deg2rad(np.linspace(-12, 12, 13))
    temoins = []
    for sens in (-1, 1):
        directions = np.cos(angles)[:, None]*sens*tangente + np.sin(angles)[:, None]*normale
        grille = centre + sens*demi_longueur*tangente + rayons[None, :, None]*directions[:, None, :]
        dans_matiere = echantillonner(domaine.astype(np.float32), grille).mean(axis=0) >= .75
        signal = (echantillonner(reponse, grille).mean(axis=0)
                  + .12*echantillonner(contraste, grille).mean(axis=0))
        profil = ndi.gaussian_filter1d(np.where(dans_matiere, signal, 0.), 1.5)
        pics, infos = find_peaks(profil, distance=round(1.5*separation),
                                prominence=max(.08, .14*float(profil.max())))
        for pic, prominence in zip(pics, infos["prominences"], strict=True):
            if not dans_matiere[pic] or profil[pic] < .18:
                continue
            xy = centre + sens*(demi_longueur+rayons[pic])*tangente
            temoins.append({"cote_axe": sens, "rayon_px": float(rayons[pic]), "xy": xy.tolist(),
                            "reponse": float(profil[pic]), "prominence": float(prominence)})
    return temoins


def couverture_temoins(temoins, points_xy, tolerance=12.):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("La tolérance doit être strictement positive.")
    if len(points_xy) >= 2 and temoins:
        distances = cKDTree(points_xy).query([t["xy"] for t in temoins])[0]
    else:
        distances = [float("inf")]*len(temoins)
    details = [dict(t, distance_fil_px=float(d) if np.isfinite(d) else None,
                    proche_fil=bool(d <= tolerance)) for t, d in zip(temoins, distances, strict=True)]
    return {"nombre_temoins": len(temoins), "nombre_absents": sum(not t["proche_fil"] for t in details),
            "tolerance_px": tolerance, "temoins": details}


def lire_fil(chemin):
    if not chemin.is_file():
        return []
    with chemin.open(encoding="utf-8", newline="") as fichier:
        return [(float(ligne["x"]), float(ligne["y"])) for ligne in csv.DictReader(fichier)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campagne", type=Path)
    parser.add_argument("--comparer", type=Path, help="Dossier de campagne d'une seconde stratégie")
    parser.add_argument("--coupes", nargs="+", type=int, required=True)
    parser.add_argument("--sortie", type=Path, required=True)
    args = parser.parse_args()
    audits = []
    for numero in args.coupes:
        dossier = f"coupe_{numero:05d}"
        source = args.campagne/dossier
        audit = {"coupe_fiji": numero}
        try:
            temoins = detecter_temoins(tifffile.imread(source/"reponse_filtre.tif"),
                                      normaliser(tifffile.imread(source/"original_uint16.tif")))
            audit["campagne"] = couverture_temoins(temoins, lire_fil(source/"fil/fil_unique.csv"))
            if args.comparer:
                audit["comparaison"] = couverture_temoins(
                    temoins, lire_fil(args.comparer/dossier/"fil/fil_unique.csv"))
        except ValueError as erreur:
            audit["erreur"] = str(erreur)
        audits.append(audit)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    with args.sortie.open("x", encoding="utf-8") as fichier:
        json.dump({"mesure": "Témoins de demi-tours issus de Sato et du contraste. Diagnostic sans vérité terrain.",
                   "coupes": audits}, fichier, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
