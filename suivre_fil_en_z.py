"""Suivre localement les mêmes plis depuis un fil d'ancrage et vérifier le retour."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from continuite_contours import moyenne_glissante
from detection_tablette import normaliser
from fil_unique import _squelette, enregistrer_fil_unique
from reproductibilite_fil import empreinte_fichier, enregistrer_json
from suivi_surface_rouleau import REGLAGES, noter_geometrie, propager, valider_geometrie
from volume_raw import VolumeRaw


def lire_ancre_csv(chemin, pas, numero_ancre=None, rayon_lissage=0.):
    with Path(chemin).open(encoding="utf-8-sig", newline="") as fichier:
        table = csv.DictReader(fichier)
        colonnes = set(table.fieldnames or ())
        x, y = ("x_raw", "y_raw") if {"x_raw", "y_raw"} <= colonnes else ("x", "y")
        if not {x, y} <= colonnes:
            raise ValueError("Le CSV doit contenir les coordonnées X,Y du volume.")
        lignes = list(table)
    if len({(ligne.get("fil"), ligne.get("profil")) for ligne in lignes}) != 1 or len(lignes) < 10:
        raise ValueError("L'ancre doit contenir un seul fil ordonné.")
    if "coupe_fiji" in colonnes:
        coupes = {int(ligne["coupe_fiji"]) for ligne in lignes}
        if len(coupes) != 1 or (numero_ancre is not None and coupes != {numero_ancre}):
            raise ValueError("La coupe Fiji du CSV doit correspondre à la coupe d’ancrage.")
    if "ordre" in colonnes:
        lignes.sort(key=lambda ligne: int(ligne["ordre"]))
        if len({int(ligne["ordre"]) for ligne in lignes}) != len(lignes):
            raise ValueError("L’ordre des points du fil doit être unique.")
    points = np.asarray([(float(ligne[x]), float(ligne[y])) for ligne in lignes])
    if not np.isfinite(points).all():
        raise ValueError("Coordonnées non finies dans le fil d'ancrage.")
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if (np.diff(s) <= 0).any():
        raise ValueError("Le fil d'ancrage contient des points consécutifs identiques.")
    if rayon_lissage:
        points, _ = moyenne_glissante(points, rayon=rayon_lissage, deplacement_max=2.)
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    abscisse = np.linspace(0, s[-1], int(np.ceil(s[-1]/pas))+1)
    return np.column_stack([np.interp(abscisse, s, coord) for coord in points.T]).astype(np.float32), abscisse


def suivre(volume, ancre, s, numero_ancre, cibles, dossier, pas_z=1,
           support_min=40., retour_max=8.):
    reglage = REGLAGES["hybride_affine"]
    mesures = []
    index_ancre = numero_ancre-1
    for numero in cibles:
        index = numero-1
        debut, fin = sorted([index, index_ancre])
        aller = propager(volume, ancre, s, index_ancre, debut, fin, pas_z, reglage, dossier)
        i, j = index-debut, index_ancre-debut
        cible = aller["profils"][i]
        observe = aller["validite"][i]
        rapport = {"coupe_fiji": numero, "distance_z": abs(numero-numero_ancre),
                   "statut": "a_revoir", "support_aller_pct": 100*float(observe.mean()),
                   "journal_aller": aller["journal"]}
        mesures.append(rapport)
        if not aller["support"][i] or rapport["support_aller_pct"] < support_min:
            rapport["motif"] = ("L’aller s’arrête sur une géométrie instable."
                                if any(not valider_geometrie(z) for z in aller["journal"])
                                else "Signal insuffisant à l’aller.")
            continue
        retour = propager(volume, cible, s, index, debut, fin, pas_z, reglage, dossier)
        ecarts = np.linalg.norm(retour["profils"][j]-ancre, axis=1)
        rapport.update(journal_retour=retour["journal"], erreur_retour_mediane_px=float(np.median(ecarts)),
                       erreur_retour_p95_px=float(np.percentile(ecarts, 95)),
                       support_retour_pct=100*float(retour["validite"][j].mean()))
        if (not retour["support"][j] or rapport["support_retour_pct"] < support_min
                or rapport["erreur_retour_p95_px"] > retour_max):
            rapport["motif"] = "Le suivi inverse ne retrouve pas suffisamment le fil d’ancrage."
            continue
        image = volume.coupe(index)
        _, topologie = _squelette(cible, image.shape)
        if tuple(topologie.values()) != (1, 2, 0):
            rapport["motif"] = "Le squelette n’est plus un chemin ouvert sans branche."
            continue
        geo = noter_geometrie(cible, cible, s)
        pas = np.linalg.norm(np.diff(cible, axis=0), axis=1)
        enregistrement = {"points_xy": cible, "observes": observe,
                          "signaux": observe.astype(float), "nombre_fils": 1,
                          "longueur_px": float(pas.sum()), "geometrie": geo,
                          "fraction_longueur_estimee": float(pas[~(observe[:-1] & observe[1:])].sum()/pas.sum()),
                          "support_aller_pct": rapport["support_aller_pct"],
                          "ecart_retour_p95_px": rapport["erreur_retour_p95_px"],
                          "nature_signal": "Indicateur de support du suivi 3D."}
        enregistrer_fil_unique(enregistrement, normaliser(image), dossier/f"coupe_{numero:05d}",
                               {"coupe_fiji": numero, "coupe_ancre_fiji": numero_ancre,
                                "methode": "suivi_affine_de_l_ancre_en_z"})
        rapport["statut"] = "suivi_coherent_a_verifier"
    return mesures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", choices=("little", "big"), required=True)
    parser.add_argument("--profil", type=Path, required=True)
    parser.add_argument("--ancre", type=int, required=True, help="Numéro Fiji du fil d’ancrage")
    parser.add_argument("--coupes", type=int, nargs="+", required=True)
    parser.add_argument("--pas-z", type=int, default=1)
    parser.add_argument("--rayon-lissage-ancre", type=float, default=0.,
                        help="Rayon de la moyenne sur l’arc en px, avec déplacement borné à 2 px")
    parser.add_argument("--sortie", type=Path, required=True)
    args = parser.parse_args()
    if args.pas_z < 1 or args.ancre in args.coupes:
        parser.error("Pas Z positif et coupes distinctes de l’ancre attendus.")
    if not 0 <= args.rayon_lissage_ancre <= 100:
        parser.error("Le rayon de lissage de l’ancre doit être compris entre 0 et 100 px.")
    try:
        ancre, s = lire_ancre_csv(args.profil, 2., args.ancre, args.rayon_lissage_ancre)
    except (ValueError, TypeError) as erreur:
        parser.error(str(erreur))
    with VolumeRaw(args.raw, ordre=args.ordre) as volume:
        if any(not 1 <= i <= volume.forme[0] for i in [args.ancre, *args.coupes]):
            parser.error("Numéros Fiji hors du volume.")
        if (ancre < 0).any() or (ancre >= np.asarray(volume.forme[1:][::-1])-1).any():
            parser.error("Le profil d’ancrage sort des dimensions du RAW.")
        _, topologie_ancre = _squelette(ancre, volume.forme[1:])
        args.sortie.mkdir(parents=True, exist_ok=False)
        mesures = suivre(volume, ancre, s, args.ancre, sorted(set(args.coupes)), args.sortie, args.pas_z)
    bilan = {"coupe_ancre_fiji": args.ancre, "fichier_profil": str(args.profil),
             "profil_sha256": empreinte_fichier(args.profil),
             "rayon_lissage_ancre_px": args.rayon_lissage_ancre,
             "deplacement_lissage_max_px": 2. if args.rayon_lissage_ancre else 0.,
             "topologie_ancre": topologie_ancre,
             "pas_z": args.pas_z, "pas_arc_px": 2., "support_min_pct": 40., "retour_p95_max_px": 8.,
             "portee": "Suivi à partir d’un profil d’ancrage. Le contrôle aller-retour mesure la stabilité du suivi.",
             "coupes": mesures}
    enregistrer_json(args.sortie/"bilan_suivi_z.json", bilan)
    print(json.dumps([{k: v for k, v in resultat.items() if not k.startswith("journal_")}
                      for resultat in mesures], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
