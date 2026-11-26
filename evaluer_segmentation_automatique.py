"""Compare des résultats déjà exportés au poster ; ne modifie aucun tracé.

La référence est disponible uniquement pour Fiji 1801. Les autres coupes sont
présentées pour contrôle visuel, sans leur attribuer de score de précision.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from comparer_pretraitements import evaluer, planche, reference_poster, superposer


def lire_traces(dossier, bilan, nom_csv="points.csv"):
    points, observations = {}, {}
    with (dossier/nom_csv).open(encoding="utf-8", newline="") as fichier:
        for ligne in csv.DictReader(fichier):
            ident = int(ligne.get("fragment", ligne.get("contour")))
            points.setdefault(ident, []).append((float(ligne["x"]), float(ligne["y"])))
            observations.setdefault(ident, []).append(ligne["observe"] == "1")
    return [{**fragment, "points_xy": np.asarray(points[fragment["id"]]),
             "observes": np.asarray(observations[fragment["id"]])}
            for fragment in bilan["fragments"]]


def vue_poster(chemin):
    with Image.open(chemin) as image:
        tableau = np.asarray(image.convert("RGB"))
    return Image.fromarray(tableau.transpose(1, 0, 2)[120:720])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resultats", type=Path)
    parser.add_argument("--continuite", action="store_true", help="Évaluer les contours après moyenne et raccords")
    parser.add_argument("--poster", type=Path,
                        default=Path("resultats_andrew_1800/reference_andrew_fig19.jpg"))
    args = parser.parse_args()
    panneaux, mesures = [], None
    for dossier in sorted(args.resultats.glob("coupe_*")):
        bilan = json.loads((dossier/"bilan.json").read_text(encoding="utf-8"))
        nom_csv, nom_image, unite = "points.csv", "superposition.png", "fragments"
        if args.continuite:
            continu = json.loads((dossier/"bilan_continuite.json").read_text(encoding="utf-8"))
            bilan["fragments"] = [dict(c, jonctions_squelette=0) for c in continu["contours"]]
            bilan["nombre_fragments"] = continu["nombre_contours"]
            nom_csv, nom_image, unite = "contours_continus.csv", "superposition_continuite.png", "contours"
        numero = bilan["source"]["coupe_fiji"]
        if numero is None:
            continue
        panneaux.append((vue_poster(dossier/nom_image), f"Fiji {numero} — sans clic",
                         f"{bilan['nombre_fragments']} {unite} ; rouge observé, orange prédit"))
        if numero != 1801:
            continue
        traces = lire_traces(dossier, bilan, nom_csv)
        reference = reference_poster(args.poster, bilan["dimensions_y_x"][0])
        mesures = {"coupe_fiji": numero, **evaluer(traces, reference),
                   "reference": str(args.poster.resolve()),
                   "usage_reference": "évaluation a posteriori des CSV ; aucun calcul ni choix de tracé",
                   "limite": "Repère raster numérisé, approximatif ; les scores dépendent de la tolérance.",
                   "temps_calcul_s": bilan["temps_calcul_s"]}
        observes = []
        for trace in traces:
            for indices in np.split(np.arange(len(trace["observes"])),
                                    np.flatnonzero(np.diff(trace["observes"]))+1):
                if len(indices) >= 2 and trace["observes"][indices[0]]:
                    xy = trace["points_xy"][indices]
                    observes.append({"points_xy": xy, "jonctions_squelette": 0,
                                     "longueur_px": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())})
        mesures["suivi_observe_seulement"] = evaluer(observes, reference)
        with Image.open(dossier/"original.png") as image:
            gris = np.asarray(image, dtype=np.float32)/255
        suffixe = "_continuite" if args.continuite else ""
        planche(args.resultats/f"comparaison_fiji_1801{suffixe}.png", "Fiji 1801 — référence et calcul automatique", [
            (vue_poster(dossier/"original.png"), "RAW — sans annotation", "Image fournie au calcul"),
            (superposer(gris, [], reference), "Andrew — dessin du poster numérisé", "Référence de comparaison"),
            (vue_poster(dossier/nom_image), f"{bilan['source']['filtre'].capitalize()} — suivi sans clic",
             f"{bilan['nombre_fragments']} {unite} ; couverture à 12 px : {mesures['suivi_observe_seulement']['couverture_12px_pct']:.1f} %"),
        ])
    if mesures is not None:
        suffixe = "_continuite" if args.continuite else ""
        (args.resultats/f"evaluation_poster_fiji_1801{suffixe}.json").write_text(
            json.dumps(mesures, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(mesures, ensure_ascii=False, indent=2))
    if panneaux:
        suffixe = "_continuite" if args.continuite else ""
        planche(args.resultats/f"apercu_coupes{suffixe}.png", "Suivi automatique — mêmes réglages sur chaque coupe", panneaux)


if __name__ == "__main__":
    main()
