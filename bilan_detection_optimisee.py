"""Mesures et planches synthétiques à partir des tracés déjà exportés."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from comparer_pretraitements import planche, reference_poster
from profil_spirale import RESERVE, SortieLimitee, densifier_simple
from shutil import disk_usage


RACINE = Path("resultats_andrew_1800")
DOSSIER = RACINE/"optimisation_synthese"
SPIRALE = RACINE/"optimisation_spirale"
RAYONS = "intensite_fusion_r8_e13_l2"
CHEMIN = RACINE/"optimisation_chemin_global"
REPONSE = RACINE/"optimisation_reponse"
AVANT = RACINE/"comparaison_pretraitements"


def charger(chemin):
    groupes = {}
    with chemin.open(encoding="utf-8-sig", newline="") as fichier:
        for ligne in csv.DictReader(fichier):
            groupes.setdefault(ligne.get("trace", "1"), []).append(
                [float(ligne["x_raw"]), float(ligne["y_raw"])])
    return [densifier_simple(np.asarray(points)) for points in groupes.values()]


def ordonner_reference(points):
    i, j = cKDTree(points).query_pairs(2.7, output_type="ndarray").T
    distances = np.linalg.norm(points[i]-points[j], axis=1)
    graphe = csr_matrix((np.tile(distances, 2), (np.r_[i, j], np.r_[j, i])), shape=(len(points),)*2)
    bouts = np.flatnonzero(np.diff(graphe.indptr) == 1)
    calcul, predecesseurs = dijkstra(graphe, indices=bouts, return_predecessors=True)
    mesures = calcul[:, bouts]
    debut, fin = np.unravel_index(np.argmax(np.where(np.isfinite(mesures), mesures, -1)), mesures.shape)
    chemin = [bouts[fin]]
    while chemin[-1] != bouts[debut]:
        chemin.append(predecesseurs[debut, chemin[-1]])
    valeurs = np.flip(calcul[debut, chemin])
    return points[chemin[::-1]], valeurs


def analyses(traces, reference, courbe_ref, s_ref):
    points = np.vstack(traces)
    arbre_points = cKDTree(points)
    arbre_ref = cKDTree(reference)
    detecte = arbre_ref.query(points)[0]
    attendu = arbre_points.query(reference)[0]
    plages = {"accord_12px_pct": 100*float(np.mean(detecte <= 12)),
              "couverture_12px_pct": 100*float(np.mean(attendu <= 12)),
              "distance_detecte_vers_repere_p50_p90_px": np.percentile(detecte, [50, 90]).tolist(),
              "distance_repere_vers_detecte_p50_p90_px": np.percentile(attendu, [50, 90]).tolist()}
    scores = []
    for x in range(-2, 3):
        for y in range(-2, 3):
            ref_deplacee = reference+[x, y]
            a = float(np.mean(arbre_ref.query(points-[x, y])[0] <= 12))
            c = float(np.mean(arbre_points.query(ref_deplacee)[0] <= 12))
            scores.append(200*a*c/max(a+c, 1e-10))
    plages["sensibilite_F12_decalage_2px_pct"] = [min(scores), max(scores)]
    projection = cKDTree(courbe_ref)
    bonds = []
    for trace in traces:
        d, indices = projection.query(trace)
        saut = np.abs(np.diff(s_ref[indices]))
        bonds.extend(saut[(d[:-1] <= 12) & (d[1:] <= 12) & (saut > 30)].tolist())
    plages["sauts_projection_plus_de_30px"] = len(bonds)
    plages["saut_projection_max_px"] = max(bonds, default=0.)
    return plages


def main():
    depart = disk_usage(RACINE).free
    if depart < RESERVE:
        raise OSError("Espace libre insuffisant pour écrire les résultats.")
    sources = {
        "ancien_5_clics": AVANT/"coupe_precedente/points_poids_20.csv",
        "tangente_5_clics": REPONSE/"precedente_renfort_15_points.csv",
        "spirale_4_reperes": SPIRALE/"germes_auto"/f"{RAYONS}.csv",
        "ajustement_9_reperes": CHEMIN/"neuf_reperes"/"profil.csv",
        "guide_17_reperes": CHEMIN/"asymetrique"/"guide.csv",
        "ajustement_17_reperes": CHEMIN/"asymetrique"/"profil.csv",
    }
    ref = reference_poster(RACINE/"reference_andrew_fig19.jpg", 900)
    courbe, s_ref = ordonner_reference(ref)
    stats = {"reference_fiji": 1801, "longueur_approx_reference_px": float(s_ref[-1]),
             "comparaison_sur_reference_numérisee": {
                  nom: analyses(charger(src), ref, courbe, s_ref) for nom, src in sources.items()}}
    tracage_cible = charger(sources["spirale_4_reperes"])[0]
    stats["ecarts_spirales_sans_recalage"] = {}
    panneaux = []
    for coupe in (1800, 1801, 1802):
        chemin = SPIRALE/("germes_auto" if coupe == 1801 else f"coupe_{coupe}")/f"{RAYONS}.csv"
        points = charger(chemin)[0]
        distances = np.r_[cKDTree(tracage_cible).query(points)[0], cKDTree(points).query(tracage_cible)[0]]
        p50, p90 = np.percentile(distances, [50, 90]).tolist()
        if coupe != 1801:
            stats["ecarts_spirales_sans_recalage"][coupe] = {"p50_px": p50, "p90_px": p90}
        with Image.open(chemin.with_suffix(".png")) as image:
            panneaux.append((image.convert("RGB"), f"Fiji {coupe}", "Coupe du poster" if coupe == 1801 else
                              f"Écart médian à Fiji 1801 · {p50:.1f} px"))
    sortie = SortieLimitee(DOSSIER)
    sortie.ecrire("mesures.json", json.dumps(stats, indent=2, ensure_ascii=False).encode())
    sortie.image("coupes_voisines.png", planche(None, "Quatre repères fixes · même méthode sur trois coupes", panneaux))
    vues = [
        (AVANT/"reference_poster_approximative.png", "Andrew · profil du poster", "Repère visuel numérisé"),
        (AVANT/"coupe_precedente"/"traces_poids_20.png", "Suivi local précédent", "5 clics · F12 49,2 %"),
        (REPONSE/"precedente_renfort_15_traces.png", "Nouveau suivi local orienté", "5 clics · F12 65,0 %"),
        (SPIRALE/"germes_auto"/f"{RAYONS}.png", "Spirale guidée par un axe", "4 repères · F12 80,0 %"),
        (CHEMIN/"neuf_reperes"/"profil.png", "Spirale guidée dans les virages", "9 repères · F12 81,6 %"),
        (CHEMIN/"asymetrique"/"profil.png", "Spirale ajustée aux crêtes orientées", "17 repères · F12 89,6 %"),
    ]
    panneaux = []
    for chemin, titre, legende in vues:
        with Image.open(chemin) as image:
            panneaux.append((image.convert("RGB"), titre, legende))
    sortie.image("comparaison.png", planche(None, "Détection des plis sur Fiji 1801", panneaux))


if __name__ == "__main__":
    main()
