"""Comparer Sato et Frangi jusqu'au fil final sur une entrée RAW commune."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from evaluer_profils_king import INDEX_POSTER, RECADRAGE, lire_profils, mesurer
from fil_unique import _squelette, construire_fil_unique, enregistrer_fil_unique
from protocole_filtres import (
    BETA_FRANGI, C_FRANGI, ECHELLES_FRANGI, ECHELLES_SATO, SIGMA_COMMUN,
    detecter_entree_commune, preparer_entree_commune,
)
from reproductibilite_fil import empreinte_fichier, enregistrer_json, ecriture_atomique
from volume_raw import VolumeRaw


STRATEGIE = "robuste"
SEPARATION = 10.
CONFIGURATIONS = (
    ("sato_5", "Sato 1, 2, 3, 4, 6", "sato", {"sigmas": ECHELLES_SATO}),
    ("sato_2", "Sato 2, 5", "sato", {"sigmas": ECHELLES_FRANGI}),
    ("frangi_2", "Frangi 2, 5", "frangi",
     {"frangi_echelles": ECHELLES_FRANGI, "beta": BETA_FRANGI, "c": C_FRANGI}),
)
COUPES = {
    1801: "Coupe du seul profil de King numérisé et recalé, utilisée pour comparer les fils.",
    1324: "Coupe historique de l'étude de paramètres et du test morphologique.",
    400: "Reprise de la première coupe de la série d'évaluation répartie en Z.",
    1000: "Reprise de la deuxième coupe de la série d'évaluation répartie en Z.",
    1600: "Reprise de la troisième coupe de la série d'évaluation répartie en Z.",
    2200: "Reprise de la quatrième coupe de la série d'évaluation répartie en Z.",
}
REFERENCE = Path("resultats_protocole/king/coordonnees_reference_xy_raw.csv")
MODULES = ("evaluer_configurations_fil_projet.py", "fil_unique.py", "profil_spirale.py",
           "protocole_filtres.py", "frangi_imagej.py", "detection_tablette.py",
           "continuite_contours.py", "segmentation_guidee.py", "suivi_couches.py",
           "evaluer_profils_king.py", "volume_raw.py")


def evaluer_king(squelette, profils):
    mesures = mesurer(squelette, profils, recadrer=True)[0]
    sensite = [mesurer(squelette, {nom: p+[dx, dy] for nom, p in profils.items()}, True)[0]
               for dx in (-2, 0, 2) for dy in (-2, 0, 2)]
    for cle in ("profil_retrouve_a_12px_pct", "distance_moyenne_profil_vers_squelette_px"):
        variations = [m[cle] for m in sensite if m[cle] is not None]
        mesures[f"{cle}_min_decalage_2px"] = min(variations, default=None)
        mesures[f"{cle}_max_decalage_2px"] = max(variations, default=None)
    return mesures


def comparer_coupe(travail):
    raw, ordre, numero, profils, sortie = travail
    cpu, debut = process_time(), perf_counter()
    with VolumeRaw(raw, ordre=ordre) as volume:
        image = volume.coupe(numero-1)
    temps_lecture = perf_counter()-debut
    debut = perf_counter()
    entree = preparer_entree_commune(image)
    temps_preparation = perf_counter()-debut
    cpu_preparation = process_time()-cpu
    empreinte = sha256(entree.tobytes()).hexdigest()
    lignes, traces = [], {}
    for identifiant, nom, filtre, options in CONFIGURATIONS:
        cpu = process_time()
        detection = detecter_entree_commune(entree, filtre, **options)
        debut_fil = perf_counter()
        try:
            fil = construire_fil_unique(detection["reponse"], entree, separation=SEPARATION,
                                        strategie=STRATEGIE)
        except ValueError as erreur:
            fil = None
            rejet = str(erreur)
        temps_fil = perf_counter()-debut_fil
        ligne = {"coupe_fiji": numero, "index_raw": numero-1, "configuration": identifiant,
                 "methode": nom, "entree_commune_sha256": empreinte,
                 "source_reference": "figure_19_numerisee" if profils else None,
                 "temps_lecture_s": temps_lecture, "temps_preparation_s": temps_preparation,
                 "temps_filtre_s": detection["temps_filtre_s"],
                 "temps_segmentation_s": detection["temps_segmentation_s"], "temps_fil_s": temps_fil,
                 "temps_cpu_s": cpu_preparation+process_time()-cpu}
        ligne["temps_calcul_s"] = sum(ligne[f"temps_{nom}_s"] for nom in
                                      ("lecture", "preparation", "filtre", "segmentation", "fil"))
        if fil is None:
            ligne.update(statut="rejete_par_modele", erreur=rejet)
            squelette = np.zeros(entree.shape, dtype=bool)
        else:
            squelette, topologie = _squelette(fil["points_xy"], entree.shape)
            relatif = Path("fils")/f"coupe_{numero:05d}"/identifiant
            enregistrer_fil_unique(fil, entree, sortie/relatif,
                                   {"raw": str(raw), "coupe_fiji": numero,
                                    "entree_commune_sha256": empreinte,
                                    "configuration_filtre": detection["configuration_filtre"]})
            ligne.update(statut="fil_propose", dossier=relatif.as_posix(), **topologie,
                         **fil["geometrie"], **{cle: fil[cle] for cle in (
                             "nombre_traversees", "nombre_demi_tours", "longueur_px",
                             "fraction_longueur_estimee", "score_image", "couverture_cretes_10px",
                         )})
            traces[identifiant] = fil["points_xy"], fil["observes"]
        if profils:
            ligne.update(evaluer_king(squelette, profils))
        lignes.append(ligne)
        print(f"Fiji {numero} | {nom} | {ligne['statut']} | {ligne['temps_calcul_s']:.1f} s",
              flush=True)
    return numero, entree, lignes, traces


def tracer_fil(axes, trace, transposer=False):
    from matplotlib.collections import LineCollection

    points, observes = trace
    if transposer:
        points = points[:, ::-1]
    segments = np.stack((points[:-1], points[1:]), axis=1)
    couleurs = np.where(observes[:-1] & observes[1:], "#ff4e50", "#ffd053")
    axes.add_collection(LineCollection(segments, colors=couleurs, linewidths=1.1, zorder=5))


def figures(sortie, analyses, profils):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    legende = [Line2D([], [], color="#ff4e50", label="Réponse du filtre suffisante"),
               Line2D([], [], color="#ffd053", label="Passage estimé à faible réponse")]
    fig, axes = plt.subplots(len(analyses), len(CONFIGURATIONS), figsize=(9, 2.8*len(analyses)),
                             squeeze=False, layout="constrained")
    for i, (numero, image, lignes, traces) in enumerate(analyses):
        for ax, ligne in zip(axes[i], lignes):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            trace = traces.get(ligne["configuration"])
            if trace:
                tracer_fil(ax, trace)
                decision = (f"{ligne['nombre_traversees']} traversées · "
                            f"{ligne['fraction_longueur_estimee']:.0%} à signal faible")
            else:
                decision = "Rejet du modèle"
            if i == 0:
                ax.set_title(ligne["methode"], fontsize=11)
            ax.text(.03, .04, f"Fiji {numero} · {decision}", transform=ax.transAxes,
                    color="white", fontsize=8, bbox={"facecolor": "#131313", "alpha": .85, "pad": 3})
            ax.set_axis_off()
    fig.suptitle("Fils proposés sur les mêmes coupes RAW", fontsize=15)
    fig.legend(handles=legende, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(sortie/"fils_par_coupe.png", dpi=160)
    plt.close(fig)

    king = next((a for a in analyses if a[0] == INDEX_POSTER+1), None)
    if king is None:
        return
    numero, image, lignes, traces = king
    fig, axes = plt.subplots(1, len(CONFIGURATIONS), figsize=(12, 3.7), layout="constrained")
    for ax, ligne in zip(axes, lignes):
        ax.imshow(image.T, cmap="gray", vmin=0, vmax=1)
        trace = traces.get(ligne["configuration"])
        if trace:
            tracer_fil(ax, trace, transposer=True)
        for serie in profils.values():
            ax.plot(serie[:, 1], serie[:, 0], "--", color="#69e9ff", linewidth=.9, zorder=6)
        ax.set_xlim(-.5, image.shape[0]-.5)
        ax.set_ylim(RECADRAGE[1]-.5, RECADRAGE[0]-.5)
        d = ligne["distance_moyenne_profil_vers_squelette_px"]
        chiffres = (f"{d:.2f} px · {ligne['profil_retrouve_a_12px_pct']:.1f} % à 12 px"
                    if d is not None else "Aucun fil")
        ax.set_title(f"{ligne['methode']}\n{chiffres}", fontsize=11)
        ax.set_axis_off()
    fig.suptitle(f"Fiji {numero} · Fils comparés au profil numérisé du poster King", fontsize=15)
    legende.append(Line2D([], [], color="#00a9c2", linestyle="--", label="King, figure 19 recalée"))
    fig.legend(handles=legende, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(sortie/"comparaison_king_fil.png", dpi=190)
    plt.close(fig)


def synthese(lignes, nombre_total):
    bilan = {}
    for identifiant, nom, _, _ in CONFIGURATIONS:
        serie = [l for l in lignes if l["configuration"] == identifiant]
        proposes = [l for l in serie if l["statut"] == "fil_propose"]
        temps = [l["temps_cpu_s"] for l in serie]
        bilan[identifiant] = {"methode": nom, "fils_proposes": len(proposes), "coupes": len(serie),
                               "coupes_rejetees": [l["coupe_fiji"] for l in serie if l not in proposes],
                               "traversees_par_coupe": {l["coupe_fiji"]: l["nombre_traversees"] for l in proposes},
                               "temps_filtre_moyen_s": mean(l["temps_filtre_s"] for l in serie),
                               "temps_fil_moyen_s": mean(l["temps_fil_s"] for l in serie),
                               "temps_cpu_moyen_s": mean(temps),
                               "temps_cpu_min_s": min(temps), "temps_cpu_max_s": max(temps),
                               "projection_volume_budget_cpu_minutes": mean(temps)*nombre_total/60}
    return bilan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", choices=("little", "big"), required=True)
    parser.add_argument("--sortie", type=Path, required=True)
    parser.add_argument("--coupes", type=int, nargs="+", default=list(COUPES))
    parser.add_argument("--reference-poster-raw", type=Path, default=REFERENCE,
                        help="Export dense du tracé recalé de la figure 19 en coordonnées RAW.")
    parser.add_argument("--travailleurs", type=int, choices=(1, 2, 3), default=1,
                        help="Nombre de coupes calculées en parallèle. Les temps de mur sont plus comparables à 1.")
    args = parser.parse_args()
    numeros = list(dict.fromkeys(args.coupes))
    with VolumeRaw(args.raw, ordre=args.ordre) as volume:
        total = volume.forme[0]
        informations_raw = volume.metadonnees
    if any(n < 1 or n > total for n in numeros):
        parser.error(f"Coupes Fiji attendues entre 1 et {total}.")
    groupes = lire_profils(args.reference_poster_raw, "raw")
    if set(groupes) != {INDEX_POSTER+1}:
        parser.error("La référence de la figure 19 doit porter sur la seule coupe Fiji 1801.")
    racine = Path(__file__).resolve().parent
    provenance = {"raw": informations_raw, "numeros_fiji": numeros,
                  "choix_des_coupes": {n: COUPES.get(n, "Coupe supplémentaire demandée.") for n in numeros},
                  "entree_commune": {"normalisation_percentiles": [1, 99.5], "gauss_sigma_px": SIGMA_COMMUN,
                                     "rayon_moyenne_z": 0, "rayon_moyenne_tangente_px": 0},
                  "configurations": {i: {"methode": f, **o} for i, _, f, o in CONFIGURATIONS},
                  "fil": {"strategie": STRATEGIE, "separation_px": SEPARATION, "morphologie_masque": False},
                  "reference": {"fichier": str(args.reference_poster_raw),
                                "sha256": empreinte_fichier(args.reference_poster_raw),
                                "origine": "Figure 19 du poster numérisée et recalée",
                                "recadrage_x_raw_px": RECADRAGE},
                  "code_sha256": {n: empreinte_fichier(racine/n) for n in MODULES},
                  "versions": {n: version(n) for n in ("numpy", "scipy", "scikit-image", "matplotlib", "Pillow")},
                  "plateforme": platform.platform(), "python": platform.python_version(),
                  "travailleurs": args.travailleurs,
                  "temps": "Sans exports ni mesures contre King. Projection indicative en temps CPU, sans mesure du volume entier.",
                  "limite": "Un profil de poster exploratoire. Fils sans annotation sur les autres coupes."}
    args.sortie.mkdir(parents=True, exist_ok=False)
    enregistrer_json(args.sortie/"configuration.json", provenance)
    travaux = [(args.raw, args.ordre, n, groupes.get(n), args.sortie) for n in numeros]
    if args.travailleurs == 1:
        analyses = list(map(comparer_coupe, travaux))
    else:
        with ProcessPoolExecutor(max_workers=args.travailleurs) as pool:
            analyses = list(pool.map(comparer_coupe, travaux))
    lignes = [l for _, _, serie, _ in analyses for l in serie]
    champs = list(dict.fromkeys(cle for l in lignes for cle in l))
    with ecriture_atomique(args.sortie/"mesures.csv", newline="") as fichier:
        sortie_csv = csv.DictWriter(fichier, fieldnames=champs)
        sortie_csv.writeheader()
        sortie_csv.writerows(lignes)
    enregistrer_json(args.sortie/"bilan.json", {"synthese": synthese(lignes, total), "mesures": lignes})
    figures(args.sortie, analyses, groupes[INDEX_POSTER+1])


if __name__ == "__main__":
    main()
