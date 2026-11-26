"""Compare deux estimations de traversées sur les mêmes réponses Sato."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from skimage.filters import sato

from auditer_temoins_plis import couverture_temoins, detecter_temoins
from continuite_contours import moyenne_directionnelle
from detection_tablette import normaliser
from evaluer_profils_king import lire_profils, mesurer
from fil_unique import construire_fil_unique, enregistrer_fil_unique
from protocole_filtres import ECHELLES_SATO, SIGMA_COMMUN, preparer_entree_commune
from volume_raw import VolumeRaw


STRATEGIES = ("robuste", "multifenetre")
ECHELLES = {"sato5": ECHELLES_SATO, "sato2": (2, 5)}
KING = Path("resultats_protocole/king/coordonnees_reference_xy_raw.csv")


def comparer(numero, configuration, sortie):
    with VolumeRaw(configuration["raw"], ordre=configuration["ordre"]) as volume:
        original = volume.coupe(numero-1)
        rayon_z = configuration["rayon_z"]
        image, voisines = (volume.moyenne_coupes(numero-1, rayon_z) if rayon_z
                           else (original, [numero]))
    gris = preparer_entree_commune(image)
    fond = normaliser(original)
    reponses = {}
    for filtre, echelles in ECHELLES.items():
        debut = perf_counter()
        reponse = sato(gris, sigmas=echelles, black_ridges=False)
        filtre_s = perf_counter()-debut
        reponse /= max(float(reponse.max()), 1e-12)
        rayon_tangente = configuration["rayon_tangente"]
        if rayon_tangente:
            reponse = moyenne_directionnelle(reponse, gris, rayon_tangente)
        reponses[filtre] = reponse, filtre_s
    temoins = None
    erreur_temoins = None
    try:
        temoins = detecter_temoins(reponses["sato5"][0], gris)
    except ValueError as erreur:
        erreur_temoins = str(erreur)

    reference = Path(configuration["reference_king"])
    profils = lire_profils(reference, repere="raw").get(numero)
    variantes = []
    for filtre, (reponse, duree_filtre) in reponses.items():
        for strategie in STRATEGIES:
            debut = perf_counter()
            mesures = {"filtre": filtre, "strategie": strategie, "filtre_s": duree_filtre}
            try:
                fil = construire_fil_unique(reponse, gris, strategie=strategie)
            except ValueError as erreur:
                mesures.update(statut="rejet", raison=str(erreur), calcul_fil_s=perf_counter()-debut)
                variantes.append(mesures)
                continue
            calcul_fil_s = perf_counter()-debut
            dossier = sortie/f"coupe_{numero:05d}"/f"{filtre}_{strategie}"
            source = {"coupe_fiji": numero, "coupes_moyenne_fiji": voisines,
                      "sigma_gaussien_xy": SIGMA_COMMUN, "rayon_tangente": rayon_tangente,
                      "echelles_px": list(ECHELLES[filtre])}
            enregistrer_fil_unique(fil, fond, dossier, source)
            bilan = json.loads((dossier/"bilan_fil_unique.json").read_text(encoding="utf-8"))
            mesures.update(statut="proposition", calcul_fil_s=calcul_fil_s,
                           traversees=fil["nombre_traversees"], longueur_px=fil["longueur_px"],
                           estimee=fil["fraction_longueur_estimee"], cretes=fil["couverture_cretes_10px"],
                           entre_bras_px=fil["geometrie"]["distance_bras_eloignes_px"],
                           intersections=fil["geometrie"]["intersections"],
                           composantes_squelette=bilan["composantes_squelette"],
                           extremites_squelette=bilan["extremites_squelette"],
                           jonctions_squelette=bilan["jonctions_squelette"])
            if temoins is not None:
                audit = couverture_temoins(temoins, fil["points_xy"])
                mesures.update(temoins=audit["nombre_temoins"], temoins_absents=audit["nombre_absents"])
            else:
                mesures["erreur_temoins"] = erreur_temoins
            if profils:
                squelette = _lire_squelette(dossier)
                mesures["king"], _, _ = mesurer(squelette, profils, recadrer=True)
            variantes.append(mesures)
    return {"coupe_fiji": numero, "variantes": variantes}


def _lire_squelette(dossier):
    with Image.open(dossier/"squelette_fil_unique.png") as fichier:
        return np.asarray(fichier) > 0


def comparer_voisines(resultats, sortie):
    """Compare les squelettes natifs sans compenser le déplacement entre coupes."""
    proches = []
    for a, b in zip(resultats, resultats[1:]):
        debut, fin = a["coupe_fiji"], b["coupe_fiji"]
        if fin-debut != 1:
            continue
        for ma, mb in zip(a["variantes"], b["variantes"], strict=True):
            mesure = {"coupes_fiji": [debut, fin], "strategie": ma["strategie"], "filtre": ma["filtre"]}
            if ma["statut"] == mb["statut"] == "proposition":
                variante = f"{ma['filtre']}_{ma['strategie']}"
                pixels_a = np.argwhere(_lire_squelette(sortie/f"coupe_{debut:05d}"/variante))
                pixels_b = np.argwhere(_lire_squelette(sortie/f"coupe_{fin:05d}"/variante))
                distances = [cKDTree(pixels_b).query(pixels_a)[0],
                             cKDTree(pixels_a).query(pixels_b)[0]]
                mesure.update(traversees=[ma["traversees"], mb["traversees"]],
                              p95_directionnel_max_px=float(max(np.percentile(d, 95) for d in distances)))
            else:
                mesure.update(statut=[ma["statut"], mb["statut"]])
            proches.append(mesure)
    return proches


def figure(sortie, resultats, numeros, filtre="sato2"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lignes = [ligne for ligne in resultats if ligne["coupe_fiji"] in numeros]
    if not lignes:
        return
    fig, axes = plt.subplots(len(lignes), 2, figsize=(10, 3.55*len(lignes)), squeeze=False,
                             layout="constrained")
    for ligne, paire in zip(lignes, axes, strict=True):
        numero = ligne["coupe_fiji"]
        mesures = [m for m in ligne["variantes"] if m["filtre"] == filtre]
        for ax, m in zip(paire, mesures, strict=True):
            ax.set_axis_off()
            nom = {"robuste": "Géométrie robuste", "multifenetre": "Géométrie multifenêtre"}[m["strategie"]]
            dossier = sortie/f"coupe_{numero:05d}"/f"{filtre}_{m['strategie']}"
            if m["statut"] == "rejet":
                ax.set_title(f"Fiji {numero} · {nom}\nRejet du modèle", fontsize=10)
                continue
            with Image.open(dossier/"fiabilite_fil_unique.png") as fichier:
                vue = np.asarray(fichier).transpose(1, 0, 2)
                if vue.shape[:2] == (900, 900):
                    vue = vue[120:720]
                ax.imshow(vue)
            temoins = m.get("temoins", 0)
            couverture = f" · {temoins-m['temoins_absents']}/{temoins} témoins" if temoins else ""
            ax.set_title(f"Fiji {numero} · {nom}\n{m['traversees']} traversées{couverture}", fontsize=10)
    echelles = " et ".join(map(str, ECHELLES[filtre]))
    fig.suptitle(f"Un seul fil sur la coupe · Sato, échelles {echelles}\n"
                 "Rouge · signal suffisant     Orange · signal faible",
                 fontsize=13, color="#253d4e")
    fig.savefig(sortie/"comparaison_fil_unique.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", choices=("little", "big"), required=True)
    parser.add_argument("--coupes", nargs="+", type=int, required=True)
    parser.add_argument("--sortie", type=Path, required=True)
    parser.add_argument("--figures", nargs="+", type=int, default=[1578, 1600, 1801])
    parser.add_argument("--rayon-z", type=int, default=0)
    parser.add_argument("--rayon-tangente", type=float, default=0)
    parser.add_argument("--processus", type=int, default=2)
    parser.add_argument("--reference-king", type=Path, default=KING,
                        help="Coordonnées de la figure 19 recalées dans le repère RAW.")
    args = parser.parse_args()
    if (min(args.rayon_z, args.rayon_tangente) < 0 or not np.isfinite(args.rayon_tangente)
            or args.processus < 1):
        parser.error("Les rayons sont positifs ou nuls et il faut au moins un processus.")
    if not args.reference_king.is_file():
        parser.error("Les coordonnées recalées du profil de King sont introuvables.")
    coupes = sorted(set(args.coupes))
    with VolumeRaw(args.raw, ordre=args.ordre) as volume:
        if min(coupes) < 1 or max(coupes) > volume.forme[0]:
            parser.error(f"Numéros Fiji attendus entre 1 et {volume.forme[0]}.")
    args.sortie.mkdir(parents=True, exist_ok=False)
    configuration = {"raw": str(args.raw), "ordre": args.ordre,
                     "rayon_z": args.rayon_z, "rayon_tangente": args.rayon_tangente,
                     "reference_king": str(args.reference_king), "coupes_fiji": coupes,
                     "sigma_gaussien_xy": SIGMA_COMMUN, "echelles_px": ECHELLES,
                     "separation_px": 10., "processus": args.processus}
    resultats = []
    with ProcessPoolExecutor(max_workers=args.processus) as processus:
        travaux = [processus.submit(comparer, n, configuration, args.sortie) for n in coupes]
        for tache in as_completed(travaux):
            coupe = tache.result()
            resultats.append(coupe)
            print(f"Fiji {coupe['coupe_fiji']} évaluée.", flush=True)
    resultats.sort(key=lambda coupe: coupe["coupe_fiji"])
    bilan = {"configuration": configuration, "coupes": resultats,
             "coherence_voisines": comparer_voisines(resultats, args.sortie),
             "limites": {
                 "temoins": "Indices locaux issus de Sato cinq échelles et du contraste, sans annotation humaine.",
                 "partie_estimee": "Longueur faiblement soutenue selon la propre réponse du filtre.",
                 "king": "Tracé numérisé sur le poster, métriques limitées au champ de la figure 19.",
                 "temps": "Temps mur par phase avec les processus indiqués dans la configuration.",
                 "coherence_voisines": "P95 le plus élevé des deux distances dirigées, sans recalage des coupes."}}
    (args.sortie/"bilan.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
    figure(args.sortie, resultats, args.figures)


if __name__ == "__main__":
    main()
