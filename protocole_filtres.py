"""Comparer Sato et Frangi sur une entrée commune et étudier Frangi sur Fiji 1324."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sato, threshold_otsu
from skimage.morphology import skeletonize

from detection_tablette import normaliser
from filtrage_courbes import decrire_squelette
from frangi_imagej import frangi_imagej_2d
from volume_raw import VolumeRaw


SIGMA_COMMUN = .7
BETA_FRANGI = .5
C_FRANGI = .01
ECHELLES_FRANGI = (2, 5)
ECHELLES_SATO = (1, 2, 3, 4, 6)
SEUIL_BAS_RELATIF = .4
SURFACE_MIN = 80


def preparer_entree_commune(image, sigma=SIGMA_COMMUN):
    """Normalisation P1/P99,5 puis un filtre gaussien 2D, pour les deux méthodes."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Le sigma de prétraitement doit être fini, positif ou nul.")
    gris = normaliser(image)
    return ndi.gaussian_filter(gris, sigma, mode="reflect") if sigma else gris


def segmenter_reponse(carte, *, ratio_bas=SEUIL_BAS_RELATIF, taille_min=SURFACE_MIN):
    """Normalise, seuille et squelettise une carte de réponse comme le détecteur historique."""
    if not 0 < ratio_bas <= 1 or taille_min < 1:
        raise ValueError("Ratio bas dans ]0,1] et taille minimale >= 1 attendus.")
    reponse = np.array(carte, dtype=np.float32, copy=True)
    maximum = float(reponse.max())
    seuil_haut, seuil_bas = 0., 0.
    masque = np.zeros(reponse.shape, bool)
    if maximum > 0:
        reponse /= maximum
        if np.ptp(reponse) > 0:
            seuil_haut = float(threshold_otsu(reponse))
            seuil_bas = ratio_bas*seuil_haut
            structure = np.ones((3, 3), bool)
            etiquettes, nombre = ndi.label(reponse > seuil_bas, structure)
            contient_fort = np.bincount(etiquettes[reponse > seuil_haut], minlength=nombre+1) > 0
            contient_fort[0] = False
            etiquettes, _ = ndi.label(contient_fort[etiquettes], structure)
            assez_grand = np.bincount(etiquettes.ravel()) >= taille_min
            assez_grand[0] = False
            masque = assez_grand[etiquettes]
    return {"reponse": reponse, "masque": masque, "squelette": skeletonize(masque),
            "seuil_haut": seuil_haut, "seuil_bas": seuil_bas}


def detecter_entree_commune(entree, filtre="sato", *, sigmas=ECHELLES_SATO,
                            frangi_echelles=ECHELLES_FRANGI, beta=BETA_FRANGI, c=C_FRANGI,
                            ratio_bas=SEUIL_BAS_RELATIF, taille_min=SURFACE_MIN):
    """Applique les filtres à la même image 2D déjà préparée, puis le même traitement aval.

    Les opérations propres aux filtres restent actives à chaque échelle. Dans
    Frangi ImageJ, c est exprimé dans l'unité du Hessien de l'entrée normalisée.
    """
    entree = np.asarray(entree, dtype=np.float32)
    if entree.ndim != 2 or min(entree.shape) < 3 or not np.isfinite(entree).all():
        raise ValueError("Une entrée commune 2D, finie et de taille au moins 3 x 3 est nécessaire.")
    if filtre not in ("sato", "frangi"):
        raise ValueError("Filtre attendu : sato ou frangi.")
    if filtre == "sato" and (not sigmas or any(not np.isfinite(s) or s <= 0 for s in sigmas)):
        raise ValueError("Les sigmas Sato doivent être finis et strictement positifs.")
    debut = perf_counter()
    if filtre == "sato":
        brute = sato(entree, sigmas=sigmas, black_ridges=False)
        configuration = {"sigmas_px": list(sigmas), "crêtes": "claires"}
    else:
        brute, _ = frangi_imagej_2d(entree, frangi_echelles, beta=beta, c=c)
        configuration = {"echelles_px": list(frangi_echelles), "beta": beta, "c": c,
                         "gauss_par_echelle": True, "spacing_xy_px": [1, 1], "crêtes": "claires"}
    temps_filtre = perf_counter()-debut
    debut = perf_counter()
    resultat = segmenter_reponse(brute, ratio_bas=ratio_bas, taille_min=taille_min)
    return {**resultat, "reponse_filtre_brute": brute, "filtre": filtre,
            "configuration_filtre": configuration, "temps_filtre_s": temps_filtre,
            "temps_segmentation_s": perf_counter()-debut}


def _vue_image(image):
    """Affichage horizontal du volume 900 × 900, avec recadrage d'affichage seul."""
    vue = image.swapaxes(0, 1)
    return vue[120:720] if image.shape[:2] == (900, 900) else vue


def _afficher(ax, fond, resultat, titre):
    rgb = np.repeat(fond[..., None], 3, axis=-1)
    rgb[ndi.binary_dilation(resultat["squelette"], iterations=1)] = (1., .25, .18)
    ax.imshow(_vue_image(rgb), interpolation="nearest")
    donnees = resultat["mesures"]
    pixels = f"{donnees['pixels_squelette']:,}".replace(",", "\u202f")
    ax.set_title(f"{titre}\n{pixels} px · {donnees['composantes']} comp. · "
                 f"{donnees['jonctions']} jonct.", fontsize=11)
    ax.set_axis_off()


def _decrire(resultat):
    structure = decrire_squelette(resultat["squelette"])
    brute = resultat["reponse_filtre_brute"]
    return {"max_reponse_brute": float(brute.max()), "p95_reponse_brute": float(np.percentile(brute, 95)),
            "pixels_masque": int(resultat["masque"].sum()), "pixels_squelette": structure["pixels"],
            "composantes": structure["fragments"], "extremites": structure["extremites"],
            "jonctions": structure["jonctions"]}


def _nom_echelles(valeurs):
    return "[" + ", ".join(f"{x:g}" for x in valeurs) + "]"


def etudier_parametres(raw, ordre, coupe, sortie):
    """Balayage Frangi β × c × ensembles d'échelles et figures à un facteur variable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=False)
    with VolumeRaw(raw, ordre=ordre) as volume:
        image = volume.coupe(coupe-1)
        origine = dict(volume.metadonnees)
    fond = normaliser(image)
    entree = preparer_entree_commune(image)
    betas = (.25, .5, .75, 1.)
    c_valeurs = (.0025, .005, .01, .04)
    groupes = ((1, 2), ECHELLES_FRANGI, (3, 6), (1, 2, 3, 4, 6))
    sorties, lignes = {}, []
    for echelles in groupes:
        for beta in betas:
            for c in c_valeurs:
                resultat = detecter_entree_commune(entree, "frangi", frangi_echelles=echelles, beta=beta, c=c)
                resultat["mesures"] = _decrire(resultat)
                sorties[beta, c, echelles] = resultat["squelette"], resultat["mesures"]
                lignes.append({"coupe_fiji": coupe, "index_python": coupe-1, "filtre": "Frangi ImageJ 2D",
                               "beta": beta, "c_normalise": c, "echelles_px": ",".join(str(s) for s in echelles),
                               **resultat["mesures"], "otsu": resultat["seuil_haut"],
                               "seuil_bas": resultat["seuil_bas"], "temps_filtre_s": resultat["temps_filtre_s"],
                               "temps_segmentation_s": resultat["temps_segmentation_s"]})

    chemin_csv = sortie/"mesures_frangi.csv"
    with chemin_csv.open("w", encoding="utf-8-sig", newline="") as flux:
        table = csv.DictWriter(flux, fieldnames=list(lignes[0]), delimiter=";")
        table.writeheader()
        table.writerows(lignes)

    fig, axes = plt.subplots(3, 4, figsize=(16, 9), layout="constrained")
    fig.suptitle(f"Frangi ImageJ 2D · sensibilité des paramètres sur la coupe RAW Fiji {coupe}\n"
                 "Le trait rouge montre le squelette avant les opérations morphologiques.", fontsize=17)
    panneaux = [((b, C_FRANGI, ECHELLES_FRANGI), f"β = {b:g}".replace(".", ",")) for b in betas]
    panneaux += [((BETA_FRANGI, c, ECHELLES_FRANGI), f"c = {c:g}".replace(".", ",")) for c in c_valeurs]
    panneaux += [((BETA_FRANGI, C_FRANGI, e), f"Échelles {_nom_echelles(e)} px") for e in groupes]
    for ax, (cle, titre) in zip(axes.flat, panneaux):
        squelette, mesures = sorties[cle]
        if cle == (BETA_FRANGI, C_FRANGI, ECHELLES_FRANGI):
            titre += " · réglage initial"
        _afficher(ax, fond, {"squelette": squelette, "mesures": mesures}, titre)
    fig.savefig(sortie/f"sensibilite_frangi_{coupe}.png", dpi=185)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.1), layout="constrained")
    fig.suptitle(f"Comparaison à entrée commune · coupe RAW Fiji {coupe}", fontsize=17)
    axes[0].imshow(_vue_image(entree), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Même image envoyée aux deux filtres\nP1/P99,5 puis Gauss σ 0,7 px", fontsize=11)
    axes[0].set_axis_off()
    sato_reference = detecter_entree_commune(entree, "sato")
    sato_echelles_appariees = detecter_entree_commune(entree, "sato", sigmas=ECHELLES_FRANGI)
    for ax, sortie_sato, echelles in zip(axes[1:3], (sato_reference, sato_echelles_appariees),
                                         (ECHELLES_SATO, ECHELLES_FRANGI)):
        sortie_sato["mesures"] = _decrire(sortie_sato)
        _afficher(ax, fond, sortie_sato, f"Sato · {_nom_echelles(echelles)} px")
    squelette, mesures = sorties[BETA_FRANGI, C_FRANGI, ECHELLES_FRANGI]
    _afficher(axes[3], fond, {"squelette": squelette, "mesures": mesures}, "Frangi · [2, 5] px · β 0,5 · c 0,01")
    fig.savefig(sortie/f"comparaison_entree_commune_{coupe}.png", dpi=185)
    plt.close(fig)
    bas, haut = np.percentile(image, (1, 99.5))
    configuration = {"source": origine, "coupe_fiji": coupe, "index_python": coupe-1,
                     "entree": {"type": str(entree.dtype), "dimensions": list(entree.shape),
                                "sha256_octets_C": sha256(entree.tobytes(order="C")).hexdigest(),
                                "percentiles": [1, 99.5], "valeurs_percentiles_raw": [float(bas), float(haut)],
                                "ecretage": [0, 1], "gauss_sigma_px": SIGMA_COMMUN, "mode_bord": "reflect"},
                     "frangi": {"betas": list(betas), "c_normalises": list(c_valeurs),
                                "ensembles_echelles_px": groupes, "reglage_initial": {"beta": BETA_FRANGI,
                                "c": C_FRANGI, "echelles_px": ECHELLES_FRANGI},
                                "gauss_interne": True, "spacing_xy_px": [1, 1]},
                     "sato": {"reglage_reference": ECHELLES_SATO, "controle_echelles_appariees": ECHELLES_FRANGI},
                     "morphologie_avant_comparaison": False,
                     "aval_commun": {"normalisation_par_maximum": True, "seuil_haut": "Otsu",
                                     "ratio_bas": SEUIL_BAS_RELATIF, "connexite": 8,
                                     "aire_min_pixels": SURFACE_MIN, "squelettisation": "Zhang (2D)"},
                     "limite": "Descripteurs du résultat sans profil de référence local. Le balayage ne valide aucun réglage.",
                     "dependances": {nom: version(nom) for nom in ("numpy", "scipy", "scikit-image", "matplotlib")},
                     "code_sha256": {nom: sha256(Path(__file__).with_name(nom).read_bytes()).hexdigest()
                                     for nom in ("protocole_filtres.py", "frangi_imagej.py", "detection_tablette.py")},
                     "mesures_comparaison": {"sato_reference": sato_reference["mesures"],
                                             "sato_echelles_appariees": sato_echelles_appariees["mesures"],
                                             "frangi_initial": mesures}}
    (sortie/"configuration.json").write_text(json.dumps(configuration, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Fiji {coupe} (index {coupe-1}) | {len(lignes)} réglages Frangi | {sortie}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--ordre", choices=("little", "big"), default="little")
    parser.add_argument("--coupe", type=int, default=1324, help="Numéro Fiji à partir de 1")
    parser.add_argument("--sortie", type=Path, default=Path("resultats_protocole/parametres"))
    args = parser.parse_args()
    if args.coupe < 1:
        parser.error("Le numéro de coupe Fiji est positif.")
    etudier_parametres(args.raw, args.ordre, args.coupe, args.sortie)


if __name__ == "__main__":
    main()
