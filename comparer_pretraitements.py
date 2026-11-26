"""Compare des traitements 2D et leurs tracés sur la coupe du poster d'Andrew.

Depuis la racine du projet : .venv/Scripts/python.exe comparer_pretraitements.py
Les pixels rouges du poster servent uniquement à l'évaluation approximative.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from skimage.exposure import equalize_adapthist
from skimage.filters import scharr, sobel
from skimage.morphology import disk, skeletonize, white_tophat
from skimage.restoration import denoise_bilateral, denoise_nl_means
import tifffile

from detection_tablette import detecter_couches, normaliser
from essai_comparaison_andrew import COULEURS, DEBUT_CROP, GERMES, HAUTEUR_CROP, densifier
from segmentation_guidee import ChampSegmentation, ParametresSegmentation
from suivi_intercoupes import estimer_recalage
from volume_raw import VolumeRaw


INDEX = 1800
DISTANCE = 8.
TOLERANCES = (6, 12, 20)
PARAMETRES = ParametresSegmentation(
    seuil_relatif=.05, seuil_min=.015, rupture_max=24, largeur_max=18,
    rayon_clic=8, pas=1, virage_max_deg=18, longueur_max=1600)


@dataclass(frozen=True)
class Variante:
    nom: str
    titre: str
    calcul: Callable[[np.ndarray, np.ndarray], np.ndarray]


def difference_gaussiennes(gris, fin, large):
    return ndi.gaussian_filter(gris, fin) - ndi.gaussian_filter(gris, large)


def contraste_local(gris, sigma):
    moyenne = ndi.gaussian_filter(gris, sigma)
    variance = ndi.gaussian_filter(gris**2, sigma) - moyenne**2
    return (gris-moyenne) / np.sqrt(np.maximum(variance, 0)+.02**2)


def barres_orientees(gris, largeur, longueur):
    """Maximum de 18 filtres de barre claire de moyenne nulle."""
    rayon = int(np.ceil(3*max(longueur, 1.8*largeur)))
    y, x = np.mgrid[-rayon:rayon+1, -rayon:rayon+1]
    resultat = np.zeros_like(gris)
    marge = np.pad(gris, rayon, mode="reflect")
    for angle in np.linspace(0, np.pi, 18, endpoint=False):
        t = (x*np.cos(angle)+y*np.sin(angle))/longueur
        n = (-x*np.sin(angle)+y*np.cos(angle))/largeur
        centre = np.exp(-.5*(t*t+n*n))
        fond = np.exp(-.5*(t*t+(n/1.8)**2))
        noyau = (centre/centre.sum()-fond/fond.sum()).astype(np.float32)
        resultat = np.maximum(resultat, fftconvolve(marge, noyau, mode="valid"))
    return resultat


def variante(nom, titre, calcul):
    return Variante(nom, titre, lambda raw, gris: calcul(gris))


def clahe(gris, fenetre, limite):
    return equalize_adapthist(gris, kernel_size=fenetre, clip_limit=limite)


def normaliser_carte(carte):
    carte = np.maximum(np.asarray(carte, np.float32), 0)
    return carte / max(float(carte.max()), 1e-8)


def variantes():
    yield variante("gris", "Gris normalisé", lambda g: g)
    yield Variante("sato", "Sato · σ 1, 2, 3, 4, 6", lambda raw, _: detecter_couches(raw)["reponse"])
    yield Variante("frangi", "Frangi ImageJ · 2 et 5, Gauss",
                   lambda raw, _: detecter_couches(raw, filtre="frangi")["reponse"])
    for bas, haut in ((.5, 99), (2, 98), (5, 95)):
        def etirer(raw, gris, bas=bas, haut=haut):
            minimum, maximum = np.percentile(raw, [bas, haut])
            return np.clip((raw.astype(np.float32)-minimum)/max(maximum-minimum, 1), 0, 1)
        yield Variante(f"percentiles_{bas:g}_{haut:g}", f"Contraste · P{bas:g} à P{haut:g}", etirer)
    for gamma in (.65, 1.5):
        yield variante(f"gamma_{gamma:g}", f"Gamma · {gamma:g}", lambda g, gamma=gamma: g**gamma)
    for fenetre in (32, 64, 128):
        for limite in (.01, .03):
            yield variante(f"clahe_{fenetre}_{limite:g}", f"CLAHE · {fenetre} px, {limite:g}",
                           lambda g, f=fenetre, c=limite: clahe(g, f, c))
    for sigma, gain in ((1, .8), (2, 1.5), (4, 2)):
        yield variante(f"netteté_{sigma}_{gain:g}", f"Netteté · σ {sigma}, gain {gain:g}",
                       lambda g, s=sigma, a=gain: np.clip(g+a*(g-ndi.gaussian_filter(g, s)), 0, 1))
    yield variante("gauss_2", "Gauss · σ 2", lambda g: ndi.gaussian_filter(g, 2))
    for taille in (3, 7):
        yield variante(f"median_{taille}", f"Médian · {taille} × {taille}",
                       lambda g, taille=taille: ndi.median_filter(g, size=taille))
    yield variante("bilateral", "Bilatéral · espace 3, intensité 0,06",
                   lambda g: denoise_bilateral(g, sigma_color=.06, sigma_spatial=3))
    yield variante("nlmeans", "Moyennes non locales · h 0,04",
                   lambda g: denoise_nl_means(g, h=.04, patch_size=5, patch_distance=6))
    for rayon in (5, 14, 26):
        yield variante(f"chapeau_{rayon}", f"Chapeau haut de forme · rayon {rayon}",
                       lambda g, rayon=rayon: white_tophat(g, disk(rayon)))
    for fin, large in ((1, 4), (2, 8), (3, 12), (5, 18)):
        yield variante(f"dog_{fin}_{large}", f"Différence de Gaussiennes · {fin} / {large}",
                       lambda g, f=fin, l=large: difference_gaussiennes(g, f, l))
    for sigma in (6, 16):
        yield variante(f"contraste_local_{sigma}", f"Contraste local normalisé · σ {sigma}",
                       lambda g, s=sigma: contraste_local(g, s))
    yield variante("sobel", "Sobel · après Gauss σ 1", lambda g: sobel(ndi.gaussian_filter(g, 1)))
    yield variante("scharr", "Scharr · après Gauss σ 2", lambda g: scharr(ndi.gaussian_filter(g, 2)))
    yield variante("clahe_sobel", "CLAHE 64 + Sobel · mélange 80 / 20",
                   lambda g: .8*clahe(g, 64, .01)+.2*normaliser_carte(sobel(g)))
    yield variante("clahe_dog", "CLAHE 64 + différence de Gaussiennes 2 / 8",
                   lambda g: difference_gaussiennes(clahe(g, 64, .01), 2, 8))
    yield variante("nlmeans_dog", "Moyennes non locales + différence de Gaussiennes 2 / 8",
                   lambda g: difference_gaussiennes(denoise_nl_means(
                       g, h=.04, patch_size=5, patch_distance=6), 2, 8))
    for fin, long in ((2, 8), (3, 12), (4, 18)):
        yield variante(f"barres_{fin}_{long}", f"Barres orientées · σ normal {fin}, tangent {long}",
                       lambda g, f=fin, l=long: barres_orientees(g, f, l))


def suivre(carte):
    champ = ChampSegmentation(normaliser_carte(carte))
    traces, erreurs = [], {}
    bandes = np.zeros(carte.shape, bool)
    recouvrement = np.zeros(carte.shape, bool)
    for identifiant, clic in enumerate(GERMES, 1):
        try:
            trace = champ.segmenter(clic, PARAMETRES,
                                    obstacles=[t["points_xy"] for t in traces], distance_min=DISTANCE)
        except ValueError as erreur:
            erreurs[identifiant] = str(erreur)
            continue
        traces.append({"id": identifiant, **trace})
        recouvrement |= bandes & trace["masque"]
        bandes |= trace["masque"]
    return traces, erreurs, int(recouvrement.sum())


def reference_poster(chemin, largeur):
    """Numérise le tracé rouge, puis inverse le cadrage du poster."""
    with Image.open(chemin) as poster:
        r, v, b = np.asarray(poster.convert("RGB").crop((81, 4, 576, 334))).transpose(2, 0, 1)
    rouge = (r > 115) & (r > 1.45*v) & (r > 1.35*b) & (v < 130) & (b < 130)
    if rouge.sum() < 500:
        raise ValueError("Tracé rouge introuvable dans le panneau du poster attendu.")
    masque = skeletonize(ndi.binary_closing(rouge))
    y, x = np.nonzero(masque)
    coord_x = DEBUT_CROP+(y+.5)*HAUTEUR_CROP/masque.shape[0]-.5
    coord_y = (x+.5)*largeur/masque.shape[1]-.5
    return np.column_stack([coord_x, coord_y])


def evaluer(traces, reference):
    """Compare les centres à la référence, avec échantillonnage régulier en arc."""
    chemins = [densifier(t["points_xy"], .5) for t in traces]
    jonctions = sum(t["jonctions_squelette"] for t in traces)
    bilan = {"traces": len(traces), "jonctions": jonctions,
             "longueur_px": sum(t["longueur_px"] for t in traces),
             "longueur_max_px": max((t["longueur_px"] for t in traces), default=0),
             "distance_min_traces_px": min((float(cKDTree(b).query(a)[0].min())
                                            for i, a in enumerate(chemins)
                                            for b in chemins[i+1:]), default=None)}
    d_trace = d_ref = np.array([np.inf])
    if chemins:
        points = np.vstack(chemins)
        d_trace = cKDTree(reference).query(points)[0]
        d_ref = cKDTree(points).query(reference)[0]
    for seuil in TOLERANCES:
        accord = float(np.mean(d_trace <= seuil))
        couverture = float(np.mean(d_ref <= seuil))
        bilan.update({f"accord_{seuil}px_pct": 100*accord,
                      f"couverture_{seuil}px_pct": 100*couverture,
                      f"f_{seuil}px_pct": 200*accord*couverture/max(accord+couverture, 1e-8)})
    return bilan


def vue(tableau):
    return tableau.T[DEBUT_CROP:DEBUT_CROP+HAUTEUR_CROP]


def image_grise(tableau):
    return Image.fromarray(np.rint(np.clip(vue(tableau), 0, 1)*255).astype(np.uint8))


def superposer(gris, traces, reference=None):
    image = image_grise(gris).convert("RGB")
    dessin = ImageDraw.Draw(image)
    if reference is not None:
        for x, y in np.rint(reference).astype(int):
            dessin.ellipse((y-1, x-DEBUT_CROP-1, y+1, x-DEBUT_CROP+1), fill=(255, 65, 65))
    for trace in traces:
        points = [(float(y), float(x-DEBUT_CROP)) for x, y in trace["points_xy"]]
        couleur = COULEURS[trace["id"]-1]
        dessin.line(points, fill=couleur, width=3)
        x, y = trace["germe_xy"]
        dessin.ellipse((y-4, x-DEBUT_CROP-4, y+4, x-DEBUT_CROP+4), outline="white", width=2)
    return image


def planche(destination, titre, panneaux, colonnes=3):
    largeur, hauteur, marge = 450, 300, 16
    lignes = (len(panneaux)+colonnes-1)//colonnes
    plan = Image.new("RGB", (colonnes*(largeur+marge)+marge, lignes*(hauteur+65)+65), "white")
    dessin = ImageDraw.Draw(plan)
    try:
        grand = ImageFont.truetype("arial.ttf", 26)
        petit = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        grand = petit = ImageFont.load_default()
    dessin.text((marge, 15), titre, font=grand, fill="#1a3447")
    for i, (image, legende, sous_titre) in enumerate(panneaux):
        x, y = marge+i%colonnes*(largeur+marge), 62+i//colonnes*(hauteur+65)
        plan.paste(image.resize((largeur, hauteur), Image.Resampling.LANCZOS), (x, y))
        dessin.text((x, y+hauteur+5), legende, font=petit, fill="#172f3d")
        dessin.text((x, y+hauteur+23), sous_titre, font=petit, fill="#415a68")
    if destination is not None:
        plan.save(destination)
    return plan


def enregistrer_points(fichier, traces):
    with fichier.open("w", encoding="utf-8", newline="") as flux:
        writer = csv.writer(flux)
        writer.writerow(["trace", "ordre", "x_raw", "y_raw", "observe", "reponse", "largeur_px"])
        for trace in traces:
            for i, ((x, y), obs, signal, largeur) in enumerate(zip(
                    trace["points_xy"], trace["observes"], trace["signaux"], trace["largeurs_px"])):
                writer.writerow([trace["id"], i, f"{x:.3f}", f"{y:.3f}", int(obs), f"{signal:.5f}",
                                 f"{largeur:.2f}" if np.isfinite(largeur) else ""])


def comparer_coupe_precedente(raw, precedent, gris, reference, sortie):
    """Vérifie si la réponse filtrée de n−1 complète le meilleur prétraitement."""
    with (sortie/"comparaison.csv").open(encoding="utf-8-sig", newline="") as flux:
        classement = csv.DictReader(flux, delimiter=";")
        meilleur = next(l for l in classement if l["variante"] not in {"gris", "sato", "frangi"})
    traitement = next(v for v in variantes() if v.nom == meilleur["variante"])
    gris_prec = normaliser(precedent)
    carte = normaliser_carte(traitement.calcul(raw, gris))
    carte_prec = normaliser_carte(traitement.calcul(precedent, gris_prec))
    retour, aller = estimer_recalage(gris, gris_prec)
    coord = np.indices(gris.shape, dtype=np.float32)+retour
    erreur = np.hypot(*(retour + np.stack([ndi.map_coordinates(f, coord, order=1) for f in aller])))
    valide = (erreur <= 1.5) & (np.hypot(*retour) <= 6)
    for axe, taille in enumerate(gris.shape):
        valide &= (coord[axe] >= 0) & (coord[axe] <= taille-1)
    recalee = ndi.map_coordinates(carte_prec, coord, order=1)
    confiance = valide*np.exp(-.5*erreur**2)
    dossier = sortie/"coupe_precedente"
    dossier.mkdir(exist_ok=True)
    panneaux, lignes = [], []
    for poids in (0, .2, .4):
        # Donner plus de poids à n−1 là où n a une réponse faible mais présente.
        soutien = confiance*(carte >= .005)*np.clip(1-carte/.12, 0, 1)
        fusion = carte+poids*soutien*np.maximum(recalee-carte, 0)
        traces, erreurs, chevauchement = suivre(fusion)
        b = {"poids_max_n_moins_1": poids, **evaluer(traces, reference),
             "pixels_chevauchement_rubans": chevauchement, "erreurs_clic": erreurs}
        lignes.append(b)
        overlay = superposer(gris, traces)
        id_variante = round(100*poids)
        overlay.save(dossier/f"traces_poids_{id_variante}.png")
        image_grise(normaliser_carte(fusion)).save(dossier/f"carte_poids_{id_variante}.png")
        enregistrer_points(dossier/f"points_poids_{id_variante}.csv", traces)
        panneaux.append((overlay, f"Poids maximal de n−1 · {id_variante} %",
                         f"Accord à 12 px {b['accord_12px_pct']:.0f} % · couverture {b['couverture_12px_pct']:.0f} %"))
    (dossier/"bilan.json").write_text(json.dumps({"traitement": traitement.titre,
        "index_raw_precedent": INDEX-1, "index_raw_cible": INDEX,
        "variantes": lignes}, indent=2, ensure_ascii=False), encoding="utf-8")
    planche(dossier/"comparaison.png", f"Apport de Fiji 1800 sur Fiji 1801 · {traitement.titre}", panneaux)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("0030_9-0569/0030_9-0569.raw"))
    parser.add_argument("--poster", type=Path, default=Path("resultats_andrew_1800/reference_andrew_fig19.jpg"))
    parser.add_argument("--sortie", type=Path, default=Path("resultats_andrew_1800/comparaison_pretraitements"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--coupe-precedente", action="store_true",
                       help="À partir du classement exporté, mesure l'apport de la coupe précédente.")
    modes.add_argument("--exporter-carte", nargs="+", choices=[v.nom for v in variantes()],
                       help="Exporte les cartes demandées en TIFF, dans l'orientation RAW.")
    args = parser.parse_args()
    sortie = args.sortie
    sortie.mkdir(parents=True, exist_ok=True)
    with VolumeRaw(args.raw, ordre="little") as volume:
        raw = volume.coupe(INDEX)
        precedent = volume.coupe(INDEX-1) if args.coupe_precedente else None
    gris = normaliser(raw)
    if args.exporter_carte:
        tifffile.imwrite(sortie/"fond_raw.tif", raw, photometric="minisblack")
        for v in variantes():
            if v.nom in args.exporter_carte:
                dossier = sortie/v.nom
                dossier.mkdir(exist_ok=True)
                tifffile.imwrite(dossier/"carte_raw.tif", normaliser_carte(v.calcul(raw, gris)),
                                 photometric="minisblack")
        return
    ref = reference_poster(args.poster, raw.shape[0])
    if precedent is not None:
        comparer_coupe_precedente(raw, precedent, gris, ref, sortie)
        return
    poster = superposer(gris, [], ref)
    poster.save(sortie/"reference_poster_approximative.png")
    lignes, rendus = [], {}
    for v in variantes():
        dossier = sortie/v.nom
        dossier.mkdir(exist_ok=True)
        debut = perf_counter()
        carte = normaliser_carte(v.calcul(raw, gris))
        temps_carte = perf_counter()-debut
        debut = perf_counter()
        traces, erreurs, chevauchement = suivre(carte)
        temps_traces = perf_counter()-debut
        bilan = {"variante": v.nom, "traitement": v.titre, **evaluer(traces, ref),
                 "pixels_chevauchement_rubans": chevauchement, "temps_carte_s": temps_carte,
                 "temps_suivi_s": temps_traces}
        lignes.append(bilan)
        rendu = superposer(gris, traces)
        rendu.save(dossier/"traces_sur_RAW.png")
        carte_vue = image_grise(carte)
        carte_vue.save(dossier/"carte.png")
        enregistrer_points(dossier/"points.csv", traces)
        (dossier/"bilan.json").write_text(json.dumps({**bilan, "erreurs_clic": erreurs, "arrets": {
            t["id"]: t["arrets"] for t in traces}}, ensure_ascii=False, indent=2), encoding="utf-8")
        rendus[v.nom] = (carte_vue, rendu)
        print(f"{v.nom}: F12={bilan['f_12px_pct']:.1f}%", flush=True)
    rang = sorted(lignes, key=lambda l: l["f_12px_pct"], reverse=True)
    with (sortie/"comparaison.csv").open("w", encoding="utf-8-sig", newline="") as flux:
        writer = csv.DictWriter(flux, fieldnames=list(rang[0]), delimiter=";")
        writer.writeheader()
        for ligne in rang:
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in ligne.items()})
    for debut in range(0, len(lignes), 12):
        panneaux = [(rendus[l["variante"]][0], l["traitement"], l["variante"])
                    for l in lignes[debut:debut+12]]
        planche(sortie/f"cartes_{1+debut//12}.png", "Cartes de réponse · coupe Fiji 1801", panneaux)
    panneaux = [(poster, "Tracé d’Andrew numérisé depuis le poster", "Référence visuelle approximative")]
    selection = [*lignes[:3], *[l for l in rang if l["variante"] not in ("gris", "sato", "frangi")][:2]]
    for l in selection:
        panneaux.append((rendus[l["variante"]][1], l["traitement"],
                         f"Accord à 12 px {l['accord_12px_pct']:.0f} % · couverture {l['couverture_12px_pct']:.0f} %"))
    planche(sortie/"meilleurs_traces.png", "Suivi à partir des mêmes clics · coupe Fiji 1801", panneaux)
    print(f"{len(lignes)} variantes exportées dans {sortie}")


if __name__ == "__main__":
    main()
