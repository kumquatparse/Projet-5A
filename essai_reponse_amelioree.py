"""Essais de cartes renforcées sur l’index RAW 1800, pour cinq clics fixes."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk, white_tophat
import tifffile

from comparer_pretraitements import (
    DISTANCE, GERMES, INDEX, PARAMETRES, contraste_local, difference_gaussiennes,
    evaluer, image_grise, normaliser_carte, reference_poster, superposer,
)
from detection_tablette import normaliser
from segmentation_guidee import ChampSegmentation, echantillonner
from suivi_intercoupes import estimer_recalage
from volume_raw import VolumeRaw


BUDGET = 15_000_000
RESERVE = 10 * 1024**3


def tenseur_structure(gris, sigma=5):
    """Axe tangent et cohérence du gradient de l'image à une échelle donnée."""
    dx = ndi.gaussian_filter(gris, 1.5, order=(0, 1))
    dy = ndi.gaussian_filter(gris, 1.5, order=(1, 0))
    jxx = ndi.gaussian_filter(dx*dx, sigma)
    jxy = ndi.gaussian_filter(dx*dy, sigma)
    jyy = ndi.gaussian_filter(dy*dy, sigma)
    angle = .5*np.arctan2(2*jxy, jxx-jyy)+np.pi/2
    coherence = np.hypot(jxx-jyy, 2*jxy)/(jxx+jyy+1e-8)
    return angle, coherence


def moyenne_tangentielle(carte, tenseur, rayon, gain=.85, incurvee=False):
    """Intègre la réponse le long de l'axe des bandes, sur ±rayon pixels."""
    angle, coherence = tenseur
    sy, sx = np.sin(angle), np.cos(angle)
    y, x = np.indices(carte.shape, dtype=np.float32)
    valeurs = np.zeros_like(carte)
    if incurvee:
        c2, s2 = np.cos(2*angle), np.sin(2*angle)
    abscisses = np.linspace(-rayon, rayon, 13)
    poids = np.exp(-.5*(abscisses / (rayon*.55))**2)
    poids /= poids.sum()
    for delta, poids_delta in zip(abscisses, poids):
        dx, dy = sx, sy
        if incurvee and delta != 0:
            milieu = [y+.5*delta*sy, x+.5*delta*sx]
            angle_m = .5*np.arctan2(ndi.map_coordinates(s2, milieu, order=1, mode="nearest"),
                                   ndi.map_coordinates(c2, milieu, order=1, mode="nearest"))
            dx, dy = np.cos(angle_m), np.sin(angle_m)
            sens = np.where(sx*dx+sy*dy >= 0, 1., -1.).astype(np.float32)
            dx, dy = dx*sens, dy*sens
        valeurs += poids_delta*ndi.map_coordinates(carte, [y+delta*dy, x+delta*dx],
                                                   order=1, mode="nearest")
    alpha = gain*coherence
    return carte*(1-alpha)+valeurs*alpha


def bord_souple(gris):
    """Support grossier par intensité, avec décroissance hors de la tablette."""
    masque = ndi.binary_closing(ndi.gaussian_filter(gris, 3)>.44, structure=disk(12))
    labels, n = ndi.label(masque)
    if n == 0:
        return np.ones_like(gris)
    corps = ndi.binary_fill_holes(labels == np.argmax(np.bincount(labels.ravel())[1:])+1)
    distance = ndi.distance_transform_edt(~corps)
    return np.exp(-.5*(distance/16)**2).astype(np.float32)


class ChampDirectionInitiale(ChampSegmentation):
    """L'angle du tenseur sert au démarrage si l'image indique un axe assez net."""

    def __init__(self, reponse, tenseur):
        super().__init__(reponse)
        angle, self.coherence = tenseur
        self.cos_2 = np.cos(2*angle)
        self.sin_2 = np.sin(2*angle)

    def germe(self, point_xy, rayon, obstacles=None, distance_min=4.):
        q, direction = super().germe(point_xy, rayon, obstacles, distance_min)
        if echantillonner(self.coherence, q) >= .32:
            angle = .5*np.arctan2(echantillonner(self.sin_2, q), echantillonner(self.cos_2, q))
            direction = np.array([np.cos(angle), np.sin(angle)])
        return q, direction


def suivre(carte, *, tenseur=None, params=PARAMETRES):
    carte = normaliser_carte(carte)
    champ = ChampSegmentation(carte) if tenseur is None else ChampDirectionInitiale(carte, tenseur)
    traces = []
    total = np.zeros(carte.shape, dtype=np.uint8)
    for identifiant, clic in enumerate(GERMES, 1):
        try:
            ligne = champ.segmenter(clic, params, obstacles=[t["points_xy"] for t in traces],
                                    distance_min=DISTANCE)
        except ValueError:
            continue
        traces.append({"id": identifiant, **ligne})
        total += ligne["masque"]
    return traces, int(np.count_nonzero(total > 1))


def cartes(gris, volume_median, tenseur):
    local = normaliser_carte(contraste_local(gris, 6))
    brode = bord_souple(gris)
    chapeau = normaliser_carte(white_tophat(gris, disk(5)))
    dog = normaliser_carte(difference_gaussiennes(gris, 1, 4))
    yield "temoin_contraste_local", local, None, PARAMETRES
    yield "angle_initial_tenseur", local, tenseur, PARAMETRES
    for longueur in (5, 10, 18):
        rayon = moyenne_tangentielle(local, tenseur, longueur)
        yield f"tangente_{longueur}", rayon, None, PARAMETRES
        if longueur < 18:
            yield f"tangente_{longueur}_angle_tenseur", rayon, tenseur, PARAMETRES
    for nom, secondaire in (("dog", dog), ("chapeau", chapeau)):
        fusion = .6*local+.4*secondaire
        yield f"local_{nom}", fusion, None, PARAMETRES
        yield f"local_{nom}_tangente", moyenne_tangentielle(fusion, tenseur, 10), None, PARAMETRES
    yield "local_support_tablette", local*brode, None, PARAMETRES
    yield "tangente_support_tablette", moyenne_tangentielle(local, tenseur, 10)*brode, None, PARAMETRES
    yield "coherence_structure", local*(.4+.6*tenseur[1]), None, PARAMETRES
    for sigma, ref in volume_median:
        carte = normaliser_carte(contraste_local(ref, 6))
        yield f"mediane_z_{sigma}", carte, None, PARAMETRES
        yield f"mediane_z_{sigma}_tangente", moyenne_tangentielle(carte, tenseur, 8), None, PARAMETRES


def cartes_affinees(gris, tenseur):
    local = normaliser_carte(contraste_local(gris, 6))
    for rayon in (14, 16, 18, 20, 24, 30):
        yield f"tangente_{rayon}", moyenne_tangentielle(local, tenseur, rayon), None, PARAMETRES
    for rayon in (14, 18, 24):
        carte = moyenne_tangentielle(local, tenseur, rayon, incurvee=True)
        yield f"tangente_incurvee_{rayon}", carte, None, PARAMETRES
    for sigma in (8, 12):
        t = tenseur_structure(gris, sigma)
        yield f"tangente_18_tenseur_{sigma}", moyenne_tangentielle(local, t, 18), None, PARAMETRES


def cartes_precedentes(gris, gris_precedent, tenseur):
    """Fusion des cartes tangentielles après recalage, seulement si le flux est cohérent."""
    params = replace(PARAMETRES, seuil_min=.024)
    cible = normaliser_carte(moyenne_tangentielle(
        normaliser_carte(contraste_local(gris, 6)), tenseur, 18))
    source = normaliser_carte(moyenne_tangentielle(
        normaliser_carte(contraste_local(gris_precedent, 6)), tenseur_structure(gris_precedent), 18))
    retour, aller = estimer_recalage(gris, gris_precedent)
    coords = np.indices(gris.shape, dtype=np.float32)+retour
    erreur = np.hypot(*(retour + np.stack([
        ndi.map_coordinates(component, coords, order=1) for component in aller])))
    valide = (erreur <= 1.5) & (np.hypot(*retour) <= 6)
    for axe, taille in enumerate(gris.shape):
        valide &= (coords[axe] >= 0) & (coords[axe] <= taille-1)
    recalee = ndi.map_coordinates(source, coords, order=1)
    confiance = valide*np.exp(-.5*erreur**2)
    faible = (cible >= .005)*np.clip(1-cible/.2, 0, 1)
    yield "isolante_temoin", cible, None, params
    for poids in (.15, .3, .45):
        fusion = cible+poids*confiance*faible*np.maximum(recalee-cible, 0)
        yield f"renfort_{int(100*poids)}", fusion, None, params
    for poids in (.15, .3):
        fusion = cible+poids*confiance*(recalee-cible)
        yield f"moyenne_{int(100*poids)}", fusion, None, params


def verifier_espace(sortie, octets=0, nom=None):
    support = sortie.resolve()
    while not support.exists():
        support = support.parent
    libre = shutil.disk_usage(support).free
    if libre < RESERVE+BUDGET:
        raise OSError("Espace libre insuffisant pour écrire les résultats avec la réserve fixée.")
    existant = sum(p.stat().st_size for p in sortie.glob("*") if p.is_file() and p.name != nom)
    if existant+octets > BUDGET:
        raise OSError("Budget de 15 Mo dépassé.")


def ecrire(sortie, nom, data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    verifier_espace(sortie, len(data), nom)
    (sortie/nom).write_bytes(data)


def png(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def csv_points(traces):
    buf = StringIO()
    table = csv.writer(buf)
    table.writerow(("trace", "ordre", "x_raw", "y_raw", "observe"))
    for tr in traces:
        for ordre, ((x, y), observation) in enumerate(zip(tr["points_xy"], tr["observes"])):
            table.writerow((tr["id"], ordre, f"{x:.3f}", f"{y:.3f}", int(observation)))
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("0030_9-0569/0030_9-0569.raw"))
    parser.add_argument("--poster", type=Path, default=Path("resultats_andrew_1800/reference_andrew_fig19.jpg"))
    parser.add_argument("--sortie", type=Path, default=Path("resultats_andrew_1800/optimisation_reponse"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--approfondir", action="store_true",
                       help="Varie la fenêtre tangentielle et l'échelle du tenseur.")
    modes.add_argument("--avec-precedente", action="store_true",
                       help="Combine les réponses tangentielles sur la coupe cible et la précédente.")
    args = parser.parse_args()
    verifier_espace(args.sortie)
    args.sortie.mkdir(parents=True, exist_ok=True)
    with VolumeRaw(args.raw, ordre="little") as vol:
        gris = normaliser(vol.coupe(INDEX))
        if args.avec_precedente:
            gris_precedent = normaliser(vol.coupe(INDEX-1))
        elif not args.approfondir:
            voisins = np.stack([vol.coupe(i) for i in range(INDEX-3, INDEX+4)])
    tenseur = tenseur_structure(gris)
    if args.approfondir:
        variantes = cartes_affinees(gris, tenseur)
        prefixe = "affine_"
    elif args.avec_precedente:
        variantes = cartes_precedentes(gris, gris_precedent, tenseur)
        prefixe = "precedente_"
    else:
        medianes = [(3, normaliser(np.median(voisins[2:5], axis=0))),
                    (7, normaliser(np.median(voisins, axis=0)))]
        variantes = cartes(gris, medianes, tenseur)
        prefixe = ""
    reference = reference_poster(args.poster, gris.shape[0])
    bilans, meilleurs = [], []

    def mesurer(nom, carte, direction, params):
        debut = perf_counter()
        traces, recouvrement = suivre(carte, tenseur=direction, params=params)
        b = {"variante": nom, **evaluer(traces, reference), "recouvrement_px": recouvrement,
             "duree_suivi_s": perf_counter()-debut, "virage_max_deg": params.virage_max_deg,
             "seuil_min": params.seuil_min, "seuil_relatif": params.seuil_relatif}
        bilans.append(b)
        meilleurs.append((b["f_12px_pct"], nom, carte, direction, traces))
        meilleurs.sort(key=lambda p: p[0], reverse=True)
        del meilleurs[3:]
        print(f"{nom}: F12={b['f_12px_pct']:.2f}%, couverture={b['couverture_12px_pct']:.2f}%", flush=True)

    for nom, carte, direction, params in variantes:
        mesurer(nom, carte, direction, params)
    if not args.avec_precedente:
        meilleur = meilleurs[0]
        for speciale, params in (
            ("seuil_008", replace(PARAMETRES, seuil_min=.008)),
            ("seuil_024", replace(PARAMETRES, seuil_min=.024)),
            ("virage_12", replace(PARAMETRES, virage_max_deg=12)),
            ("virage_24", replace(PARAMETRES, virage_max_deg=24)),
        ):
            mesurer(f"{meilleur[1]}_{speciale}", meilleur[2], meilleur[3], params)

    bilans.sort(key=lambda b: b["f_12px_pct"], reverse=True)
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(bilans[0]), delimiter=";")
    writer.writeheader()
    writer.writerows(bilans)
    ecrire(args.sortie, f"{prefixe}comparaison.csv", buf.getvalue())
    ecrire(args.sortie, f"{prefixe}comparaison.json", json.dumps(bilans, indent=2, ensure_ascii=False))
    for _, nom, carte, _, traces in meilleurs:
        ecrire(args.sortie, f"{prefixe}{nom}_traces.png", png(superposer(gris, traces)))
        ecrire(args.sortie, f"{prefixe}{nom}_carte.png", png(image_grise(normaliser_carte(carte))))
        ecrire(args.sortie, f"{prefixe}{nom}_points.csv", csv_points(traces))
    if not args.avec_precedente:
        buf = BytesIO()
        tifffile.imwrite(buf, normaliser_carte(meilleurs[0][2]), photometric="minisblack")
        ecrire(args.sortie, f"{prefixe}meilleure_carte_raw.tif", buf.getvalue())


if __name__ == "__main__":
    main()
