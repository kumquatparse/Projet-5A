"""Compare la segmentation guidée au tracé du poster sur la coupe d'Andrew.

Exemple :
    .venv/Scripts/python.exe essai_comparaison_andrew.py --index-raw 1800

Le RAW est lu selon les dimensions documentées (Z,Y,X). La vue du poster est
reproduite par transposition puis recadrage des lignes 120:720, comme dans le
script fourni dans Données/make_images.py (volume[120:720, :, :]).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from skimage.draw import line as draw_line

from detection_tablette import detecter_couches
from segmentation_guidee import ChampSegmentation, ParametresSegmentation
from volume_raw import VolumeRaw


COULEURS = [(255, 60, 60), (50, 255, 110), (40, 170, 255),
            (255, 180, 20), (255, 60, 220)]
GERMES = [(333, 500), (435, 500), (487, 500), (525, 500), (289, 500)]
DEBUT_CROP = 120
HAUTEUR_CROP = 600


def densifier(points: np.ndarray, pas: float = .25) -> np.ndarray:
    morceaux = []
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b-a)/pas)))
        morceaux.append(a+(b-a)*np.linspace(0, 1, n+1)[:, None])
    return np.vstack(morceaux) if morceaux else np.asarray(points, float)


def rendre_coupe(gris: np.ndarray, tracks: list[dict], coupe: Path) -> np.ndarray:
    fond = np.rint(np.clip(gris, 0, 1)*255).astype(np.uint8)
    rgb = np.repeat(fond[..., None], 3, axis=2)
    for track, couleur in zip(tracks, COULEURS):
        pts = track["points_xy"]
        for a, b in zip(pts[:-1], pts[1:]):
            rr, cc = draw_line(round(a[1]), round(a[0]), round(b[1]), round(b[0]))
            rgb[rr, cc] = couleur
        x, y = np.rint(track["germe_xy"]).astype(int)
        rr, cc = draw_line(y-4, x, y+4, x)
        rgb[rr, cc] = (0, 0, 0)
        rr, cc = draw_line(y, x-4, y, x+4)
        rgb[rr, cc] = (0, 0, 0)
    vue = rgb.transpose(1, 0, 2)[DEBUT_CROP:DEBUT_CROP+HAUTEUR_CROP, :]
    Image.fromarray(vue).save(coupe)
    return vue


def suivre(image: np.ndarray, sigmas: tuple[float, ...], seuil: float,
           seuil_min: float, virage: float,
           distance: float) -> tuple[dict, list[dict], list[dict]]:
    detection = detecter_couches(image, sigmas=sigmas, taille_min=1, ratio_bas=.4)
    champ = ChampSegmentation(detection["reponse"])
    params = ParametresSegmentation(
        seuil_relatif=seuil, seuil_min=seuil_min, rupture_max=24,
        largeur_max=18, rayon_clic=8,
        pas=1, virage_max_deg=virage, longueur_max=1600)
    tracks, bilan = [], []
    for identifiant, germe in enumerate(GERMES, 1):
        try:
            trace = champ.segmenter(germe, params, obstacles=[t["points_xy"] for t in tracks],
                                    distance_min=distance)
            tracks.append({"id": identifiant, **trace})
            bilan.append({
                "id": identifiant, "germe_xy_raw": list(germe),
                "longueur_px": round(trace["longueur_px"], 2),
                "nombre_points": len(trace["points_xy"]),
                "extremites_xy_raw": np.round(
                    [trace["points_xy"][0], trace["points_xy"][-1]], 2).tolist(),
                "arrets": trace["arrets"], "jonctions": trace["jonctions_squelette"],
            })
        except ValueError as erreur:
            bilan.append({"id": identifiant, "germe_xy_raw": list(germe),
                          "erreur": str(erreur)})
    return detection, tracks, bilan


def separations_minimales(tracks: list[dict]) -> list[dict]:
    infos = []
    for i in range(len(tracks)):
        for j in range(i+1, len(tracks)):
            a, b = densifier(tracks[i]["points_xy"]), densifier(tracks[j]["points_xy"])
            distance = float(cKDTree(b).query(a, k=1)[0].min())
            infos.append({"couche_a": tracks[i]["id"], "couche_b": tracks[j]["id"],
                          "distance_minimale_px_approx": round(distance, 2)})
    return infos


def composer_comparaison(reference: Path, fond_vue: Path, notre_vue: Path,
                         destination: Path, coupe_fiji: int) -> None:
    andrew = Image.open(reference).convert("RGB")
    # Zone image du panneau du poster : les axes extérieurs ne sont pas nécessaires.
    panneau = andrew.crop((80, 2, 579, 337))
    pixels = np.asarray(panneau)
    masque = ((pixels[..., 0] > 115) &
              (pixels[..., 0] > 1.45*pixels[..., 1]) &
              (pixels[..., 0] > 1.35*pixels[..., 2]) &
              (pixels[..., 1] < 130) & (pixels[..., 2] < 130))
    fond = Image.open(fond_vue).convert("RGB")
    masque_vue = np.asarray(Image.fromarray(np.uint8(masque)*255).resize(
        fond.size, Image.Resampling.NEAREST)) > 0
    panneau = np.asarray(fond).copy()
    panneau[masque_vue] = (255, 48, 48)
    panneau = Image.fromarray(panneau)
    notre = Image.open(notre_vue).convert("RGB")
    taille = (720, 480)
    panneau = panneau.resize(taille, Image.Resampling.LANCZOS)
    notre = notre.resize(taille, Image.Resampling.LANCZOS)
    marge, haut, espace = 32, 78, 40
    largeur = marge*2+taille[0]*2+espace
    hauteur = haut+taille[1]+80
    canvas = Image.new("RGB", (largeur, hauteur), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        titre = ImageFont.truetype("arial.ttf", 24)
        sous = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        titre, sous = ImageFont.load_default(), ImageFont.load_default()
    draw.text((marge, 18), f"Même coupe : RAW index 1800 / Fiji {coupe_fiji}",
              fill="#13324b", font=titre)
    x1, x2 = marge, marge+taille[0]+espace
    draw.text((x1, 52), "Andrew — tracé du poster", fill="#263c50", font=sous)
    draw.text((x2, 52), "Sato — suivi guidé par clic", fill="#263c50", font=sous)
    canvas.paste(panneau, (x1, haut))
    canvas.paste(notre, (x2, haut))
    draw.text((marge, haut+taille[1]+16),
              "Le tracé Sato conserve des lignes séparées; plusieurs parcours s'arrêtent avant de fermer le pli.",
              fill="#333333", font=sous)
    canvas.save(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("0030_9-0569/0030_9-0569.raw"))
    parser.add_argument("--index-raw", type=int, default=1800,
                        help="Index RAW commençant à 0; l'index 1800 est la coupe Fiji 1801.")
    parser.add_argument("--sortie", type=Path,
                        default=Path("resultats_andrew_1800/comparaison_same_cut"))
    parser.add_argument("--reference", type=Path,
                        default=Path("resultats_andrew_1800/reference_andrew_fig19.jpg"))
    parser.add_argument("--sigmas", type=float, nargs="+", default=[1, 2, 3, 4, 6])
    parser.add_argument("--seuil", type=float, default=.05)
    parser.add_argument("--seuil-min", type=float, default=.015,
                        help="Seuil absolu minimal de réponse Sato (normalisée).")
    parser.add_argument("--virage", type=float, default=18)
    parser.add_argument("--distance", type=float, default=8)
    args = parser.parse_args()

    args.sortie.mkdir(parents=True, exist_ok=True)
    if not args.reference.is_file():
        raise FileNotFoundError(f"Référence Andrew absente : {args.reference}")
    reference_export = args.sortie/"reference_andrew_fig19.jpg"
    if args.reference.resolve() != reference_export.resolve():
        Image.open(args.reference).convert("RGB").save(reference_export, quality=95)
    with VolumeRaw(args.raw, ordre="little") as volume:
        if not 1 <= args.index_raw < volume.forme[0]:
            raise ValueError("Il faut une coupe précédente et un index RAW valide.")
        raw_prec = volume.coupe(args.index_raw-1)
        raw = volume.coupe(args.index_raw)

    bilans, vues = {}, {}
    for nom, index, image in (("n_moins_1", args.index_raw-1, raw_prec),
                              ("n", args.index_raw, raw)):
        detection, tracks, bilan = suivre(image, tuple(args.sigmas), args.seuil,
                                          args.seuil_min, args.virage, args.distance)
        dossier = args.sortie/nom
        dossier.mkdir(parents=True, exist_ok=True)
        fond_vue = dossier/"fond_raw_transpose.png"
        image_vue = dossier/"superposition_sato.png"
        rendre_coupe(detection["gris"], [], fond_vue)
        vue = rendre_coupe(detection["gris"], tracks, image_vue)
        vues[nom] = image_vue
        bilans[nom] = {
            "index_raw_zero_base": index, "coupe_fiji": index+1,
            "filtre": "Sato", "sigmas_px": list(args.sigmas),
            "parametres": {"seuil_relatif": args.seuil, "seuil_min": args.seuil_min,
                           "virage_max_deg": args.virage,
                           "distance_min_intercouches_px": args.distance,
                           "pas_px": 1, "rupture_max_px": 24},
            "couches": bilan,
            "separations_intercouches": separations_minimales(tracks),
            "pixels_vue": list(vue.shape[:2]),
        }
        (dossier/"bilan.json").write_text(
            json.dumps(bilans[nom], ensure_ascii=False, indent=2), encoding="utf-8")
        with (dossier/"points_couches.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["couche", "ordre", "x_raw", "y_raw", "x_vue_andrew", "y_vue_andrew"])
            for track in tracks:
                for ordre, (x, y) in enumerate(track["points_xy"]):
                    writer.writerow([track["id"], ordre, f"{x:.3f}", f"{y:.3f}",
                                     f"{y:.3f}", f"{x-DEBUT_CROP:.3f}"])

    comparaison = args.sortie/"comparaison_andrew_sato.png"
    composer_comparaison(args.reference, args.sortie/"n"/"fond_raw_transpose.png",
                         vues["n"], comparaison, args.index_raw+1)
    (args.sortie/"README.txt").write_text(
        "Comparaison locale sur le plan de coupe du poster d'Andrew.\n"
        f"RAW index {args.index_raw} (base 0) = Fiji {args.index_raw+1} (base 1).\n"
        "Le script de préparation du poster recadre la première coordonnée à 120:720; "
        "les vues exportées transposent la coupe RAW puis appliquent ce recadrage.\n"
        "Les clics servent d'amorces; les trajectoires utilisent la réponse Sato. "
        "Les traits colorés ne sont pas une annotation de vérité terrain.\n"
        "Les distances et longueurs sont en pixels. Andrew n'a pas fourni ici de masque "
        "numérique permettant un score de précision/rappel.\n",
        encoding="utf-8")
    print(f"Comparaison : {comparaison}")
    for nom, bilan in bilans.items():
        longueurs = [round(c.get("longueur_px", 0), 1) for c in bilan["couches"]]
        print(f"{nom}: longueurs suivies (px) = {longueurs}; "
              f"séparations minimales = {bilan['separations_intercouches']}")


if __name__ == "__main__":
    main()
