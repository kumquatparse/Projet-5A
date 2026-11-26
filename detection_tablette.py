"""Détection des lignes des couches repliées dans des coupes tomographiques.

Exemple : python detection_tablette.py exemples/coupe_1324.png --sortie resultats
Le traitement conserve tous les fragments assez longs, sans remplir les plis.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.exposure import equalize_adapthist
from skimage.filters import sato, threshold_otsu
from skimage.morphology import skeletonize


def normaliser(image: np.ndarray) -> np.ndarray:
    """Passe en niveaux de gris puis normalise, y compris les données 16 bits."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 3 and image.shape[-1] in (3, 4):
        image = image[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    if image.ndim != 2 or min(image.shape) < 3:
        raise ValueError("Une coupe 2D en niveaux de gris ou RGB est nécessaire.")
    if not np.isfinite(image).all():
        raise ValueError("L'image contient des valeurs NaN ou infinies.")
    bas, haut = np.percentile(image, (1, 99.5))
    if haut <= bas:
        # Cas d'une image très clairsemée : ne pas effacer ses rares lignes.
        bas, haut = float(image.min()), float(image.max())
    if haut <= bas:
        return np.zeros_like(image)
    return np.clip((image - bas) / (haut - bas), 0, 1).astype(np.float32)


def detecter_couches(
    image: np.ndarray,
    sigmas: tuple[float, ...] = (1, 2, 3, 4, 6),
    taille_min: int = 80,
    ratio_bas: float = 0.4,
    facteur_seuil: float = 1.0,
    bord: int = 0,
    lignes_sombres: bool = False,
    contraste_local: bool = False,
    filtre: str = "sato",
    frangi_echelles: tuple[int, ...] = (2, 5),
    frangi_spacing: tuple[float, float] = (1., 1.),
    frangi_gauss: bool = True,
) -> dict:
    """Renvoie réponse du filtre choisi, masque, squelette et seuils.

    Les sigmas sont en pixels. Le squelette suit le milieu des bandes
    détectées ; il ne donne ni une surface 3D ni une identité de couche.
    """
    if not sigmas or any(not np.isfinite(s) or s <= 0 for s in sigmas):
        raise ValueError("Les sigmas doivent être strictement positifs et finis.")
    if not 0 < ratio_bas <= 1:
        raise ValueError("ratio_bas doit appartenir à ]0, 1].")
    if not np.isfinite(facteur_seuil) or facteur_seuil <= 0:
        raise ValueError("facteur_seuil doit être strictement positif et fini.")
    if taille_min < 1 or bord < 0:
        raise ValueError("taille_min >= 1 et bord >= 0 sont nécessaires.")

    if filtre not in ("sato", "frangi"):
        raise ValueError("Filtre attendu : sato ou frangi.")
    if filtre == "frangi" and contraste_local:
        raise ValueError("CLAHE n'est pas appliqué à Frangi : conserver les intensités originales pour c=15.")
    gris = normaliser(image)
    if 2 * bord >= min(gris.shape):
        raise ValueError("La largeur du bord exclut toute l'image.")
    details_filtre = {"filtre": filtre}
    if filtre == "sato":
        travail = equalize_adapthist(gris, clip_limit=0.01) if contraste_local else gris
        travail = ndi.gaussian_filter(travail, sigma=0.7)
        reponse = sato(travail, sigmas=sigmas, black_ridges=lignes_sombres)
    else:
        from frangi_imagej import frangi_imagej_2d
        reponse, par_echelle = frangi_imagej_2d(
            image, frangi_echelles, frangi_spacing, frangi_gauss, lignes_sombres)
        details_filtre.update({
            "reponse_filtre_brute": reponse.copy(),
            "reponses_frangi_echelles": par_echelle,
            "configuration_filtre": {
                "implementation": "portage 2D ImageJ Ops 2.2.0 ; Gauss SciPy flottant",
                "echelles": list(frangi_echelles), "spacing_xy": list(frangi_spacing),
                "gauss_par_echelle": frangi_gauss, "beta": .5, "c": 15,
                "agregation": "maximum des cartes par échelle (choix du projet)",
                "intensites": "valeurs originales ; aucune normalisation avant Frangi",
                "reference_document": "Travaux en cours, pages 7-9 et 12",
                "egalite_bit_a_bit_FIJI_validee": False,
            },
        })
    domaine = np.ones(gris.shape, dtype=bool)
    if bord:
        domaine[:bord, :] = domaine[-bord:, :] = False
        domaine[:, :bord] = domaine[:, -bord:] = False
    reponse[~domaine] = 0
    maximum = float(reponse.max())
    if maximum > 0:
        reponse /= maximum

    masque = np.zeros(gris.shape, dtype=bool)
    seuil_haut = seuil_bas = 0.0
    valeurs = reponse[domaine]
    if maximum > 0 and np.ptp(valeurs) > 0:
        seuil_haut = float(threshold_otsu(valeurs)) * facteur_seuil
        seuil_bas = ratio_bas * seuil_haut

        # Hystérésis à 8 voisins : garder une zone faible seulement si elle
        # contient au moins un pixel fort. L'étiquetage évite une propagation
        # itérative coûteuse sur les longs plis.
        etiquettes, nombre = ndi.label(reponse > seuil_bas, np.ones((3, 3)))
        forts = np.bincount(etiquettes[reponse > seuil_haut], minlength=nombre + 1) > 0
        forts[0] = False
        masque = forts[etiquettes]

        # Conserver TOUS les fragments assez grands, pas seulement le plus gros.
        etiquettes, _ = ndi.label(masque, np.ones((3, 3)))
        garder = np.bincount(etiquettes.ravel()) >= taille_min
        garder[0] = False
        masque = garder[etiquettes]

    return {
        **details_filtre,
        "gris": gris,
        "reponse": reponse,
        "masque": masque,
        "squelette": skeletonize(masque),
        "seuil_bas": seuil_bas,
        "seuil_haut": seuil_haut,
    }


def enregistrer(resultat: dict, dossier: Path, parametres: dict) -> None:
    """Enregistre les étapes et les points (x, y) des fragments du squelette."""
    dossier.mkdir(parents=True, exist_ok=True)
    for nom in ("reponse", "masque", "squelette"):
        pixels = np.rint(np.clip(resultat[nom], 0, 1) * 255).astype(np.uint8)
        Image.fromarray(pixels).save(dossier / f"{nom}.png")

    if resultat.get("filtre") == "frangi":
        import tifffile
        tifffile.imwrite(dossier/"reponse_filtre_brute.tif", resultat["reponse_filtre_brute"])
        tifffile.imwrite(dossier/"reponse_filtre_normalisee.tif", resultat["reponse"])
        for echelle, carte in resultat["reponses_frangi_echelles"].items():
            tifffile.imwrite(dossier/f"frangi_echelle_{echelle}.tif", carte)

    fond = np.rint(resultat["gris"] * 255).astype(np.uint8)
    superposition = np.repeat(fond[..., None], 3, axis=-1)
    # Le trait est épaissi pour l'affichage uniquement ; le PNG squelette
    # et le CSV conservent la finesse d'un pixel.
    superposition[ndi.binary_dilation(resultat["squelette"])] = (255, 50, 50)
    Image.fromarray(superposition).save(dossier / "superposition.png")

    fragments, nombre = ndi.label(resultat["squelette"], np.ones((3, 3)))
    yy, xx = np.nonzero(resultat["squelette"])
    with (dossier / "points.csv").open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.writer(fichier)
        writer.writerow(["fragment", "x", "y"])
        writer.writerows(zip(fragments[yy, xx].tolist(), xx.tolist(), yy.tolist()))

    bilan = {
        **parametres,
        "filtre": resultat.get("filtre", "sato"),
        "configuration_filtre": resultat.get("configuration_filtre"),
        "forme_y_x": list(resultat["gris"].shape),
        "seuil_bas": resultat["seuil_bas"],
        "seuil_haut": resultat["seuil_haut"],
        "nombre_fragments": nombre,
        "pixels_masque": int(resultat["masque"].sum()),
        "pixels_squelette": int(resultat["squelette"].sum()),
        "avertissement": "Un fragment connexe n'est pas une couche identifiée. "
        "Les points CSV sont en ordre de lecture, pas ordonnés le long des courbes.",
    }
    (dossier / "parametres.json").write_text(
        json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def lire_coupes(chemin, args):
    """Numéros demandés en convention FIJI (1..N), indices rendus en Python."""
    def selection(nombre, raw=False):
        numeros = args.coupes
        if numeros is None:
            numeros = range(1, nombre+1) if (args.toutes_coupes or not raw) else [nombre//2+1]
        if any(numero < 1 or numero > nombre for numero in numeros):
            raise ValueError(f"Numéros de coupe attendus entre 1 et {nombre}.")
        return [numero-1 for numero in numeros]

    if chemin.suffix.lower() == ".raw":
        from volume_raw import VolumeRaw
        with VolumeRaw(chemin, forme=args.raw_shape, type_pixels=args.raw_dtype,
                       ordre=args.raw_order, decalage=args.raw_offset) as volume:
            print(f"RAW : {volume.forme[0]} coupes de {volume.forme[2]} x {volume.forme[1]}, "
                  f"{volume.metadonnees['type_pixels']}, ordre {volume.metadonnees['ordre_octets']}")
            for index in selection(volume.forme[0], raw=True):
                coupe = volume.coupe(index, voisinage=args.voisinage_z)
                infos = {"raw": volume.metadonnees, "voisinage_z": args.voisinage_z,
                         "nombre_coupes_fichier": volume.forme[0]}
                if args.suivi_z and index > 0:
                    infos["_image_precedente"] = volume.coupe(index-1)
                yield index, coupe, infos
    else:
        if args.voisinage_z:
            raise ValueError("--voisinage-z est disponible pour un volume RAW.")
        with Image.open(chemin) as image:
            nombre = getattr(image, "n_frames", 1)
            for index in selection(nombre):
                infos = {"nombre_coupes_fichier": nombre}
                if args.suivi_z and index > 0:
                    image.seek(index-1)
                    avant = image.convert("RGB") if image.mode == "P" else image
                    infos["_image_precedente"] = np.array(avant, copy=True)
                image.seek(index)
                coupe = image.convert("RGB") if image.mode == "P" else image
                yield index, np.array(coupe, copy=True), infos


def fichiers_consecutifs(avant, apres):
    """Évite de traiter coupe_10 comme n-1 de coupe_2 si des fichiers manquent."""
    a = re.match(r"^(.*?)(\d+)(\D*)$", avant.stem)
    b = re.match(r"^(.*?)(\d+)(\D*)$", apres.stem)
    if a is None and b is None:
        return True  # Sans numéros, l'ordre naturel du dossier définit la séquence.
    return bool(a and b and a[1] == b[1] and a[3] == b[3]
                and avant.suffix.lower() == apres.suffix.lower()
                and int(b[2]) == int(a[2])+1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entree", type=Path, help="Image, TIFF, RAW avec .info ou dossier d'images")
    parser.add_argument("--sortie", type=Path, default=Path("resultats"))
    parser.add_argument("--sigmas", type=float, nargs="+", default=[1, 2, 3, 4, 6])
    parser.add_argument("--filtre", choices=["sato", "frangi"], default="sato")
    parser.add_argument("--frangi-echelles", type=int, nargs="+", default=[2, 5])
    parser.add_argument("--frangi-spacing", type=float, nargs=2, metavar=("X", "Y"), default=[1., 1.])
    parser.add_argument("--frangi-gauss", action=argparse.BooleanOptionalAction, default=True,
                        help="Gauss à chaque échelle Frangi ; --no-frangi-gauss pour le désactiver")
    parser.add_argument("--taille-min", type=int, default=80, help="Surface minimale en pixels")
    parser.add_argument("--ratio-bas", type=float, default=0.4)
    parser.add_argument("--facteur-seuil", type=float, default=1.0)
    parser.add_argument("--bord", type=int, default=0, help="Marge à ignorer en pixels")
    parser.add_argument("--lignes-sombres", action="store_true")
    parser.add_argument("--contraste-local", action="store_true")
    parser.add_argument("--continuite", action="store_true", help="Estimer largeur, directions et raccords")
    parser.add_argument("--mode-suivi", choices=["local", "global"], default="local",
                        help="Sélection locale ou conjointe des raccords sans croisement")
    parser.add_argument("--distance-max", type=float, default=250, help="Longueur de trou admissible en pixels")
    parser.add_argument("--largeur-max", type=float, default=50, help="Étendue maximale du profil d'épaisseur en pixels")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--coupes", nargs="+", type=int, help="Numéros FIJI à partir de 1")
    selection.add_argument("--toutes-coupes", action="store_true", help="Traiter tout le RAW (défaut RAW : coupe centrale)")
    parser.add_argument("--raw-shape", nargs=3, type=int, metavar=("Z", "Y", "X"))
    parser.add_argument("--raw-dtype", help="Type NumPy des pixels si absent du .info, par exemple uint16")
    parser.add_argument("--raw-order", choices=["little", "big"], help="Ordre des octets, obligatoire si absent du .info")
    parser.add_argument("--raw-offset", type=int, default=0, help="En-tête RAW en octets")
    parser.add_argument("--voisinage-z", type=int, default=0, help="Rayon du lissage entre coupes RAW voisines")
    parser.add_argument("--suivi-z", action="store_true", help="Guider n avec les lignes recalées de n-1")
    parser.add_argument("--couloir-z", type=float, default=3, help="Rayon du couloir autour du tracé précédent en pixels")
    parser.add_argument("--memoire-z", type=int, default=5, help="Nombre maximal de coupes sans observation indépendante")
    parser.add_argument("--deplacement-z-max", type=float, default=6, help="Déplacement maximal admissible entre n-1 et n en pixels")
    parser.add_argument("--filtrage-branches", choices=["fort", "aucun"], default="fort",
                        help="Conserver des courbes sans bifurcations (défaut : fort)")
    parser.add_argument("--longueur-min-courbe", type=float, default=80,
                        help="Longueur minimale des courbes conservées en pixels")
    args = parser.parse_args()
    if args.suivi_z and args.voisinage_z:
        parser.error("--suivi-z utilise seulement le passé ; conserver --voisinage-z 0 pour ne pas lire les coupes futures.")

    extensions = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".raw"}
    if args.entree.is_dir():
        def tri_naturel(p):
            return [int(v) if v.isdigit() else v.lower() for v in re.split(r"(\d+)", p.name)]
        fichiers = sorted((p for p in args.entree.iterdir() if p.suffix.lower() in extensions),
                          key=tri_naturel)
    else:
        fichiers = [args.entree]
    if not fichiers:
        parser.error("Aucune image trouvée dans ce dossier.")
    parametres = {
        "sigmas": tuple(args.sigmas),
        "taille_min": args.taille_min,
        "ratio_bas": args.ratio_bas,
        "facteur_seuil": args.facteur_seuil,
        "bord": args.bord,
        "lignes_sombres": args.lignes_sombres,
        "contraste_local": args.contraste_local,
        "filtre": args.filtre,
        "frangi_echelles": tuple(args.frangi_echelles),
        "frangi_spacing": tuple(args.frangi_spacing),
        "frangi_gauss": args.frangi_gauss,
    }
    etat_z = None
    reference_z = None
    derniere_image_unique = False
    for chemin in fichiers:
        if chemin.suffix.lower() not in extensions:
            parser.error("Format attendu : PNG, TIFF, JPEG, BMP ou RAW décrit par un .info.")
        try:
            for index, coupe, infos in lire_coupes(chemin, args):
                debut = perf_counter()
                resultat = detecter_couches(coupe, **parametres)
                filtrages = {}
                if args.filtrage_branches == "fort":
                    from filtrage_courbes import filtrer_resultat
                    resultat["squelette_detection_brute"] = resultat["squelette"].copy()
                    filtrages["detection"] = filtrer_resultat(resultat, args.longueur_min_courbe)
                image_precedente = infos.pop("_image_precedente", None)
                image_unique = infos["nombre_coupes_fichier"] == 1
                if args.suivi_z:
                    from suivi_intercoupes import initialiser_etat, suivre_coupe
                    consecutif = reference_z is not None and (
                        (reference_z[0] == chemin and reference_z[1]+1 == index)
                        or (args.entree.is_dir() and image_unique and derniere_image_unique
                            and reference_z[0] != chemin
                            and fichiers_consecutifs(reference_z[0], chemin))
                    )
                    amorcage = False
                    if not consecutif:
                        etat_z = None
                        reference_z = None
                        if image_precedente is not None:
                            detection_precedente = detecter_couches(image_precedente, **parametres)
                            if args.filtrage_branches == "fort":
                                filtrages["reference_n_moins_1"] = filtrer_resultat(
                                    detection_precedente, args.longueur_min_courbe)
                            etat_z = initialiser_etat(detection_precedente)
                            reference_z = (chemin, index-1)
                            amorcage = True
                    reference_utilisee = reference_z
                    etat_z = suivre_coupe(resultat, etat_z, couloir=args.couloir_z,
                                         memoire=args.memoire_z, deplacement_max=args.deplacement_z_max)
                    if args.filtrage_branches == "fort":
                        from filtrage_courbes import filtrer_etat_suivi
                        filtrages["apres_suivi"] = filtrer_etat_suivi(
                            resultat, etat_z, args.longueur_min_courbe)
                    resultat["bilan_suivi_z"].update({
                        "source_precedente": str(reference_utilisee[0].resolve()) if reference_utilisee else None,
                        "numero_FIJI_precedent": reference_utilisee[1]+1 if reference_utilisee else None,
                        "amorcage_independant_n_moins_1": amorcage,
                    })
                    reference_z = (chemin, index)
                    derniere_image_unique = image_unique
                if args.continuite:
                    from suivi_couches import completer_couches
                    completer_couches(
                        resultat, sigmas=tuple(args.sigmas), distance_max=args.distance_max,
                        largeur_max=args.largeur_max, lignes_sombres=args.lignes_sombres,
                        bord=args.bord, mode=args.mode_suivi,
                    )
                    if args.filtrage_branches == "fort":
                        from filtrage_courbes import filtrer_continuite
                        filtrages["raccords_spatiaux"] = filtrer_continuite(
                            resultat, args.longueur_min_courbe)
                secondes = perf_counter() - debut
                nom = f"{chemin.name}_coupe_{index:04d}"
                dossier = args.sortie / nom
                enregistrer(resultat, dossier, {
                    **parametres, **infos,
                    "source": str(chemin.resolve()),
                    "index_coupe": index, "numero_coupe_FIJI": index+1,
                    "duree_detection_secondes": round(secondes, 3),
                    "continuite": args.continuite,
                    "mode_suivi": args.mode_suivi if args.continuite else None,
                    "distance_max": args.distance_max if args.continuite else None,
                    "largeur_max": args.largeur_max if args.continuite else None,
                    "suivi_z": resultat.get("bilan_suivi_z"),
                    "filtrage_branches": {"mode": args.filtrage_branches,
                                          "longueur_min_courbe_px": args.longueur_min_courbe,
                                          "etapes": filtrages},
                })
                if args.continuite:
                    from suivi_couches import enregistrer_suivi
                    enregistrer_suivi(resultat, dossier)
                if args.suivi_z:
                    from suivi_intercoupes import enregistrer_suivi_z
                    enregistrer_suivi_z(resultat, dossier)
                if filtrages:
                    Image.fromarray(np.uint8(resultat["squelette_detection_brute"])*255).save(
                        dossier/"squelette_detection_brute.png")
                    (dossier/"bilan_filtrage_branches.json").write_text(
                        json.dumps(filtrages, ensure_ascii=False, indent=2), encoding="utf-8")
                suffixe = " - aucun tracé retenu" if not resultat["squelette"].any() else ""
                print(f"{nom} (FIJI {index+1}) : {secondes:.2f} s -> {dossier}{suffixe}")
        except (OSError, ValueError) as erreur:
            parser.error(f"{chemin} : {erreur}")


if __name__ == "__main__":
    main()
