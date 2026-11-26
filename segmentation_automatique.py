"""Suit les bandes d'une coupe sans clic ni coordonnées prédéfinies.

Exemple : python segmentation_automatique.py volume.raw --raw-order little --coupes 1801
Le calcul reçoit seulement la coupe ou sa réponse filtrée. Il ne charge aucun
poster, guide géométrique, contour de référence ou résultat d'une autre coupe.
Les identifiants exportés désignent des fragments, pas des couches physiques.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.draw import line

from detection_tablette import detecter_couches, lire_coupes, normaliser
from segmentation_guidee import ChampSegmentation, ParametresSegmentation, echantillonner


@dataclass(frozen=True)
class ParametresAutomatiques:
    essais_max: int = 45
    longueur_min: float = 100.
    distance_min: float = 8.
    rayon_suppression: float = 12.
    rayon_essai: float = 15.
    signal_germe_min: float = .04
    fiabilite_min: float = .3
    fraction_observee_min: float = .8

    def valider(self):
        if (isinstance(self.essais_max, bool) or not isinstance(self.essais_max, int)
                or not 1 <= self.essais_max <= 1000):
            raise ValueError("Le nombre d'essais doit être un entier entre 1 et 1000.")
        valeurs = asdict(self)
        if not all(np.isfinite(v) for v in valeurs.values()):
            raise ValueError("Les paramètres automatiques doivent être finis.")
        if self.longueur_min <= 0 or self.distance_min < 1 or self.rayon_essai <= 0:
            raise ValueError("Longueur et rayon positifs, distance minimale >= 1 px attendus.")
        if self.rayon_suppression < self.distance_min:
            raise ValueError("Le rayon de suppression doit couvrir la distance minimale.")
        if not all(0 < v <= 1 for v in (self.signal_germe_min, self.fiabilite_min,
                                        self.fraction_observee_min)):
            raise ValueError("Les seuils de signal, fiabilité et observation doivent être dans ]0, 1].")


def suivi_par_defaut():
    return ParametresSegmentation(
        seuil_relatif=.08, seuil_min=.015, rupture_max=10, largeur_max=20,
        rayon_clic=1.5, pas=1.5, virage_max_deg=24, longueur_max=6000)


def segmenter_automatiquement(reponse, params=None, params_suivi=None):
    """Sélectionne les amorces par support tangent, puis suit dans les deux sens.

    La réponse est une carte flottante Sato/Frangi, pas son aperçu PNG. Chaque
    tracé retenu interdit aux suivants de repasser au même endroit. Un essai
    trop court est écarté ; le calcul s'arrête au budget ou faute de candidats.
    """
    params = params or ParametresAutomatiques()
    params_suivi = params_suivi or suivi_par_defaut()
    params.valider()
    params_suivi.valider()
    champ = ChampSegmentation(reponse)
    candidats = (champ.cretes & (champ.signal > params.signal_germe_min)
                 & (champ.fiabilite > params.fiabilite_min))
    # La Hessienne peut répondre au bord d'une carte constante positive.
    if np.ptp(champ.reponse) == 0:
        candidats[:] = False
    ys, xs = np.nonzero(candidats)
    points = np.column_stack([xs, ys])
    angles = champ.angle[ys, xs]
    tangentes = np.column_stack([np.cos(angles), np.sin(angles)])
    positions = points[:, None] + np.arange(-15, 16, 5)[None, :, None]*tangentes[:, None]
    support = echantillonner(champ.signal, positions).mean(axis=1)
    scores = support*(.4+.6*champ.fiabilite[ys, xs])
    libres = np.ones(len(points), bool)
    traces, essais = [], []
    masque = np.zeros(champ.signal.shape, bool)
    for _ in range(params.essais_max):
        if not libres.any():
            break
        index = int(np.argmax(np.where(libres, scores, -np.inf)))
        germe = points[index]
        libres &= np.linalg.norm(points-germe, axis=1) > params.rayon_essai
        essai = {"germe_candidat_xy": germe.tolist(), "score": float(scores[index])}
        essais.append(essai)
        try:
            trace = champ.segmenter(germe, params_suivi,
                                    obstacles=[t["points_xy"] for t in traces],
                                    distance_min=params.distance_min)
        except ValueError as erreur:
            essai.update(retenu=False, raison=str(erreur))
            continue
        fraction = float(trace["observes"].mean())
        essai.update(longueur_px=trace["longueur_px"], fraction_observee=fraction)
        if trace["longueur_px"] < params.longueur_min or fraction < params.fraction_observee_min:
            essai.update(retenu=False, raison="fragment trop court ou trop prédit")
            continue
        # Même séparation des bandes que dans l'interface guidée : un pixel libre.
        trace["masque"] &= ~ndi.binary_dilation(masque)
        trace["pixels_masque"] = int(trace["masque"].sum())
        masque |= trace["masque"]
        trace.update(id=len(traces)+1, fraction_observee=fraction)
        traces.append(trace)
        essai.update(retenu=True, fragment=trace["id"])
        distances = ndi.distance_transform_edt(~trace["squelette"])
        libres &= distances[ys, xs] > params.rayon_suppression
    return {"traces": traces, "masque": masque, "reponse": champ.reponse,
            "parametres_auto": asdict(params), "parametres_suivi": asdict(params_suivi),
            "nombre_candidats": len(points), "essais": essais,
            "arret": "budget atteint" if libres.any() else "candidats épuisés"}


def enregistrer_automatique(resultat, image, dossier, source=None):
    """Exporte un dossier neuf ; les coordonnées restent celles de l'image source."""
    gris = normaliser(image)
    if gris.shape != resultat["reponse"].shape:
        raise ValueError("Le fond et la réponse filtrée doivent avoir les mêmes dimensions.")
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=False)
    fond = np.uint8(np.rint(gris*255))
    superposition = Image.fromarray(fond).convert("RGB")
    dessin = ImageDraw.Draw(superposition)
    observe = np.zeros(gris.shape, bool)
    prediction = np.zeros(gris.shape, bool)
    labels = np.zeros(gris.shape, np.uint16)
    for trace in resultat["traces"]:
        labels[trace["masque"]] = trace["id"]
        for i, (a, b) in enumerate(zip(trace["points_xy"][:-1], trace["points_xy"][1:])):
            vu = bool(trace["observes"][i] and trace["observes"][i+1])
            couleur = (255, 55, 55) if vu else (255, 170, 30)
            dessin.line([tuple(a), tuple(b)], fill=couleur, width=2)
            rr, cc = line(round(a[1]), round(a[0]), round(b[1]), round(b[0]))
            (observe if vu else prediction)[rr, cc] = True
    for nom, pixels in (("original", fond), ("superposition", np.asarray(superposition)),
                        ("masque", np.uint8(resultat["masque"])*255),
                        ("squelette_observe", np.uint8(observe)*255),
                        ("prediction", np.uint8(prediction)*255)):
        Image.fromarray(pixels).save(dossier/f"{nom}.png")
    import tifffile
    tifffile.imwrite(dossier/"fragments_labels.tif", labels, compression="zlib")
    tifffile.imwrite(dossier/"reponse_filtre_utilisee.tif", resultat["reponse"], compression="zlib")
    with (dossier/"points.csv").open("w", newline="", encoding="utf-8") as fichier:
        table = csv.writer(fichier)
        table.writerow(["fragment", "ordre", "x", "y", "s_px", "observe", "reponse", "largeur_px"])
        for trace in resultat["traces"]:
            xy = trace["points_xy"]
            s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            for i, ((x, y), arc, vu, signal, largeur) in enumerate(zip(
                    xy, s, trace["observes"], trace["signaux"], trace["largeurs_px"])):
                table.writerow([trace["id"], i, f"{x:.3f}", f"{y:.3f}", f"{arc:.3f}",
                                int(vu), f"{signal:.6f}", f"{largeur:.3f}" if np.isfinite(largeur) else ""])
    bilan = {k: v for k, v in resultat.items() if k not in ("traces", "masque", "reponse", "continuite")}
    bilan.update(source=source, dimensions_y_x=list(gris.shape),
                 nombre_fragments=len(resultat["traces"]),
                 fragments=[{k: t[k] for k in ("id", "longueur_px", "arrets", "ferme",
                                              "fraction_observee", "jonctions_squelette")}
                            for t in resultat["traces"]],
                 legende={"rouge": "suivi observé", "orange": "courte rupture prédite"},
                 limites="Fragments 2D ; continuité complète et identité des couches non garanties.")
    (dossier/"bilan.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
    if "continuite" in resultat:
        from continuite_contours import enregistrer_continuite
        enregistrer_continuite(resultat["continuite"], gris, dossier)


def lire_avec_moyenne(args):
    """Moyenne arithmétique des coupes voisines ; conserve le fond central."""
    if not args.moyenne_z:
        yield from lire_coupes(args.entree, args)
        return
    from volume_raw import VolumeRaw
    with VolumeRaw(args.entree, ordre=args.raw_order) as volume:
        numeros = args.coupes or [volume.forme[0]//2+1]
        if any(not 1 <= numero <= volume.forme[0] for numero in numeros):
            raise ValueError(f"Numéros FIJI attendus entre 1 et {volume.forme[0]}.")
        for numero in numeros:
            index = numero-1
            moyenne, voisines = volume.moyenne_coupes(index, args.moyenne_z)
            yield index, moyenne, {"fond_central": volume.coupe(index),
                                   "coupes_moyenne_fiji": voisines}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entree", type=Path, help="Image, TIFF multipage ou RAW avec .info")
    parser.add_argument("--coupes", type=int, nargs="+", help="Numéros d'image à partir de 1 (FIJI pour le RAW)")
    parser.add_argument("--sortie", type=Path, default=Path("resultats_automatiques"))
    parser.add_argument("--raw-order", choices=["little", "big"])
    parser.add_argument("--filtre", choices=["sato", "frangi"], default="sato")
    parser.add_argument("--protocole-commun", action="store_true",
                        help="Appliquer la même normalisation et le même lissage à Sato et Frangi")
    parser.add_argument("--echelles", type=float, nargs="+",
                        help="Échelles du filtre en pixels, avec --protocole-commun")
    parser.add_argument("--beta-frangi", type=float, help="Beta de Frangi, avec --protocole-commun")
    parser.add_argument("--c-frangi", type=float, help="Paramètre c de Frangi sur l'entrée normalisée")
    parser.add_argument("--modele-unet", type=Path, help="Poids U-Net optionnels ; usage expérimental à valider sur le RAW")
    parser.add_argument("--strategie-fil", choices=("historique", "robuste", "multifenetre"), default="historique",
                        help="Stratégie de sélection des traversées du rouleau")
    parser.add_argument("--essais-max", type=int, default=45)
    parser.add_argument("--longueur-min", type=float, default=100.)
    parser.add_argument("--distance-min", type=float, default=8.)
    parser.add_argument("--moyenne-z", type=int, default=0,
                        help="Rayon de moyenne arithmétique autour de chaque coupe RAW (3 = 7 coupes)")
    parser.add_argument("--moyenne-tangente", type=float, default=0.,
                        help="Rayon de moyenne de la réponse le long des bandes, en px")
    parser.add_argument("--continuite", action="store_true", help="Moyenner les tracés et raccorder les bouts compatibles")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--un-seul-fil", dest="un_seul_fil", action="store_true",
                      help="Produire une unique spirale continue (mode par défaut)")
    mode.add_argument("--fragments", dest="un_seul_fil", action="store_false",
                      help="Revenir à la détection indépendante des fragments")
    parser.add_argument("--controle-plis", action="store_true",
                        help="Signaler les retours possiblement omis et les changements sur deux coupes RAW voisines")
    parser.add_argument("--moyenne-contour", type=float, default=5., help="Rayon de moyenne glissante le long de l'arc, en px")
    parser.add_argument("--raccord-max", type=float, default=100., help="Distance maximale entre extrémités à raccorder, en px")
    parser.add_argument("--reponse-importee", action="store_true",
                        help="Entrée déjà filtrée : aucun nouveau Sato/Frangi")
    parser.add_argument("--fond", type=Path, help="Fond original pour une réponse importée, même dimensions et pages")
    parser.set_defaults(un_seul_fil=True, toutes_coupes=False, raw_shape=None, raw_dtype=None, raw_offset=0,
                        voisinage_z=0, suivi_z=False)
    args = parser.parse_args()
    if args.reponse_importee and args.protocole_commun:
        parser.error("--protocole-commun attend les intensités originales.")
    if args.controle_plis and not args.un_seul_fil:
        parser.error("--controle-plis s’applique au suivi d’un fil unique.")
    reglages_filtre = {}
    if args.echelles is not None:
        if not args.protocole_commun:
            parser.error("--echelles requiert --protocole-commun.")
        if (not np.isfinite(args.echelles).all() or min(args.echelles) <= 0
                or len(set(args.echelles)) != len(args.echelles)):
            parser.error("--echelles attend des valeurs positives, finies et distinctes.")
        if args.filtre == "frangi":
            if any(not echelle.is_integer() for echelle in args.echelles):
                parser.error("Frangi requiert des échelles entières.")
            reglages_filtre["frangi_echelles"] = tuple(map(int, args.echelles))
        else:
            reglages_filtre["sigmas"] = tuple(args.echelles)
    for nom, valeur in (("beta", args.beta_frangi), ("c", args.c_frangi)):
        if valeur is None:
            continue
        if not args.protocole_commun or args.filtre != "frangi" or not np.isfinite(valeur) or valeur <= 0:
            parser.error(f"{nom} doit être positif et fini, avec --filtre frangi --protocole-commun.")
        reglages_filtre[nom] = valeur
    if args.fond and not args.reponse_importee:
        parser.error("--fond accompagne uniquement --reponse-importee.")
    if args.reponse_importee and args.entree.suffix.lower() == ".raw":
        parser.error("Importer une réponse en TIFF ou PNG ; le RAW contient les intensités originales.")
    if args.moyenne_z < 0 or (args.moyenne_z and args.entree.suffix.lower() != ".raw"):
        parser.error("--moyenne-z attend un rayon positif ou nul et une entrée RAW.")
    if (not np.isfinite([args.moyenne_contour, args.moyenne_tangente, args.raccord_max]).all()
            or not 0 <= args.moyenne_contour <= 100 or not 0 <= args.moyenne_tangente <= 100
            or args.raccord_max <= 0):
        parser.error("Rayons de moyenne entre 0 et 100 px et distance de raccord > 0 attendus.")
    params = ParametresAutomatiques(essais_max=args.essais_max, longueur_min=args.longueur_min,
                                   distance_min=args.distance_min,
                                   rayon_suppression=max(12., args.distance_min))
    params.valider()
    modele, provenance_apprentissage = None, None
    if args.modele_unet:
        if not args.un_seul_fil:
            parser.error("--modele-unet s'applique au suivi d'un fil unique.")
        from unet_plis import charger_modele, predire_carte
        import torch
        torch.set_num_threads(2)
        modele, provenance_apprentissage = charger_modele(args.modele_unet)
    coupe_precedente = None
    for index, image, infos in lire_avec_moyenne(args):
        debut = perf_counter()
        provenance_filtre = {}
        if args.reponse_importee:
            reponse, fond = image, image
            if args.fond:
                with Image.open(args.fond) as fichier:
                    fichier.seek(index)
                    fond = np.array(fichier, copy=True)
        elif args.protocole_commun:
            from protocole_filtres import SIGMA_COMMUN, detecter_entree_commune, preparer_entree_commune
            entree = preparer_entree_commune(image)
            detection = detecter_entree_commune(entree, args.filtre, **reglages_filtre)
            reponse, fond = detection["reponse"], image
            provenance_filtre = {"protocole_filtre": "entree_commune",
                                 "configuration_filtre": detection["configuration_filtre"],
                                 "gauss_entree_sigma_px": SIGMA_COMMUN,
                                 "entree_filtre_sha256": sha256(entree.tobytes(order="C")).hexdigest(),
                                 "temps_filtre_s": detection["temps_filtre_s"],
                                 "temps_segmentation_s": detection["temps_segmentation_s"]}
        else:
            reponse, fond = detecter_couches(image, filtre=args.filtre)["reponse"], image
        if args.moyenne_tangente:
            from continuite_contours import moyenne_directionnelle
            reponse = moyenne_directionnelle(reponse, normaliser(fond), args.moyenne_tangente)
        carte_apprise = predire_carte(modele, infos.get("fond_central", fond)) if modele is not None else None
        source = {"fichier": str(args.entree.resolve()), "numero_image": index+1,
                  "coupe_fiji": index+1 if args.entree.suffix.lower() == ".raw" else None,
                  "filtre": "importe" if args.reponse_importee else args.filtre,
                  "fond": str(args.fond.resolve()) if args.fond else None,
                  "coupes_moyenne_fiji": infos.get("coupes_moyenne_fiji"),
                  "rayon_moyenne_tangente_px": args.moyenne_tangente,
                  "modele_unet": str(args.modele_unet.resolve()) if args.modele_unet else None,
                  "provenance_apprentissage": provenance_apprentissage,
                  "strategie_fil": args.strategie_fil if args.un_seul_fil else None,
                  **provenance_filtre}
        dossier = args.sortie/f"coupe_{index+1:05d}"
        if args.un_seul_fil:
            from fil_unique import construire_fil_unique, enregistrer_fil_unique
            options = {"strategie": args.strategie_fil} if args.strategie_fil != "historique" else {}
            gris = normaliser(fond)
            resultat = construire_fil_unique(reponse, gris, separation=max(10., args.distance_min),
                                              carte_apprise=carte_apprise, **options)
            if args.controle_plis:
                from controler_demi_tours import controler_coupe
                try:
                    controle = controler_coupe(reponse, gris, resultat["points_xy"], resultat)
                except ValueError as erreur:
                    controle = {"alerte": "enveloppe_de_matiere_non_localisee", "motif": str(erreur)}
                resultat["controle_plis"] = controle
                if controle["alerte"]:
                    print(f"Image {index+1} à revoir : {controle['alerte']}.", flush=True)
                numero = source["coupe_fiji"]
                if numero is not None:
                    traversees = resultat["nombre_traversees"]
                    if coupe_precedente and abs(numero-coupe_precedente[0]) == 1:
                        voisin, avant = coupe_precedente
                        changement = traversees != avant
                        resultat["controle_voisinage"] = {
                            "coupe_voisine_fiji": voisin,
                            "traversees_coupe_voisine": avant,
                            "traversees_coupe": traversees,
                            "alerte": "changement_du_nombre_de_traversees" if changement else None,
                        }
                        if changement:
                            print(f"Fiji {voisin} et {numero} à revoir : {avant} et {traversees} traversées.",
                                  flush=True)
                    coupe_precedente = numero, traversees
            resultat["temps_calcul_s"] = perf_counter()-debut
            enregistrer_fil_unique(resultat, normaliser(infos.get("fond_central", fond)), dossier, source)
            print(f"Image {index+1} : 1 fil, {resultat['longueur_px']:.0f} px, "
                  f"{resultat['temps_calcul_s']:.1f} s ; {dossier}", flush=True)
            continue
        resultat = segmenter_automatiquement(reponse, params)
        if args.continuite:
            from continuite_contours import construire_contours
            resultat["continuite"] = construire_contours(
                resultat["traces"], resultat["reponse"], rayon=args.moyenne_contour,
                distance_max=args.raccord_max, separation=max(1., min(4., args.distance_min/2)))
        resultat["temps_calcul_s"] = perf_counter()-debut
        enregistrer_automatique(resultat, infos.get("fond_central", fond), dossier, source)
        if args.moyenne_z:
            Image.fromarray(np.uint8(np.rint(normaliser(image)*255))).save(dossier/"image_moyenne.png")
        print(f"Image {index+1} : {len(resultat['traces'])} fragments, "
              f"{len(resultat['essais'])} essais, {resultat['temps_calcul_s']:.1f} s ; {dossier}", flush=True)
        if args.continuite:
            continu = resultat["continuite"]
            print(f"  Moyenne et raccords : {len(continu['contours'])} contours, "
                  f"{len(continu['raccords'])} raccords prédits.", flush=True)


if __name__ == "__main__":
    main()
