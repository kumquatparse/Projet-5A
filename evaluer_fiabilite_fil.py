"""Compare deux stratégies de suivi. Les références ne sont lues qu'à l'évaluation.

Les spirales de test ont un ordre analytique. Fiji 1801 est le seul repère réel,
numérisé à partir d'un poster. Les autres coupes apportent des diagnostics d'image.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import skimage
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from skimage.morphology import skeletonize
import tifffile

from comparer_pretraitements import reference_poster
from fil_unique import construire_fil_unique
from segmentation_guidee import ChampSegmentation
from suivi_couches import rasteriser, voisins_graphe
from suivi_surface_rouleau import segments_croises


STRATEGIES = ("historique", "robuste")
CAS = ("spirale_nette", "pli_faible", "spirale_asymetrique", "deux_tours", "fond_sans_feuille")
DOSSIER_POSTER = Path("resultats_andrew_1800/reference_andrew_fig19.jpg")


def empreinte(chemin):
    with chemin.open("rb") as flux:
        return hashlib.file_digest(flux, "sha256").hexdigest()


def polyligne(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or len(points) < 2:
        raise ValueError("Polyligne invalide.")
    longueurs = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if np.any(np.diff(longueurs) <= 0):
        raise ValueError("La polyligne contient des points successifs identiques.")
    return points, longueurs


def reechantillonner(points, pas=1.):
    points, longueurs = polyligne(points)
    s = np.linspace(0, longueurs[-1], int(np.ceil(longueurs[-1]/pas))+1)
    return np.column_stack([np.interp(s, longueurs, v) for v in points.T])


def distances_bilaterales(points, reference, tolerances, *, reference_ordonnee=False):
    """Rappel géométrique et précision séparés pour repérer les plis omis."""
    if points is None:
        return {f"{mesure}_{t:g}px": 0. for t in tolerances
                for mesure in ("precision", "couverture", "f")}
    candidat = reechantillonner(points)
    cible = reechantillonner(reference) if reference_ordonnee else np.asarray(reference)
    d_candidat = cKDTree(cible).query(candidat)[0]
    d_reference = cKDTree(candidat).query(cible)[0]
    mesures = {"distance_p95_candidat_px": float(np.percentile(d_candidat, 95)),
               "distance_p95_reference_px": float(np.percentile(d_reference, 95))}
    for t in tolerances:
        precision = float((d_candidat <= t).mean())
        couverture = float((d_reference <= t).mean())
        f = 2*precision*couverture/(precision+couverture) if precision+couverture > 0 else 0.
        mesures.update({f"precision_{t:g}px": precision, f"couverture_{t:g}px": couverture, f"f_{t:g}px": f})
    return mesures


def _intersections_transect(points, centre, axe):
    """Positions sur le transect en gardant l'ordre du fil de bout en bout."""
    projection = (points-centre)@axe
    a, b = projection[:-1], projection[1:]
    indices = np.flatnonzero(((a < 0) & (b >= 0)) | ((a >= 0) & (b < 0)))
    entree, sortie = points[indices], points[indices+1]
    fractions = a[indices]/(a[indices]-b[indices])
    intersections = entree + fractions[:, None]*(sortie-entree)
    return (intersections-centre)@np.array([-axe[1], axe[0]])


def mesurer_ordre(points, reference, centre, axe):
    """Compte tours, traversées et rangs radiaux sur une spirale de référence ordonnée."""
    attendu = _intersections_transect(reference, centre, axe)

    def tours(chemin):
        angle = np.unwrap(np.arctan2(chemin[:, 1]-centre[1], chemin[:, 0]-centre[0]))
        return float((angle[-1]-angle[0])/(2*np.pi))

    tours_reference = abs(tours(reference))
    resultat = {"tours_reference": tours_reference, "tours_entiers_reference": int(tours_reference),
                "traversees_reference": len(attendu)}
    if points is None:
        return resultat | {"tours_candidat": None, "traversees_candidat": None,
                            "tours_entiers_candidat": None,
                            "ordre_radial_exact": False, "erreur_max_bouts_px": None,
                            "erreur_max_traversees_px": None}
    bouts = reference[[0, -1]]
    erreur_direct = np.linalg.norm(points[[0, -1]]-bouts, axis=1)
    erreur_inverse = np.linalg.norm(points[[-1, 0]]-bouts, axis=1)
    if erreur_inverse.sum() < erreur_direct.sum():
        points, erreur_direct = points[::-1], erreur_inverse
    observe = _intersections_transect(points, centre, axe)
    ordre = len(observe) == len(attendu) and np.array_equal(rankdata(observe), rankdata(attendu))
    decalage = float(np.max(np.abs(attendu-observe))) if len(observe) == len(attendu) and len(attendu) else None
    tours_candidat = abs(tours(points))
    return resultat | {"tours_candidat": tours_candidat, "tours_entiers_candidat": int(tours_candidat),
                        "traversees_candidat": len(observe),
                        "ordre_radial_exact": bool(ordre), "erreur_max_bouts_px": float(erreur_direct.max()),
                        "erreur_max_traversees_px": decalage}


def mesurer_topologie(masque):
    graphe = voisins_graphe(masque)
    _, composantes = ndi.label(masque, np.ones((3, 3)))
    extremites = sum(len(voisins) == 1 for voisins in graphe.values())
    jonctions = sum(len(voisins) > 2 for voisins in graphe.values())
    return {"composantes": composantes, "extremites": extremites, "jonctions": jonctions,
            "fil_simple": (composantes, extremites, jonctions) == (1, 2, 0)}


def profil_synthetique(cas):
    """Formes déterministes avec centre, extrémités et ordres connus avant traitement."""
    if cas not in CAS:
        raise ValueError(f"Cas synthétique inconnu : {cas}")
    forme = (216, 336)
    centre = np.array([167., 106.])
    rotation = np.deg2rad(23 if cas == "spirale_asymetrique" else 0)
    matrice = np.array([[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]])
    if cas == "fond_sans_feuille":
        return np.zeros(forme, np.float32), np.full(forme, .15, np.float32), None, centre, matrice[:, 0]
    # Le rouleau peut se terminer au milieu d'un tour. Le cas asymétrique a
    # sept traversées réelles, ce qui met à l'épreuve l'hypothèse du nombre pair.
    n = {"deux_tours": 2.15, "spirale_asymetrique": 3.6}.get(cas, 3.85)
    angle = np.linspace(.29, .29+2*np.pi*n, 5200)
    rayon = 12.+2.1*(angle-angle[0])
    x, y = (84+rayon)*np.cos(angle), rayon*np.sin(angle)
    if cas == "spirale_asymetrique":
        x = x*(1+.09*np.sin(angle)) + .15*y
        y = y*(1+.10*np.cos(angle))
    reference = np.column_stack([x, y])@matrice.T+centre
    yy, xx = np.mgrid[:forme[0], :forme[1]]
    d, indices = cKDTree(reference).query(np.column_stack([xx.ravel(), yy.ravel()]))
    amplitude = np.ones(len(reference))
    if cas == "pli_faible":
        # Une traversée interne et un retour externe ont une réponse atténuée.
        amplitude[np.abs(angle-2.4*np.pi) < 1.05] = .24
        amplitude[np.abs(angle-6.1*np.pi) < .50] = .39
        amplitude = ndi.gaussian_filter1d(amplitude, 15)
    reponse = (amplitude[indices]*np.exp(-.5*(d/1.8)**2)).reshape(forme).astype(np.float32)
    gris = (.14+.72*reponse+.018*np.sin(xx/19+yy/31)).astype(np.float32)
    if cas == "spirale_asymetrique":
        gris += np.random.default_rng(653).normal(0, .012, forme).astype(np.float32)
    return reponse, gris.clip(0, 1), reference, centre, matrice[:, 0]


def mesurer_synthetique(cas, strategie):
    reponse, gris, reference, centre, axe = profil_synthetique(cas)
    resultat = {"cas": cas, "strategie": strategie, "fil_attendu": reference is not None}
    try:
        # La référence, le centre et l'axe sont réservés aux mesures ci-dessous.
        fil = construire_fil_unique(reponse, gris, separation=8, strategie=strategie)
        points = fil["points_xy"]
        masque = np.zeros_like(gris, dtype=bool)
        pixels = rasteriser(points[:, ::-1])
        masque[tuple(pixels.T)] = True
        resultat.update(mesurer_topologie(skeletonize(masque)))
        resultat.update(statut="fil", points_sha256=hashlib.sha256(np.round(points, 6).astype("<f8").tobytes()).hexdigest(),
                        bandes_estimees=fil["nombre_traversees"], longueur_px=fil["longueur_px"])
    except ValueError as erreur:
        resultat.update(statut="rejet", erreur=str(erreur))
        points = None
    if reference is not None:
        resultat.update(distances_bilaterales(points, reference, (3, 6, 12), reference_ordonnee=True))
        resultat.update(mesurer_ordre(points, reference, centre, axe))
    return resultat


def lire_campagne(racine):
    if racine is None:
        return {}, {}
    with (racine/"bilan_campagne.json").open(encoding="utf-8") as flux:
        bilan = json.load(flux)
    coupes = {coupe["coupe_fiji"]: coupe for coupe in bilan["coupes"]}
    if len(coupes) != len(bilan["coupes"]):
        raise ValueError(f"Une coupe est présente plusieurs fois dans {racine}.")
    return bilan["configuration"], coupes


def lire_fil(dossier):
    dossier_fil = dossier/"fil"
    fichier = dossier_fil/"fil_unique.csv"
    with fichier.open(encoding="utf-8", newline="") as flux:
        lignes = list(csv.DictReader(flux))
    if not lignes or any(int(ligne["fil"]) != 1 or int(ligne["ordre"]) != i for i, ligne in enumerate(lignes)):
        raise ValueError(f"Coordonnées d'un fil unique non ordonnées dans {fichier}.")
    points = np.array([[float(ligne["x"]), float(ligne["y"])] for ligne in lignes])
    # L'export arrondit au millième et peut donc produire de rares points égaux.
    points = points[np.r_[True, np.any(np.diff(points, axis=0), axis=1)]]
    polyligne(points)
    with Image.open(dossier_fil/"squelette_fil_unique.png") as im:
        masque = np.asarray(im.convert("L")) > 0
    topologie = mesurer_topologie(masque)
    topologie["intersections_polyligne"] = len(segments_croises(points))
    return points, topologie, empreinte(fichier), masque.shape


def cretes_fortes(carte):
    """Crêtes filtrées fortes. Ce repère automatique peut contenir des artefacts."""
    champ = ChampSegmentation(carte)
    fortes = champ.cretes & (champ.fiabilite >= .5)
    if not fortes.any():
        return np.empty((0, 2))
    seuil = max(.07, float(np.quantile(champ.signal[fortes], .70)))
    masque = fortes & (champ.signal >= seuil)
    y, x = np.nonzero(masque)
    return np.column_stack([x, y])


def _carte_commune(dossiers):
    cartes = [dossier/"reponse_filtre.tif" for dossier in dossiers]
    if not cartes or not all(fichier.is_file() for fichier in cartes):
        return None
    carte = tifffile.imread(cartes[0])
    if any(not np.array_equal(carte, tifffile.imread(fichier)) for fichier in cartes[1:]):
        return None
    return carte


def _ecart_coupes_voisines(premiere, seconde):
    p = reechantillonner(premiere)
    q = reechantillonner(seconde)
    distances = np.r_[cKDTree(q).query(p)[0], cKDTree(p).query(q)[0]]
    grille = np.linspace(0, 1, 401)
    def interp(points):
        s = np.linspace(0, 1, len(points))
        return np.column_stack([np.interp(grille, s, v) for v in points.T])
    a, b = interp(p), interp(q)
    direct = np.linalg.norm(a-b, axis=1)
    inverse = np.linalg.norm(a-b[::-1], axis=1)
    ecart = direct if direct.mean() <= inverse.mean() else inverse
    return {"p95_distance_bilaterale_px": float(np.percentile(distances, 95)),
            "p95_ecart_a_abscisse_relative_px": float(np.percentile(ecart, 95))}


def comparer_campagnes(racines, poster, numeros=None):
    config, coupes = {}, {}
    for strategie, racine in racines.items():
        config[strategie], coupes[strategie] = lire_campagne(racine)
    a, b = (set(coupes[strategie]) for strategie in STRATEGIES)
    tous = sorted(a | b)
    communs = sorted(a & b)
    choisis = tous if numeros is None else sorted(set(numeros))
    if set(choisis)-set(tous):
        raise ValueError(f"Coupes absentes des deux campagnes : {sorted(set(choisis)-set(tous))}.")
    cles = ("raw", "ordre", "nombre_total", "moyenne_z", "moyenne_tangente", "separation_fil_px")
    differences = [nom for nom in cles if a and b and config["historique"].get(nom) != config["robuste"].get(nom)]
    lignes, points_coupes = [], {}
    for numero in choisis:
        dossiers = {s: racines[s]/coupes[s][numero]["dossier"] for s in STRATEGIES if numero in coupes[s]}
        carte = _carte_commune(list(dossiers.values())) if not differences else None
        cretes = cretes_fortes(carte) if carte is not None else np.empty((0, 2))
        for s, dossier in dossiers.items():
            coupe = coupes[s][numero]
            ligne = {"coupe_fiji": numero, "strategie": s, "statut": coupe["statut"],
                     "proxy_points_cretes_fortes": len(cretes)}
            points, hauteur = None, carte.shape[0] if carte is not None else None
            if coupe["statut"] == "proposition_a_verifier":
                points, topologie, sha, forme = lire_fil(dossier)
                hauteur = forme[0]
                ligne.update(topologie, sha256_csv=sha, bandes_estimees=coupe.get("nombre_traversees"),
                             longueur_px=coupe.get("longueur_px"), fraction_signal_faible=coupe.get("fraction_estimee"))
                empreinte_attendue = coupe.get("fichiers_sha256", {}).get("fil/fil_unique.csv")
                if empreinte_attendue is not None and empreinte_attendue != sha:
                    raise ValueError(f"Empreinte du fil différente du manifeste dans {dossier}.")
                points_coupes[s, numero] = points
            if len(cretes):
                distance = cKDTree(reechantillonner(points)).query(cretes)[0] if points is not None else np.full(len(cretes), np.inf)
                ligne["proxy_couverture_cretes_8px"] = float((distance <= 8).mean())
            if numero == 1801 and poster is not None and hauteur is not None:
                ligne.update({f"poster_{k}": v for k, v in distances_bilaterales(points, reference_poster(poster, hauteur),
                                                                                                  (6, 12, 20)).items()})
            lignes.append(ligne)
    voisinage = []
    for strategie in STRATEGIES:
        disponibles = sorted(n for s, n in points_coupes if s == strategie)
        for n, m in zip(disponibles, disponibles[1:]):
            if m-n <= 3:
                voisinage.append({"strategie": strategie, "coupes_fiji": [n, m],
                                  **_ecart_coupes_voisines(points_coupes[strategie, n], points_coupes[strategie, m])})
    pair = {(x["strategie"], x["coupe_fiji"]): x for x in lignes}
    evalues_communs = sorted(set(communs)&set(choisis))
    paires = [(pair["historique", n], pair["robuste", n]) for n in evalues_communs]
    differences_proxy = [y["proxy_couverture_cretes_8px"]-x["proxy_couverture_cretes_8px"] for x, y in paires
                         if "proxy_couverture_cretes_8px" in x and "proxy_couverture_cretes_8px" in y]
    resume = {"nombre_coupes_communes_evaluees": len(evalues_communs),
              "fils_simples_historiques": sum(x.get("fil_simple", False) and x["intersections_polyligne"] == 0 for x, _ in paires),
              "fils_simples_robustes": sum(y.get("fil_simple", False) and y["intersections_polyligne"] == 0 for _, y in paires),
              "nombre_paires_proxy_comparables": len(differences_proxy),
              "delta_proxy_median": float(np.median(differences_proxy)) if differences_proxy else None}
    return {"configurations": config, "coupes_communes": communs, "coupes_evaluees": choisis,
            "coupes_uniquement_historiques": sorted(a-b), "coupes_uniquement_robustes": sorted(b-a),
            "differences_configuration": differences, "resume_comparaison": resume,
            "coupes": lignes, "voisinage_proche": voisinage}


def ecrire_csv(chemin, lignes):
    cles = list(dict.fromkeys(cle for ligne in lignes for cle in ligne))
    if cles:
        with chemin.open("w", encoding="utf-8", newline="") as flux:
            writer = csv.DictWriter(flux, fieldnames=cles)
            writer.writeheader()
            writer.writerows(lignes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historique", type=Path, default=Path("resultats_campagne_fil_unique"))
    parser.add_argument("--robuste", type=Path)
    parser.add_argument("--poster", type=Path, default=DOSSIER_POSTER)
    parser.add_argument("--coupes", type=int, nargs="+")
    parser.add_argument("--cas", nargs="+", choices=CAS, default=CAS)
    parser.add_argument("--sans-synthetique", action="store_true")
    parser.add_argument("--seulement-synthetique", action="store_true")
    parser.add_argument("--sortie", type=Path, required=True)
    args = parser.parse_args()
    if args.sans_synthetique and args.seulement_synthetique:
        parser.error("Choisir un seul mode d'évaluation.")
    if args.sortie.exists():
        parser.error(f"La sortie {args.sortie} existe. Choisir un dossier neuf.")
    synthese = {"version_protocole": 1, "python": platform.python_version(),
                "dependances": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-image": skimage.__version__},
                "script_sha256": empreinte(Path(__file__)),
                "limites": ["Le poster n'est qu'un repère numérisé sur Fiji 1801 avec un alignement approximatif.",
                            "La couverture des crêtes est un indicateur sans annotation. Le calcul réutilise la carte filtrée et peut récompenser des artefacts.",
                            "La proximité en Z est un contrôle de stabilité en coordonnées natives. Elle ne valide pas les plis suivis."]}
    if not args.sans_synthetique:
        synthese["fil_unique_synthetique_sha256"] = empreinte(Path(__file__).with_name("fil_unique.py"))
        synthese["synthese_cas"] = []
        for cas in dict.fromkeys(args.cas):
            for strategie in STRATEGIES:
                resultat = mesurer_synthetique(cas, strategie)
                synthese["synthese_cas"].append(resultat)
                print(f"{cas} {strategie} : {resultat['statut']}", flush=True)
    if not args.seulement_synthetique:
        synthese["poster_sha256"] = empreinte(args.poster)
        synthese["campagnes"] = comparer_campagnes({"historique": args.historique, "robuste": args.robuste},
                                                     args.poster, args.coupes)
    args.sortie.mkdir(parents=True, exist_ok=False)
    (args.sortie/"bilan.json").write_text(json.dumps(synthese, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                          encoding="utf-8")
    ecrire_csv(args.sortie/"synthese_cas.csv", synthese.get("synthese_cas", []))
    ecrire_csv(args.sortie/"coupes.csv", synthese.get("campagnes", {}).get("coupes", []))


if __name__ == "__main__":
    main()
