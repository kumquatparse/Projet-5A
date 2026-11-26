"""Suit les retours successifs du rouleau en coordonnées autour de son axe.

Les coordonnées du modèle et les amorces sont dans la vue recadrée du poster.
Le tracé du poster est chargé après le calcul, uniquement pour la comparaison.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
import json
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from skimage.morphology import disk, isotropic_closing, white_tophat

from comparer_pretraitements import (contraste_local, difference_gaussiennes, evaluer,
                                     reference_poster, superposer)
from essai_comparaison_andrew import DEBUT_CROP
from segmentation_guidee import echantillonner
from volume_raw import VolumeRaw
from detection_tablette import normaliser


INDEX = 1800
RAYONS = np.arange(2., 254., 1.5)
PAS = 4.
RESERVE = 11 * 1024**3
BUDGET_SORTIE = 10 * 1024**2


@dataclass(frozen=True)
class Axe:
    gauche: tuple[float, float] = (231., 338.)
    droite: tuple[float, float] = (663., 260.)

    def repere(self):
        vecteur = np.subtract(self.droite, self.gauche)
        longueur = float(np.linalg.norm(vecteur))
        tangente = vecteur/longueur
        return longueur, tangente, np.array([-tangente[1], tangente[0]])

    def carte(self, cote):
        longueur, tangente, normale = self.repere()
        angle = np.linspace(0., np.pi, 97)
        demi_droite = np.linspace(longueur/2, longueur, int(longueur/(2*PAS))+1)
        axe_droite = np.asarray(self.gauche)+demi_droite[:, None]*tangente
        if cote == "droite":
            centres = np.vstack([axe_droite[:-1], np.tile(self.droite, (len(angle), 1)),
                                 axe_droite[-2::-1]])
            arcs = np.sin(angle)[:, None]*tangente+np.cos(angle)[:, None]*normale
            directions = np.vstack([np.tile(normale, (len(axe_droite)-1, 1)), arcs,
                                    np.tile(-normale, (len(axe_droite)-1, 1))])
        else:
            demi_gauche = np.linspace(longueur/2, 0, len(demi_droite))
            axe_gauche = np.asarray(self.gauche)+demi_gauche[:, None]*tangente
            centres = np.vstack([axe_gauche[:-1], np.tile(self.gauche, (len(angle), 1)),
                                 axe_gauche[-2::-1]])
            arcs = -np.sin(angle)[:, None]*tangente-np.cos(angle)[:, None]*normale
            directions = np.vstack([np.tile(-normale, (len(axe_gauche)-1, 1)), arcs,
                                    np.tile(normale, (len(axe_gauche)-1, 1))])
        return convertir(centres[:, None]+directions[:, None]*RAYONS[None, :, None])

    def ligne(self, bas, fraction, rayons=RAYONS):
        longueur, tangente, normale = self.repere()
        axe = np.asarray(self.gauche)+fraction[:, None]*longueur*tangente
        return convertir(axe[:, None]+(1 if bas else -1)*normale*rayons[None, :, None])


def convertir(vue):
    """Inverse de la transposition et du recadrage appliqués à l'affichage."""
    return np.stack([vue[..., 1]+DEBUT_CROP, vue[..., 0]], axis=-1)


def cartes_reponse(gris):
    lissage = ndi.gaussian_filter(gris, 1)
    masque = gris > .32
    def echelle(carte):
        haut = max(float(np.percentile(carte[masque], 96)), .0001) if masque.any() else 1.
        return np.clip(carte/haut, 0, 1.5)
    contraste = echelle(contraste_local(lissage, 6))
    chapeau = echelle(white_tophat(lissage, disk(6)))
    dog = echelle(difference_gaussiennes(gris, 1.4, 5))
    brut = np.clip((lissage-.36)/.5, 0, 1)
    fusion = .36*contraste+.31*chapeau+.23*dog+.10*brut
    return {"contraste": contraste, "chapeau": chapeau, "dog": dog,
            "fusion": fusion, "intensite_fusion": .5*brut+.5*fusion,
            "intensite": brut}


def profil_transversal(axe, carte, bas, fraction=np.linspace(.39, .61, 29)):
    return ndi.gaussian_filter1d(echantillonner(carte, axe.ligne(bas, fraction)).mean(axis=0), 1.)


def amorces(axe, carte, rayons_bas, rayons_haut, separation):
    """Déplace chaque rayon approximatif au maximum local de la bande centrale."""
    resultat = []
    for bas, valeurs in ((True, rayons_bas), (False, rayons_haut)):
        profil = profil_transversal(axe, carte, bas)
        indices = []
        for rayon in valeurs:
            candidats = np.flatnonzero(np.abs(RAYONS-rayon) <= 8)
            scores = profil[candidats] - .004*np.abs(RAYONS[candidats]-rayon)
            indices.append(int(candidats[np.argmax(scores)]))
        if np.any(np.diff(RAYONS[indices]) < separation):
            raise ValueError("Deux amorces sur le même côté sélectionnent une bande trop proche.")
        resultat.append(indices)
    return resultat


def amorces_automatiques(axe, carte):
    positions = []
    for bas in (True, False):
        profil = profil_transversal(axe, carte, bas)
        pics, _ = find_peaks(profil, prominence=.03, distance=9)
        pics = pics[(RAYONS[pics] >= 8) & (RAYONS[pics] <= 160)]
        if len(pics) < 4:
            raise ValueError("Moins de quatre bandes visibles d'un côté de l'axe.")
        positions.append(np.sort(pics[np.argsort(profil[pics])[-4:]]))
    return positions


def prior_exterieur(gris, grille, seuil):
    """Cherche le bord du corps clair au bout du pli extérieur gauche."""
    ferme = isotropic_closing(ndi.gaussian_filter(gris, 2) > seuil, radius=10)
    composantes, nombre = ndi.label(ferme)
    if not nombre:
        return None
    tailles = np.bincount(composantes.ravel())[1:]
    corps = ndi.binary_fill_holes(composantes == (1+int(tailles.argmax())))
    occupe = echantillonner(corps.astype(np.float32), grille) > .5
    bord = np.max(np.where(occupe, RAYONS, 0), axis=1)
    cible = ndi.gaussian_filter1d(ndi.median_filter(bord, 7), 3)-8.
    fenetre = np.zeros(len(bord))
    base = (len(bord)-97)//2
    fenetre[base:base+97] = np.sin(np.linspace(0, np.pi, 97))**1.5
    fenetre *= bord > 60.
    return .48*fenetre[:, None]*np.exp(-.5*((RAYONS-cible[:, None])/17.)**2)


def chemin_dp(grille, carte, depart, arrivee, precedent, rigidite, separation, lissage,
              rayons=RAYONS, interdit=None, prior=None, repere=None):
    """Maximise la réponse le long du chemin avec coût de pente et de courbure."""
    n, m = grille.shape[:2]
    poids = echantillonner(carte, grille)
    if lissage:
        poids = ndi.gaussian_filter(poids, (lissage, .65))
    # Le couloir dépend des amorces et laisse les extrémités du rouleau s'évaser.
    arcs, guide = [0, n-1], [rayons[depart], rayons[arrivee]]
    if repere is not None:
        distances_repere = np.linalg.norm(grille-convertir(np.asarray(repere)), axis=-1)
        ligne, colonne = np.unravel_index(np.argmin(distances_repere), distances_repere.shape)
        if not 0 < ligne < n-1 or distances_repere[ligne, colonne] > 12.:
            raise ValueError("Le repère extérieur se trouve hors du demi-tour attendu.")
        arcs.insert(1, ligne)
        guide.insert(1, rayons[colonne])
    interpolation = np.interp(np.arange(n), arcs, guide)
    variation = (rayons[None, :]-interpolation[:, None])/65
    gain = poids-.11*variation**2
    if prior is not None:
        gain += prior
    valide = np.all((grille >= 1) & (grille < np.asarray(carte.shape[::-1])-2), axis=-1)
    if precedent is not None:
        points, chemin_radial = precedent
        valide &= rayons[None, :] >= rayons[chemin_radial, None]+separation
        distances = cKDTree(points).query(grille.reshape(-1, 2))[0].reshape(n, m)
        valide &= distances >= separation
    if interdit is not None:
        valide &= ~interdit
    if repere is not None:
        valide[ligne] &= distances_repere[ligne] <= 12.
    gain[~valide] = -np.inf
    deltas = np.arange(-5, 6)
    indices = np.arange(m)
    provenance = indices[:, None]-deltas
    observations = (provenance >= 0) & (provenance < m)
    provenance = provenance.clip(0, m-1)
    penalty = rigidite*(.02*deltas[None, :]**2+.13*(deltas[None, :]-deltas[:, None])**2)
    etat = np.full((m, len(deltas)), -np.inf)
    etat[depart] = gain[0, depart]-.025*deltas**2
    historie = np.empty((n, m, len(deltas)), dtype=np.int8)
    for i in range(1, n):
        scores = etat[provenance]-penalty.T[None, :, :]
        choix = scores.argmax(axis=2)
        etat = scores.max(axis=2)+gain[i, :, None]
        etat[~observations] = -np.inf
        historie[i] = choix
    pente = int(np.argmax(etat[arrivee]))
    if not np.isfinite(etat[arrivee, pente]):
        raise ValueError("Aucun chemin ne conserve l’écartement entre les plis.")
    chemin = np.empty(n, dtype=int)
    chemin[-1] = arrivee
    for i in range(n-1, 0, -1):
        chemin[i-1] = provenance[chemin[i], pente]
        pente = historie[i, chemin[i], pente]
    return grille[np.arange(n), chemin], chemin


def prolonger(axe, carte, bas, r, extremite, obstacles, rigidite, separation, lissage):
    # De gauche à l'amorce centrale, pour ajouter les deux extrémités ouvertes.
    longueur, tangente, normale = axe.repere()
    delta = np.subtract(extremite, axe.gauche)
    limite = float(delta@tangente)/longueur
    rayon_depart = float(delta@normale)*(1 if bas else -1)
    rayons = np.arange(-43., RAYONS[-1]+1, 1.5)
    arrivee = int(np.argmin(np.abs(rayons-RAYONS[r])))
    fractions = np.linspace(limite, .5, max(2, round((.5-limite)*100)))
    grille = axe.ligne(bas, fractions, rayons)
    arbre = cKDTree(obstacles)
    interdit = arbre.query(grille.reshape(-1, 2))[0].reshape(grille.shape[:2]) < separation
    candidats = np.flatnonzero((np.abs(rayons-rayon_depart) <= 6) & ~interdit[0])
    if not len(candidats) or limite >= .5:
        return grille[-1, arrivee][None]
    scores = echantillonner(carte, grille[0, candidats])-.055*np.abs(rayons[candidats]-rayon_depart)
    debut = candidats[np.argmax(scores)]
    try:
        pts, _ = chemin_dp(grille, carte, debut, arrivee, None, rigidite, separation, lissage,
                           rayons, interdit)
    except ValueError:
        return grille[-1, arrivee][None]
    return pts


def calculer(axe, carte, bas, haut, rigidite, separation, lissage, grille_gauche, grille_droite,
             extremite_interieure, extremite_exterieure, enveloppe, pointe):
    precedents = {"gauche": None, "droite": None}
    arcs = []
    for i in range(len(bas)):
        for cote, grille, depart, arrivee in (
            ("droite", grille_droite, bas[i], haut[i]),
            ("gauche", grille_gauche, haut[i], bas[i+1] if i+1 < len(bas) else None),
        ):
            if arrivee is None:
                break
            precedent = precedents[cote]
            contour = cote == "gauche" and i+2 == len(bas)
            arc, chemin = chemin_dp(grille, carte, depart, arrivee, precedent, rigidite, separation,
                                    lissage, prior=enveloppe if contour else None,
                                    repere=pointe if contour else None)
            arcs.append(arc)
            dense = densifier_simple(arc)
            precedents[cote] = dense, chemin
    # Ne pas considérer le segment directement relié au point de jonction comme obstacle.
    debut = prolonger(axe, carte, True, bas[0], extremite_interieure,
                     densifier_simple(np.vstack(arcs[1:])),
                     rigidite, separation, lissage)
    fin = prolonger(axe, carte, False, haut[-1], extremite_exterieure,
                    densifier_simple(np.vstack(arcs[:-1])),
                    rigidite, separation, lissage)
    return [debut, *arcs, fin[::-1]]


def densifier_simple(points):
    delta = np.diff(points, axis=0)
    s = np.r_[0., np.cumsum(np.linalg.norm(delta, axis=1))]
    if not s[-1]:
        return points[:1]
    t = np.linspace(0, s[-1], int(np.ceil(s[-1]))+1)
    return np.column_stack([np.interp(t, s, points[:, k]) for k in range(2)])


def trace_export(arcs):
    points = densifier_simple(joindre(arcs))
    longueur = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    return {"id": 1, "points_xy": points, "germe_xy": points[0],
            "longueur_px": longueur, "jonctions_squelette": 0}


def joindre(arcs):
    points = np.vstack(arcs)
    return points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]


def controle_geometrie(points):
    """Intersection exacte des segments non contigus et distance des bras éloignés."""
    a, b = points[:-1], points[1:]
    milieu = .5*(a+b)
    portee = max(40., float(np.linalg.norm(b-a, axis=1).max()))+1e-6
    voisin = cKDTree(milieu).query_pairs(portee, output_type="ndarray")
    gauche, droite = voisin.T
    non_adjacent = droite-gauche > 1
    i, j = gauche[non_adjacent], droite[non_adjacent]
    def croise(u, v):
        return u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    det = croise(b[i]-a[i], b[j]-a[j])
    non_parallele = np.abs(det) > 1e-10
    t = np.divide(croise(a[j]-a[i], b[j]-a[j]), det, where=non_parallele,
                  out=np.full_like(det, -1))
    u = np.divide(croise(a[j]-a[i], b[i]-a[i]), det, where=non_parallele,
                  out=np.full_like(det, -1))
    def distance_point_segment(point, origine, fin):
        segment = fin-origine
        d = point-origine
        rapport = np.sum(d*segment, axis=1)/np.sum(segment**2, axis=1)
        return np.linalg.norm(d-np.clip(rapport, 0, 1)[:, None]*segment, axis=1)
    def distances_segments(i, j):
        return np.minimum.reduce([distance_point_segment(a[i], a[j], b[j]),
                                  distance_point_segment(b[i], a[j], b[j]),
                                  distance_point_segment(a[j], a[i], b[i]),
                                  distance_point_segment(b[j], a[i], b[i])])
    intersections = ((t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)) | (distances_segments(i, j) < 1e-6)
    s = np.r_[0., np.cumsum(np.linalg.norm(b-a, axis=1))]
    non_locaux = s[droite]-s[gauche] > 32
    i, j = gauche[non_locaux], droite[non_locaux]
    proximite = float(distances_segments(i, j).min()) if len(i) else None
    return {"intersections": int(intersections.sum()),
            "distance_bras_eloignes_px": proximite}


class SortieLimitee:
    def __init__(self, dossier):
        self.dossier = dossier
        self.total = 0

    def ecrire(self, nom, data):
        support = next(p for p in (self.dossier.resolve(), *self.dossier.resolve().parents) if p.exists())
        if (self.total+len(data) > BUDGET_SORTIE or disk_usage(support).free-len(data) < RESERVE):
            raise OSError("Écriture annulée pour préserver l’espace libre.")
        self.dossier.mkdir(parents=True, exist_ok=True)
        (self.dossier/nom).write_bytes(data)
        self.total += len(data)

    def image(self, nom, image):
        flux = BytesIO()
        image.save(flux, format="PNG")
        self.ecrire(nom, flux.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coupe", type=int, default=INDEX+1)
    parser.add_argument("--raw", type=Path, default=Path("0030_9-0569/0030_9-0569.raw"))
    parser.add_argument("--poster", type=Path, default=Path("resultats_andrew_1800/reference_andrew_fig19.jpg"))
    parser.add_argument("--sortie", type=Path)
    parser.add_argument("--bas", nargs=4, type=float, default=[17, 43, 78, 111])
    parser.add_argument("--haut", nargs=4, type=float, default=[27, 62, 95, 134])
    parser.add_argument("--axe-gauche", nargs=2, type=float, default=(231., 338.))
    parser.add_argument("--axe-droit", nargs=2, type=float, default=(663., 260.))
    parser.add_argument("--extremite-interieure", nargs=2, type=float, default=(252., 314.))
    parser.add_argument("--extremite-exterieure", nargs=2, type=float, default=(226., 168.))
    parser.add_argument("--germes-auto", action="store_true", help="Sélectionne les quatre pics par côté.")
    parser.add_argument("--enveloppe", type=float, help="Seuil du corps clair pour le pli le plus extérieur.")
    parser.add_argument("--pointe-exterieure", nargs=2, type=float,
                        help="Repère optionnel au bout du pli extérieur gauche dans la vue recadrée.")
    parser.add_argument("--configuration", nargs=4, metavar=("CARTE", "RIGIDITÉ", "ÉCART", "LISSAGE"),
                        help="Calcule uniquement cette configuration pour une autre coupe.")
    args = parser.parse_args()
    dossier = args.sortie or Path("resultats_andrew_1800/optimisation_spirale")
    if args.sortie is None and args.coupe != INDEX+1:
        dossier = dossier/f"coupe_{args.coupe}"
    sortie = SortieLimitee(dossier)
    axe = Axe(tuple(args.axe_gauche), tuple(args.axe_droit))
    with VolumeRaw(args.raw, ordre="little") as volume:
        gris = normaliser(volume.coupe(args.coupe-1))
    cartes = cartes_reponse(gris)
    grille_gauche, grille_droite = axe.carte("gauche"), axe.carte("droite")
    bas, haut = (amorces_automatiques(axe, cartes["fusion"]) if args.germes_auto
                 else amorces(axe, cartes["fusion"], args.bas, args.haut, 7.))
    enveloppe = prior_exterieur(gris, grille_gauche, args.enveloppe) if args.enveloppe is not None else None
    print(f"Rayons sur le bras bas : {RAYONS[bas]} ; haut : {RAYONS[haut]}", flush=True)
    calculs, lignes = [], []
    if args.configuration:
        nom, *reglages = args.configuration
        if nom not in cartes:
            parser.error(f"Carte inconnue. Choix : {', '.join(cartes)}.")
        configurations = [(nom, *map(float, reglages))]
    else:
        configurations = [(nom, rigidite, separation, lissage)
                          for nom in cartes for rigidite in (1., 3.2, 8.)
                          for separation, lissage in ((7., 0.), (13., 2.), (17., 3.))]
        configurations.append(("fusion", 2.4, 7., 0.))
    for nom, rigidite, separation, lissage in configurations:
        identifiant = f"{nom}_r{rigidite:g}_e{separation:g}_l{lissage:g}"
        debut = perf_counter()
        try:
            arcs = calculer(axe, cartes[nom], bas, haut, rigidite, separation, lissage,
                            grille_gauche, grille_droite, args.extremite_interieure,
                            args.extremite_exterieure, enveloppe, args.pointe_exterieure)
        except ValueError as erreur:
            lignes.append({"variante": identifiant, "erreur": str(erreur)})
            continue
        trace = trace_export(arcs)
        geometrie = controle_geometrie(joindre(arcs))
        calculs.append((identifiant, trace, geometrie, perf_counter()-debut))
    # Ne jamais évaluer une autre coupe contre le tracé d'Andrew de Fiji 1801.
    reference = reference_poster(args.poster, gris.shape[0]) if args.coupe == INDEX+1 else None
    for identifiant, trace, geometrie, temps in calculs:
        mesure = evaluer([trace], reference) if reference is not None else {}
        lignes.append({"variante": identifiant, **mesure, **geometrie, "temps_s": temps})
        score = f"F12={mesure['f_12px_pct']:.1f}" if mesure else "coupe voisine"
        print(identifiant, geometrie, score, flush=True)
    resultat = {"coupe_fiji": args.coupe, "axe": vars(axe),
                "extremite_interieure_vue": args.extremite_interieure,
                "extremite_exterieure_vue": args.extremite_exterieure,
                "germes_auto": args.germes_auto, "enveloppe_seuil": args.enveloppe,
                "pointe_exterieure_vue": args.pointe_exterieure,
                "rayons_bas_px": RAYONS[bas].tolist(),
                "rayons_haut_px": RAYONS[haut].tolist(), "variantes": lignes}
    sortie.ecrire("bilan.json", json.dumps(resultat, ensure_ascii=False, indent=2).encode())
    admissibles = {l["variante"]: l for l in lignes if l.get("intersections") == 0}
    if not admissibles:
        return
    # Classement pour cet essai. La référence ne change aucun tracé ni réglage d'une variante.
    ordre = sorted(admissibles, key=lambda x: -admissibles[x].get("f_12px_pct", 0))
    for nom in ordre[:3]:
        trace = next(t for k, t, *_ in calculs if k == nom)
        sortie.image(f"{nom}.png", superposer(gris, [trace]))
        flux = StringIO()
        writer = csv.writer(flux)
        writer.writerow(["x_raw", "y_raw"])
        writer.writerows(np.round(trace["points_xy"], 3))
        sortie.ecrire(f"{nom}.csv", flux.getvalue().encode())


if __name__ == "__main__":
    main()
