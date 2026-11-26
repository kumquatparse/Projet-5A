"""Suivi causal n-1 vers n des lignes observées dans des coupes successives.

Le flux optique recale la coupe précédente. Son résultat guide un seuillage
plus sensible dans un couloir limité, sans remplacer l'évidence de l'image n.
Les raccords de Bézier de suivi_couches.py ne sont jamais propagés ici.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.registration import optical_flow_tvl1
from skimage.transform import resize


@dataclass
class EtatSuivi:
    gris: np.ndarray
    squelette: np.ndarray
    confiance: np.ndarray
    age: np.ndarray


def initialiser_etat(resultat):
    squelette = resultat["squelette"].copy()
    return EtatSuivi(resultat["gris"].copy(), squelette,
                     squelette.astype(np.float32), np.zeros(squelette.shape, np.uint16))


def estimer_recalage(courante, precedente, reduction=2):
    """Flux inverse : au pixel n (y,x), lire n-1 en (y+v,x+u).

    Un second flux permet de contrôler la cohérence aller-retour. Les amplitudes
    sont remises en pixels pleine résolution, y compris pour les tailles impaires.
    """
    if courante.shape != precedente.shape or courante.ndim != 2:
        raise ValueError("Les deux coupes doivent avoir la même forme 2D.")
    if not isinstance(reduction, int) or reduction < 1:
        raise ValueError("La réduction du flux doit être un entier positif.")
    forme = tuple(max(1, int(np.ceil(v/reduction))) for v in courante.shape)
    a = resize(ndi.gaussian_filter(courante, 1), forme, anti_aliasing=True,
               preserve_range=True).astype(np.float32)
    b = resize(ndi.gaussian_filter(precedente, 1), forme, anti_aliasing=True,
               preserve_range=True).astype(np.float32)
    options = dict(num_warp=5, num_iter=10, prefilter=True)
    retour = optical_flow_tvl1(a, b, **options)
    aller = optical_flow_tvl1(b, a, **options)
    def agrandir(flux):
        return np.array([resize(composante, courante.shape, preserve_range=True)
                         *courante.shape[k]/forme[k] for k, composante in enumerate(flux)],
                        dtype=np.float32)
    return agrandir(retour), agrandir(aller)


def deplacer(carte, coordonnees, ordre=1):
    return ndi.map_coordinates(carte, coordonnees, order=ordre, mode="constant", cval=0)


def suivre_coupe(resultat, precedent=None, couloir=3.0, memoire=5,
                 deplacement_max=6.0, flux_imposes=None):
    """Ajoute à la détection n les régions faibles soutenues par n-1.

    Les pixels ajoutés doivent encore dépasser 0,3 fois le seuil bas de n.
    Une composante est amorcée par un pixel détecté indépendamment dans n, ou
    soutenu par n-1 dépassant 0,15 fois le seuil haut. Les ajouts ont un âge limité et une
    confiance décroissante ; une observation indépendante les réinitialise.
    """
    if not np.isfinite(couloir) or couloir <= 0:
        raise ValueError("Le couloir z doit être strictement positif et fini.")
    if not isinstance(memoire, (int, np.integer)) or not 1 <= memoire <= 65534:
        raise ValueError("La mémoire z doit être un entier entre 1 et 65534.")
    if not np.isfinite(deplacement_max) or deplacement_max <= 0:
        raise ValueError("Le déplacement maximal doit être strictement positif et fini.")

    gris, reponse = resultat["gris"], resultat["reponse"]
    observe = resultat["masque"].copy()
    trace_observe = resultat["squelette"].copy()
    forme = gris.shape
    prior = np.zeros(forme, np.float32)
    fiabilite = np.zeros(forme, np.float32)
    age_transporte = np.zeros(forme, np.uint16)
    retour = np.zeros((2, *forme), np.float32)
    erreur_ar = np.zeros(forme, np.float32)
    admissible = np.zeros(forme, bool)
    masque = observe.copy()
    exploitable = (precedent is not None and precedent.squelette.any()
                  and np.ptp(gris) > 0 and reponse.max() > 0
                  and resultat["seuil_haut"] > 0)
    if precedent is not None and precedent.gris.shape != forme:
        raise ValueError("La taille de la coupe précédente a changé.")

    if exploitable:
        if flux_imposes is None:
            retour, aller = estimer_recalage(gris, precedent.gris)
        else:
            retour, aller = [np.asarray(f, np.float32) for f in flux_imposes]
            if retour.shape != (2, *forme) or aller.shape != retour.shape:
                raise ValueError("Chaque flux imposé doit avoir la forme (2, Y, X).")
            if not np.isfinite(retour).all() or not np.isfinite(aller).all():
                raise ValueError("Les flux imposés doivent être finis.")
        grille = np.indices(forme, dtype=np.float32)
        coords = grille + retour
        valide = ((coords[0] >= 0) & (coords[0] <= forme[0]-1)
                  & (coords[1] >= 0) & (coords[1] <= forme[1]-1))
        erreur_ar = np.hypot(retour[0]+deplacer(aller[0], coords),
                              retour[1]+deplacer(aller[1], coords))
        mouvement = np.hypot(retour[0], retour[1])
        image_recalee = deplacer(precedent.gris, coords)
        # Une différence brute rejetterait précisément les lignes qui pâlissent.
        # La corrélation locale normalisée tolère ce changement de contraste,
        # tout en refusant les zones sans texture ou de structure incompatible.
        moyenne_n = ndi.gaussian_filter(gris, 4)
        moyenne_p = ndi.gaussian_filter(image_recalee, 4)
        variance_n = np.maximum(ndi.gaussian_filter(gris*gris, 4)-moyenne_n**2, 0)
        variance_p = np.maximum(ndi.gaussian_filter(image_recalee**2, 4)-moyenne_p**2, 0)
        covariance = ndi.gaussian_filter(gris*image_recalee, 4)-moyenne_n*moyenne_p
        correlation = covariance/np.sqrt(np.maximum(variance_n*variance_p, 1e-12))
        correlation[(variance_n < 1e-6) | (variance_p < 1e-6)] = 0
        accord_image = np.clip((correlation-0.15)/0.7, 0, 1)
        fiabilite = (np.exp(-0.5*(erreur_ar/1.5)**2)*accord_image).astype(np.float32)
        fiabilite *= valide & (mouvement <= deplacement_max) & (erreur_ar <= 2.5)

        distances, proches = ndi.distance_transform_edt(~precedent.squelette, return_indices=True)
        tube = precedent.confiance[tuple(proches)]*np.exp(-0.5*(distances/max(couloir/2, .5))**2)
        tube[distances > couloir] = 0
        prior = (deplacer(tube, coords)*fiabilite*0.85).astype(np.float32)
        age_transporte = deplacer(precedent.age[tuple(proches)].astype(np.float32), coords,
                                  ordre=0).astype(np.uint16)
        prior[age_transporte >= memoire] = 0
        bas, haut = resultat["seuil_bas"], resultat["seuil_haut"]
        admissible = (prior >= 0.25) & (reponse > 0.3*bas)
        support = (reponse > bas) | admissible
        seuil_amorce = max(0.15*haut, 0.3*bas)
        germes = observe | ((prior >= 0.45) & (reponse > seuil_amorce))
        # L'étiquetage en huit voisins prolonge les régions faibles sans
        # propagation itérative lente et sans recopier un masque absent de n.
        labels, nombre = ndi.label(support, np.ones((3, 3)))
        garder = np.bincount(labels[germes], minlength=nombre+1) > 0
        garder[0] = False
        masque |= garder[labels] & admissible

    trace = skeletonize(masque)
    confiance = np.zeros(forme, np.float32)
    age = np.zeros(forme, np.uint16)
    if trace_observe.any():
        d_obs = ndi.distance_transform_edt(~trace_observe)
        ancre = trace & ((d_obs <= 2) | observe)
    else:
        ancre = np.zeros(forme, bool)
    dependants = trace & ~ancre
    confiance[ancre] = 1
    confiance[dependants] = prior[dependants]
    age[dependants] = age_transporte[dependants]+1
    # Aucune ligne sans confiance ne sert de source à la coupe suivante.
    source_suivante = trace & (confiance > 0)
    recupere = trace & ~observe
    bilan = {
        "reference_n_moins_1_disponible": precedent is not None,
        "recalage_exploitable": bool(exploitable), "couloir_px": float(couloir),
        "memoire_max_coupes": int(memoire), "deplacement_max_px": float(deplacement_max),
        "pixels_squelette_independant": int(trace_observe.sum()),
        "pixels_squelette_suivi": int(trace.sum()),
        "pixels_squelette_recuperes": int(recupere.sum()),
        "pixels_masque_ajoutes": int((masque & ~observe).sum()),
        "fragments_independants": int(ndi.label(trace_observe, np.ones((3, 3)))[1]),
        "fragments_suivis": int(ndi.label(trace, np.ones((3, 3)))[1]),
        "age_max_propage": int(age[source_suivante].max()) if source_suivante.any() else 0,
        "note": "Le vert est soutenu par n-1 et par un signal faible de n ; ce n'est pas une vérité terrain.",
    }
    if exploitable and precedent.squelette.any():
        zone = prior > 0
        bilan["deplacement_median_zone_prior_px"] = float(np.median(np.hypot(*retour)[zone])) if zone.any() else None
    resultat.update({
        "masque_independant": observe, "squelette_independant": trace_observe,
        "masque": masque, "squelette": trace,
        "squelette_suivi_z": trace, "squelette_recupere_z": recupere,
        "prior_z": prior, "fiabilite_recalage_z": fiabilite,
        "flux_retour_z": retour, "erreur_aller_retour_z": erreur_ar,
        "bilan_suivi_z": bilan,
    })
    return EtatSuivi(gris.copy(), source_suivante, confiance, age)


def enregistrer_suivi_z(resultat, dossier: Path):
    dossier.mkdir(parents=True, exist_ok=True)
    for nom, cle in [("squelette_independant", "squelette_independant"),
                     ("squelette_suivi_z", "squelette_suivi_z"),
                     ("lignes_recuperees_z", "squelette_recupere_z"),
                     ("prior_n_moins_1", "prior_z")]:
        Image.fromarray(np.uint8(np.clip(resultat[cle], 0, 1)*255)).save(dossier/f"{nom}.png")
    base = np.repeat(np.rint(resultat["gris"]*255).astype(np.uint8)[..., None], 3, axis=2)
    observe_affiche = resultat.get("squelette_observe_affichage_z", resultat["squelette_independant"])
    base[ndi.binary_dilation(observe_affiche)] = (255, 50, 50)
    base[ndi.binary_dilation(resultat["squelette_recupere_z"])] = (0, 255, 80)
    Image.fromarray(base).save(dossier/"superposition_suivi_z.png")
    np.savez_compressed(dossier/"recalage_z.npz", flux_retour_y_x=resultat["flux_retour_z"],
                        fiabilite=resultat["fiabilite_recalage_z"],
                        erreur_aller_retour=resultat["erreur_aller_retour_z"])
    (dossier/"bilan_suivi_z.json").write_text(
        json.dumps(resultat["bilan_suivi_z"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
