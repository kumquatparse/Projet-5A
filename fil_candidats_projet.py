"""Détection de traversées du rouleau sur plusieurs longueurs d'observation.

L'estimation utilise uniquement l'image de la coupe. Les repères de King ne
servent pas à déterminer l'axe, les bandes ou le seuil de détection.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from fil_unique import _estimer_axe
from segmentation_guidee import echantillonner


FRACTIONS_FENETRE = (.33, .43, .60, .76, 1.)
PENTES = np.linspace(-.33, .33, 15)
PROMINENCE_RELATIVE = .064


def estimer_geometrie_multifenetre(reponse, separation, carte_contraste=None):
    """Estime un axe et des traversées à partir des crêtes de la coupe.

    Une feuille déformée peut avoir des traversées proches mais de pentes
    différentes. Les fenêtres courtes préservent les traces visibles sur
    une courte longueur, les longues imposent un contexte axial plus large.
    L'estimation conserve le nombre pair demandé par le solveur de spirale.
    """
    if carte_contraste is None:
        raise ValueError("La géométrie multifenêtre nécessite la carte de contraste de la coupe.")
    centre, tangente, normale, demi_longueur, demi_fenetre, direction, rayons = _estimer_axe(reponse)
    profils = []
    for fraction in FRACTIONS_FENETRE:
        abscisses = np.linspace(-fraction*demi_fenetre, fraction*demi_fenetre, 41)
        grille = (centre + abscisses[:, None, None]*direction
                  + rayons[None, :, None]*normale)
        deplacement = abscisses[:, None, None]*normale
        inclines = []
        for pente in PENTES:
            incline = grille + pente*deplacement
            cretes = echantillonner(reponse, incline).mean(axis=0)
            contraste = echantillonner(carte_contraste, incline).mean(axis=0)
            inclines.append(cretes + .27*contraste)
        local = ndi.gaussian_filter1d(np.max(inclines, axis=0), 1)
        profils.append((local-local.min())/max(float(np.ptp(local)), 1e-8))
    profil = np.mean(profils, axis=0)
    amplitude = float(np.ptp(profil))
    pics, infos = find_peaks(profil, distance=max(6, round(1.2*separation)),
                            prominence=PROMINENCE_RELATIVE*amplitude)
    if len(pics) % 2:
        pics = np.delete(pics, int(np.argmin(infos["prominences"])))
    if not 2 <= len(pics) <= 16:
        raise ValueError(f"Nombre de traversées insuffisant ou ambigu : {len(pics)}.")
    bandes = rayons[pics]
    milieu = .5*(bandes[len(bandes)//2-1]+bandes[len(bandes)//2])
    centre += milieu*normale
    return centre, tangente, normale, demi_longueur, bandes-milieu
