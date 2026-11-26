"""Frangi 2D d'après ImageJ Ops 2.2.0, avec les paramètres du document fourni.

Portage du calcul de DefaultFrangi (ImageJ2, BSD-2-Clause ; voir licenses/).
Source : https://github.com/imagej/imagej-ops/blob/imagej-ops-2.2.0/src/main/java/net/imagej/ops/filter/vesselness/DefaultFrangi.java

Le lissage est réalisé en flottant par SciPy. Il ne revendique pas une égalité
bit à bit avec les noyaux et arrondis de FIJI. Aucun étalonnage 3D n'est inféré.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def frangi_imagej_2d(image, echelles=(2, 5), spacing_xy=(1., 1.),
                    gauss=True, lignes_sombres=False, *, beta=.5, c=15.):
    """Réponses par échelle, puis maximum pixel à pixel (choix du projet).

    Les intensités d'entrée sont conservées. Le paramètre c dépend de leur
    unité. Les valeurs par défaut beta=0,5 et c=15 reproduisent le noyau
    ImageJ d'origine. spacing_xy suit l'ordre X,Y de FIJI.
    Chaque échelle est à la fois le sigma gaussien et le pas des différences
    finies, comme dans la commande FrangiVesselness du projet ImageJ Ops.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 3 and image.shape[-1] in (3, 4):
        image = image[..., :3] @ np.array([.2126, .7152, .0722])
    if image.ndim != 2 or min(image.shape) < 3 or not np.isfinite(image).all():
        raise ValueError("Frangi attend une image 2D finie d'au moins 3 x 3 pixels.")
    echelles = tuple(echelles)
    if (not echelles or any(isinstance(s, (bool, np.bool_)) or
                           not np.isfinite(s) or int(s) != s or s <= 0 for s in echelles)):
        raise ValueError("Les échelles ImageJ doivent être des entiers strictement positifs.")
    if len(set(echelles)) != len(echelles):
        raise ValueError("Les échelles doivent être distinctes.")
    spacing = np.asarray(spacing_xy, dtype=float)
    if spacing.shape != (2,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("spacing_xy attend deux distances positives finies, dans l'ordre X,Y.")
    if not isinstance(gauss, (bool, np.bool_)):
        raise ValueError("L'option gauss doit être booléenne.")
    if not np.isfinite([beta, c]).all() or beta <= 0 or c <= 0:
        raise ValueError("beta et c doivent être strictement positifs et finis.")
    if lignes_sombres:
        image = -image
    sy, sx = image.shape
    cartes = {}
    for valeur in echelles:
        s = int(valeur)
        travail = ndi.gaussian_filter(image, s, mode="mirror", truncate=3.) if gauss else image
        # Boundary.SINGLE du noyau ImageJ : miroir sans répéter le bord.
        p = np.pad(travail, s, mode="reflect")
        centre = p[s:s+sy, s:s+sx]
        hxx = (p[s:s+sy, 2*s:2*s+sx]-2*centre+p[s:s+sy, :sx])/(2*(s*spacing[0])**2)
        hyy = (p[2*s:2*s+sy, s:s+sx]-2*centre+p[:sy, s:s+sx])/(2*(s*spacing[1])**2)
        # Ce terme diagonal reproduit le calcul de DefaultFrangi, et non
        # le stencil classique à quatre points d'une autre implémentation.
        hxy = (p[2*s:2*s+sy, 2*s:2*s+sx]-2*centre+p[:sy, :sx])/(2*s*s*np.sum(spacing**2))
        delta = np.hypot(hxx-hyy, 2*hxy)
        a, b = .5*(hxx+hyy-delta), .5*(hxx+hyy+delta)
        premier = np.abs(a) <= np.abs(b)
        l1, l2 = np.where(premier, a, b), np.where(premier, b, a)
        reponse = np.zeros(image.shape, dtype=np.float64)
        bon = l2 < 0
        rb = np.divide(np.abs(l1), np.abs(l2), out=np.zeros_like(l1), where=bon)
        norme2 = hxx*hxx+hyy*hyy+2*hxy*hxy
        reponse[bon] = np.exp(-(rb[bon]**2)/(2*beta**2))*(-np.expm1(-norme2[bon]/(2*c**2)))
        cartes[s] = reponse.astype(np.float32)
    maximum = np.maximum.reduce(list(cartes.values()))
    return maximum, cartes
