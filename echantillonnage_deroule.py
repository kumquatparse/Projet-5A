"""Rééchantillonnage du RAW sur une surface suivie, une coupe à la fois.

Les lignes de la carte déroulée suivent Z, les colonnes suivent le profil
ordonné. Chaque colonne doit désigner le même passage de la feuille entre
les coupes. Les deux signes de décalage dépendent du sens de parcours XY.
"""
from __future__ import annotations

from functools import lru_cache
from math import ceil, sqrt

import numpy as np
from scipy import ndimage as ndi


def _profil_normal(profil, sigma_tangente):
    xy = np.asarray(profil, dtype=np.float32)
    tangente = np.gradient(xy, axis=0)
    if sigma_tangente > 0:
        tangente = ndi.gaussian_filter1d(tangente, sigma_tangente, axis=0, mode="nearest")
    vitesse = np.linalg.norm(tangente, axis=1)
    unitaire = tangente / np.maximum(vitesse[:, None], 1e-8)
    normale = np.column_stack((-unitaire[:, 1], unitaire[:, 0]))
    # Le jacobien d'une courbe décalée change de signe à un point de rebroussement.
    courbure = np.einsum("ij,ij->i", np.gradient(unitaire, axis=0), normale)
    courbure /= np.maximum(vitesse, 1e-8)
    return normale, courbure, vitesse > 1e-6


def _verifier_budget(octets, budget_mio):
    if not np.isfinite(budget_mio) or budget_mio <= 0:
        raise ValueError("Le budget de mémoire doit être strictement positif.")
    if octets > budget_mio * 1024**2:
        raise MemoryError(f"Les sorties demandent {octets / 1024**2:.1f} Mio. "
                          "Réduire le nombre de coupes, de décalages ou de colonnes.")


def echantillonner_deroule(volume, profils_xy, indices_z, offsets=(-6, -3, 0, 3, 6), *,
                           pas_colonnes=1, valides=None, lire_coupe=None,
                           sigma_tangente=1.5, jacobien_min=.2, normale_3d=False,
                           rapport_z_xy=1., budget_mio=256):
    """Échantillonne aux décalages indiqués en px, par interpolation du RAW.

    Le résultat contient `plans` (float32, offset × z × colonne), `validite`
    (même forme), `offsets_px`, `indices_z` (base 0) et `indices_colonnes`.
    Les échantillons hors image, invalidés par le suivi, ou au-delà d'un
    rebroussement de la courbe décalée sont NaN. `valides` peut exclure une
    coupe entière (Z,) ou des positions individuelles (Z,S). `lire_coupe`
    remplace facultativement volume.coupe pour employer une autre intensité.

    `normale_3d` inclut la variation de la surface le long de Z. Le facteur
    `rapport_z_xy` est l'espacement axial divisé par l'espacement latéral.
    Dans ce mode, au plus quatre coupes sources sont conservées en cache.
    """
    profils = np.asarray(profils_xy)
    z = np.asarray(indices_z)
    decalages = np.asarray(offsets, dtype=np.float32)
    nz_volume, hauteur, largeur = volume.forme
    if profils.ndim != 3 or profils.shape[1] < 3 or profils.shape[2] != 2:
        raise ValueError("Les profils XY doivent avoir la forme (Z, S, 2), S >= 3.")
    nz, ns = profils.shape[:2]
    if (not nz or z.shape != (nz,) or not np.issubdtype(z.dtype, np.integer) or
            np.any(z < 0) or np.any(z >= nz_volume)):
        raise ValueError("Il faut un indice RAW entier et valide pour chaque profil.")
    z = z.astype(np.intp, copy=False)
    if np.any(np.diff(z) <= 0):
        raise ValueError("Les indices RAW doivent être strictement croissants.")
    if (decalages.ndim != 1 or not len(decalages) or not np.isfinite(decalages).all() or
            len(np.unique(decalages)) != len(decalages)):
        raise ValueError("Spécifier des décalages distincts et finis.")
    if not isinstance(pas_colonnes, (int, np.integer)) or pas_colonnes < 1:
        raise ValueError("Le pas des colonnes doit être un entier positif.")
    if not np.isfinite(sigma_tangente) or sigma_tangente < 0:
        raise ValueError("Le lissage de la tangente doit être fini et positif ou nul.")
    if not np.isfinite(jacobien_min) or not 0 <= jacobien_min <= 1:
        raise ValueError("Le jacobien minimal doit être compris entre 0 et 1.")
    if not np.isfinite(rapport_z_xy) or rapport_z_xy <= 0:
        raise ValueError("Le rapport d'espacement axial doit être strictement positif.")
    masque = None if valides is None else np.asarray(valides, dtype=bool)
    if masque is not None and masque.shape not in {(nz,), (nz, ns)}:
        raise ValueError("Le masque de suivi doit avoir la forme (Z,) ou (Z, S).")
    colonnes = np.arange(0, ns, pas_colonnes, dtype=np.intp)
    forme = (len(decalages), nz, len(colonnes))
    _verifier_budget(5 * int(np.prod(forme, dtype=np.int64)), budget_mio)
    plans = np.full(forme, np.nan, dtype=np.float32)
    validite = np.zeros(forme, dtype=bool)
    lire = volume.coupe if lire_coupe is None else lire_coupe

    @lru_cache(maxsize=4 if normale_3d else 0)
    def source(index):
        image = np.asarray(lire(index))
        if image.shape != (hauteur, largeur):
            raise ValueError(f"Dimensions inattendues pour la coupe {index}.")
        return image

    def bilineaire(image, y, x):
        return ndi.map_coordinates(image, [y, x], output=np.float32,
                                   order=1, prefilter=False, mode="nearest")

    for ligne, index in enumerate(z):
        if masque is not None and not np.any(masque[ligne]):
            continue
        nxy, k, stable = _profil_normal(profils[ligne], sigma_tangente)
        nxy, k, stable = nxy[colonnes], k[colonnes], stable[colonnes]
        if masque is not None:
            stable &= masque[ligne] if masque.ndim == 1 else masque[ligne, colonnes]
        coord = profils[ligne, colonnes]
        nz_px = None
        if normale_3d and nz > 1:
            i, j = max(0, ligne - 1), min(nz - 1, ligne + 1)
            derivee_z = (profils[j, colonnes] - profils[i, colonnes]) / ((z[j] - z[i]) * rapport_z_xy)
            composante_z = -np.einsum("ij,ij->i", nxy, derivee_z)
            norme = np.sqrt(1 + composante_z**2)
            nxy = nxy / norme[:, None]
            nz_px = composante_z / (norme * rapport_z_xy)
        image = source(int(index)) if nz_px is None else None
        for plan, d in enumerate(decalages):
            xy = coord + d * nxy
            abscisse, ordonnee = xy.T
            bon = (stable & np.isfinite(xy).all(axis=1) & (1 - d*k >= jacobien_min) &
                   (abscisse >= 0) & (abscisse <= largeur - 1) &
                   (ordonnee >= 0) & (ordonnee <= hauteur - 1))
            profondeur = None if nz_px is None else index + d * nz_px
            if profondeur is not None:
                bon &= np.isfinite(profondeur) & (profondeur >= 0) & (profondeur <= nz_volume - 1)
            c = np.flatnonzero(bon)
            if not len(c):
                continue
            if profondeur is None:
                intensite = bilineaire(image, ordonnee[c], abscisse[c])
            else:
                p = profondeur[c]
                bas = np.floor(p).astype(np.intp)
                haut = np.minimum(bas + 1, nz_volume - 1)
                poids = p - bas
                intensite = np.zeros(len(c), dtype=np.float32)
                for demandes, coefficients in ((bas, 1 - poids), (haut, poids)):
                    for q in np.unique(demandes[coefficients > 0]):
                        sel = (demandes == q) & (coefficients > 0)
                        intensite[sel] += coefficients[sel] * bilineaire(
                            source(int(q)), ordonnee[c[sel]], abscisse[c[sel]])
            fini = np.isfinite(intensite)
            plans[plan, ligne, c[fini]] = intensite[fini]
            validite[plan, ligne, c[fini]] = True
    return {"plans": plans, "validite": validite, "offsets_px": decalages, "indices_z": z,
            "indices_colonnes": colonnes, "normale_3d": bool(normale_3d)}


def noter_deroule(resultat, *, marge_colonnes=12, max_pixels=400_000):
    """Compare la couverture et le contraste local, à titre de diagnostic.

    Le classement combine détail dans deux directions, contraste local et
    couverture des pixels. C'est un indicateur d'image, pas une mesure de
    lisibilité d'inscriptions. Les deux signes sont classés séparément.
    """
    plans, validite = resultat["plans"], resultat["validite"]
    if not isinstance(max_pixels, (int, np.integer)) or max_pixels < 16:
        raise ValueError("Le budget de notation doit être au moins de 16 pixels.")
    if not isinstance(marge_colonnes, (int, np.integer)) or marge_colonnes < 0:
        raise ValueError("La marge de notation doit être un entier positif ou nul.")
    marge = min(marge_colonnes, max(0, (plans.shape[2] - 8) // 2))
    vue = slice(marge, -marge if marge else None)
    pas = max(1, ceil(sqrt(plans.shape[1]*plans.shape[2] / max_pixels)))
    mesures = []
    for i, d in enumerate(resultat["offsets_px"]):
        a = plans[i, ::pas, vue][:, ::pas]
        masque = validite[i, ::pas, vue][:, ::pas] & np.isfinite(a)
        couverture = float(masque.mean())
        bilan = {"indice": i, "offset_px": float(d), "couverture": couverture,
                 "contraste_local_p80": None, "detail_s_p80": None, "detail_z_p80": None,
                 "score_image": None}
        if np.count_nonzero(masque) >= 8:
            bas, haut = np.percentile(a[masque], [1, 99])
            x = np.where(masque, np.clip(a, bas, haut), 0)
            poids = ndi.gaussian_filter(masque.astype(np.float32), 2)
            fond = ndi.gaussian_filter(x, 2) / np.maximum(poids, 1e-6)
            residu = x-fond
            coeur = masque & (poids > .65)
            if coeur.any():
                contraste = float(np.percentile(np.abs(residu[coeur]), 80))
                details = []
                for axe in (1, 0):
                    voisins = np.take(coeur, range(coeur.shape[axe] - 1), axis=axe) & np.take(
                        coeur, range(1, coeur.shape[axe]), axis=axe)
                    val = np.abs(np.diff(residu, axis=axe))[voisins]
                    details.append(float(np.percentile(val, 80)) if len(val) else None)
                disponible = [v for v in details if v is not None]
                detail = (sqrt(details[0]*details[1]) if len(disponible) == 2 else
                          (disponible[0] if disponible else 0.))
                bilan.update(contraste_local_p80=contraste, detail_s_p80=details[0],
                             detail_z_p80=details[1], score_image=couverture*(contraste+detail))
        mesures.append(bilan)

    def meilleur(signe):
        candidats = [m for m in mesures if m["offset_px"]*signe > 0 and m["score_image"] is not None]
        return max(candidats, key=lambda m: m["score_image"])["indice"] if candidats else None

    return {"mesures": mesures, "meilleur_negatif": meilleur(-1), "meilleur_positif": meilleur(1),
            "pas_evaluation_px": pas}


def extraire_faces_adaptatives(resultat, *, sigma_z=3., sigma_s=6., recul_px=.5,
                              confiance_min=0., budget_mio=256):
    """Cherche deux interfaces sombre/clair de part et d'autre du profil.

    Le métal est supposé plus clair que son voisinage. Les transitions sont
    comparées après régularisation dans le plan (z,s), puis chacune des deux
    profondeurs retenues est elle-même régularisée et rééchantillonnée entre
    les décalages fournis. `recul_px` place l'échantillon un peu dans le métal.
    Si un côté est inconnu, les intensités y restent NaN. La confiance relative
    compare la transition choisie à la meilleure alternative du même côté.
    """
    a, m = resultat["plans"], resultat["validite"]
    offsets = np.asarray(resultat["offsets_px"], dtype=np.float32)
    ordre = np.argsort(offsets)
    sigmas = (sigma_z, sigma_s)
    if not np.all(np.isfinite([*sigmas, recul_px, confiance_min])):
        raise ValueError("Les réglages des faces doivent être finis.")
    if min(*sigmas, recul_px) < 0 or not 0 <= confiance_min <= 1:
        raise ValueError("Lissage et recul positifs, confiance minimale de 0 à 1.")
    forme = a.shape[1:]
    # Deux sorties plus huit tableaux de travail au maximum pendant un scan.
    _verifier_budget(int(np.prod(forme, dtype=np.int64))*64, budget_mio)
    surfaces = np.full((2, *forme), np.nan, np.float32)
    profondeurs = np.full_like(surfaces, np.nan)
    confiance = np.zeros_like(surfaces)
    validite = np.zeros((2, *forme), bool)
    for face, signe in enumerate((-1, 1)):
        meme_face = ordre[offsets[ordre]*signe >= 0]
        if len(meme_face) < 2:
            continue
        premier = np.zeros(forme, np.float32)
        second = np.zeros_like(premier)
        profondeur = np.zeros_like(premier)
        for i, j in zip(meme_face[:-1], meme_face[1:]):
            valides = m[i] & m[j]
            gradient = np.where(valides, a[i]-a[j], 0)
            gradient *= signe / (offsets[j]-offsets[i])
            poids = ndi.gaussian_filter(valides.astype(np.float32), sigmas)
            contraste = ndi.gaussian_filter(gradient, sigmas) / np.maximum(poids, 1e-8)
            contraste[~(valides & (poids >= .5))] = 0.
            meilleur = contraste > premier
            second = np.where(meilleur, premier, np.maximum(second, contraste))
            premier[meilleur] = contraste[meilleur]
            profondeur[meilleur] = (offsets[i]+offsets[j])*.5
        present = premier > 0
        certitude = (premier-second) / np.maximum(premier, 1e-8)
        poids = np.where(present, premier * (.2 + .8*np.clip(certitude, 0, 1)), 0)
        normalisation = ndi.gaussian_filter(poids, sigmas)
        d = ndi.gaussian_filter(profondeur * poids, sigmas) / np.maximum(normalisation, 1e-8)
        d = np.clip(d - signe*recul_px, offsets[meme_face[0]], offsets[meme_face[-1]])
        calibrable = present & (certitude >= confiance_min)
        for i, j in zip(meme_face[:-1], meme_face[1:]):
            sel = calibrable & m[i] & m[j] & (d >= offsets[i]) & (d <= offsets[j])
            t = (d[sel] - offsets[i]) / (offsets[j]-offsets[i])
            surfaces[face, sel] = a[i, sel]*(1 - t) + a[j, sel]*t
            profondeurs[face, sel] = d[sel]
            confiance[face, sel] = certitude[sel]
            validite[face, sel] = True
    return {"plans": surfaces, "validite": validite, "offsets_adaptatifs_px": profondeurs,
            "confiance": confiance, "faces": ("negative", "positive"),
            "indices_z": resultat["indices_z"], "indices_colonnes": resultat["indices_colonnes"]}
