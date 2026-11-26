"""Propage un profil ouvert dans le RAW, à abscisse curviligne constante."""
from __future__ import annotations

import csv
import ctypes
from dataclasses import dataclass
from pathlib import Path
from shutil import disk_usage
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from volume_raw import VolumeRaw


MIO = 1024**2
GIO = 1024**3
ESPACE_RESERVE = 11 * GIO
RAM_RESERVEE = 1536 * MIO
RAYON_MODELE = 9


class _MemoireWindows(ctypes.Structure):
    _fields_ = [("taille", ctypes.c_uint32), ("charge", ctypes.c_uint32)] + [
        (nom, ctypes.c_uint64) for nom in (
            "physique", "disponible", "page", "page_dispo", "virtuelle", "virtuelle_dispo", "reserve")]


class _ProcessusWindows(ctypes.Structure):
    _fields_ = [("taille", ctypes.c_uint32), ("defauts", ctypes.c_uint32)] + [
        (nom, ctypes.c_size_t) for nom in (
            "pic_ram", "ram", "pic_pagine", "pagine", "pic_non_pagine", "non_pagine", "page", "pic_page")]


def ressources(dossier):
    dossier = Path(dossier).resolve()
    support = next(p for p in (dossier, *dossier.parents) if p.exists())
    stats = {"disque_octets": disk_usage(support).free}
    if sys.platform == "win32":
        etat = _MemoireWindows()
        etat.taille = ctypes.sizeof(etat)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(etat)):
            raise OSError("État de la mémoire Windows inaccessible.")
        stats["ram_disponible_octets"] = etat.disponible
        processus = _ProcessusWindows()
        processus.taille = ctypes.sizeof(processus)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(processus), processus.taille):
            stats["pic_ram_processus_octets"] = processus.pic_ram
    return stats


def verifier_ressources(dossier, ecriture=0, futur_ram=0):
    stats = ressources(dossier)
    if stats["disque_octets"]-ecriture < ESPACE_RESERVE:
        raise OSError("Marge disque insuffisante pour continuer.")
    if stats.get("ram_disponible_octets", float("inf"))-futur_ram < RAM_RESERVEE:
        raise MemoryError("Calcul suspendu pour préserver 1,5 Gio de RAM disponible sous Windows.")
    return stats


class LectureTranches:
    """Même format que VolumeRaw, un seul tampon uint16 par lecture."""

    def __init__(self, chemin):
        with VolumeRaw(chemin, ordre="little") as validation:
            self.forme = validation.forme
            self.dtype = np.dtype(validation.metadonnees["type_pixels"]).newbyteorder("<")
        self.flux = Path(chemin).open("rb")
        self.taille_coupe = self.forme[1]*self.forme[2]

    def coupe(self, index):
        if not 0 <= index < self.forme[0]:
            raise IndexError(f"Index RAW hors volume : {index}.")
        self.flux.seek(int(index)*self.taille_coupe*self.dtype.itemsize)
        pixels = np.fromfile(self.flux, dtype=self.dtype, count=self.taille_coupe)
        if len(pixels) != self.taille_coupe:
            raise OSError(f"Lecture incomplète de la coupe {index+1}.")
        return pixels.reshape(self.forme[1:])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.flux.close()


@dataclass(frozen=True)
class Reglage:
    mode: str
    rayon: int = 7
    lissage_s: float = 3.0
    mise_a_jour: float = .22
    poids_deplacement: float = .025


REGLAGES = {
    "fixe": Reglage("fixe"),
    "crete": Reglage("crete", 7, 3.0, .22, .035),
    "correlation": Reglage("correlation", 7, 3.5, .27, .023),
    "hybride": Reglage("hybride", 7, 3.5, .20, .026),
    "hybride_affine": Reglage("hybride_affine", 7, 3.8, .20, .033),
    "hybride_pose": Reglage("hybride_pose", 7, 4.3, .22, .026),
    "hybride_souple": Reglage("hybride", 9, 4.3, .24, .015),
    "hybride_stable": Reglage("hybride", 6, 4.8, .15, .041),
}


def profil_csv(chemin, pas):
    with Path(chemin).open(newline="", encoding="utf-8-sig") as fichier:
        lignes = csv.DictReader(fichier)
        points = np.array([(float(p["x_raw"]), float(p["y_raw"])) for p in lignes])
    if len(points) < 10 or not np.isfinite(points).all():
        raise ValueError("Profil ordonné x_raw, y_raw incomplet.")
    longueur = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    s = np.linspace(0, longueur[-1], int(np.ceil(longueur[-1]/pas))+1)
    profil = np.column_stack([np.interp(s, longueur, p) for p in points.T])
    return profil.astype(np.float32), s.astype(np.float32)


def normales(profil):
    tangent = np.gradient(ndi.gaussian_filter1d(profil, 1.35, axis=0, mode="nearest"), axis=0)
    norme = np.linalg.norm(tangent, axis=1)
    signe = np.array([-1, 1], dtype=np.float32)
    return tangent[:, ::-1]*signe/np.maximum(norme, 1e-5)[:, None]


def echantillons(image, profil, offsets):
    xy = profil[:, None]+normales(profil)[:, None]*np.asarray(offsets, dtype=np.float32)[None, :, None]
    valeurs = ndi.map_coordinates(image, [xy[..., 1], xy[..., 0]], output=np.float32,
                                  order=1, mode="constant", cval=0, prefilter=False)
    return ndi.gaussian_filter(valeurs, (.8, .65), mode="nearest")


def ecart_non_local(profil, s, portee=24.):
    paires = cKDTree(profil).query_pairs(portee, output_type="ndarray")
    i, j = paires.T
    garde = s[j]-s[i] > 32
    i, j = i[garde], j[garde]
    minima = np.full(len(s), portee, np.float32)
    distances = np.linalg.norm(profil[j]-profil[i], axis=1)
    np.minimum.at(minima, i, distances)
    np.minimum.at(minima, j, distances)
    return minima


def segments_croises(profil):
    """Indices des segments qui s'intersectent, excluant les voisins immédiats."""
    a = profil[:-1]
    v = np.diff(profil, axis=0)
    longueurs = np.linalg.norm(v, axis=1)
    i, j = cKDTree(a+.5*v).query_pairs(float(longueurs.max())+1e-5, output_type="ndarray").T
    non_voisins = j-i > 1
    i, j = i[non_voisins], j[non_voisins]
    delta = a[j]-a[i]
    def produit(u, w):
        return u[:,0]*w[:,1]-u[:,1]*w[:,0]
    det = produit(v[i],v[j])
    normal = np.abs(det) > 1e-7
    t = np.divide(produit(delta,v[j]),det,out=np.full_like(det,-1),where=normal)
    u = np.divide(produit(delta,v[i]),det,out=np.full_like(det,-1),where=normal)
    croise = (0 <= t) & (t <= 1) & (0 <= u) & (u <= 1)
    colineaire = ~normal & (np.abs(produit(delta,v[i])) <= 1e-6)
    if colineaire.any():
        directions = v[i[colineaire]]
        carre = np.sum(directions**2,axis=1)
        ta = np.sum(delta[colineaire]*directions,axis=1)/np.maximum(carre,1e-9)
        tb = np.sum((delta[colineaire]+v[j[colineaire]])*directions,axis=1)/np.maximum(carre,1e-9)
        croise[colineaire] = (np.minimum(ta,tb) <= 1) & (np.maximum(ta,tb) >= 0)
    return np.column_stack([i[croise],j[croise]])


def diagnostic_geometrique(profil, precedent, s):
    pas = np.linalg.norm(np.diff(profil, axis=0), axis=1)
    rapport = pas/np.maximum(np.diff(s), .001)
    distance = ecart_non_local(profil, s)
    deplacement = np.linalg.norm(profil-precedent, axis=1)
    orientation = np.sum(np.diff(profil, axis=0)*np.diff(precedent, axis=0), axis=1)
    croisements = segments_croises(profil)
    probleme = np.zeros(len(s),dtype=bool)
    mauvais_pas = (rapport > 2.3) | (orientation <= 0)
    probleme[:-1] |= mauvais_pas
    probleme[1:] |= mauvais_pas
    probleme |= distance < 8.5
    probleme[croisements.ravel()] = True
    mesures = {"distance_non_locale_echantillonnee_px": float(distance.min()),
            "deplacement_p95_px": float(np.percentile(deplacement, 95)),
            "deplacement_max_px": float(deplacement.max()),
            "etirement_p05_p95": np.percentile(rapport, (5,95)).tolist(),
            "etirement_max": float(rapport.max()), "pas_inverses": int((orientation <= 0).sum()),
            "croisements": len(croisements)}
    return mesures, probleme


def noter_geometrie(profil, precedent, s):
    return diagnostic_geometrique(profil, precedent, s)[0]


def valider_geometrie(mesures):
    return (mesures["distance_non_locale_echantillonnee_px"] >= 8.5 and
            mesures["etirement_max"] <= 2.3 and mesures["pas_inverses"] == 0 and mesures["croisements"] == 0)


def correlation_fenetres(fenetres, modele):
    centre = modele-modele.mean(axis=1, keepdims=True)
    var = fenetres.var(axis=-1)
    # Le modèle a une moyenne nulle. Le produit scalaire évite une copie des fenêtres.
    produit = np.einsum("ijk,ik->ij", fenetres, centre)/modele.shape[-1]
    return produit/np.sqrt((var+12**2)*(centre.var(axis=1)[:, None]+12**2))


def prediction_affine(avant, apres, profil):
    """Estime le déplacement global par Lucas-Kanade sur de petits voisinages."""
    r = np.arange(-5.,6.,dtype=np.float32)
    oy, ox = np.meshgrid(r,r,indexing="ij")
    offsets = np.column_stack([ox.ravel(),oy.ravel()])
    points = profil[::9]
    xy = points[:,None]+offsets[None]
    def prelever(image,x=0.,y=0.):
        return ndi.map_coordinates(image,[xy[...,1]+y,xy[...,0]+x],
                                   output=np.float32,order=1,mode="nearest",prefilter=False)
    gx = (prelever(avant,1)-prelever(avant,-1))*.5
    gy = (prelever(avant,y=1)-prelever(avant,y=-1))*.5
    dt = prelever(apres)-prelever(avant)
    dt -= np.median(dt,axis=1,keepdims=True)
    poids = np.exp(-np.sum(offsets**2,axis=1)/21)
    xx = (gx*gx)@poids+1.
    yy = (gy*gy)@poids+1.
    croise = (gx*gy)@poids
    tx,ty = -(gx*dt)@poids,-(gy*dt)@poids
    det = xx*yy-croise**2
    d = np.column_stack([(yy*tx-croise*ty)/det,(xx*ty-croise*tx)/det])
    bon = (det/(xx+yy)**2 > .035) & (np.linalg.norm(d,axis=1) <= 4)
    if bon.sum() < 22:
        return profil
    bases = np.column_stack([np.ones(len(profil)),(profil-profil.mean(axis=0))/300.])
    sample = bases[::9][bon]
    d = d[bon]
    regle = np.diag([.05,.9,.9])
    w = np.ones(len(sample))
    for _ in range(3):
        mu = np.linalg.solve(sample.T@(w[:,None]*sample)+regle,sample.T@(w[:,None]*d))
        erreur = np.linalg.norm(sample@mu-d,axis=1)
        w = 1/np.maximum(1,erreur/.7)
    champ = bases@mu
    return (profil+np.clip(champ,-2.,2.)).astype(np.float32)


def pose_matiere(image):
    """Ajuste position, orientation et largeur à la composante claire du RAW."""
    a = ndi.gaussian_filter(image[::4,::4].astype(np.float32),1)
    fond, haut = np.percentile(a,(50,98))
    zone = a > fond+.26*(haut-fond)
    y,x = np.mgrid[-4:5,-4:5]
    zone[:24] = zone[-24:] = False
    labels,n = ndi.label(ndi.binary_closing(zone,structure=x*x+y*y<=16))
    if n == 0:
        return None
    comptes = np.bincount(labels.ravel())
    comptes[0] = 0
    corps = ndi.binary_fill_holes(labels == comptes.argmax())
    points = 4*np.column_stack(np.nonzero(corps)[::-1])
    if len(points) < 900:
        return None
    mu = points.mean(axis=0)
    valeurs,bases = np.linalg.eigh(np.cov(points.T))
    axe = bases[:,1]
    if axe[1] < 0:
        axe = -axe
    echelles = np.sqrt(valeurs[::-1])
    return np.r_[mu, np.arctan2(axe[0],axe[1]), echelles]


def appliquer_pose(profil, avant, apres):
    def axes(angle):
        s,c = np.sin(angle),np.cos(angle)
        return np.array([[s,-c],[c,s]])
    echelle = np.clip(apres[3:]/avant[3:],.65,1.35)
    p = ((profil-avant[:2])@axes(avant[2])*echelle)@axes(apres[2]).T
    return (p+apres[:2]).astype(np.float32)


def ajuster(image, prediction, ancre, modele, s, reglage):
    rayon = reglage.rayon
    decalages = np.arange(-rayon, rayon+1)
    brut = echantillons(image, prediction, np.arange(-rayon-RAYON_MODELE, rayon+RAYON_MODELE+1))
    fenetres = sliding_window_view(brut, 2*RAYON_MODELE+1, axis=-1)
    corr = correlation_fenetres(fenetres, modele)
    # Réponse claire au centre par rapport aux flancs du ruban.
    crete = (fenetres[..., 8:11].mean(axis=-1)-.5*(fenetres[..., 3:6].mean(axis=-1)+
             fenetres[..., 13:16].mean(axis=-1)))
    crete = np.clip(crete / (modele.std(axis=1)[:, None]+100.), -1., 1.)
    poids = .15 if reglage.mode.startswith("hybride") else (0. if reglage.mode == "correlation" else 1.)
    poids_signal = np.clip(modele.std(axis=1)/200., .08, 1.)
    score = (1-poids)*corr+poids*crete
    score = ndi.gaussian_filter1d(score*poids_signal[:, None], reglage.lissage_s, axis=0)
    score -= reglage.poids_deplacement*(decalages/3.)**2
    # La prédiction se recale librement, mais une crête faible doit rester dans son pli.
    normale = normales(prediction)
    tendance = np.sum((prediction-ancre)*normale, axis=1)
    score -= .005*np.clip(tendance[:, None]/20., -2, 2)*(decalages/2)
    garde = np.minimum(rayon, np.maximum(0., (ecart_non_local(prediction,s)-8.5)/2))
    score[np.abs(decalages)[None, :] > garde[:, None]] = -np.inf
    choix = np.argmax(score, axis=1)
    n = np.arange(len(s))
    delta = decalages[choix].astype(np.float32)
    # Raffinement quadratique des maximas intérieurs, avant régularisation de la courbe.
    interieur = (choix > 0) & (choix < len(decalages)-1)
    ii = n[interieur]
    jj = choix[interieur]
    g, c, d = score[ii, jj-1], score[ii, jj], score[ii, jj+1]
    fini = np.isfinite(g) & np.isfinite(d)
    curvature = g[fini]-2*c[fini]+d[fini]
    delta[ii[fini]] += np.clip(.5*(g[fini]-d[fini])/np.minimum(curvature, -1e-5), -.5,.5)
    if reglage.mode == "fixe":
        delta[:] = 0
    delta = np.clip(ndi.gaussian_filter1d(ndi.median_filter(delta, size=5), reglage.lissage_s), -garde, garde)
    nouveau = prediction+delta[:, None]*normale
    geo, problemes = diagnostic_geometrique(nouveau, prediction, s)
    for facteur in (.35, .15, 0.):
        if not problemes.any():
            break
        distances = ndi.distance_transform_edt(~problemes)
        delta *= np.minimum(1.,facteur+.065*distances)
        nouveau = prediction+delta[:, None]*normale
        geo, problemes = diagnostic_geometrique(nouveau,prediction,s)
    for facteur in (.5, .25, 0.):
        if valider_geometrie(geo):
            break
        nouveau = prediction+(facteur*delta)[:, None]*normale
        geo = noter_geometrie(nouveau, prediction, s)
    nouvel_echantillon = echantillons(image, nouveau, np.arange(-RAYON_MODELE,RAYON_MODELE+1))
    accord = correlation_fenetres(nouvel_echantillon[:, None],modele)[:, 0]
    contraste = nouvel_echantillon.std(axis=1)
    valide = (accord > .38) & (contraste > 46) & (nouvel_echantillon[:, RAYON_MODELE] > 6250)
    valide &= np.all((nouveau >= 1) & (nouveau < np.asarray(image.shape[::-1])-2), axis=1)
    valide = ndi.gaussian_filter1d(valide.astype(np.float32), 2) >= .60
    geo.update({"correlation_mediane": float(np.median(accord)), "support_pct": 100*float(valide.mean()),
                "saturation_pct": 100*float(np.mean(np.abs(delta) >= rayon-.51))})
    if not valider_geometrie(geo):
        valide[:] = False
    return nouveau, nouvel_echantillon, valide, geo


def propager(volume, ancre, s, z_ancre, debut, fin, pas_z, reglage, dossier):
    """Suivi bidirectionnel, calcul par tranches espacées et interpolation entre tranches."""
    n = fin-debut+1
    demande = n*len(s)*9
    if demande > 96*MIO:
        raise MemoryError("Trop de coordonnées en sortie. Augmenter le pas le long du profil.")
    controles = [verifier_ressources(dossier, futur_ram=demande+64*MIO)]
    profils = np.broadcast_to(ancre, (n,*ancre.shape)).copy()
    validite = np.zeros((n, len(s)), dtype=bool)
    support = np.zeros(n, dtype=bool)
    image_ancre = volume.coupe(z_ancre)
    pose_ancre = pose_matiere(image_ancre) if reglage.mode == "hybride_pose" else None
    modele_ancre = echantillons(image_ancre, ancre, np.arange(-RAYON_MODELE,RAYON_MODELE+1))
    validite[z_ancre-debut] = (modele_ancre.std(axis=1) > 46) & (modele_ancre[:,RAYON_MODELE]>6250)
    support[z_ancre-debut] = True
    journal = []
    for sens, borne in ((-1,debut),(1,fin)):
        courant, modele, precedent = z_ancre, modele_ancre.copy(), ancre.copy()
        image_precedente = image_ancre
        pose_precedente = pose_ancre
        faibles = 0
        while courant != borne:
            if len(journal)%12 == 0:
                controles.append(verifier_ressources(dossier))
            suivant = max(borne, courant-pas_z) if sens < 0 else min(borne, courant+pas_z)
            image = volume.coupe(suivant)
            modele_cible = .94*modele+.06*modele_ancre
            prediction = precedent
            if reglage.mode == "hybride_affine":
                candidate = prediction_affine(image_precedente,image,precedent)
                if valider_geometrie(noter_geometrie(candidate,precedent,s)):
                    prediction = candidate
            if pose_precedente is not None:
                mesure_pose = pose_matiere(image)
                if mesure_pose is not None:
                    limite = np.array([3.,3.,.012,1.8,1.8])
                    pose = pose_precedente+.42*np.clip(mesure_pose-pose_precedente,-limite,limite)
                    candidate = appliquer_pose(precedent,pose_precedente,pose)
                    guide = appliquer_pose(ancre,pose_ancre,pose)
                    candidate += .014*(guide-candidate)
                    if valider_geometrie(noter_geometrie(candidate,precedent,s)):
                        prediction, pose_precedente = candidate, pose
            points, intensites, valide, mesures = ajuster(image, prediction, ancre, modele_cible, s, reglage)
            mesures.update({"fiji": suivant+1, "pas_z": abs(suivant-courant)})
            journal.append(mesures)
            fiable = valider_geometrie(mesures) and mesures["support_pct"] >= 28
            if not fiable:
                faibles += 1
                if faibles >= 2:
                    break
            else:
                faibles = 0
            support[suivant-debut] = fiable
            profils[suivant-debut] = points
            validite[suivant-debut] = valide & fiable
            for inter in range(courant+sens, suivant, sens):
                w = (inter-courant)/(suivant-courant)
                profils[inter-debut] = (1-w)*precedent+w*points
                accepte = support[courant-debut] & fiable
                if accepte and len(segments_croises(profils[inter-debut])):
                    accepte = False
                validite[inter-debut] = (validite[courant-debut] & validite[suivant-debut]) & accepte
                support[inter-debut] = accepte
            efficace = (reglage.mise_a_jour*valide*fiable)[:, None]
            modele += efficace*(intensites-modele)
            precedent, courant = points, suivant
            image_precedente = image
    return {"profils": profils, "validite": validite, "support": support,
            "journal": journal, "ressources": controles}
