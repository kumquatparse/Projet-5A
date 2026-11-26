"""Suivi bidirectionnel d'une bande dans une réponse filtrée, depuis un clic.

Un seul prolongement est choisi à chaque pas : ce suivi ne fait pas de
croissance de région sur toute une composante ramifiée. Les courtes ruptures
éventuellement franchies sont signalées et exclues du masque observé.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.draw import line, polygon

from suivi_couches import champ_directions, voisins_graphe


@dataclass(frozen=True)
class ParametresSegmentation:
    seuil_relatif: float = .18
    seuil_min: float = .015
    rupture_max: float = 6.
    largeur_max: float = 30.
    rayon_clic: float = 8.
    pas: float = 1.5
    virage_max_deg: float = 24.
    longueur_max: float = 4000.

    def valider(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Les réglages doivent être finis.")
        if not .01 <= self.seuil_relatif <= .9:
            raise ValueError("Le seuil relatif doit être compris entre 0,01 et 0,9.")
        if not .001 <= self.seuil_min <= .1:
            raise ValueError("Le seuil minimal doit être compris entre 0,001 et 0,1.")
        if not 0 <= self.rupture_max <= 30 or not 2 <= self.largeur_max <= 80:
            raise ValueError("Rupture : 0 à 30 px ; largeur maximale : 2 à 80 px.")
        if not 0 <= self.rayon_clic <= 30 or not .5 <= self.pas <= 3:
            raise ValueError("Rayon du clic : 0 à 30 px ; pas : 0,5 à 3 px.")
        if not 5 <= self.virage_max_deg <= 45 or self.longueur_max <= 0:
            raise ValueError("Virage : 5 à 45 degrés ; longueur strictement positive.")


def echantillonner(carte, points):
    """Coordonnées publiques X,Y, interpolation bilinéaire, zéro hors image."""
    p = np.asarray(points, float)
    plats = p.reshape(-1, 2)
    valeurs = ndi.map_coordinates(carte, [plats[:, 1], plats[:, 0]], order=1,
                                  mode="constant", cval=0.)
    return valeurs.reshape(p.shape[:-1])


class ChampSegmentation:
    """Préparation réutilisable pour tous les clics sur une même carte filtrée."""

    def __init__(self, reponse):
        r = np.asarray(reponse, np.float32)
        if r.ndim != 2 or min(r.shape) < 9 or not np.isfinite(r).all() or (r < 0).any():
            raise ValueError("La réponse filtrée doit être une image 2D finie et positive d'au moins 9 x 9.")
        maximum = float(r.max())
        self.reponse = (r/max(maximum, 1e-12)).copy()
        self.signal = ndi.gaussian_filter(self.reponse, .65)
        self.angle, self.fiabilite = champ_directions(self.signal, sigmas=(1.5, 2.5))
        yy, xx = np.mgrid[:r.shape[0], :r.shape[1]]
        normale = np.array([-np.sin(self.angle), np.cos(self.angle)])
        a = ndi.map_coordinates(self.signal, [yy+normale[1], xx+normale[0]], order=1, mode="nearest")
        b = ndi.map_coordinates(self.signal, [yy-normale[1], xx-normale[0]], order=1, mode="nearest")
        self.cretes = ((self.signal >= a) & (self.signal >= b) &
                       (self.signal > .025) & (self.fiabilite > .08))
        self._complexe = np.exp(2j*self.angle)

    @staticmethod
    def _arbre_lignes(lignes):
        """Index de points denses sur des polylignes, pour des distances fiables."""
        denses = []
        for ligne in lignes or ():
            ligne = np.asarray(ligne, float)
            if ligne.ndim != 2 or ligne.shape[1] != 2 or not len(ligne):
                continue
            if len(ligne) == 1:
                denses.append(ligne)
                continue
            for a, b in zip(ligne[:-1], ligne[1:]):
                n = max(1, int(math.ceil(float(np.linalg.norm(b-a))/.4)))
                denses.append(a+(b-a)*np.linspace(0, 1, n+1)[:, None])
        return cKDTree(np.vstack(denses)) if denses else None

    @staticmethod
    def _segments_autorises(depart, arrivees, arbre, distance_min):
        """Échantillonne chaque petit pas pour interdire aussi les croisements entre pixels."""
        if arbre is None:
            return np.ones(len(arrivees), bool)
        fractions = np.linspace(.2, 1., 5)
        echantillons = depart[None, None, :] + fractions[None, :, None] * (arrivees[:, None, :]-depart)
        distances = arbre.query(echantillons.reshape(-1, 2), k=1)[0].reshape(len(arrivees), -1)
        return np.all(distances >= distance_min, axis=1)

    def germe(self, point_xy, rayon, obstacles=None, distance_min=4.):
        p = np.asarray(point_xy, float)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError("Le clic doit contenir deux coordonnées finies X,Y.")
        h, w = self.signal.shape
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            raise ValueError("Le clic est hors de l'image.")
        x0, x1 = max(0, int(p[0]-rayon)-1), min(w, int(p[0]+rayon)+2)
        y0, y1 = max(0, int(p[1]-rayon)-1), min(h, int(p[1]+rayon)+2)
        ys, xs = np.nonzero(self.cretes[y0:y1, x0:x1])
        pts = np.column_stack([xs+x0, ys+y0]).astype(float)
        distances = np.linalg.norm(pts-p, axis=1)
        permis = distances <= rayon+.01
        pts, distances = pts[permis], distances[permis]
        if not len(pts):
            raise ValueError("Aucune crête visible près du clic. Cliquer plus près du centre d'une bande claire.")
        if obstacles is not None:
            permis = obstacles.query(pts, k=1)[0] >= distance_min
            pts, distances = pts[permis], distances[permis]
            if not len(pts):
                raise ValueError("Le clic est trop proche d'une ligne déjà sélectionnée (distance minimale : 4 px).")
        # La proximité domine : ne pas attirer le clic vers une autre bande forte.
        valeurs = echantillonner(self.signal, pts)
        indice = int(np.argmin(distances-.7*valeurs))
        q = pts[indice]
        angle = float(echantillonner(self.angle, q))
        return q, np.array([math.cos(angle), math.sin(angle)])

    def _orientation(self, points):
        c = echantillonner(self._complexe.real, points)
        s = echantillonner(self._complexe.imag, points)
        return .5*np.arctan2(s, c), echantillonner(self.fiabilite, points)

    def _prolonger(self, germe, direction, seuil, params, obstacle=None,
                   obstacles=None, distance_min=4.):
        points, observes = [germe.copy()], [True]
        signaux = [float(echantillonner(self.signal, germe))]
        courant, tangente = germe.copy(), direction.copy()
        longueur, manque = 0., 0.
        dernier_observe = 0
        h, w = self.signal.shape
        pas, limite = params.pas, math.radians(params.virage_max_deg)
        angles = np.deg2rad(np.array([-24, -12, 0, 12, 24.]))*params.virage_max_deg/24
        offsets = np.array([-.8, -.4, 0., .4, .8])
        fin = "longueur maximale"
        ferme = False
        # Index spatial : arrêt avant de toucher une portion éloignée du tracé.
        grille = {}
        taille = 3.
        def proches(p):
            ix, iy = np.floor(p/taille).astype(int)
            return [j for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    for j in grille.get((ix+dx, iy+dy), ())]
        def memoriser(p, i):
            case = tuple(np.floor(p/taille).astype(int))
            grille.setdefault(case, []).append(i)
        memoriser(germe, 0)
        for _ in range(int(params.longueur_max/pas)+2):
            if manque:
                candidats = np.array([courant+pas*tangente])
                vecteurs = tangente[None]
                tours = np.array([0.])
            else:
                theta0 = math.atan2(tangente[1], tangente[0])
                theta = theta0+np.repeat(angles, len(offsets))
                vs = np.column_stack([np.cos(theta), np.sin(theta)])
                normales = np.column_stack([-vs[:, 1], vs[:, 0]])
                candidats = courant+pas*vs+np.tile(offsets, len(angles))[:, None]*normales
                vecteurs = candidats-courant
                vecteurs /= np.linalg.norm(vecteurs, axis=1)[:, None]
                tours = np.arccos(np.clip(vecteurs@tangente, -1, 1))
                permis = tours <= limite+1e-8
                candidats, vecteurs, tours = candidats[permis], vecteurs[permis], tours[permis]
            valide = ((candidats[:, 0] >= 1) & (candidats[:, 0] < w-1) &
                      (candidats[:, 1] >= 1) & (candidats[:, 1] < h-1))
            if obstacles is not None:
                valide &= self._segments_autorises(courant, candidats, obstacles, distance_min)
            if not valide.any():
                fin = "arrêt avant une autre couche" if obstacles is not None else "bord de l'image"
                break
            valeurs = echantillonner(self.signal, candidats)
            futur = echantillonner(self.signal, candidats+2*pas*vecteurs)
            normales = np.column_stack([-vecteurs[:, 1], vecteurs[:, 0]])
            lateral = .5*(echantillonner(self.signal, candidats+2*normales)+
                          echantillonner(self.signal, candidats-2*normales))
            angle_image, fiab = self._orientation(candidats)
            axes = np.column_stack([np.cos(angle_image), np.sin(angle_image)])
            alignement = np.abs(np.sum(axes*vecteurs, axis=1))
            # Signal, centrage sur le pic, continuité tangentielle et regard en avant.
            echelle = max(signaux[-1], seuil*2, .05)
            score = (.85*np.minimum(valeurs/echelle, 1.6)+.25*np.minimum(futur/echelle, 1.6)
                     +.7*(valeurs-lateral)/echelle
                     -.50*(tours/limite)**2-.28*fiab*(1-alignement))
            score[~valide] = -np.inf
            choix = int(np.argmax(score))
            suivant, nouvelle = candidats[choix], vecteurs[choix]
            signal = float(valeurs[choix])
            # À une fin de ligne, ne pas tourner pour chercher un voisin faible.
            if signal < seuil:
                suivant, nouvelle = courant+pas*tangente, tangente
                signal = float(echantillonner(self.signal, suivant))
                if obstacles is not None and not self._segments_autorises(
                        courant, suivant[None, :], obstacles, distance_min)[0]:
                    fin = "arrêt avant une autre couche"; break
                manque += pas
                if manque > params.rupture_max:
                    fin = "signal insuffisant"; break
            else:
                # Deux sorties réellement distinctes et de scores proches : arrêt.
                alternatives = (np.linalg.norm(candidats-suivant, axis=1) > 1.2)
                alternatives &= (valeurs >= seuil) & valide
                alternatives &= (np.sum(vecteurs*nouvelle, axis=1) < math.cos(math.radians(18)))
                if (not manque and alternatives.any() and
                        float(np.max(score[alternatives])) > float(score[choix])-.025):
                    fin = "continuation ambiguë"; break
                manque = 0.
            if not (1 <= suivant[0] < w-1 and 1 <= suivant[1] < h-1):
                fin = "bord de l'image"; break
            longueur += float(np.linalg.norm(suivant-courant))
            if longueur > 25 and np.linalg.norm(suivant-germe) < 2.5:
                fermeture_separee = (obstacles is None or self._segments_autorises(
                    courant, germe[None, :], obstacles, distance_min)[0])
                if np.dot(nouvelle, direction) > .6 and not manque and fermeture_separee:
                    points.append(germe.copy()); observes.append(True); signaux.append(signaux[0])
                    dernier_observe = len(points)-1
                    ferme = True; fin = "boucle fermée"; break
            proches_anciens = [j for j in proches(suivant) if j < len(points)-12]
            if any(np.linalg.norm(suivant-points[j]) < 2.5 for j in proches_anciens):
                fin = "rencontre du tracé"; break
            if obstacle is not None and len(obstacle):
                if np.min(np.linalg.norm(obstacle-suivant, axis=1)) < 2.5:
                    fin = "rencontre de l'autre sens"; break
            points.append(suivant.copy()); observes.append(signal >= seuil); signaux.append(signal)
            memoriser(suivant, len(points)-1)
            if signal >= seuil:
                dernier_observe = len(points)-1
            courant = suivant
            # L'inertie amortit les petites marches d'escalier sans imposer une droite.
            tangente = .3*tangente+.7*nouvelle
            tangente /= np.linalg.norm(tangente)
            if longueur >= params.longueur_max:
                break
        return (np.asarray(points[:dernier_observe+1]), np.asarray(observes[:dernier_observe+1]),
                np.asarray(signaux[:dernier_observe+1]), fin, ferme)

    def segmenter(self, clic_xy, params=None, obstacles=None, distance_min=4.):
        params = params or ParametresSegmentation()
        params.valider()
        if not np.isfinite(distance_min) or distance_min < 0:
            raise ValueError("La distance minimale entre couches doit être positive ou nulle.")
        arbre_obstacles = self._arbre_lignes(obstacles)
        germe, direction = self.germe(clic_xy, params.rayon_clic, arbre_obstacles, distance_min)
        niveau = float(echantillonner(self.signal, germe))
        seuil = max(params.seuil_min, params.seuil_relatif*niveau)
        avant = self._prolonger(germe, direction, seuil, params,
                                obstacles=arbre_obstacles, distance_min=distance_min)
        if avant[4]:
            points, observes, signaux = avant[:3]
            arrets = [avant[3], "sens unique : boucle fermée"]
            ferme = True
        else:
            obstacle = avant[0][12:] if len(avant[0]) > 12 else None
            arriere = self._prolonger(germe, -direction, seuil, params, obstacle,
                                      arbre_obstacles, distance_min)
            points = np.vstack([arriere[0][:0:-1], avant[0]])
            observes = np.r_[arriere[1][:0:-1], avant[1]]
            signaux = np.r_[arriere[2][:0:-1], avant[2]]
            arrets = [arriere[3], avant[3]]
            ferme = False
        if len(points) < 4:
            raise ValueError("Tracé trop court : choisir un point plus net ou diminuer le seuil.")
        centres, largeurs, masque = self._ruban(points, observes, seuil, params.largeur_max)
        squelette = np.zeros(self.signal.shape, bool)
        for a, b in zip(points[:-1], points[1:]):
            rr, cc = line(int(round(a[1])), int(round(a[0])), int(round(b[1])), int(round(b[0])))
            squelette[rr, cc] = True
        graphe = voisins_graphe(squelette)
        return {
            "clic_xy": np.asarray(clic_xy, float), "germe_xy": germe,
            "points_xy": points, "observes": observes, "signaux": signaux,
            "largeurs_px": largeurs, "masque": masque, "squelette": squelette,
            "ferme": ferme, "arrets": arrets, "parametres": asdict(params),
            "seuil_absolu": seuil,
            "longueur_px": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            "pixels_masque": int(masque.sum()),
            "distance_min_couches_px": float(distance_min),
            "jonctions_squelette": sum(len(v) >= 3 for v in graphe.values()),
            "note": "Bande de réponse filtrée sélectionnée ; aucune épaisseur physique ni identité 3D validée.",
        }

    def _ruban(self, points, observes, seuil, largeur_max):
        derivees = np.gradient(points, axis=0)
        tangentes = derivees/np.maximum(np.linalg.norm(derivees, axis=1)[:, None], 1e-8)
        normales = np.column_stack([-tangentes[:, 1], tangentes[:, 0]])
        s = np.arange(-largeur_max/2, largeur_max/2+.25, .5)
        profils = echantillonner(self.signal, points[:, None, :]+s[None, :, None]*normales[:, None, :])
        profils = ndi.gaussian_filter1d(profils, .7, axis=1)
        milieu = int(np.argmin(np.abs(s)))
        gauche, droite = np.zeros(len(points)), np.zeros(len(points))
        largeurs = np.full(len(points), np.nan)
        for i, profil in enumerate(profils):
            if not observes[i]:
                continue
            limite = max(seuil, .5*float(profil[milieu]))
            for sens in (-1, 1):
                index, avant = milieu, float(profil[milieu])
                while 0 <= index+sens < len(s):
                    suivant = index+sens
                    # Arrêt à mi-hauteur ou au creux séparant deux bandes.
                    if profil[suivant] < limite:
                        break
                    if abs(s[index]) >= 1.5 and profil[suivant] > avant+.01:
                        break
                    avant = float(profil[suivant]); index = suivant
                if sens == -1: gauche[i] = s[index]
                else: droite[i] = s[index]
            largeurs[i] = droite[i]-gauche[i]
        limites_g = points+gauche[:, None]*normales
        limites_d = points+droite[:, None]*normales
        masque = np.zeros(self.signal.shape, bool)
        for i in range(len(points)-1):
            if observes[i] and observes[i+1]:
                quad = np.array([limites_g[i], limites_g[i+1], limites_d[i+1], limites_d[i]])
                rr, cc = polygon(quad[:, 1], quad[:, 0], shape=masque.shape)
                masque[rr, cc] = True
        return points, largeurs, masque
