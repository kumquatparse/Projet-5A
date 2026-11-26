"""Tests de continuité, de direction et de largeur sur des géométries connues."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import ndimage as ndi

from detection_tablette import detecter_couches
from suivi_couches import (
    champ_directions, completer_couches, courbes_ordonnees, enregistrer_suivi,
    mesurer_largeurs, predire_raccords,
    choisir_raccords_globaux, rasteriser,
)


class SuiviTests(unittest.TestCase):
    @staticmethod
    def candidat(i, j, depart, arrivee, score):
        return dict(i=i, j=j, score=score,
                    points=rasteriser(np.linspace(depart, arrivee, 100)),
                    largeur_depart_px=4, largeur_arrivee_px=4)

    def test_choix_global_reserve_les_bouts_aux_deux_couches(self):
        # Le meilleur raccord local vole un bout à une autre couche.
        candidats = [
            self.candidat(1, 2, (20, 50), (80, 20), 0.7),
            self.candidat(0, 2, (20, 20), (80, 20), 1.0),
            self.candidat(1, 3, (20, 50), (80, 50), 0.9),
        ]
        self.assertEqual(choisir_raccords_globaux(candidats, 4), {1, 2})

    def test_choix_global_evite_les_croisements(self):
        candidats = [
            self.candidat(0, 2, (20, 20), (80, 80), 0.8),
            self.candidat(1, 3, (20, 80), (80, 20), 0.6),
            self.candidat(0, 3, (20, 20), (80, 20), 1.0),
            self.candidat(1, 2, (20, 80), (80, 80), 1.0),
        ]
        self.assertEqual(choisir_raccords_globaux(candidats, 4), {2, 3})
        self.assertEqual(choisir_raccords_globaux([], 4), set())

    def test_choix_global_tient_compte_de_la_largeur_des_rubans(self):
        large = self.candidat(0, 1, (20, 20), (80, 20), 0.8)
        large.update(largeur_depart_px=20, largeur_arrivee_px=20)
        fin = self.candidat(2, 3, (20, 31), (80, 31), 1.0)
        # Les centres sont séparés, mais les deux rubans se recouvrent.
        self.assertEqual(choisir_raccords_globaux([large, fin], 4), {0})

    def test_direction_horizontale_verticale_et_sombre(self):
        yy, xx = np.mgrid[:100, :120]
        for normal, attendu, sombre in [(yy, 0, False), (xx, np.pi/2, False),
                                        (yy, 0, True)]:
            image = np.exp(-0.5*((normal-50)/2)**2).astype(np.float32)
            if sombre:
                image = 1-image
            angle, confiance = champ_directions(image, sigmas=(2,), lignes_sombres=sombre)
            self.assertGreater(np.cos(2*(angle[50, 50]-attendu)), 0.99)
            self.assertGreater(confiance[50, 50], 0.95)

    def test_largeur_gaussienne_connue(self):
        yy, _ = np.mgrid[:100, :140]
        sigma = 3
        gris = np.exp(-0.5*((yy-50)/sigma)**2).astype(np.float32)
        squelette = np.zeros(gris.shape, bool)
        squelette[50, 20:120] = True
        angle, confiance = champ_directions(gris, sigmas=(3,))
        largeur = mesurer_largeurs(gris, squelette, angle, confiance)
        attendu = 2*np.sqrt(2*np.log(2))*sigma
        self.assertAlmostEqual(float(np.nanmedian(largeur)), attendu, delta=0.3)

    def test_raccord_de_deux_bandes_interrompues_sans_changement_de_couche(self):
        yy, _ = np.mgrid[:130, :200]
        gris = (0.1 + 0.7*np.exp(-0.5*((yy-40)/2)**2)
                + 0.6*np.exp(-0.5*((yy-90)/2)**2)).astype(np.float32)
        masque = np.zeros(gris.shape, bool)
        squelette = np.zeros_like(masque)
        for y in (40, 90):
            squelette[y, 20:81] = True
            squelette[y, 120:181] = True
            masque[y-3:y+4, 20:81] = True
            masque[y-3:y+4, 120:181] = True
        resultat = dict(gris=gris, reponse=masque.astype(np.float32),
                        masque=masque, squelette=squelette)
        completer_couches(resultat, sigmas=(1, 2, 3), distance_max=65)
        self.assertEqual(len(resultat["raccords"]), 2)
        self.assertEqual(ndi.label(resultat["squelette_continu"], np.ones((3, 3)))[1], 2)
        self.assertTrue(resultat["squelette_continu"][40, 80:121].all())
        self.assertTrue(resultat["squelette_continu"][90, 80:121].all())
        self.assertFalse(resultat["prediction"][55:75].any())
        self.assertTrue(np.isfinite(resultat["largeur_apparente_px"][40, 85:115]).all())

    def test_refuse_largeurs_incompatibles_et_trou_trop_long(self):
        s = np.zeros((80, 150), bool)
        s[40, 10:51] = s[40, 90:131] = True
        largeur = np.full(s.shape, np.nan, np.float32)
        largeur[40, 10:51] = 4
        largeur[40, 90:131] = 16
        angle = np.zeros(s.shape, np.float32)
        confiance = np.ones(s.shape, np.float32)
        self.assertEqual(len(predire_raccords(s, s.astype(float), angle, confiance,
                                              largeur, distance_max=60)[2]), 0)
        largeur[s] = 5
        self.assertEqual(len(predire_raccords(s, s.astype(float), angle, confiance,
                                              largeur, distance_max=20)[2]), 0)

    def test_raccord_courbe_suit_un_arc(self):
        yy, xx = np.mgrid[:170, :180]
        rayon = 60
        centre = np.array([85, 85])
        s = np.zeros(yy.shape, bool)
        for debut, fin in [(0.25, 1.15), (1.75, 2.85)]:
            t = np.linspace(debut, fin, 400)
            points = np.rint(centre + rayon*np.c_[np.sin(t), np.cos(t)]).astype(int)
            s[tuple(points.T)] = True
        from skimage.morphology import skeletonize
        s = skeletonize(s)
        distance_radiale = np.hypot(yy-centre[0], xx-centre[1])-rayon
        reponse = np.exp(-0.5*(distance_radiale/2)**2)
        angle = np.arctan2(yy-centre[0], xx-centre[1])+np.pi/2
        largeur = np.full(s.shape, np.nan, np.float32)
        largeur[s] = 5
        prediction, _, raccords, _ = predire_raccords(
            s, reponse, angle, np.ones_like(angle), largeur, distance_max=45
        )
        self.assertEqual(len(raccords), 1)
        self.assertLess(float(np.max(np.abs(distance_radiale[prediction]))), 3)
        self.assertEqual(ndi.label(s | prediction, np.ones((3, 3)))[1], 1)

    def test_refuse_traverser_une_autre_couche(self):
        s = np.zeros((100, 150), bool)
        s[50, 10:51] = s[50, 90:131] = True
        s[20:81, 70] = True
        largeur = np.full(s.shape, np.nan, np.float32)
        largeur[s] = 5
        angle = np.zeros(s.shape, np.float32)
        angle[20:81, 70] = np.pi/2
        prediction, _, raccords, _ = predire_raccords(
            s, s.astype(float), angle, np.ones_like(angle), largeur, distance_max=60
        )
        self.assertFalse(prediction.any())
        self.assertEqual(raccords, [])

    def test_ordre_des_points_et_export(self):
        yy, _ = np.mgrid[:90, :140]
        image = (0.1+0.7*np.exp(-0.5*((yy-45)/2)**2)).astype(np.float32)
        resultat = detecter_couches(image)
        completer_couches(resultat, distance_max=40)
        for courbe in resultat["courbes"]:
            pas = np.linalg.norm(np.diff(courbe, axis=0), axis=1)
            self.assertTrue((pas <= np.sqrt(2)+1e-8).all())
        racine = Path("tmp/tests")
        racine.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=racine) as temporaire:
            dossier = Path(temporaire)
            enregistrer_suivi(resultat, dossier)
            with (dossier / "courbes_ordonnees.csv").open(encoding="utf-8", newline="") as f:
                lignes = list(csv.DictReader(f))
            self.assertGreater(len(lignes), 90)
            for point in lignes:
                if point["largeur_apparente_px"]:
                    distance = np.hypot(float(point["bord1_x"])-float(point["bord2_x"]),
                                        float(point["bord1_y"])-float(point["bord2_y"]))
                    self.assertAlmostEqual(distance, float(point["largeur_apparente_px"]), places=5)

    def test_pas_de_prediction_sur_image_vide(self):
        resultat = detecter_couches(np.zeros((70, 100), np.uint16))
        completer_couches(resultat)
        self.assertFalse(resultat["ruban_estime"].any())
        self.assertEqual(resultat["raccords"], [])
        self.assertEqual(courbes_ordonnees(resultat["squelette_continu"]), [])


if __name__ == "__main__":
    unittest.main()
