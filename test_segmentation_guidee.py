"""Vérifie le suivi sélectionné par clic sur des cartes filtrées contrôlées."""
import unittest
import numpy as np
from scipy import ndimage as ndi
from skimage.draw import line

from segmentation_guidee import ChampSegmentation, ParametresSegmentation


class SegmentationGuideeTests(unittest.TestCase):
    def test_une_bande_parmi_deux_paralleles(self):
        yy, xx = np.mgrid[:130, :210]
        r = np.exp(-.5*((yy-50)/2.5)**2)+.9*np.exp(-.5*((yy-66)/2.5)**2)
        a = ChampSegmentation(r).segmenter((100, 51))
        self.assertGreater(a["longueur_px"], 190)
        self.assertLess(float(np.max(abs(a["points_xy"][:, 1]-50))), 1.5)
        self.assertFalse(a["masque"][66].any())
        self.assertEqual(a["jonctions_squelette"], 0)

    def test_ne_prend_pas_branche_perpendiculaire(self):
        yy, xx = np.mgrid[:150, :220]
        r = np.maximum(np.exp(-.5*((yy-75)/2.5)**2),
                       np.exp(-.5*((xx-110)/2.5)**2)*((yy > 25) & (yy < 78)))
        a = ChampSegmentation(r).segmenter((45, 75))
        self.assertGreater(a["longueur_px"], 195)
        self.assertLess(float(np.max(abs(a["points_xy"][:, 1]-75))), 3)
        self.assertEqual(a["jonctions_squelette"], 0)

    def test_deux_traces_perpendiculaires_ne_se_croisent_pas(self):
        yy, xx = np.mgrid[:150, :220]
        horizontale = np.exp(-.5*((yy-75)/2.5)**2)
        verticale = np.exp(-.5*((xx-110)/2.5)**2)*((yy >= 20) & (yy <= 90))
        champ = ChampSegmentation(np.maximum(horizontale, verticale))
        a = champ.segmenter((50, 75))
        b = champ.segmenter((110, 40), obstacles=[a["points_xy"]])
        arbre = champ._arbre_lignes([a["points_xy"]])
        distances = arbre.query(b["points_xy"], k=1)[0]
        self.assertGreaterEqual(float(distances.min()), 3.95)
        self.assertIn("arrêt avant une autre couche", b["arrets"])
        self.assertLess(float(b["points_xy"][:, 1].max()), 75)

    def test_refuse_germe_trop_proche_dune_autre_ligne(self):
        yy, xx = np.mgrid[:100, :180]
        r = np.exp(-.5*((yy-50)/2.5)**2)
        champ = ChampSegmentation(r)
        a = champ.segmenter((60, 50))
        with self.assertRaisesRegex(ValueError, "trop proche"):
            champ.segmenter((130, 51), obstacles=[a["points_xy"]])

    def test_conserve_le_pli_en_u(self):
        y, x = np.mgrid[:190, :220]
        distance = np.minimum(np.hypot(x-65, np.maximum(20-y, np.maximum(y-110, 0))),
                              np.hypot(x-145, np.maximum(20-y, np.maximum(y-110, 0))))
        arc = np.abs(np.hypot(x-105, y-110)-40)
        distance = np.where(y >= 110, np.minimum(distance, arc), distance)
        r = np.exp(-.5*(distance/2.5)**2)
        a = ChampSegmentation(r).segmenter((65, 65))
        self.assertGreater(a["longueur_px"], 280)
        self.assertGreater(float(a["points_xy"][:, 1].max()), 148)
        self.assertTrue((a["points_xy"][:, 0] > 140).any())
        self.assertFalse(a["masque"][100, 105])

    def test_cycle_ferme_sans_remplir_interieur(self):
        yy, xx = np.mgrid[:150, :220]
        r = np.exp(-.5*((np.hypot(xx-100, yy-75)-35)/2.5)**2)
        a = ChampSegmentation(r).segmenter((135, 75))
        self.assertTrue(a["ferme"])
        self.assertLess(abs(a["longueur_px"]-2*np.pi*35), 12)
        self.assertFalse(a["masque"][75, 100])
        self.assertEqual(a["jonctions_squelette"], 0)

    def test_franchit_courte_rupture_sans_la_segmenter(self):
        yy, xx = np.mgrid[:110, :200]
        r = np.exp(-.5*((yy-50)/2.5)**2)
        r[:, 95:99] *= .001
        a = ChampSegmentation(r).segmenter((45, 50))
        self.assertGreater(a["points_xy"][:, 0].max(), 180)
        self.assertTrue((~a["observes"]).any())
        self.assertFalse(a["masque"][:, 97].any())

    def test_arret_sur_longue_lacune(self):
        yy, xx = np.mgrid[:110, :200]
        r = np.exp(-.5*((yy-50)/2.5)**2)
        r[:, 90:125] = 0
        a = ChampSegmentation(r).segmenter((45, 50))
        self.assertLess(a["points_xy"][:, 0].max(), 96)
        self.assertIn("signal insuffisant", a["arrets"])
        self.assertTrue(a["observes"][-1])

    def test_largeur_sur_bande_gaussienne(self):
        yy, xx = np.mgrid[:110, :180]
        r = np.exp(-.5*((yy-50)/3)**2)
        a = ChampSegmentation(r).segmenter((90, 50))
        self.assertAlmostEqual(float(np.nanmedian(a["largeurs_px"])), 2*np.sqrt(2*np.log(2))*3, delta=1)
        self.assertGreater(a["pixels_masque"], 900)

    def test_parametres_et_clic_invalide(self):
        for r in (np.zeros((4, 4)), np.full((20, 20), np.nan), -np.ones((20, 20))):
            with self.assertRaises(ValueError): ChampSegmentation(r)
        a = ChampSegmentation(np.zeros((30, 30)))
        for point in ((15, 15), (-1, 1), (float("nan"), 10)):
            with self.assertRaises(ValueError): a.segmenter(point)
        for p in (ParametresSegmentation(seuil_relatif=0), ParametresSegmentation(rupture_max=-1),
                  ParametresSegmentation(pas=0), ParametresSegmentation(largeur_max=float("nan"))):
            with self.assertRaises(ValueError): p.valider()


if __name__ == "__main__": unittest.main()
