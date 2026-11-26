"""Moyenne le long d'un pli, raccords ordonnés et conservation des voisins."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from continuite_contours import construire_contours, moyenne_directionnelle, moyenne_glissante
from segmentation_automatique import lire_avec_moyenne


class ContinuiteTests(unittest.TestCase):
    @staticmethod
    def ligne(debut, fin, y, ident):
        x = np.arange(debut, fin+1, dtype=float)
        return {"id": ident, "points_xy": np.column_stack([x, np.full(len(x), y)]),
                "observes": np.ones(len(x), bool)}

    def test_moyenne_reduit_les_oscillations_sans_deplacer_les_bouts(self):
        x = np.arange(10., 210.)
        points = np.column_stack([x, 50+1.2*(-1)**np.arange(len(x))])
        lisse, observe = moyenne_glissante(points, rayon=5)
        np.testing.assert_array_equal(lisse[[0, -1]], points[[0, -1]])
        self.assertLess(float(lisse[15:-15, 1].std()), .35)
        self.assertTrue(observe.all())

    def test_moyenne_directionnelle_comble_une_rupture_sans_fusionner_les_bandes(self):
        y, x = np.mgrid[:100, :220]
        fond = np.exp(-.5*((y-40)/2)**2)+np.exp(-.5*((y-70)/2)**2)
        carte = fond*((x < 103) | (x > 111))
        copie = carte.copy()
        moyenne = moyenne_directionnelle(carte, fond)
        np.testing.assert_array_equal(carte, copie)
        self.assertGreater(float(moyenne[40, 107]), .4)
        self.assertLess(float(moyenne[55, :].max()), .01)
        self.assertTrue(np.isfinite(moyenne).all())

    def test_trois_fragments_remis_en_ordre_et_raccords_signales(self):
        traces = [self.ligne(80, 130, 50, 2), self.ligne(10, 60, 50, 1),
                  self.ligne(150, 210, 50, 3)]
        resultat = construire_contours(traces, np.ones((100, 230)), distance_max=40)
        self.assertEqual(len(resultat["contours"]), 1)
        self.assertEqual(len(resultat["raccords"]), 2)
        contour = resultat["contours"][0]
        self.assertEqual(set(contour["fragments_source"]), {1, 2, 3})
        xy = contour["points_xy"]
        self.assertAlmostEqual(contour["longueur_px"], 200, places=5)
        self.assertLessEqual(float(np.linalg.norm(np.diff(xy, axis=0), axis=1).max()), 1.001)
        self.assertTrue(np.allclose(xy[:, 1], 50))
        self.assertGreater(int((~contour["observes"]).sum()), 10)

    def test_deux_plis_paralleles_restent_deux_contours(self):
        traces = [self.ligne(10, 90, 45, 1), self.ligne(115, 210, 45, 2),
                  self.ligne(10, 90, 76, 3), self.ligne(115, 210, 76, 4)]
        resultat = construire_contours(traces, np.ones((100, 230)), distance_max=40)
        self.assertEqual(len(resultat["contours"]), 2)
        groupes = {frozenset(c["fragments_source"]) for c in resultat["contours"]}
        self.assertEqual(groupes, {frozenset({1, 2}), frozenset({3, 4})})

    def test_un_autre_pli_interdit_un_raccord(self):
        verticale = np.column_stack([np.full(71, 100.), np.arange(15., 86.)])
        traces = [self.ligne(10, 85, 50, 1), self.ligne(115, 210, 50, 2),
                  {"id": 3, "points_xy": verticale}]
        resultat = construire_contours(traces, np.ones((100, 230)), distance_max=40)
        self.assertEqual(len(resultat["raccords"]), 0)
        self.assertEqual(len(resultat["contours"]), 3)

    def test_courbe_fermee_preservee_et_entree_vide(self):
        angle = np.linspace(0, 2*np.pi, 300)
        points = 60+30*np.column_stack([np.cos(angle), np.sin(angle)])
        resultat = construire_contours([{"id": 1, "points_xy": points}], np.ones((120, 120)))
        lisse = resultat["contours"][0]["points_xy"]
        self.assertLess(np.linalg.norm(lisse[0]-lisse[-1]), 1e-6)
        self.assertLess(float(abs(np.linalg.norm(lisse-60, axis=1)-30).max()), 1.)
        self.assertEqual(construire_contours([], np.zeros((100, 100)))["contours"], [])
        with self.assertRaises(ValueError):
            construire_contours([], np.zeros((100, 100)), rayon=-1)

    def test_moyenne_raw_arithmetique_aux_bords_et_fond_central(self):
        with tempfile.TemporaryDirectory() as temp:
            chemin = Path(temp)/"volume.raw"
            volume = np.stack([np.full((10, 12), n, np.uint16) for n in (100, 200, 600, 800)])
            volume.astype("<u2").tofile(chemin)
            Path(str(chemin)+".info").write_text(
                "NUM_X = 12\nNUM_Y = 10\nNUM_Z = 4\n! DATA FORMAT : UINT16\n", encoding="utf-8")
            avant = chemin.read_bytes()
            args = SimpleNamespace(entree=chemin, raw_order="little", coupes=[1, 3], moyenne_z=1)
            sorties = list(lire_avec_moyenne(args))
            np.testing.assert_allclose(sorties[0][1], 150.)
            np.testing.assert_allclose(sorties[1][1], (200+600+800)/3, atol=.0001)
            np.testing.assert_array_equal(sorties[1][2]["fond_central"], volume[2])
            self.assertEqual(sorties[0][2]["coupes_moyenne_fiji"], [1, 2])
            self.assertEqual(chemin.read_bytes(), avant)


if __name__ == "__main__":
    unittest.main()
