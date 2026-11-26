"""Contrôles sans clic sur des courbes connues et sur les exports."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import tifffile

from segmentation_automatique import (
    ParametresAutomatiques, enregistrer_automatique, segmenter_automatiquement,
)


class SegmentationAutomatiqueTests(unittest.TestCase):
    def test_deux_bandes_courbes_et_point_isole(self):
        yy, xx = np.mgrid[:140, :240]
        decalage = 5*np.sin(xx/45)
        reponse = np.exp(-.5*((yy-45-decalage)/2.5)**2)
        reponse += .8*np.exp(-.5*((yy-76-decalage)/2.5)**2)
        reponse += 2*np.exp(-((yy-115)**2+(xx-120)**2)/6)
        copie = reponse.copy()
        resultat = segmenter_automatiquement(reponse)
        np.testing.assert_array_equal(reponse, copie)
        self.assertEqual(len(resultat["traces"]), 2)
        for trace in resultat["traces"]:
            self.assertGreater(trace["longueur_px"], 230)
            xy = trace["points_xy"]
            niveau = float(np.median(xy[:, 1]-5*np.sin(xy[:, 0]/45)))
            self.assertLess(min(abs(niveau-45), abs(niveau-76)), 1.)
            self.assertLess(xy[:, 0].min(), 4)
            self.assertGreater(xy[:, 0].max(), 235)

    @staticmethod
    def courbe_u():
        y, x = np.mgrid[:190, :220]
        distance = np.minimum(np.hypot(x-65, np.maximum(20-y, np.maximum(y-110, 0))),
                              np.hypot(x-145, np.maximum(20-y, np.maximum(y-110, 0))))
        arc = np.abs(np.hypot(x-105, y-110)-40)
        distance = np.where(y >= 110, np.minimum(distance, arc), distance)
        return np.exp(-.5*(distance/2.5)**2)

    def test_pli_en_u_et_rotation_sans_reperes(self):
        for carte in (self.courbe_u(), np.rot90(self.courbe_u())):
            resultat = segmenter_automatiquement(carte)
            self.assertEqual(len(resultat["traces"]), 1)
            trace = resultat["traces"][0]
            self.assertGreater(trace["longueur_px"], 280)
            self.assertEqual(trace["jonctions_squelette"], 0)
            xy = np.rint(trace["points_xy"]).astype(int)
            self.assertGreater(float(carte[xy[:, 1], xy[:, 0]].mean()), .9)

    def test_couches_separees_aux_intersections(self):
        yy, xx = np.mgrid[:240, :250]
        carte = np.maximum(np.exp(-.5*((yy-120)/2.5)**2),
                           .8*np.exp(-.5*((xx-125)/2.5)**2))
        resultat = segmenter_automatiquement(carte, ParametresAutomatiques(longueur_min=65))
        traces = resultat["traces"]
        self.assertGreaterEqual(len(traces), 2)
        for i, a in enumerate(traces):
            for b in traces[i+1:]:
                arbre = cKDTree(b["points_xy"])
                self.assertGreater(arbre.query(a["points_xy"])[0].min(), 7.8)
                self.assertFalse((ndi.binary_dilation(a["masque"]) & b["masque"]).any())

    def test_rupture_predite_et_exports(self):
        yy, xx = np.mgrid[:100, :220]
        carte = np.exp(-.5*((yy-50)/2.5)**2)*((xx < 105) | (xx > 109))
        resultat = segmenter_automatiquement(carte)
        self.assertEqual(len(resultat["traces"]), 1)
        self.assertGreater(int((~resultat["traces"][0]["observes"]).sum()), 0)
        with tempfile.TemporaryDirectory() as temp:
            dossier = Path(temp)/"export"
            enregistrer_automatique(resultat, carte, dossier, {"coupe_fiji": None})
            bilan = json.loads((dossier/"bilan.json").read_text(encoding="utf-8"))
            self.assertEqual(bilan["nombre_fragments"], 1)
            self.assertIsNone(bilan["source"]["coupe_fiji"])
            labels = tifffile.imread(dossier/"fragments_labels.tif")
            self.assertEqual(labels.dtype, np.uint16)
            self.assertFalse(labels[:, 107].any())
            np.testing.assert_array_equal(tifffile.imread(dossier/"reponse_filtre_utilisee.tif"),
                                          resultat["reponse"])
            with (dossier/"points.csv").open(encoding="utf-8", newline="") as flux:
                points = list(csv.DictReader(flux))
            self.assertEqual(len(points), len(resultat["traces"][0]["points_xy"]))
            self.assertTrue(any(p["observe"] == "0" for p in points))
            with self.assertRaises(FileExistsError):
                enregistrer_automatique(resultat, carte, dossier)

    def test_fond_uniforme_et_validation(self):
        for carte in (np.zeros((100, 120)), np.ones((100, 120))):
            resultat = segmenter_automatiquement(carte)
            self.assertEqual(len(resultat["traces"]), 0)
            self.assertFalse(resultat["masque"].any())
        with self.assertRaises(ValueError):
            segmenter_automatiquement(np.full((100, 120), np.nan))
        for param in (ParametresAutomatiques(essais_max=0),
                      ParametresAutomatiques(longueur_min=-1),
                      ParametresAutomatiques(distance_min=20),
                      ParametresAutomatiques(signal_germe_min=float("nan"))):
            with self.assertRaises(ValueError):
                segmenter_automatiquement(np.zeros((100, 120)), param)


if __name__ == "__main__":
    unittest.main()
