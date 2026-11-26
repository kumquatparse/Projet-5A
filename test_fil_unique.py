"""Un fil complet sur une spirale analytique, sans guide ni coordonnées fournies."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from fil_unique import construire_fil_unique, enregistrer_fil_unique
from suivi_couches import voisins_graphe


class FilUniqueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        theta = np.linspace(0, 7.5*np.pi, 5000)
        rayon = 12+2.1*theta
        cls.reference = np.column_stack([220+(100+rayon)*np.cos(theta),
                                         140+rayon*np.sin(theta)])
        y, x = np.mgrid[:280, :440]
        distance = cKDTree(cls.reference).query(np.column_stack([x.ravel(), y.ravel()]))[0]
        cls.reponse = np.exp(-.5*(distance.reshape(x.shape)/2)**2).astype(np.float32)
        cls.gris = .15+.75*cls.reponse
        cls.resultat = construire_fil_unique(cls.reponse, cls.gris, separation=6)

    def test_un_parcours_couvre_la_spirale_sans_croisement(self):
        resultat = self.resultat
        self.assertEqual(resultat["nombre_fils"], 1)
        self.assertEqual(resultat["nombre_traversees"], 8)
        self.assertEqual(resultat["geometrie"]["intersections"], 0)
        distance = cKDTree(resultat["points_xy"]).query(self.reference)[0]
        self.assertGreater(float(np.mean(distance < 8)), .85)
        pas = np.linalg.norm(np.diff(resultat["points_xy"], axis=0), axis=1)
        self.assertLess(float(pas.max()), 1.5)
        self.assertGreater(float(pas.min()), 0.)

    def test_rotation_de_la_coupe_sans_reperes(self):
        resultat = construire_fil_unique(np.rot90(self.reponse), np.rot90(self.gris), separation=6)
        reference = np.column_stack([self.reference[:, 1], self.reponse.shape[1]-1-self.reference[:, 0]])
        distance = cKDTree(resultat["points_xy"]).query(reference)[0]
        self.assertGreater(float(np.mean(distance < 8)), .85)
        self.assertEqual(resultat["geometrie"]["intersections"], 0)

    def test_export_un_fil_deux_extremites_zero_branche(self):
        with tempfile.TemporaryDirectory() as temp:
            dossier = Path(temp)/"un_fil"
            enregistrer_fil_unique(self.resultat, self.gris, dossier, {"coupe_fiji": None})
            masque = np.asarray(Image.open(dossier/"squelette_fil_unique.png")) > 0
            self.assertEqual(ndi.label(masque, np.ones((3, 3)))[1], 1)
            graphe = voisins_graphe(masque)
            self.assertEqual(sum(len(v) == 1 for v in graphe.values()), 2)
            self.assertEqual(sum(len(v) > 2 for v in graphe.values()), 0)
            bilan = json.loads((dossier/"bilan_fil_unique.json").read_text(encoding="utf-8"))
            self.assertEqual(bilan["nombre_fils"], 1)
            with (dossier/"fil_unique.csv").open(encoding="utf-8", newline="") as fichier:
                points = list(csv.DictReader(fichier))
            self.assertEqual({p["fil"] for p in points}, {"1"})
            self.assertTrue(all(float(a["s_px"]) < float(b["s_px"]) for a, b in zip(points, points[1:])))
            with self.assertRaises(FileExistsError):
                enregistrer_fil_unique(self.resultat, self.gris, dossier)

    def test_coupe_incompatible_signalee(self):
        for reponse, gris in ((np.zeros((80, 100)), np.zeros((80, 100))),
                              (np.ones((100, 100)), np.ones((100, 100))),
                              (np.full((80, 100), np.nan), np.zeros((80, 100)))):
            with self.assertRaises(ValueError):
                construire_fil_unique(reponse, gris)

    def test_guidage_appris_invalide_refuse(self):
        with self.assertRaisesRegex(ValueError, "probabilité"):
            construire_fil_unique(self.reponse, self.gris, separation=6,
                                   carte_apprise=np.full(self.gris.shape, np.nan))


if __name__ == "__main__":
    unittest.main()
