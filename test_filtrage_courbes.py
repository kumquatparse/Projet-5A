"""Vérifie la suppression des embranchements sans effacer les courbes utiles."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from filtrage_courbes import (
    reduire_ramifications, filtrer_resultat, filtrer_etat_suivi, decrire_squelette,
)
from suivi_intercoupes import suivre_coupe


class FiltrageTests(unittest.TestCase):
    def test_enleve_branche_perpendiculaire_conserve_ligne(self):
        s = np.zeros((210, 160), bool)
        s[20:191, 75] = True
        s[100, 75:111] = True
        r = np.full(s.shape, .1, np.float32)
        r[20:191, 75] = 1
        propre, b = reduire_ramifications(s, r, longueur_min=60)
        self.assertGreater(np.mean(propre[20:191, 75]), .97)
        self.assertFalse(propre[:, 80:].any())
        self.assertEqual(b["apres"]["jonctions"], 0)
        self.assertTrue((~propre | s).all())

    def test_echelle_parallele_sans_ponts_ni_fusion(self):
        s = np.zeros((240, 220), bool)
        r = np.full(s.shape, .1, np.float32)
        for y in (40, 80, 120, 160, 200):
            s[y, 45:166] = True
        for x in (45, 105, 165):
            s[20:221, x] = True
            r[20:221, x] = 1
        propre, b = reduire_ramifications(s, r, longueur_min=80)
        self.assertEqual(b["apres"]["jonctions"], 0)
        self.assertEqual(b["apres"]["fragments"], 3)
        for x in (45, 105, 165):
            self.assertGreater(np.mean(propre[20:221, x]), .95)

    def test_conserve_le_pli_en_u(self):
        vrai = np.zeros((170, 180), bool)
        vrai[20:111, 60] = vrai[20:111, 110] = True
        theta = np.linspace(0, np.pi, 500)
        yy, xx = np.rint(110+25*np.sin(theta)).astype(int), np.rint(85+25*np.cos(theta)).astype(int)
        vrai[yy, xx] = True
        vrai = skeletonize(vrai)
        s = vrai.copy()
        s[70, 110:141] = True
        s[90, 30:61] = True
        r = np.full(s.shape, .05, np.float32)
        r[vrai] = 1
        propre, b = reduire_ramifications(s, r, longueur_min=80)
        distances = ndi.distance_transform_edt(~propre)
        self.assertGreater(np.mean(distances[vrai] <= 1), .95)
        self.assertLess(distances[135, 85], 2)
        self.assertEqual(b["apres"]["jonctions"], 0)

    def test_conserve_courbe_fermee_lisse(self):
        s = np.zeros((100, 100), bool)
        theta = np.linspace(0, 2*np.pi, 1000)
        s[np.rint(50+22*np.sin(theta)).astype(int), np.rint(50+22*np.cos(theta)).astype(int)] = True
        s = skeletonize(s)
        propre, b = reduire_ramifications(s, longueur_min=60)
        np.testing.assert_array_equal(propre, s)
        self.assertEqual(b["apres"]["extremites"], 0)

    def test_elimine_fragments_courts_et_image_vide(self):
        s = np.zeros((150, 150), bool)
        s[20, 10:22] = True
        s[80, 20:141] = True
        propre, b = reduire_ramifications(s, longueur_min=60)
        self.assertFalse(propre[20].any())
        self.assertTrue(propre[80, 20:141].all())
        vide, _ = reduire_ramifications(np.zeros_like(s))
        self.assertFalse(vide.any())

    def test_etat_propage_et_exports_restent_sans_jonction(self):
        s = np.zeros((180, 150), bool)
        s[10:171, 70] = s[90, 70:111] = True
        r = {"gris": s.astype(np.float32), "reponse": s.astype(np.float32),
             "masque": ndi.binary_dilation(s), "squelette": s.copy(),
             "seuil_bas": .1, "seuil_haut": .3}
        etat = suivre_coupe(r)
        b = filtrer_etat_suivi(r, etat, longueur_min=80)
        self.assertEqual(decrire_squelette(etat.squelette)["jonctions"], 0)
        self.assertTrue((etat.confiance[~etat.squelette] == 0).all())
        self.assertEqual(b["apres"]["jonctions"], 0)
        np.testing.assert_array_equal(r["squelette_suivi_z"], r["squelette"])
        np.testing.assert_array_equal(r["squelette_observe_affichage_z"] | r["squelette_recupere_z"],
                                      r["squelette"])

    def test_parametres_et_reponse_invalides(self):
        s = np.zeros((30, 40), bool)
        for kwargs in (dict(longueur_min=float("nan")), dict(recul=2),
                       dict(variation_max=0), dict(reponse=np.ones((2, 3)))):
            with self.assertRaises(ValueError):
                reduire_ramifications(s, **kwargs)

    def test_cli_filtre_par_defaut(self):
        yy, xx = np.mgrid[:180, :180]
        image = (.1 + .8*np.exp(-.5*((xx-80)/2)**2)
                 + .5*np.exp(-.5*((yy-90)/2)**2)*(xx >= 80)*(xx < 125))
        root = Path("tmp/tests")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporaire:
            dossier = Path(temporaire)
            source = dossier/"branche.tif"
            Image.fromarray(np.uint16(image*30000+10000)).save(source)
            sortie = dossier/"sortie"
            execution = subprocess.run([sys.executable, "detection_tablette.py", str(source),
                                        "--sortie", str(sortie)], capture_output=True)
            self.assertEqual(execution.returncode, 0, execution.stderr.decode(errors="replace"))
            resultat = next(sortie.iterdir())
            bilan = json.loads((resultat/"bilan_filtrage_branches.json").read_text(encoding="utf-8"))
            self.assertEqual(bilan["detection"]["apres"]["jonctions"], 0)
            with Image.open(resultat/"squelette.png") as im:
                propre = np.array(im) > 0
            self.assertGreater(propre.sum(), 100)


if __name__ == "__main__":
    unittest.main()
