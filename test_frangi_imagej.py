"""Contrôles du portage Frangi 2D et de son intégration au suivi causal."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import tifffile

from detection_tablette import detecter_couches
from frangi_imagej import frangi_imagej_2d


class FrangiTests(unittest.TestCase):
    def test_reference_scalaire_espacements_et_bords(self):
        image = np.random.default_rng(3).uniform(30000, 50000, (9, 11))
        s, dx, dy = 2, 1.7, .8
        reponse, _ = frangi_imagej_2d(image, (s,), (dx, dy), gauss=False)
        p = np.pad(image, s, mode="reflect")
        reference = np.zeros_like(image)
        for y in range(image.shape[0]):
            for x in range(image.shape[1]):
                yy, xx = y+s, x+s
                h = np.empty((2, 2))
                h[0, 0] = (p[yy, xx+s]-2*p[yy, xx]+p[yy, xx-s])/(2*(s*dx)**2)
                h[1, 1] = (p[yy+s, xx]-2*p[yy, xx]+p[yy-s, xx])/(2*(s*dy)**2)
                h[0, 1] = h[1, 0] = (p[yy+s, xx+s]-2*p[yy, xx]+p[yy-s, xx-s])/(2*s*s*(dx*dx+dy*dy))
                l1, l2 = sorted(np.linalg.eigvalsh(h), key=abs)
                if l2 < 0:
                    reference[y, x] = np.exp(-2*(l1/l2)**2)*(-np.expm1(-np.sum(h*h)/450))
        np.testing.assert_allclose(reponse, reference, rtol=1e-6, atol=1e-8)

    def test_polarite_claire_et_sombre(self):
        yy, _ = np.mgrid[:81, :100]
        image = 30000+15000*np.exp(-.5*((yy-40)/2)**2)
        clair, _ = frangi_imagej_2d(image, (2,), gauss=False)
        sombre, _ = frangi_imagej_2d(image, (2,), gauss=False, lignes_sombres=True)
        self.assertGreater(float(clair[40, 50]), .8)
        self.assertEqual(float(sombre[40, 50]), 0.)
        inverse, _ = frangi_imagej_2d(65535-image, (2,), gauss=False, lignes_sombres=True)
        np.testing.assert_allclose(inverse, clair, atol=1e-7)

    def test_maximum_multiechelle_independant_ordre(self):
        image = np.random.default_rng(42).uniform(1000, 60000, (45, 53))
        a, cartes = frangi_imagej_2d(image, (2, 5))
        b, _ = frangi_imagej_2d(image, (5, 2))
        np.testing.assert_array_equal(a, np.maximum(cartes[2], cartes[5]))
        np.testing.assert_array_equal(a, b)

    def test_gauss_et_source_non_modifiee(self):
        image = np.zeros((61, 67), dtype=np.uint16)
        image[30, 33] = 60000
        copie = image.copy()
        a, _ = frangi_imagej_2d(image, (2,), gauss=False)
        b, _ = frangi_imagej_2d(image, (2,), gauss=True)
        self.assertFalse(np.allclose(a, b))
        np.testing.assert_array_equal(image, copie)
        for valeur in (0, 40000):
            c, _ = frangi_imagej_2d(np.full((25, 25), valeur), (2, 5))
            self.assertFalse(c.any())

    def test_conserve_unite_intensite_avant_c15(self):
        yy, _ = np.mgrid[:81, :100]
        image = 30000+15000*np.exp(-.5*((yy-40)/2)**2)
        brut, _ = frangi_imagej_2d(image, (2,))
        normalise, _ = frangi_imagej_2d(image/65535, (2,))
        self.assertGreater(float(brut.max()), .5)
        self.assertLess(float(normalise.max()), 1e-4)

    def test_parametres_invalides(self):
        image = np.zeros((20, 20))
        for p in [dict(echelles=()), dict(echelles=(0,)), dict(echelles=(2.5,)),
                  dict(echelles=(2, 2)), dict(spacing_xy=(1, 1, 1)),
                  dict(spacing_xy=(0, 1)), dict(spacing_xy=(float("nan"), 1)), dict(gauss="oui")]:
            with self.assertRaises(ValueError):
                frangi_imagej_2d(image, **p)
        with self.assertRaises(ValueError):
            detecter_couches(image, filtre="autre")
        with self.assertRaises(ValueError):
            detecter_couches(image, filtre="frangi", contraste_local=True)

    def test_sato_par_defaut_inchange(self):
        image = np.random.default_rng(2).uniform(size=(60, 70))
        a, b = detecter_couches(image), detecter_couches(image, filtre="sato")
        for cle in ("reponse", "masque", "squelette"):
            np.testing.assert_array_equal(a[cle], b[cle])

    def test_cli_frangi_reference_et_exports(self):
        racine = Path("tmp/tests")
        racine.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=racine) as temp:
            d = Path(temp)
            yy, _ = np.mgrid[:100, :130]
            image = np.uint16(30000+20000*np.exp(-.5*((yy-45)/3)**2))
            source = d/"exemple.raw"
            np.stack([image, image]).tofile(source)
            Path(str(source)+".info").write_text("NUM_X = 130\nNUM_Y = 100\nNUM_Z = 2\n! DATA FORMAT : UINT16\n", encoding="utf-8")
            sortie = d/"resultats"
            execution = subprocess.run([
                sys.executable, "detection_tablette.py", str(source), "--raw-order", "little",
                "--coupes", "2", "--suivi-z", "--filtre", "frangi", "--no-frangi-gauss",
                "--filtrage-branches", "aucun", "--sortie", str(sortie),
            ], capture_output=True)
            self.assertEqual(execution.returncode, 0, execution.stderr.decode(errors="replace"))
            dossier = next(sortie.iterdir())
            p = json.loads((dossier/"parametres.json").read_text(encoding="utf-8"))
            self.assertEqual(p["filtre"], "frangi")
            self.assertFalse(p["configuration_filtre"]["gauss_par_echelle"])
            self.assertEqual(p["suivi_z"]["numero_FIJI_precedent"], 1)
            self.assertTrue(p["suivi_z"]["amorcage_independant_n_moins_1"])
            attendu = detecter_couches(image, filtre="frangi", frangi_gauss=False)
            np.testing.assert_array_equal(tifffile.imread(dossier/"reponse_filtre_brute.tif"), attendu["reponse_filtre_brute"])
            for s in (2, 5):
                self.assertTrue((dossier/f"frangi_echelle_{s}.tif").exists())
            self.assertTrue((dossier/"reponse_filtre_normalisee.tif").exists())


if __name__ == "__main__":
    unittest.main()
