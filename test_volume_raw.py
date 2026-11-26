"""Lecture RAW : axes, ordre des octets, numérotation, bruit et source intacte."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from volume_raw import VolumeRaw


class RawTests(unittest.TestCase):
    def setUp(self):
        racine = Path("tmp/tests")
        racine.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=racine)
        self.dossier = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def ecrire(self, donnees, ordre="little", description=True):
        source = self.dossier / "échantillon.raw"
        dtype = donnees.dtype.newbyteorder("<" if ordre == "little" else ">")
        donnees.astype(dtype).tofile(source)
        if description:
            z, y, x = donnees.shape
            Path(str(source)+".info").write_text(
                f"NUM_X = {x}\nNUM_Y = {y}\nNUM_Z = {z}\n! DATA FORMAT : {dtype.name.upper()}\n",
                encoding="utf-8",
            )
        return source

    def test_axes_lecture_16_bits_et_source_intacte(self):
        donnees = (45000+np.arange(3*4*5)).astype(np.uint16).reshape(3, 4, 5)
        source = self.ecrire(donnees)
        avant = source.read_bytes()
        with VolumeRaw(source, ordre="little") as volume:
            coupe = volume.coupe(1)
            np.testing.assert_array_equal(coupe, donnees[1])
            coupe[:] = 0  # La coupe rendue est indépendante du fichier d'origine.
            np.testing.assert_array_equal(volume.coupe(1), donnees[1])
        self.assertEqual(avant, source.read_bytes())

    def test_big_endian_et_offset(self):
        donnees = (1000+np.arange(60)).astype(np.uint16).reshape(3, 4, 5)
        source = self.ecrire(donnees, ordre="big", description=False)
        source.write_bytes(b"HEADER12"+source.read_bytes())
        with VolumeRaw(source, forme=donnees.shape, type_pixels="uint16",
                       ordre="big", decalage=8) as volume:
            np.testing.assert_array_equal(volume.coupe(2), donnees[2])

    def test_pas_de_deviner_ordre_ou_dimensions_inconnus(self):
        donnees = np.zeros((3, 4, 5), np.uint16)
        source = self.ecrire(donnees)
        with self.assertRaisesRegex(ValueError, "ordre des octets"):
            VolumeRaw(source)
        Path(str(source)+".info").unlink()
        with self.assertRaisesRegex(ValueError, "description complète"):
            VolumeRaw(source, ordre="little")

    def test_taille_incoherente_et_coupes_hors_volume(self):
        source = self.ecrire(np.zeros((3, 4, 5), np.uint16))
        with self.assertRaisesRegex(ValueError, "Taille RAW incohérente"):
            VolumeRaw(source, forme=(4, 4, 5), ordre="little")
        with VolumeRaw(source, ordre="little") as volume:
            for index in (-1, 3):
                with self.assertRaises(ValueError):
                    volume.coupe(index)
            with self.assertRaises(ValueError):
                volume.coupe(1, voisinage=-1)

    def test_voisinage_reduit_bruit_et_ne_cree_pas_de_bord_noir(self):
        yy, xx = np.mgrid[:40, :50]
        fond = 20+xx/50+yy/40
        donnees = (fond+np.random.default_rng(42).normal(0, 0.8, (9, 40, 50))).astype(np.float32)
        source = self.ecrire(donnees)
        with VolumeRaw(source, ordre="little") as volume:
            bruit_initial = np.std(volume.coupe(4)-fond)
            bruit_lisse = np.std(volume.coupe(4, voisinage=3)-fond)
            self.assertLess(bruit_lisse, 0.6*bruit_initial)
            self.assertLess(abs(float(np.mean(volume.coupe(0, voisinage=3)-fond))), 0.1)

    def test_cli_selection_fiji_et_suivi(self):
        yy, _ = np.mgrid[:80, :100]
        donnees = np.array([40000+15000*np.exp(-0.5*((yy-y)/2)**2)
                           for y in (20, 40, 60)], dtype=np.uint16)
        source = self.ecrire(donnees)
        avant = source.read_bytes()
        sortie = self.dossier / "resultats"
        commande = [sys.executable, "detection_tablette.py", str(source),
                    "--raw-order", "little", "--coupes", "2", "--continuite",
                    "--mode-suivi", "global", "--sortie", str(sortie)]
        execution = subprocess.run(commande, capture_output=True)
        self.assertEqual(execution.returncode, 0, execution.stderr.decode(errors="replace"))
        dossiers = list(sortie.iterdir())
        self.assertEqual(len(dossiers), 1)
        bilan = json.loads((dossiers[0]/"parametres.json").read_text(encoding="utf-8"))
        self.assertEqual(bilan["index_coupe"], 1)
        self.assertEqual(bilan["numero_coupe_FIJI"], 2)
        self.assertEqual(bilan["raw"]["forme_z_y_x"], [3, 80, 100])
        with Image.open(dossiers[0]/"squelette.png") as image:
            yy, _ = np.nonzero(np.asarray(image))
        self.assertAlmostEqual(float(np.median(yy)), 40, delta=1)
        self.assertEqual(source.read_bytes(), avant)


if __name__ == "__main__":
    unittest.main()
