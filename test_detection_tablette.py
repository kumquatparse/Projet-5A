"""Contrôles synthétiques ; ils ne remplacent pas des annotations du volume réel."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from detection_tablette import detecter_couches


def plis_synthetiques():
    """Trois lignes courbes séparées, d'intensités différentes, avec du bruit."""
    yy, xx = np.mgrid[:180, :240]
    image = np.full(xx.shape, 0.15, dtype=np.float32)
    verites = []
    for niveau, amplitude in [(38, 0.65), (85, 0.45), (132, 0.55)]:
        ligne_y = niveau + 9 * np.sin(np.arange(240) / 38)
        image += amplitude * np.exp(-0.5 * ((yy - ligne_y) / 1.8) ** 2)
        trace = np.zeros(xx.shape, dtype=bool)
        trace[np.rint(ligne_y[15:-15]).astype(int), np.arange(15, 225)] = True
        verites.append(trace)
    image += np.random.default_rng(42).normal(0, 0.008, image.shape)
    return image, verites


class DetectionTests(unittest.TestCase):
    def test_images_constantes_sans_fausse_couche(self):
        for valeur in [0, 128, 50000]:
            resultat = detecter_couches(np.full((100, 100), valeur, dtype=np.uint16))
            self.assertFalse(resultat["masque"].any())
            self.assertFalse(resultat["squelette"].any())

    def test_trois_plis_conserves_et_non_fusionnes(self):
        image, verites = plis_synthetiques()
        resultat = detecter_couches(image)
        distances = ndi.distance_transform_edt(~resultat["squelette"])
        etiquettes, _ = ndi.label(resultat["masque"], np.ones((3, 3)))
        identifiants = []
        for verite in verites:
            rappel = float(np.mean(distances[verite] <= 2))
            self.assertGreater(rappel, 0.95)
            ids, comptes = np.unique(etiquettes[verite], return_counts=True)
            principal = int(ids[np.argmax(comptes)])
            self.assertNotEqual(principal, 0)
            identifiants.append(principal)
        self.assertEqual(len(set(identifiants)), 3)

    def test_lignes_sombres(self):
        image, verites = plis_synthetiques()
        resultat = detecter_couches(1 - image, lignes_sombres=True)
        distances = ndi.distance_transform_edt(~resultat["squelette"])
        for verite in verites:
            self.assertGreater(float(np.mean(distances[verite] <= 2)), 0.95)

    def test_16_bits_a_forte_valeur_moyenne(self):
        image, verites = plis_synthetiques()
        image16 = np.rint(45000 + 15000 * image).astype(np.uint16)
        resultat = detecter_couches(image16)
        distances = ndi.distance_transform_edt(~resultat["squelette"])
        for verite in verites:
            self.assertGreater(float(np.mean(distances[verite] <= 2)), 0.95)

    def test_rotation_des_plis(self):
        image, verites = plis_synthetiques()
        resultat = detecter_couches(np.rot90(image))
        distances = ndi.distance_transform_edt(~resultat["squelette"])
        for verite in verites:
            self.assertGreater(float(np.mean(distances[np.rot90(verite)] <= 2)), 0.95)

    def test_parametres_invalides(self):
        image = np.zeros((30, 30))
        for parametres in [dict(sigmas=(0,)), dict(ratio_bas=0), dict(bord=15),
                           dict(taille_min=0), dict(facteur_seuil=float("nan"))]:
            with self.assertRaises(ValueError):
                detecter_couches(image, **parametres)

    def test_cli_tiff_multipage_16_bits_et_chemin_unicode(self):
        image, _ = plis_synthetiques()
        image16 = np.rint(45000 + 15000 * image).astype(np.uint16)
        # Les fichiers temporaires restent dans l'espace de travail.
        racine = Path("tmp/tests")
        racine.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=racine) as temporaire:
            dossier = Path(temporaire)
            source = dossier / "coupes_étalonnées.tif"
            Image.fromarray(image16).save(
                source, save_all=True,
                append_images=[Image.fromarray(np.full_like(image16, 45000))],
            )
            sortie = dossier / "sortie"
            commande = [sys.executable, "detection_tablette.py", str(source),
                        "--sortie", str(sortie)]
            execution = subprocess.run(commande, capture_output=True)
            self.assertEqual(execution.returncode, 0, execution.stderr.decode(errors="replace"))
            bilans = sorted(sortie.glob("*/parametres.json"))
            self.assertEqual(len(bilans), 2)
            premier, second = [json.loads(p.read_text(encoding="utf-8")) for p in bilans]
            self.assertGreater(premier["pixels_squelette"], 500)
            self.assertEqual(second["pixels_squelette"], 0)
            self.assertEqual(second["index_coupe"], 1)


if __name__ == "__main__":
    unittest.main()
