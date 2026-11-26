"""Tests de calcul et de provenance ; aucune prétention de précision sur le RAW."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

TORCH_DISPONIBLE = importlib.util.find_spec("torch") is not None
if TORCH_DISPONIBLE:
    import torch
    from unet_plis import (PetitUNet, charger_modele, entrainer_reel, image_synthetique, lire_annotations_validees,
                           perte_segmentation, predire_carte)


@unittest.skipUnless(TORCH_DISPONIBLE, "Dépendance optionnelle PyTorch absente")
class UNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_synthetique_reproductible_et_masque_geometrique(self):
        image, masque = image_synthetique(12, 64)
        image2, masque2 = image_synthetique(12, 64)
        np.testing.assert_array_equal(image, image2)
        np.testing.assert_array_equal(masque, masque2)
        self.assertEqual(image.shape, (64, 64))
        self.assertTrue(np.isfinite(image).all())
        self.assertTrue(set(np.unique(masque)) <= {0., 1.})
        self.assertGreater(float(masque.mean()), .01)
        self.assertLess(float(masque.mean()), .5)

    def test_reseau_et_perte_topologique_differentiables(self):
        modele = PetitUNet()
        entree = torch.rand(2, 1, 40, 48)
        cible = torch.zeros_like(entree)
        cible[:, :, 16:19, 5:40] = 1
        logits = modele(entree)
        self.assertEqual(logits.shape, cible.shape)
        perte = perte_segmentation(logits, cible)
        perte.backward()
        self.assertTrue(torch.isfinite(perte))
        gradients = [p.grad for p in modele.parameters() if p.grad is not None]
        self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)

    def test_prediction_par_tuiles_sans_trou_aux_bords(self):
        class Constant(torch.nn.Module):
            def forward(self, x):
                return torch.zeros_like(x)
        carte = predire_carte(Constant(), np.zeros((51, 29), np.float32), taille=32, recouvrement=8)
        self.assertEqual(carte.shape, (51, 29))
        np.testing.assert_allclose(carte, .5, atol=1e-6)
        complete = predire_carte(Constant(), np.zeros((51, 29), np.float32))
        np.testing.assert_allclose(complete, carte)

    def test_poids_rechargeables_avec_provenance(self):
        modele = PetitUNet()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"modele.pt"
            torch.save({"state_dict": modele.state_dict(), "largeur": 8, "provenance": "synthetique"}, path)
            copie, provenance = charger_modele(path)
            self.assertEqual(provenance, "synthetique")
            for a, b in zip(modele.parameters(), copie.parameters()):
                torch.testing.assert_close(a, b)

    def test_pseudo_annotations_non_validees_refusees(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"annotations.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["validation_humaine", "masque_corrige", "split_z", "image"])
                writer.writeheader()
                writer.writerow({"validation_humaine": "non", "masque_corrige": "auto.png", "split_z": "train", "image": "raw.tif"})
            with self.assertRaisesRegex(ValueError, "corrigés et validés"):
                lire_annotations_validees(path)

    def _manifeste_synthetique(self, dossier):
        lignes = []
        for numero, bloc, graine in ((30, "train", 12), (300, "validation", 13), (700, "test", 14)):
            image, masque = image_synthetique(graine, 48)
            Image.fromarray(np.uint16(image*65535)).save(dossier/f"image_synthetique_{numero}.png")
            Image.fromarray(np.uint8(masque*255)).save(dossier/f"masque_synthetique_{numero}.png")
            lignes.append({"coupe_fiji": numero, "volume": "fixture_synthetique", "split_z": bloc,
                           "image": f"image_synthetique_{numero}.png", "masque_corrige": f"masque_synthetique_{numero}.png",
                           "validation_humaine": "oui", "masque_propose": ""})
        return lignes

    def _ecrire_manifeste_synthetique(self, path, lignes):
        with path.open("w", encoding="utf-8", newline="") as f:
            table = csv.DictWriter(f, fieldnames=list(lignes[0]))
            table.writeheader()
            table.writerows(lignes)

    def test_fuites_entre_blocs_refusees_sur_positions_et_pixels(self):
        with tempfile.TemporaryDirectory() as temp:
            dossier = Path(temp)
            path = dossier/"fixture_synthetique.csv"
            lignes = self._manifeste_synthetique(dossier)
            lignes[1]["coupe_fiji"] = 35
            self._ecrire_manifeste_synthetique(path, lignes)
            with self.assertRaisesRegex(ValueError, "trop proches"):
                entrainer_reel(path, dossier/"rejet", iterations=1)
            lignes[1]["coupe_fiji"] = 300
            source, destination = (dossier/ligne["image"] for ligne in lignes[:2])
            with Image.open(source) as image:
                image.save(destination, compress_level=1)
            self._ecrire_manifeste_synthetique(path, lignes)
            with self.assertRaisesRegex(ValueError, "pixels identiques"):
                entrainer_reel(path, dossier/"rejet", iterations=1)
            self.assertFalse((dossier/"rejet").exists())

    def test_entrainement_corrige_reproductible_sur_fixture_synthetique(self):
        with tempfile.TemporaryDirectory() as temp:
            dossier = Path(temp)
            path = dossier/"fixture_synthetique.csv"
            self._ecrire_manifeste_synthetique(path, self._manifeste_synthetique(dossier))
            premier, second = (entrainer_reel(path, dossier/nom, iterations=2, taille=32, lot=2)
                               for nom in ("premier", "second"))
            for cle in ("poids_sha256", "manifeste_sha256", "historique", "validation", "test_final"):
                self.assertEqual(premier[cle], second[cle])
            self.assertEqual(premier["nombre_images_par_bloc"], {"train": 1, "validation": 1, "test": 1})
            rapport = json.loads((dossier/"premier"/"bilan_apprentissage.json").read_text(encoding="utf-8"))
            self.assertEqual(rapport["test_final"]["images"], 1)
            self.assertEqual({ann["volume"] for ann in rapport["annotations"]}, {"fixture_synthetique"})
            modele, provenance = charger_modele(dossier/"premier"/"unet_reel.pt")
            self.assertEqual(provenance, "masques_corriges_declares_valides")
            self.assertGreater(sum(p.numel() for p in modele.parameters()), 0)


if __name__ == "__main__":
    unittest.main()
