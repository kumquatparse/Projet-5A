"""Vérifie le repère RAW et le contrôle des statuts du paquet Fiji."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from evaluer_profils_king import lire_profils
from preparer_references_profils import (CHAMPS_FIJI, assembler, exporter,
                                         lire_trace)


class ReferencesFijiTests(unittest.TestCase):
    def setUp(self):
        temporaire = TemporaryDirectory()
        self.addCleanup(temporaire.cleanup)
        self.dossier = Path(temporaire.name)
        self.source = self.dossier / "mini.raw"
        self.volume = (48000 + np.arange(3 * 5 * 9)).astype("<u2").reshape(3, 5, 9)
        self.volume.tofile(self.source)
        self.source.with_suffix(".raw.info").write_text(
            "NUM_Z = 3\nNUM_Y = 5\nNUM_X = 9\n! DATA FORMAT : UINT16\n", encoding="utf-8")
        self.paquet = self.dossier / "paquet"
        self.sortie = self.dossier / "sortie"
        exporter(self.source, "little", (2, 3), self.paquet)
        manifeste = json.loads((self.paquet / "manifeste.json").read_text(encoding="utf-8"))
        self.coupe = manifeste["coupes"][0]
        self.trace = self.paquet / self.coupe["trace_fiji"]
        self.tiff = self.paquet / self.coupe["image"]
        self.validation = self.paquet / "validation.csv"

    def ecrire_trace(self, points, titre="fiji_00002.tif"):
        with self.trace.open("w", newline="", encoding="utf-8") as fichier:
            table = csv.writer(fichier)
            table.writerow(CHAMPS_FIJI)
            table.writerows((titre, 9, 5, *point) for point in points)

    def test_export_import_et_ordre_xy(self):
        with Image.open(self.tiff) as image:
            np.testing.assert_array_equal(image, self.volume[1])
        self.ecrire_trace([(1, 5, 2), (2, 7, 3.75), (0, 1.5, 0)])
        with self.assertRaisesRegex(ValueError, "Aucun tracé manuel validé"):
            assembler(self.paquet, self.sortie)
        self.assertFalse(self.sortie.exists())
        contenu = self.validation.read_text(encoding="utf-8-sig")
        self.validation.write_text(contenu.replace("2;a_tracer;;", "2;valide;Témoin de test;"),
                                  encoding="utf-8-sig")
        self.assertEqual(assembler(self.paquet, self.sortie), (1, 3))
        profils = lire_profils(self.sortie / "profils_manuels_raw.csv", "raw")
        self.assertEqual(list(profils), [2])
        np.testing.assert_array_equal(profils[2]["fil_manuel_independant"],
                                      [[1.5, 0], [5, 2], [7, 3.75]])
        provenance = json.loads((self.sortie / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual([coupe["statut"] for coupe in provenance["coupes"]], ["valide", "a_tracer"])
        self.assertIn("trace_fiji_sha256", provenance["coupes"][0])
        with self.tiff.open("ab") as fichier:
            fichier.write(b"TIFF modifie")
        with self.assertRaisesRegex(ValueError, "TIFF a changé"):
            assembler(self.paquet, self.dossier / "sortie_alteree")

    def test_rejette_mauvaise_image_coordonnees_ordre_et_boucle(self):
        points = [(0, 1.5, 0), (1, 5, 2), (2, 7, 3.75)]
        self.ecrire_trace(points, titre="fiji_00003.tif")
        with self.assertRaisesRegex(ValueError, "titre ou dimensions"):
            lire_trace(self.trace, self.coupe)
        cas = [((2, "NaN", 1), "coordonnée hors image"),
               ((2, 6, 5), "coordonnée hors image"),
               ((0, 7, 1), "sans trous ni doublons"),
               ((2, 1.5, 0), "un fil ouvert")]
        for dernier, erreur in cas:
            with self.subTest(dernier=dernier):
                self.ecrire_trace([*points[:2], dernier])
                with self.assertRaisesRegex(ValueError, erreur):
                    lire_trace(self.trace, self.coupe)


if __name__ == "__main__":
    unittest.main()
