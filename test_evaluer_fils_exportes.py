import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from evaluer_fils_exportes import evaluer
from suivre_fil_en_z import lire_ancre_csv


class TestEvaluationDesFils(unittest.TestCase):
    def test_mesure_fil_et_garde_coupes_manquantes(self):
        with TemporaryDirectory() as temporaire:
            dossier = Path(temporaire)
            coupe = dossier/"coupe_00002"
            coupe.mkdir()
            pixels = np.zeros((30, 40), dtype=np.uint8)
            pixels[12, 10:21] = 255
            Image.fromarray(pixels).save(coupe/"squelette_fil_unique.png")
            bilan = {"source": {"coupe_fiji": 2}, "composantes_squelette": 1,
                     "extremites_squelette": 2, "jonctions_squelette": 0}
            fiche = coupe/"bilan_fil_unique.json"
            fiche.write_text(json.dumps(bilan), encoding="utf-8")
            volume = SimpleNamespace(forme=(10, 30, 40))
            points = np.array([[10, 15], [20, 15]])
            profils = {1: {"annote": points}, 2: {"annote": points}}
            lignes, preuves = evaluer(volume, profils, [dossier])
            self.assertEqual([ligne["statut"] for ligne in lignes], ["export_absent", "mesure"])
            self.assertEqual(lignes[1]["distance_moyenne_profil_vers_squelette_px"], 3.)
            self.assertEqual(lignes[1]["profil_retrouve_a_3px_pct"], 100.)
            self.assertEqual(len(preuves), 1)
            bilan["source"]["coupe_fiji"] = 1
            fiche.write_text(json.dumps(bilan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Fiji 2"):
                evaluer(volume, profils, [dossier])

    def test_ancre_ordonne_et_verifie_le_numero_fiji(self):
        with TemporaryDirectory() as temporaire:
            fichier = Path(temporaire)/"profil.csv"
            fichier.write_text("coupe_fiji,profil,ordre,x_raw,y_raw\n"
                               + "".join(f"2,unique,{i},{i},5\n" for i in range(11, -1, -1)),
                               encoding="utf-8")
            points, _ = lire_ancre_csv(fichier, 2., numero_ancre=2, rayon_lissage=2.)
            np.testing.assert_array_equal(points[[0, -1]], [[0, 5], [11, 5]])
            with self.assertRaisesRegex(ValueError, "Fiji"):
                lire_ancre_csv(fichier, 2., numero_ancre=1)


if __name__ == "__main__":
    unittest.main()
