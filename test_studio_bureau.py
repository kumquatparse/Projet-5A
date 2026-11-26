"""Parcours natifs : pas de navigateur, aperçu et vraie extraction asynchrone."""

from pathlib import Path
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from studio_tablette.bureau import Application
from studio_tablette.catalogue import OUTILS


class BureauTests(unittest.TestCase):
    def setUp(self):
        self.racine = Path(__file__).resolve().parent
        (self.racine / "tmp").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=self.racine / "tmp")
        self.addCleanup(self.temp.cleanup)
        self.dossier = Path(self.temp.name)
        self.fenetre = tk.Tk()
        self.fenetre.withdraw()
        self.addCleanup(self.fenetre.destroy)
        self.app = Application(self.fenetre, self.racine)
        self.app.studio.dossier = self.dossier / "studio"
        self.donnees = np.arange(3*8*10, dtype=np.uint16).reshape(3, 8, 10)
        self.raw = self.dossier / "volume test.raw"
        self.donnees.astype("<u2").tofile(self.raw)
        Path(str(self.raw) + ".info").write_text("NUM_X = 10\nNUM_Y = 8\nNUM_Z = 3\n! DATA FORMAT : UINT16\n", encoding="utf-8")

    def attendre(self, condition):
        limite = time.monotonic() + 15
        while not condition():
            self.fenetre.update()
            if time.monotonic() > limite:
                self.fail("Le parcours natif n’a pas terminé en 15 secondes")
            time.sleep(.02)

    def test_demarrage_natif_et_tous_les_formulaires(self):
        with patch("studio_tablette.serveur.webbrowser.open") as navigateur, patch("studio_tablette.serveur.ThreadingHTTPServer") as serveur:
            for outil in OUTILS:
                self.app.arbre.selection_set(outil.identifiant)
                self.app.selectionner()
                self.assertEqual(set(self.app.saisies), {champ.nom for champ in outil.champs})
            navigateur.assert_not_called()
            serveur.assert_not_called()

    def test_apercu_et_extraction_reelle_sans_modifier_raw(self):
        self.app.volume.set(str(self.raw))
        self.app.coupe.set("2")
        self.app.afficher_coupe()
        self.attendre(lambda: self.app.image is not None)
        self.assertIn("Coupe 2 / 3", self.app.infos.get())
        self.app.arbre.selection_set("extraire_substack")
        self.app.selectionner()
        self.app.saisies["raw"].set(str(self.raw))
        self.app.saisies["debut"].set("2")
        self.app.saisies["fin"].set("3")
        self.app.saisies["sortie"].set(str(self.dossier / "export"))
        avant = self.raw.read_bytes()
        self.app.lancer()
        analyse = self.app.analyse
        self.assertIsNotNone(analyse)
        self.addCleanup(lambda: (analyse.execution.annuler(), analyse.execution.attendre(10)))
        self.attendre(lambda: self.app.analyse is None)
        self.assertEqual(analyse.code, 0)
        np.testing.assert_array_equal(tifffile.imread(self.dossier / "export/sous_volume.tif"), self.donnees[1:])
        self.assertEqual(self.raw.read_bytes(), avant)
        self.assertTrue(self.app.liste_fichiers.get_children())


if __name__ == "__main__":
    unittest.main()
