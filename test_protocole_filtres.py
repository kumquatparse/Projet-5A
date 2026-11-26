"""Régressions mesurant l'équité du protocole et la mise à l'échelle de Frangi."""
import unittest
from unittest.mock import patch

import numpy as np

from detection_tablette import detecter_couches
from frangi_imagej import frangi_imagej_2d
from protocole_filtres import detecter_entree_commune, preparer_entree_commune


class ProtocoleFiltresTests(unittest.TestCase):
    def test_meme_tableau_aux_deux_filtres_et_meme_aval(self):
        image = np.random.default_rng(12).integers(0, 65536, (80, 100), dtype=np.uint16)
        entree = preparer_entree_commune(image)
        temoin = entree.copy()
        carte = np.zeros(entree.shape, np.float32)
        carte[30:39, 10:90] = .6
        with (patch("protocole_filtres.sato", return_value=carte) as sato,
              patch("protocole_filtres.frangi_imagej_2d", return_value=(carte, {})) as frangi):
            a = detecter_entree_commune(entree, "sato")
            b = detecter_entree_commune(entree, "frangi")
        self.assertIs(sato.call_args.args[0], entree)
        self.assertIs(frangi.call_args.args[0], entree)
        self.assertEqual(entree.dtype, np.float32)
        np.testing.assert_array_equal(entree, temoin)
        for champ in ("seuil_haut", "seuil_bas", "reponse", "masque", "squelette"):
            np.testing.assert_array_equal(a[champ], b[champ])

    def test_sato_protocole_reproduit_sato_de_reference(self):
        image = np.random.default_rng(18).integers(3000, 60000, (65, 80), dtype=np.uint16)
        a = detecter_entree_commune(preparer_entree_commune(image), "sato")
        b = detecter_couches(image, filtre="sato")
        for champ in ("reponse", "masque", "squelette", "seuil_bas", "seuil_haut"):
            np.testing.assert_array_equal(a[champ], b[champ])

    def test_frangi_c_dans_unite_hessienne_et_beta_variable(self):
        image = np.random.default_rng(16).uniform(size=(65, 55))
        a, _ = frangi_imagej_2d(image, beta=.5, c=.01)
        b, _ = frangi_imagej_2d(1000*image, beta=.5, c=10.)
        c, _ = frangi_imagej_2d(image, beta=.25, c=.01)
        np.testing.assert_allclose(a, b, atol=1e-7)
        self.assertGreater(float(np.max(abs(a-c))), .05)
        for parametres in ({"beta": 0}, {"c": 0}, {"beta": np.nan}, {"c": np.inf}):
            with self.assertRaisesRegex(ValueError, "beta et c"):
                frangi_imagej_2d(image, **parametres)


if __name__ == "__main__":
    unittest.main()
