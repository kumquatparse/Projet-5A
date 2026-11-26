import unittest

import numpy as np

from evaluer_fiabilite_fil import distances_bilaterales, mesurer_ordre, mesurer_topologie, profil_synthetique


class EvaluationFiabiliteTests(unittest.TestCase):
    def test_un_fragment_proche_nest_pas_un_profil_complet(self):
        _, _, reference, _, _ = profil_synthetique("spirale_nette")
        mesures = distances_bilaterales(reference[:1300], reference, (3,), reference_ordonnee=True)
        self.assertAlmostEqual(mesures["precision_3px"], 1.)
        self.assertLess(mesures["couverture_3px"], .4)
        self.assertEqual(distances_bilaterales(None, reference, (3,))["f_3px"], 0.)

    def test_ordre_invariant_au_sens_de_lecture_mais_detecte_un_tour_omis(self):
        _, _, reference, centre, axe = profil_synthetique("spirale_asymetrique")
        valide = mesurer_ordre(reference[::-1], reference, centre, axe)
        self.assertTrue(valide["ordre_radial_exact"])
        self.assertAlmostEqual(valide["erreur_max_bouts_px"], 0.)
        self.assertAlmostEqual(valide["tours_candidat"], valide["tours_reference"])
        incomplet = mesurer_ordre(reference[1700:], reference, centre, axe)
        self.assertFalse(incomplet["ordre_radial_exact"])
        self.assertLess(incomplet["traversees_candidat"], incomplet["traversees_reference"])
        self.assertGreater(incomplet["erreur_max_bouts_px"], 5)

    def test_branche_connectee_rejetee(self):
        masque = np.zeros((20, 25), dtype=bool)
        masque[10, 3:21] = True
        self.assertTrue(mesurer_topologie(masque)["fil_simple"])
        masque[5:10, 10] = True
        branche = mesurer_topologie(masque)
        self.assertEqual(branche["composantes"], 1)
        self.assertGreater(branche["jonctions"], 0)
        self.assertFalse(branche["fil_simple"])


if __name__ == "__main__":
    unittest.main()
