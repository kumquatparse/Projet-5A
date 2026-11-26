"""Contrôles du guidage n-1, de son sens de recalage et de sa causalité."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from detection_tablette import detecter_couches, fichiers_consecutifs
from suivi_intercoupes import initialiser_etat, suivre_coupe, estimer_recalage


def scene(facteur=1):
    yy, xx = np.mgrid[:130, :170]
    image = np.full(yy.shape, .1, np.float32)
    verite = np.zeros(yy.shape, bool)
    for base in (24, 65, 106):
        centre = base + 5*np.sin(np.arange(170)/30)
        amplitude = np.full(170, .8, np.float32)
        if base == 65:
            amplitude[50:120] *= facteur
            verite[np.rint(centre[60:110]).astype(int), np.arange(60, 110)] = True
        image += amplitude*np.exp(-.5*((yy-centre)/2)**2)
    image += np.random.default_rng(12).normal(0, .001, image.shape)
    return image, verite


def flux_nuls(forme):
    return np.zeros((2, *forme), np.float32), np.zeros((2, *forme), np.float32)


class IntercoupesTests(unittest.TestCase):
    def test_sans_precedente_detection_inchangee(self):
        image, _ = scene(.06)
        r = detecter_couches(image)
        avant = r["masque"].copy()
        etat = suivre_coupe(r)
        np.testing.assert_array_equal(r["masque"], avant)
        self.assertFalse(r["squelette_recupere_z"].any())
        self.assertFalse(r["bilan_suivi_z"]["reference_n_moins_1_disponible"])
        self.assertTrue(etat.squelette.any())

    def test_recupere_une_portion_faible_sur_la_bonne_couche(self):
        avant, verite = scene()
        image, _ = scene(.06)
        precedent = initialiser_etat(detecter_couches(avant))
        r = detecter_couches(image)
        rappel_avant = np.mean(ndi.distance_transform_edt(~r["squelette"])[verite] <= 2)
        suivre_coupe(r, precedent, flux_imposes=flux_nuls(image.shape))
        rappel_apres = np.mean(ndi.distance_transform_edt(~r["squelette"])[verite] <= 2)
        self.assertLess(rappel_avant, .3)
        self.assertGreater(rappel_apres, .95)
        self.assertGreater(r["bilan_suivi_z"]["pixels_squelette_recuperes"], 40)
        yy, _ = np.nonzero(r["squelette_recupere_z"])
        self.assertTrue(((yy > 55) & (yy < 75)).all())

    def test_ne_recopie_pas_une_ligne_sur_une_coupe_vide(self):
        image, _ = scene()
        precedent = initialiser_etat(detecter_couches(image))
        r = detecter_couches(np.zeros_like(image))
        suivre_coupe(r, precedent)
        self.assertFalse(r["masque"].any())
        self.assertFalse(r["squelette_recupere_z"].any())

    def test_recuperation_avec_recalage_estime_et_ligne_deplacee(self):
        avant, verite = scene()
        courant, _ = scene(.06)
        mouvement = (1.25, -.75)
        courant = ndi.shift(courant, mouvement, order=1, mode="nearest")
        verite = ndi.shift(verite.astype(np.float32), mouvement, order=1) > .3
        r = detecter_couches(courant)
        suivre_coupe(r, initialiser_etat(detecter_couches(avant)))
        rappel = np.mean(ndi.distance_transform_edt(~r["squelette"])[verite] <= 2)
        self.assertGreater(rappel, .8)

    def test_changement_de_structure_non_propage(self):
        avant, _ = scene()
        courant = 1-avant
        r = detecter_couches(courant)
        suivre_coupe(r, initialiser_etat(detecter_couches(avant)),
                     flux_imposes=flux_nuls(avant.shape))
        self.assertFalse(r["squelette_recupere_z"].any())

    def test_ne_propage_pas_les_raccords_geometriques(self):
        r0 = detecter_couches(np.zeros((130, 170), np.float32))
        r0["prediction"] = np.ones((130, 170), bool)
        r0["squelette_continu"] = np.ones((130, 170), bool)
        precedent = initialiser_etat(r0)
        self.assertFalse(precedent.squelette.any())
        image, _ = scene(.06)
        r = detecter_couches(image)
        avant = r["masque"].copy()
        suivre_coupe(r, precedent)
        np.testing.assert_array_equal(avant, r["masque"])

    def test_age_limite_sans_observation_independante(self):
        image0, _ = scene()
        image, verite = scene(.06)
        etat = initialiser_etat(detecter_couches(image0))
        historique = []
        for _ in range(4):
            r = detecter_couches(image)
            etat = suivre_coupe(r, etat, memoire=2, flux_imposes=flux_nuls(image.shape))
            historique.append(np.mean(ndi.distance_transform_edt(~r["squelette"])[verite] <= 2))
        self.assertGreater(historique[0], .95)
        self.assertLess(historique[-1], .3)
        self.assertLessEqual(int(etat.age.max()), 2)

    def test_refuse_deplacement_trop_grand(self):
        image, _ = scene()
        r = detecter_couches(image)
        precedent = initialiser_etat(r)
        a, b = flux_nuls(image.shape)
        a[1] = 20
        b[1] = -20
        r = detecter_couches(image)
        suivre_coupe(r, precedent, flux_imposes=(a, b), deplacement_max=6)
        self.assertFalse(r["prior_z"].any())
        self.assertFalse(r["squelette_recupere_z"].any())

    def test_recalage_sens_et_echelle_sur_tailles_impaires(self):
        rng = np.random.default_rng(7)
        avant = ndi.gaussian_filter(rng.normal(size=(97, 131)), 2).astype(np.float32)
        avant = (avant-avant.min())/np.ptp(avant)
        courant = ndi.shift(avant, (2, -3), order=1, mode="nearest")
        retour, aller = estimer_recalage(courant, avant)
        self.assertEqual(retour.shape, (2, 97, 131))
        erreur = np.hypot(retour[0, 15:-15, 15:-15]+2, retour[1, 15:-15, 15:-15]-3)
        self.assertLess(float(np.median(erreur)), .8)
        self.assertGreater(float(np.median(aller[0, 15:-15, 15:-15])), 1)

    def test_conserve_les_nouvelles_lignes_independantes(self):
        image0, _ = scene()
        image0[85:] = .1
        image, _ = scene()
        r = detecter_couches(image)
        avant = r["masque"].copy()
        suivre_coupe(r, initialiser_etat(detecter_couches(image0)), flux_imposes=flux_nuls(image.shape))
        self.assertTrue(r["masque"][avant].all())
        self.assertTrue(r["squelette"][100:115].any())

    def test_causal_pas_de_lecture_de_n_plus_1_et_amorcage_exact(self):
        racine = Path("tmp/tests")
        racine.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=racine) as temporaire:
            root = Path(temporaire)
            image0, _ = scene()
            image, _ = scene(.06)
            donnees = np.uint16(np.array([image0, image, image0])*30000+10000)
            source = root/"v.raw"
            Path(str(source)+".info").write_text(
                "NUM_X = 170\nNUM_Y = 130\nNUM_Z = 3\nDATA FORMAT : UINT16\n", encoding="utf-8")
            traces = []
            for essai in range(2):
                donnees.tofile(source)
                sortie = root/f"sortie{essai}"
                cmd = [sys.executable, "detection_tablette.py", str(source), "--raw-order", "little",
                       "--coupes", "2", "--suivi-z", "--sortie", str(sortie)]
                execution = subprocess.run(cmd, capture_output=True)
                self.assertEqual(execution.returncode, 0, execution.stderr.decode(errors="replace"))
                dossier = next(sortie.iterdir())
                with Image.open(dossier/"squelette_suivi_z.png") as im:
                    traces.append(np.array(im))
                bilan = json.loads((dossier/"bilan_suivi_z.json").read_text(encoding="utf-8"))
                self.assertEqual(bilan["numero_FIJI_precedent"], 1)
                self.assertTrue(bilan["amorcage_independant_n_moins_1"])
                donnees[2] = 0
            np.testing.assert_array_equal(*traces)

    def test_parametres_invalides(self):
        image, _ = scene()
        for params in [dict(couloir=0), dict(memoire=0), dict(deplacement_max=float("nan"))]:
            with self.assertRaises(ValueError):
                suivre_coupe(detecter_couches(image), **params)

    def test_numero_manquant_ne_devient_pas_n_moins_1(self):
        self.assertTrue(fichiers_consecutifs(Path("coupe_1.tif"), Path("coupe_2.tif")))
        self.assertFalse(fichiers_consecutifs(Path("coupe_2.tif"), Path("coupe_10.tif")))
        self.assertFalse(fichiers_consecutifs(Path("coupe_2.tif"), Path("autre_3.tif")))


if __name__ == "__main__":
    unittest.main()
