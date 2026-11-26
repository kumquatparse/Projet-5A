"""Contrôles des cartes importées, exports et de l'API de l'interface locale."""
from pathlib import Path
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import numpy as np
from PIL import Image
import tifffile
from scipy import ndimage as ndi

from interface_segmentation import ApplicationSegmentation, creer_gestionnaire, ServeurSegmentation, main
from segmentation_guidee import ChampSegmentation


class InterfaceSegmentationTests(unittest.TestCase):
    def setUp(self):
        racine = Path("tmp/tests")
        racine.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=racine)
        self.d = Path(self.temp.name)
        yy, xx = np.mgrid[:110, :180]
        self.reponse = np.exp(-.5*((yy-50)/3)**2).astype(np.float32)
        self.source = self.d/"carte_frangi.tif"
        tifffile.imwrite(self.source, self.reponse)
        self.app = ApplicationSegmentation(self.source, self.d/"exports", image_filtree=True)

    def tearDown(self):
        self.app.fermer()
        self.temp.cleanup()

    def test_carte_importee_non_refiltree(self):
        with patch("interface_segmentation.detecter_couches", side_effect=AssertionError("Refiltrage interdit")):
            v = self.app.charger(1, "importe")
            np.testing.assert_array_equal(v["champ"].reponse, self.reponse)
            self.assertEqual(v["configuration"]["refiltrage"], False)
            j = self.app.vue_json(1, "importe")
            self.assertFalse(j["fond_est_original"])
        with self.assertRaises(ValueError): self.app.charger(2, "importe")

    def test_export_labels_points_et_source_intacte(self):
        avant = self.source.read_bytes()
        r = self.app.segmenter({"numero": 1, "filtre": "importe", "point": [90, 50]})
        export = self.app.exporter([r["id"]])
        d = Path(export["dossier"])
        labels = tifffile.imread(d/"segmentation_labels.tif")
        self.assertEqual(labels.dtype, np.uint16)
        self.assertTrue((labels[50] == 1).any())
        self.assertFalse(labels[20].any())
        session = json.loads((d/"session.json").read_text(encoding="utf-8"))
        self.assertIsNone(session["numero_FIJI"])
        self.assertEqual(session["numero_image_dans_fichier"], 1)
        self.assertEqual(session["selections"][0]["clic_xy"], [90., 50.])
        self.assertEqual(session["selections"][0]["jonctions_squelette"], 0)
        self.assertTrue((d/"contour_couche_01.csv").exists())
        with zipfile.ZipFile(d.with_suffix(".zip")) as z:
            self.assertIsNone(z.testzip())
            self.assertIn("segmentation_labels.tif", z.namelist())
        self.assertEqual(self.source.read_bytes(), avant)
        with self.assertRaises(ValueError): self.app.exporter([r["id"], r["id"]])

    def test_deux_lignes_restent_separees_dans_api_et_export(self):
        yy, xx = np.mgrid[:110, :180]
        reponse = np.maximum(np.exp(-.5*((yy-50)/3)**2),
                             np.exp(-.5*((xx-90)/3)**2)*((yy >= 15) & (yy <= 60)))
        self.app.charger(1, "importe")["champ"] = ChampSegmentation(reponse)
        a = self.app.segmenter({"numero": 1, "filtre": "importe", "point": [40, 50]})
        b = self.app.segmenter({"numero": 1, "filtre": "importe", "point": [90, 32],
                                "obstacles": [a["id"]]})
        ra = self.app.selections[a["id"]]["resultat"]
        rb = self.app.selections[b["id"]]["resultat"]
        distances = ChampSegmentation._arbre_lignes([ra["points_xy"]]).query(rb["points_xy"])[0]
        self.assertGreaterEqual(float(distances.min()), 3.95)
        self.assertIn("arrêt avant une autre couche", b["arrets"])
        self.assertFalse((rb["masque"] & ndi.binary_dilation(ra["masque"], iterations=1)).any())
        export = self.app.exporter([a["id"], b["id"]])
        self.assertEqual(export["pixels_chevauchement"], 0)
        labels = tifffile.imread(Path(export["dossier"])/"segmentation_labels.tif")
        self.assertFalse((labels == 65535).any())

    def test_refuse_un_second_clic_sur_la_meme_ligne(self):
        a = self.app.segmenter({"numero": 1, "filtre": "importe", "point": [70, 50]})
        with self.assertRaisesRegex(ValueError, "trop proche"):
            self.app.segmenter({"numero": 1, "filtre": "importe", "point": [100, 50],
                                "obstacles": [a["id"]]})

    def test_api_http_et_origine(self):
        serveur = ServeurSegmentation(("127.0.0.1", 0), creer_gestionnaire(self.app))
        t = threading.Thread(target=serveur.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{serveur.server_address[1]}"
        try:
            with urlopen(base+"/api/info") as r:
                self.assertEqual(json.load(r)["application"], "segmentation-guidee-v1")
            donnees = json.dumps({"numero": 1, "filtre": "importe", "point": [90, 50]}).encode()
            req = Request(base+"/api/segmenter", data=donnees, headers={"Content-Type": "application/json"})
            with urlopen(req) as r:
                self.assertGreater(json.load(r)["longueur_px"], 160)
            mal = Request(base+"/api/segmenter", data=donnees,
                          headers={"Content-Type": "application/json", "Origin": "https://example.org"})
            with self.assertRaises(HTTPError) as e: urlopen(mal)
            self.assertEqual(e.exception.code, 403)
            e.exception.close()
            with self.assertRaises(HTTPError) as e: urlopen(base+"/../README.md")
            self.assertEqual(e.exception.code, 404)
            e.exception.close()
            # Le lanceur réutilise ce serveur et ne crée pas de second service.
            with patch("sys.argv", ["interface_segmentation.py", "--image-filtree", str(self.source),
                                    "--port", str(serveur.server_address[1]), "--ouvrir"]), \
                    patch("interface_segmentation.webbrowser.open") as ouvrir:
                main()
                ouvrir.assert_called_once_with(base)
        finally:
            serveur.shutdown(); serveur.server_close(); t.join()


if __name__ == "__main__": unittest.main()
