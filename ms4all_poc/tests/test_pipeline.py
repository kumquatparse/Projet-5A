import copy
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from app import Handler, create_preview, report_for_export
from core import build_report, validate_dataset
from pdf_report import render_pdf


DATA = Path(__file__).resolve().parents[1] / "data"


def fixture():
    return json.loads((DATA / "demo_ozonation.json").read_text(encoding="utf-8"))


class PipelineTests(unittest.TestCase):
    def test_examples_all_profiles_export_with_explicit_limits(self):
        from pypdf import PdfReader
        for path in DATA.glob("demo_*.json"):
            data = validate_dataset(json.loads(path.read_text(encoding="utf-8")))
            for profile in ("student", "researcher", "industry"):
                with self.subTest(path=path.name, profile=profile):
                    report = build_report(data, {"profile": profile})
                    pdf = render_pdf(report)
                    self.assertTrue(pdf.startswith(b"%PDF-"))
                    reader = PdfReader(io.BytesIO(pdf))
                    text = " ".join(page.extract_text() for page in reader.pages)
                    self.assertIn("SYNTH", text.upper())
                    self.assertIn("danger", text.lower())
                    self.assertIn("temps", text.lower())
                    self.assertTrue(1 <= len(reader.pages) <= 6)
                    self.assertIn(data["id"], text)

    def test_unknown_identity_cannot_be_given_a_structure(self):
        data = fixture()
        unknown = next(s for s in data["species"] if s["identity_status"] == "unresolved")
        unknown["smiles"] = "CCO"
        with self.assertRaises(ValueError):
            validate_dataset(data)

    def test_invalid_times_and_nonfinite_counts_are_rejected(self):
        for mutation in ("times", "infinite", "unknown"):
            with self.subTest(mutation=mutation):
                data = fixture()
                if mutation == "times":
                    data["series"][1]["time"] = data["series"][0]["time"]
                elif mutation == "infinite":
                    data["series"][0]["counts"]["parent"] = float("inf")
                else:
                    data["series"][0]["counts"]["invented"] = 1
                with self.assertRaises(ValueError):
                    validate_dataset(data)

    def test_partial_and_empty_selections_preserve_scope_warning(self):
        data = fixture()
        for selection in (["parent"], []):
            report = build_report(data, {"selected_species": selection, "sections": ["summary"]})
            self.assertEqual(len(report["selected_species"]), len(selection))
            self.assertTrue(report["excluded_species"])
            self.assertTrue(any("filtré" in warning for warning in report["warnings"]))
            self.assertTrue(any("innocuité" in warning for warning in report["warnings"]))

    def test_preview_export_is_identical_and_rejects_changed_options(self):
        data, options = fixture(), {"profile": "student"}
        preview = create_preview(data, options)
        exported = report_for_export(data, options, preview["preview_token"])
        self.assertEqual(exported, preview)
        with self.assertRaises(ValueError):
            report_for_export(data, {"profile": "industry"}, preview["preview_token"])
        changed = copy.deepcopy(data)
        changed["series"][-1]["counts"]["parent"] += 1
        with self.assertRaises(ValueError):
            report_for_export(changed, options, preview["preview_token"])

    def test_imported_markup_is_text_in_pdf(self):
        data = fixture()
        data["limitations"].append('<script>alert("test")</script> & texte importé')
        report = build_report(data, {"title": "Rapport <b>personnalisé</b>"})
        self.assertTrue(render_pdf(report).startswith(b"%PDF-"))


class QuietHandler(Handler):
    def log_message(self, *args):
        pass


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join(timeout=3)

    def request(self, path, body=None, headers=None):
        raw = json.dumps(body).encode() if body is not None else None
        extra = {"Content-Type": "application/json"} if raw else {}
        extra.update(headers or {})
        return urllib.request.urlopen(urllib.request.Request(self.base + path, data=raw, headers=extra), timeout=10)

    def test_real_http_preview_pdf_flow(self):
        with self.request("/api/examples") as response:
            examples = json.load(response)["examples"]
        self.assertEqual(len(examples), 2)
        with self.request("/api/examples/" + examples[0]["id"]) as response:
            data = json.load(response)
        payload = {"data": data, "options": {"profile": "researcher"}}
        with self.request("/api/preview", payload) as response:
            preview = json.load(response)
        payload["preview_token"] = preview["preview_token"]
        with self.request("/api/pdf", payload) as response:
            self.assertEqual(response.headers.get_content_type(), "application/pdf")
            self.assertTrue(response.read().startswith(b"%PDF-"))

    def test_invalid_import_and_external_origin_are_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/api/preview", {"data": {}})
        self.assertEqual(caught.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/api/preview", {"data": fixture()}, {"Origin": "https://unrelated.example"})
        self.assertEqual(caught.exception.code, 403)


if __name__ == "__main__":
    unittest.main()
