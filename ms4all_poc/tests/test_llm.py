import json
import os
import unittest
from unittest.mock import patch

from llm import assist_report, public_configuration, validate_plan


REPORT = {"profile": "student", "summary": "Synthèse initiale.",
          "facts": [{"id": "f1", "text": "Fait calculé.", "source_ids": []}],
          "sections": [{"id": "summary", "title": "Synthèse", "paragraphs": ["Synthèse initiale."]},
                       {"id": "sources", "title": "Sources", "paragraphs": []}],
          "warnings": ["Toxicité non documentée."]}


class Response:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size):
        return json.dumps(self.value).encode()


class EditorialSafetyTests(unittest.TestCase):
    def test_refuses_invented_fact_and_removed_section(self):
        for plan in [
            {"summary_fact_ids": ["invented"], "section_order": ["summary", "sources"]},
            {"summary_fact_ids": ["f1"], "section_order": ["summary"]},
            {"summary_fact_ids": ["f1"], "section_order": ["summary", "summary"]},
            {"summary_fact_ids": ["f1"], "section_order": ["summary", "sources"], "text": "Sans danger"},
        ]:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                validate_plan(plan, REPORT)

    def test_no_configuration_preserves_facts_and_warnings(self):
        with patch.dict(os.environ, {}, clear=True):
            result = assist_report(REPORT, True)
        self.assertEqual(result["summary"], REPORT["summary"])
        self.assertEqual(result["warnings"], REPORT["warnings"])
        self.assertEqual(result["ai"]["mode"], "template")

    def test_valid_plan_can_only_reuse_existing_text(self):
        plan = {"summary_fact_ids": ["f1"], "section_order": ["sources", "summary"]}
        reply = {"choices": [{"message": {"content": json.dumps(plan)}}], "usage": {"total_tokens": 30}}
        env = {"MS4ALL_LLM_BASE_URL": "http://127.0.0.1:11434/v1", "MS4ALL_LLM_MODEL": "test-local"}
        with patch.dict(os.environ, env, clear=True), patch("llm.urllib.request.urlopen", return_value=Response(reply)):
            result = assist_report(REPORT, True)
        self.assertEqual(result["summary"], "Fait calculé.")
        self.assertEqual(result["warnings"], REPORT["warnings"])
        self.assertEqual(result["sections"][1]["paragraphs"], ["Fait calculé."])
        self.assertEqual(result["ai"]["mode"], "assisted")
        self.assertEqual(REPORT["summary"], "Synthèse initiale.")

    def test_rejected_plan_falls_back_without_leaking_provider_text(self):
        reply = {"choices": [{"message": {"content": '{"invented": "secret_provider_text"}'}}]}
        env = {"MS4ALL_LLM_BASE_URL": "https://example.test/v1", "MS4ALL_LLM_MODEL": "test", "MS4ALL_LLM_API_KEY": "secret-key"}
        with patch.dict(os.environ, env, clear=True), patch("llm.urllib.request.urlopen", return_value=Response(reply)):
            result = assist_report(REPORT, True)
            public = public_configuration()
        self.assertEqual(result["ai"]["mode"], "template")
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("secret", json.dumps(public))

    def test_plain_http_only_for_loopback(self):
        with patch.dict(os.environ, {"MS4ALL_LLM_BASE_URL": "http://example.test/v1", "MS4ALL_LLM_MODEL": "test", "MS4ALL_LLM_API_KEY": "key"}, clear=True):
            self.assertFalse(public_configuration()["llm_configured"])


if __name__ == "__main__":
    unittest.main()
