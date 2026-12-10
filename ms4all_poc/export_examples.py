"""Generate two shareable example PDFs without contacting any LLM."""
import json
from pathlib import Path

from core import build_report
from llm import assist_report
from pdf_report import render_pdf


def main():
    root = Path(__file__).resolve().parent
    output = root / "output" / "pdf"
    output.mkdir(parents=True, exist_ok=True)
    examples = [("demo_ozonation.json", "student", "rapport_etudiant_metaldehyde.pdf"),
                ("demo_comparaison.json", "industry", "rapport_industriel_metaldehyde.pdf")]
    for source, profile, filename in examples:
        data = json.loads((root / "data" / source).read_text(encoding="utf-8"))
        report = assist_report(build_report(data, {"profile": profile}), False)
        destination = output / filename
        destination.write_bytes(render_pdf(report))
        print(destination)


if __name__ == "__main__":
    main()
