"""Measure the actual report pipeline, optionally including an explicitly enabled LLM."""
import argparse
import json
import statistics
import time
from pathlib import Path

from app import ROOT
from core import build_report, validate_dataset
from llm import assist_report
from pdf_report import render_pdf


def main():
    parser = argparse.ArgumentParser(description="Benchmark de la génération de rapports")
    parser.add_argument("--ai", action="store_true", help="Appeler le modèle configuré (peut être payant)")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "benchmark.json")
    args = parser.parse_args()
    if not 1 <= args.repeat <= 10:
        parser.error("--repeat doit être compris entre 1 et 10")
    results = []
    for path in sorted((ROOT / "data").glob("demo_*.json")):
        data = validate_dataset(json.loads(path.read_text(encoding="utf-8")))
        for profile in ("student", "researcher", "industry"):
            for attempt in range(args.repeat):
                options = {"profile": profile, "selected_species": [s["id"] for s in data["species"]]}
                start = time.perf_counter()
                report = assist_report(build_report(data, options), args.ai)
                pdf = render_pdf(report)
                results.append({"simulation": data["id"], "profile": profile, "attempt": attempt + 1,
                                "elapsed_seconds": round(time.perf_counter() - start, 4),
                                "pdf_bytes": len(pdf), "facts": len(report["facts"]),
                                "warnings": len(report["warnings"]), "ai": report["ai"]})
    result = {"scope": "Deux exemples synthétiques, trois profils. Mesure technique, pas validation scientifique.",
              "ai_requested": args.ai, "runs": results,
              "median_seconds": round(statistics.median(r["elapsed_seconds"] for r in results), 4)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(results)} rapports ; médiane {result['median_seconds']} s ; résultats : {args.output}")


if __name__ == "__main__":
    main()
