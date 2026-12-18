"""Prepare a private, portable Stigmergic-XRAG deployment bundle."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


RESULT_FILES = [
    "revised_evaluation/explanation_evaluation/explanation_citation_summary.csv",
    "revised_evaluation/final_llm_metrics.csv",
    "revised_evaluation/final_ml_llm_comparison.csv",
    "revised_evaluation/final_paired_bootstrap.csv",
    "revised_evaluation/final_paired_predictions.csv",
    "revised_evaluation/revised_context_summary.csv",
    "revised_evaluation/semantic_evaluation/human_review/"
    "grounding_reliability_validation/cross/reliability_summary.json",
    "revised_evaluation/semantic_evaluation/human_review/"
    "grounding_reliability_validation/repeat/reliability_summary.json",
    "revised_evaluation/semantic_evaluation/human_review/"
    "method_grounding_analysis/method_metrics.csv",
    "revised_evaluation/semantic_evaluation/human_review/"
    "method_grounding_analysis/paired_comparisons.csv",
    "revised_evaluation/semantic_evaluation/verified_semantic_inputs.jsonl",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source, destination)

    if sha256(source) != sha256(destination):
        raise RuntimeError(
            f"Checksum verification failed: {destination}"
        )

    return {
        "bytes": destination.stat().st_size,
        "sha256": sha256(destination),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--inference-dir",
        type=Path,
        default=Path("artifacts/inference"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/private-deployment"),
    )

    args = parser.parse_args()

    manifest_path = args.inference_dir / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8-sig")
    )

    report = {
        "configuration": manifest["configuration"],
        "historical_companies": manifest["historical_companies"],
        "inference_files": {},
        "research_result_files": {},
        "missing_files": [],
    }

    print("=" * 75)
    print("STIGMERGIC-XRAG DEPLOYMENT BUNDLE")
    print("=" * 75)

    print("\nVerifying inference artifacts:")

    for name, expected_hash in manifest["artifact_hashes"].items():
        source = args.inference_dir / name

        if not source.is_file():
            raise FileNotFoundError(source)

        if sha256(source) != expected_hash:
            raise RuntimeError(f"Original artifact hash mismatch: {name}")

        destination = args.output_dir / "inference" / name

        report["inference_files"][name] = verified_copy(
            source,
            destination,
        )

        print(f"PASS: {name}")

    report["inference_files"]["manifest.json"] = verified_copy(
        manifest_path,
        args.output_dir / "inference" / "manifest.json",
    )

    print("PASS: manifest.json")

    print("\nPreparing Research Explorer files:")

    for name in RESULT_FILES:
        source = args.results_dir / name
        destination = args.output_dir / "results" / name

        if not source.is_file():
            report["missing_files"].append(name)
            print(f"MISSING: {name}")
            continue

        report["research_result_files"][name] = verified_copy(
            source,
            destination,
        )

        print(f"PASS: {name}")

    report["complete"] = not report["missing_files"]

    report_path = args.output_dir / "bundle_manifest.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("DEPLOYMENT BUNDLE SUMMARY")
    print("=" * 75)

    print("Inference files:", len(report["inference_files"]))

    print(
        "Research result files:",
        len(report["research_result_files"]),
        "/",
        len(RESULT_FILES),
    )

    print("Missing files:", len(report["missing_files"]))
    print("API calls: 0")
    print("Report:", report_path)

    if not report["complete"]:
        print("\nPARTIAL: Research result files are missing.")
        return 2

    print("\nPASS: Deployment bundle complete.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())