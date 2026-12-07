"""Stigmergic-XRAG research pipeline."""

import argparse
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(ROOT / "src")
)

import matplotlib

matplotlib.use("Agg")

from stigmergic_xrag import ResearchPipeline


def run_explainability(source_dir, output_dir):

    from stigmergic_xrag.explainability import (
        run_explanation_evaluation
    )

    from stigmergic_xrag.explanation_statistics import (
        run_explanation_statistics
    )

    from stigmergic_xrag.explanation_visualization import (
        run_explanation_visualizations
    )

    print("\n" + "=" * 80)
    print("EXPLAINABILITY EVALUATION PIPELINE")
    print("=" * 80)

    run_explanation_evaluation(
        source_dir=source_dir,
        reproduction_dir=output_dir
    )

    run_explanation_statistics(
        reproduction_dir=output_dir
    )

    run_explanation_visualizations(
        reproduction_dir=output_dir
    )

    print(
        "\nPASS: Complete automated "
        "explainability pipeline."
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Original research project"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Separate reproduction workspace"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "report",
            "prepare",
            "resume",
            "rebuild-contexts",
            "interim",
            "development",
            "original",
            "raw",
            "explainability",
            "full-report"
        ],
        default="report"
    )

    parser.add_argument(
        "--api-budget",
        type=int,
        default=0,
        help=(
            "Explicit maximum live attempts. "
            "Only used in resume mode."
        )
    )

    args = parser.parse_args()

    if (
        args.api_budget < 0
        or (
            args.api_budget
            and args.mode != "resume"
        )
    ):

        parser.error(
            "Positive API budgets require "
            "--mode resume; budget cannot be negative."
        )

    source_dir = Path(args.source).resolve()
    output_dir = Path(args.output).resolve()

    # Protect original research artifacts
    if (
        source_dir == output_dir
        or source_dir in output_dir.parents
        or output_dir in source_dir.parents
    ):

        parser.error(
            "Source and reproduction directories "
            "must remain separate."
        )

    p = ResearchPipeline(
        args.source,
        args.output
    )

    if args.mode == "report":

        p.run_report()

    elif args.mode == "explainability":

        run_explainability(
            source_dir,
            output_dir
        )

    elif args.mode == "full-report":

        p.run_report()

        run_explainability(
            source_dir,
            output_dir
        )

    elif args.mode == "prepare":

        p.prepare()

    elif args.mode == "resume":

        p.prepare()

        summary = p.complete(
            api_budget=args.api_budget
        )

        if summary["remaining_predictions"] == 0:

            p.evaluate()

    elif args.mode == "rebuild-contexts":

        p.prepare(rebuild_contexts=True)

        p.complete()

        p.evaluate()

    elif args.mode == "interim":

        p.run_interim()

    elif args.mode == "development":

        p.run_development()

    elif args.mode in ("original", "raw"):

        p.run_original(
            from_raw=args.mode == "raw"
        )

    print(f"\nOutputs: {p.output}")


if __name__ == "__main__":
    main()