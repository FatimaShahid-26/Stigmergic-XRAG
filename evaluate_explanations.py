import argparse
import sys

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(ROOT_DIR / "src")
)

from stigmergic_xrag.explainability import (
    run_explanation_evaluation
)

from stigmergic_xrag.explanation_statistics import (
    run_explanation_statistics
)

from stigmergic_xrag.explanation_visualization import (
    run_explanation_visualizations
)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate cached LLM explanations "
            "without new inference."
        )
    )

    parser.add_argument(
        "--source",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    source_dir = args.source.resolve()

    reproduction_dir = args.output.resolve()

    if (
        source_dir == reproduction_dir
        or source_dir in reproduction_dir.parents
        or reproduction_dir in source_dir.parents
    ):

        raise ValueError(
            "Source and reproduction directories "
            "must remain separate."
        )

    run_explanation_evaluation(
        source_dir=source_dir,
        reproduction_dir=reproduction_dir
    )

    run_explanation_statistics(
    reproduction_dir=reproduction_dir
    )

    run_explanation_visualizations(
    reproduction_dir=reproduction_dir
    )

if __name__ == "__main__":
    main()