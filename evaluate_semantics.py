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

from stigmergic_xrag.semantic_inputs import (
    run_semantic_input_recovery
)

from stigmergic_xrag.semantic_screening import (
    run_semantic_screening
)

from stigmergic_xrag.semantic_review import (
    run_semantic_review_preparation
)

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Recover verified semantic inputs "
            "from cached LLM experiments."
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

    run_semantic_input_recovery(

        source_dir=source_dir,

        reproduction_dir=reproduction_dir

    )

    run_semantic_screening(
    reproduction_dir=reproduction_dir
    )

    run_semantic_review_preparation(
    reproduction_dir=reproduction_dir
    )

if __name__ == "__main__":
    main()