#!/usr/bin/env python3
"""Run selected-model mutation-count and round extrapolation analyses."""

from __future__ import annotations

import argparse

from mid1.ridge_extrapolation import run_ridge_extrapolation
from mid1.utils import PATHS, create_run_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", default="results/tables/selected_models.csv")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    arguments = parser.parse_args()
    output = create_run_directory("ridge_extrapolation")
    print(
        run_ridge_extrapolation(
            arguments.selected,
            arguments.config,
            PATHS.features,
            output,
        )
    )


if __name__ == "__main__":
    main()
