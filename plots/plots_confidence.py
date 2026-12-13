"""Export confidence-measure summary tables as CSV files.

Usage:
    from plots.plots_confidence import run
    results = run("results", out_dir="confidence_outputs")
    results["delta_vs_k_panels"].table

Command line:
    python -m plots.plots_confidence results --out-dir confidence_outputs
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

import pandas as pd

try:
    from .metadata import dataset_model_display_name
    from .plots_common import (
        DEFAULT_DIR,
        distribution_summary,
        load_folder,
        per_example_table,
        save_csv,
        summarise_by_k,
    )
except ImportError:  # run directly from inside the plots folder
    from metadata import dataset_model_display_name
    from plots_common import (
        DEFAULT_DIR,
        distribution_summary,
        load_folder,
        per_example_table,
        save_csv,
        summarise_by_k,
    )


@dataclass(frozen=True)
class TableSpec:
    name: str
    prepare: Callable[[pd.DataFrame], pd.DataFrame]
    export: Callable[[pd.DataFrame], pd.DataFrame] = lambda table: table


class Result(NamedTuple):
    table: pd.DataFrame


SPECS = [
    TableSpec("delta_by_dataset_model", lambda df: summarise_by_k(df, ("delta",))),
    TableSpec("delta_vs_k_panels", summarise_by_k),
    TableSpec("delta_distributions", per_example_table, export=distribution_summary),
]


def run(
    directory: str | Path = DEFAULT_DIR,
    out_dir: str | Path = "confidence_outputs",
    only: list[str] | None = None,
    per_example: bool = False,
    filters: dict | None = None,
) -> dict[str, Result]:
    """Write summary CSVs and return their tables; this module does not build figures."""
    df_ex = load_folder(directory, **(filters or {}))
    if df_ex.empty:
        return {}

    combos = df_ex.groupby(["dataset", "model"]).size()
    print(
        f"\nCombinations found ({len(combos)}): "
        + ", ".join(
            f"{dataset_model_display_name(dataset, model)} ({n} rows)"
            for (dataset, model), n in combos.items()
        )
    )

    unknown = set(only or []) - {spec.name for spec in SPECS}
    if unknown:
        raise ValueError(f"Unknown table names {sorted(unknown)}; choose from {[s.name for s in SPECS]}")

    output_dir = Path(out_dir)
    selected = set(only or [spec.name for spec in SPECS])
    results = {}
    for spec in SPECS:
        if spec.name not in selected:
            continue
        data = spec.prepare(df_ex)
        if data.empty:
            print(f"{spec.name}: no data, skipped.")
            continue
        table = spec.export(data)
        save_csv(table, output_dir / f"{spec.name}.csv")
        results[spec.name] = Result(table)

    if per_example:
        save_csv(per_example_table(df_ex), output_dir / "delta_per_example.csv")
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", default=DEFAULT_DIR)
    parser.add_argument("--out-dir", default="confidence_outputs", help="folder for CSV outputs")
    parser.add_argument("--only", nargs="*", choices=[spec.name for spec in SPECS], help="write only these CSVs")
    parser.add_argument("--per-example", action="store_true", help="also save per-example Δ values as CSV")
    args = parser.parse_args(argv)

    results = run(
        args.directory,
        out_dir=args.out_dir,
        only=args.only,
        per_example=args.per_example,
    )
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
