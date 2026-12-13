"""
Combined necessity-score plot: one Δ line per dataset-model combination.

from exper_code.plot_delta_dataset_model import run
fig = run("results")
fig.show()

Command line:
    python -m exper_code.plot_delta_dataset_model results --out delta_by_dataset_model.html
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

try:
    from . import plots_common as pc
    from .metadata import dataset_display_name, dataset_model_display_name, model_display_name
    from .plots_style import apply_plot_style
except ImportError:
    import plots_common as pc
    from metadata import dataset_display_name, dataset_model_display_name, model_display_name
    from plots_style import apply_plot_style

DEFAULT_DIR = "results"


def load_folder(directory: str | Path = DEFAULT_DIR, **filters: Any) -> pd.DataFrame:
    """Load generation files under `directory` into one df."""
    return pc.load_folder(directory, **filters)


def add_combo(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a '_combo' column such as 'MuSiQue · Mistral-7B-Instruct-v0.3'."""
    df = df.copy()
    df["_combo"] = (
        df["dataset"].map(dataset_display_name)
        + " · "
        + df["model"].map(model_display_name)
    )
    return df


def check_combinations(df: pd.DataFrame) -> None:
    for col in ("citation_mode", "control_strategy"):
        if col in df.columns:
            mixed = df.groupby("_combo")[col].nunique(dropna=False)
            mixed = mixed[mixed > 1]
            if not mixed.empty:
                print(f"WARNING: {col} varies within {list(mixed.index)}; filter the files before plotting.")
    duplicated = df.duplicated(["_combo", "k", "ex_id"], keep=False)
    if duplicated.any():
        files = sorted(df.loc[duplicated, "source_file"].unique())
        print(f"WARNING: {int(duplicated.sum())} rows repeat the same (combination, k, example); "
              f"likely several files for one combination (e.g. original and NLI_ copies): {files}")


def plot_delta_by_dataset_model(
    df_ex: pd.DataFrame, print_numbers: bool = False
) -> go.Figure:
    """Mean necessity score Δ vs k, with t-based 95% CIs.
    print_numbers=True - print the plotted means, intervals, and sample sizes.
    """
    required = {"k", "delta", "dataset", "model"}
    if df_ex.empty or not required.issubset(df_ex.columns):
        print(f"plot_delta_by_dataset_model: df_ex needs columns {sorted(required)}.")
        return go.Figure()

    df = add_combo(df_ex.dropna(subset=["k", "delta"]))
    check_combinations(df)

    k_vals = sorted(df["k"].unique())
    fig = go.Figure()

    # a list of dash styles to cycle through
    dash_styles = ["solid", "dash", "dot", "dashdot", "longdash"]
    number_rows = []

    for i, (combo, sub) in enumerate(df.groupby("_combo", sort=True)):
        color = pc.PALETTE[i % len(pc.PALETTE)]
        dash_style = dash_styles[i % len(dash_styles)]
        
        rows = []
        for k in k_vals:
            values = sub.loc[sub["k"] == k, "delta"]
            if values.empty:
                continue
            ci_low, ci_high = pc.t_ci95(values)
            mean = values.mean()
            n = len(values)
            rows.append((k, mean, ci_low, ci_high, n))
            number_rows.append({
                "dataset-model": combo,
                "k": k,
                "n": n,
                "mean_delta": mean,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            })
        if not rows:
            continue
        ks, means, lows, highs, ns = (np.array(col) for col in zip(*rows))

        fig.add_trace(go.Scatter(
            x=list(ks) + list(ks[::-1]),
            y=list(highs) + list(lows[::-1]),
            fill="toself", fillcolor=color, opacity=0.10,
            line=dict(width=0), showlegend=False, hoverinfo="skip",
            legendgroup=combo,
        ))
        fig.add_trace(go.Scatter(
            x=ks, y=means, mode="lines+markers", name=combo, legendgroup=combo,
            line=dict(color=color, width=2.6, dash=dash_style),
            marker=dict(size=8, color=color, line=dict(width=1.5, color="white")),
            customdata=np.stack([ns, lows, highs], axis=-1),
            hovertemplate=(
                f"<b>{combo}</b><br>k=%{{x}}<br>mean Δ=%{{y:.4f}}<br>"
                "95% CI=[%{customdata[1]:.4f}, %{customdata[2]:.4f}]<br>"
                "n=%{customdata[0]}<extra></extra>"
            ),
        ))

    if print_numbers:
        print("Necessity score plotted values (mean and 95% CI):")
        print(pd.DataFrame(number_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    fig.add_hline(y=0, line=dict(color="lightgray", dash="dot", width=1.2))
    fig.update_layout(
        title=(
            "Necessity score (Δ) across k by dataset and model<br>"
            f"<sup>Shaded regions represent 95% CI.</sup>"
        ),
        height=620, width=860,
        margin=dict(b=150),
        xaxis=dict(title="k", tickmode="array", tickvals=list(k_vals)),
        yaxis=dict(title="Mean necessity score (Δ)"),
        legend=dict(
            orientation="h", 
            yanchor="bottom", 
            y=-0.38, 
            xanchor="center", 
            x=0.5,
            itemwidth=60  #increases the width of the line shown in the legend
        ),
    )
    return apply_plot_style(fig)

def run(
    directory: str | Path = DEFAULT_DIR,
    print_numbers: bool = False,
    **filters: Any,) -> go.Figure:
    """
    Load files and return the figure.

    print_numbers=True - print the plotted means, intervals, and sample sizes.
    """
    df_ex = load_folder(directory, **filters)
    if df_ex.empty:
        return go.Figure()
    combos = df_ex.groupby(["dataset", "model"]).size()
    print(f"\nCombinations found ({len(combos)}):")
    for (dataset, model), n in combos.items():
        print(f"  {dataset_model_display_name(dataset, model)}: {n} rows")
    return plot_delta_by_dataset_model(df_ex, print_numbers=print_numbers)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", default=DEFAULT_DIR)
    parser.add_argument("--out", help="write the figure to this .html file")
    parser.add_argument("--show", action="store_true", help="open the figure in the browser")
    args = parser.parse_args(argv)

    fig = run(args.directory)
    if not fig.data:
        return 1
    if args.out:
        fig.write_html(args.out)
        print(f"written: {args.out}")
    if args.show or not args.out:
        fig.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())