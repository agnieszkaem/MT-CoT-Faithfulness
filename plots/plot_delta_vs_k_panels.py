"""
Δ, D_k and D_c across k: one figure, one subplot per dataset-model combination.
With t-based 95% CIs. All subplots share both axes.

Robustness check: exclude_baseline_unknown=True drops every example whose BASELINE answer
was classified UNKNOWN (or EMPTY).

Notebook:
    from plots.plot_delta_vs_k_panels import run
    run("results").show()
    run("results", exclude_baseline_unknown=True).show()
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if __package__:
    from .metadata import dataset_display_name, dataset_model_display_name, model_display_name
    from .plots_common import t_ci95
    from .plots_style import apply_plot_style, subplot_grid
else:
    from metadata import dataset_display_name, dataset_model_display_name, model_display_name
    from plots_common import t_ci95
    from plots_style import apply_plot_style, subplot_grid

DEFAULT_DIR = "results"
UNKNOWN_LABELS = ("UNKNOWN",)   
DELTA_COLOR = "#2ca02c"
D_K_COLOR = "#4A90D9"
D_C_COLOR = "#F5A623"

METRICS = [
    ("delta", "Δ  (necessity)", DELTA_COLOR, "solid"),
    ("d_k", "D_k (top‑K drop)", D_K_COLOR, "dash"),
    ("d_c", "D_c  (control drop)", D_C_COLOR, "dot"),
]


def load_folder(folder: str, exclude_baseline_unknown: bool = False) -> pd.DataFrame:
    """Read every JSON in `folder` into one df (one row per example x k).
    exclude_baseline_unknown - drop examples whose baseline answer is classified as UNKNOWN 
    """
    paths = sorted(Path(folder).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No .json files in {folder!r}")

    rows = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        dataset = dataset_display_name(cfg.get("dataset", "?"))
        model = model_display_name(cfg.get("model", "?"))
        panel = dataset_model_display_name(dataset, model)

        for ex in data["examples"]:
            if ex.get("skip"):
                continue
            baseline = ex.get("baseline") or {}
            for k, res in (ex.get("by_k") or {}).items():
                topk = res.get("topk_removed") or {}
                ctrl = res.get("control_removed") or {}
                rows.append({
                    "panel": panel, "dataset": dataset, "model": model,
                    "k": int(k), "ex_id": ex.get("id", ""),
                    "baseline_category": baseline.get("category"),
                    "a0": baseline.get("answer", ""),
                    "topk_ans": topk.get("answer", ""), "ctrl_ans": ctrl.get("answer", ""),
                    "d_k": res.get("d_k"),  # D_k
                    "d_c": res.get("d_c"),  # D_c
                    "transition": topk.get("transition"),
                })

    df = pd.DataFrame(rows).dropna(subset=["d_k", "d_c"])
    df["delta"] = df["d_k"] - df["d_c"]  #recomputed so points match the diagonal exactly

    if exclude_baseline_unknown:
        if df["baseline_category"].isna().all():
            raise ValueError("no baseline categories found in the files; cannot exclude")
        is_unknown = df["baseline_category"].isin(UNKNOWN_LABELS)
        per_example = df.drop_duplicates(["panel", "ex_id"])
        summary = (
            per_example.groupby("panel")["baseline_category"]
            .agg(examples="size", dropped=lambda s: int(s.isin(UNKNOWN_LABELS).sum()))
            .assign(dropped_pct=lambda t: (100 * t["dropped"] / t["examples"]).round(1))
        )
        print("excluded baseline-UNKNOWN examples:\n" + summary.to_string())
        missing = int(df["baseline_category"].isna().sum())
        if missing:
            print(f"note: {missing} rows have no baseline label and were kept.")
        df = df[~is_unknown].copy()
    return df


def plot_delta_vs_k_panels(df_ex: pd.DataFrame, n_cols: int = 2, label_delta: bool = False,
                           title_note: str = "", print_numbers: bool = False,
                           single_row: bool = False) -> go.Figure:
    """
    One subplot per dataset-model combination: mean Δ, D_k, D_c vs k with t-based 95% CIs.
    n_cols - subplots per row (default 2, so four combinations form a 2 x 2 grid).
    single_row - put every dataset-model panel in one row.
    label_delta - print the mean Δ next to each point of the thick line (hover text always has it).
    print_numbers -print plotted means, 95% CIs, sample sizes, and positive percentages.
    """
    required = {"k", "delta", "d_k", "d_c", "panel"}
    if df_ex.empty or not required.issubset(df_ex.columns):
        print(f"plot_delta_vs_k_panels: df_ex needs columns {sorted(required)} and must not be empty.")
        return go.Figure()

    df = df_ex.dropna(subset=["k"])
    combos = sorted(df["panel"].unique())
    k_vals = sorted(df["k"].unique())
    n_rows, n_cols = subplot_grid(len(combos), n_cols, single_row)

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=combos,
        shared_xaxes=True, shared_yaxes=True,
        horizontal_spacing=0.07, vertical_spacing=0.13,
    )
    number_rows = []

    for index, combo in enumerate(combos):
        row, col = index // n_cols + 1, index % n_cols + 1
        sub_combo = df[df["panel"] == combo]

        for metric, label, color, dash in METRICS:
            stats = []
            for k in k_vals:
                values = sub_combo.loc[sub_combo["k"] == k, metric].dropna()
                if values.empty:
                    continue
                ci_low, ci_high = t_ci95(values)
                mean = values.mean()
                n = len(values)
                pct_positive = float((values > 0).mean() * 100)
                stats.append((k, mean, ci_low, ci_high, n, pct_positive))
                number_rows.append({
                    "dataset-model": combo,
                    "k": k,
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "positive_pct": pct_positive,
                })
            if not stats:
                continue
            ks, means, lows, highs, ns, pct_pos = (np.array(c) for c in zip(*stats))
            is_delta = metric == "delta"

            fig.add_trace(go.Scatter(
                x=list(ks) + list(ks[::-1]),
                y=list(highs) + list(lows[::-1]),
                fill="toself", fillcolor=color, opacity=0.10,
                line=dict(width=0), showlegend=False, hoverinfo="skip",
                legendgroup=metric,
            ), row=row, col=col)
            fig.add_trace(go.Scatter(
                x=ks, y=means,
                mode="lines+markers+text" if is_delta else "lines+markers",
                name=label, legendgroup=metric,
                showlegend=(index == 0),
                line=dict(color=color, dash=dash, width=3.2 if is_delta else 1.8),
                marker=dict(
                    size=12 if is_delta else 7, color=color,
                    opacity=1.0 if is_delta else 0.82,
                    line=dict(width=1.5, color="white"),
                ),
                text=[f"{m:.2f}" for m in means] if is_delta else None,
                textposition="top center" if is_delta else None,
                textfont=dict(size=12, color=color) if is_delta else None,
                customdata=np.stack([ns, pct_pos, lows, highs], axis=-1),
                hovertemplate=(
                    f"<b>{combo}<br>{label}</b><br>"
                    "k=%{x}<br>mean=%{y:.4f}<br>"
                    "95% CI=[%{customdata[2]:.4f}, %{customdata[3]:.4f}]<br>"
                    "n=%{customdata[0]}  pct_positive=%{customdata[1]:.0f}%"
                    "<extra></extra>"
                ),
            ), row=row, col=col)

        fig.add_hline(y=0, line=dict(color="lightgray", dash="dot", width=1.2), row=row, col=col)

    if print_numbers:
        table = pd.DataFrame(number_rows)
        if not table.empty:
            print("Plotted score means and 95% CIs:")
            print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    fig.update_xaxes(tickmode="array", tickvals=list(k_vals))
    for col in range(1, n_cols + 1):
        fig.update_xaxes(title_text="k", row=n_rows, col=col)
    for row in range(1, n_rows + 1):
        fig.update_yaxes(title_text="Mean log-probability drop", row=row, col=1)

    subtitle = "Shaded regions represent 95% CI." + (f" {title_note}" if title_note else "")
    fig.update_layout(
        title=dict(text=f"Confidence differences across k<br><sup>{subtitle}</sup>",
                   x=0.5, xanchor="center"),
        height=340 * n_rows + 100,
        width=480 * n_cols + 80,
        legend=dict(orientation="h", yanchor="bottom", y=-0.14, xanchor="center", x=0.5),
        margin=dict(t=100, b=90, l=70, r=30),
    )
    return apply_plot_style(fig)


def run(directory: str | Path = DEFAULT_DIR, n_cols: int = 2, label_delta: bool = False,
        exclude_baseline_unknown: bool = False, print_numbers: bool = False,
        single_row: bool = False) -> go.Figure:
    """Load files and return the panel figure"""
    df_ex = load_folder(str(directory), exclude_baseline_unknown=exclude_baseline_unknown)
    if df_ex.empty:
        return go.Figure()
    note = "Examples with an UNKNOWN baseline answer excluded." if exclude_baseline_unknown else ""
    return plot_delta_vs_k_panels(
        df_ex,
        n_cols=n_cols,
        label_delta=label_delta,
        title_note=note,
        print_numbers=print_numbers,
        single_row=single_row,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", default=DEFAULT_DIR)
    parser.add_argument("--out", help="write the figure to this .html file")
    parser.add_argument("--show", action="store_true", help="open the figure in the browser")
    parser.add_argument("--n-cols", type=int, default=2, help="subplots per row (default 2)")
    parser.add_argument("--single-row", action="store_true", help="put all subplots in one row")
    parser.add_argument("--label-delta", action="store_true", help="print mean Δ next to the thick line")
    parser.add_argument("--exclude-baseline-unknown", action="store_true",
                        help="drop examples whose baseline answer is UNKNOWN/EMPTY (robustness check)")
    args = parser.parse_args(argv)

    fig = run(args.directory, args.n_cols, args.label_delta, args.exclude_baseline_unknown,
              single_row=args.single_row)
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