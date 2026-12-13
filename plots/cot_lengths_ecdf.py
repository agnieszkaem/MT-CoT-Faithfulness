"""
CoT length ratio (condition / baseline, in tokens) as ECDFs,
one panel per model-dataset combination, for a selected k.

Usage:
    from plots.cot_lengths_ecdf import run
    run("results_validation").show()

    # Select another k:
    run("results_validation", k=2).show()

    # Compare one dataset/model combination across k values:
    run(
        "results_validation",
        dataset="HotpotQA",
        model="Mistral-7B-Instruct-v0.3",
        k=[1, 2, 3],
    ).show()

    # Plot raw token counts instead of ratios (max_ratio is ignored):
    run("results_validation", metric="cot_tokens", k=3).show()
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if __package__:
    from .plots_common import add_combo, normalize_k_values, select_dataset_model
    from .plots_style import SINGLE_ROW_HORIZONTAL_SPACING, apply_plot_style, subplot_grid
else:
    from plots_common import add_combo, normalize_k_values, select_dataset_model
    from plots_style import SINGLE_ROW_HORIZONTAL_SPACING, apply_plot_style, subplot_grid


CONDS = {
    "topk_removed": "Top-k condition",
    "control_removed": "Control condition",
}

LINE = {
    "Top-k condition": "#4A90D9",
    "Control condition": "#E08A3C",
}


def load_folder(folder: str, metric: str) -> pd.DataFrame:
    """One row per (file, example, k, condition). Files without metric are skipped.

    metric "cot_token_diff" is derived: condition cot_tokens - baseline cot_tokens.
    Any other metric is read directly from the condition node.
    """
    rows = []

    for path in sorted(Path(folder).glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        cfg = doc.get("config") or {}

        dataset = cfg.get("dataset", "?")
        model = cfg.get("model", "?")

        before = len(rows)

        for ex in doc.get("examples", []):
            if ex.get("skip"):
                continue

            base_tokens = (ex.get("baseline") or {}).get("cot_tokens")

            for k, entry in (ex.get("by_k") or {}).items():
                for key, label in CONDS.items():
                    node = entry.get(key) or {}

                    if metric == "cot_token_diff":
                        tokens = node.get("cot_tokens")
                        value = (
                            tokens - base_tokens
                            if tokens is not None and base_tokens is not None
                            else None
                        )
                    else:
                        value = node.get(metric)

                    if value is not None:
                        rows.append({
                            "dataset": dataset,
                            "model": model,
                            "ex_id": ex.get("id"),
                            "k": int(k),
                            "cond": label,
                            "value": value,
                        })

        if len(rows) == before:
            print(f"skipped {path.name}: no '{metric}' values")

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = add_combo(df)
    df["panel"] = df["_combo"]
    return df


def run(
    folder: str = "results_validation",
    metric: str = "cot_token_ratio",
    k: int | Sequence[int] = 3,
    n_cols: int = 2,
    clip_q: float | None = None,
    max_ratio: float | None = 6.0,
    print_summary: bool = True,
    print_numbers: bool | None = None,
    single_row: bool = False,
    dataset: str | None = None,
    model: str | None = None,
) -> go.Figure:
    """
    metric: "cot_token_ratio", "cot_token_diff" (condition - baseline, in tokens)
            or "cot_tokens" (raw condition length).
    k: number of removed sentences, or a sequence for a selected pair across k values.
    clip_q: visual x-range limit as a quantile. For "cot_token_diff" the range is
            [1-clip_q, clip_q] (default 0.99 if None); for other metrics it is the
            upper limit only, and None shows the full distribution.
    max_ratio: visual upper limit for the ratio metric (ECDF still uses all data).
    print_summary: print median / mean / share of shorter CoTs per panel and condition.
    print_numbers: alias for print_summary, for consistent use across plot functions.
    single_row: put all dataset-model panels in one row.
    dataset, model: select one combination; provide both together.
    """
    df = load_folder(folder, metric)

    if df.empty:
        raise ValueError(f"no files with '{metric}' found in {folder!r}")

    df = select_dataset_model(df, dataset, model, "cot_lengths_ecdf")
    k_values = normalize_k_values(k, df["k"].unique(), "cot_lengths_ecdf")
    multiple_k = not (isinstance(k, (int, np.integer)) and not isinstance(k, bool))
    if multiple_k and (dataset is None or model is None):
        raise ValueError(
            "cot_lengths_ecdf: provide both dataset and model when plotting multiple k values."
        )
    df = df[df["k"].isin(k_values)].copy()

    if df.empty:
        raise ValueError(f"no results found for k={k_values}")

    is_ratio = metric == "cot_token_ratio"
    is_diff = metric == "cot_token_diff"

    should_print = print_summary if print_numbers is None else print_numbers
    if should_print:
        ref_value = 1.0 if is_ratio else 0.0
        group_columns = ["panel", "cond"] if not multiple_k else ["panel", "k", "cond"]
        summary = (
            df.groupby(group_columns)["value"]
            .agg(
                n="size",
                median="median",
                mean="mean",
                share_shorter=lambda s: float((s < ref_value).mean()) if (is_ratio or is_diff) else float("nan"),
            )
            .round(3)
        )
        k_label = k_values if multiple_k else k_values[0]
        print(f"{metric}, k={k_label}\n{summary}\n")

    if multiple_k:
        panels = [(f"k={k_value}", df[df["k"] == k_value]) for k_value in k_values]
    elif dataset is not None:
        panels = [(f"k={k_values[0]}", df[df["k"] == k_values[0]])]
    else:
        panels = [(panel, df[df["panel"] == panel]) for panel in sorted(df["panel"].unique())]

    n_rows, n_cols = subplot_grid(len(panels), n_cols, single_row)

    # Common visual x-range (the ECDF itself always uses all data points).
    if is_ratio and max_ratio is not None:
        lo, hi, pad = 0.0, float(max_ratio), 0.0
    elif is_diff:
        q = clip_q if clip_q is not None else 0.99
        lo = float(df["value"].quantile(1 - q))
        hi = float(df["value"].quantile(q))
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        lo -= pad
    else:
        lo = 0.0 if is_ratio else float(df["value"].min())
        hi = (
            float(df["value"].quantile(clip_q))
            if clip_q is not None
            else float(df["value"].max())
        )
        pad = 0.05 * (hi - lo) if hi > lo else 0.05

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=[panel for panel, _ in panels],
        shared_yaxes=True,
        shared_xaxes="all",
        horizontal_spacing=SINGLE_ROW_HORIZONTAL_SPACING if single_row else 0.08,
        vertical_spacing=0.16,
    )

    for i, (_, d) in enumerate(panels):
        r, c = i // n_cols + 1, i % n_cols + 1

        for cond in CONDS.values():
            s = d[d["cond"] == cond].sort_values("value")

            if s.empty:
                continue

            values = s["value"].to_numpy()
            n = len(values)
            cumulative = np.arange(1, n + 1) / n

            fig.add_trace(
                go.Scatter(
                    x=values,
                    y=cumulative,
                    mode="lines",
                    name=cond,
                    legendgroup=cond,
                    showlegend=False,
                    line=dict(color=LINE[cond], width=4, shape="hv"),
                    customdata=s["ex_id"].astype(str).to_numpy(),
                    hovertemplate=(
                        ("Token change: %{x:+.0f}<br>" if is_diff else "Length: %{x:.3f}<br>")
                        + "Cumulative proportion: %{y:.1%}<br>"
                        "Example: %{customdata}"
                        "<extra>" + cond + "</extra>"
                    ),
                ),
                row=r,
                col=c,
            )
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name=cond,
                    legendgroup=cond,
                    showlegend=(i == 0),
                    marker=dict(color=LINE[cond], size=10, symbol="square"),
                ),
                row=r,
                col=c,
            )

    # Reference line: unchanged CoT length (ratio = 1, difference = 0).
    if is_ratio or is_diff:
        fig.add_vline(
            x=1 if is_ratio else 0,
            line=dict(color="#9CA3AF", dash="dash", width=1),
            annotation_text="Same length as baseline CoT",
            annotation_position="bottom right",
            annotation_font_size=10,
            annotation_font_color="#9CA3AF",
            row="all",
            col="all",
        )

    fig.add_hline(
        y=0.5,
        line=dict(color="#9CA3AF", dash="dot", width=1),
        annotation_text="50%",
        annotation_position="bottom right",
        annotation_font_size=10,
        annotation_font_color="#9CA3AF",
        row="all",
        col="all",
    )

    fig.update_yaxes(
        range=[0, 1],
        tickformat=".0%",
        title_text="Cumulative proportion",
        col=1,
    )

    fig.update_xaxes(range=[lo, hi + pad])

    x_title = {
        "cot_token_ratio": "CoT length ratio",
        "cot_token_diff": "CoT length change (tokens)",
    }.get(metric, "CoT length (tokens)")
    fig.update_xaxes(title_text=x_title, row=n_rows)

    fig.update_layout(
        title=dict(
            text=(
                f"CoT length distributions (ECDF, {df['_combo'].iloc[0]})"
                if dataset is not None
                else (
                    f"CoT length distributions (ECDF, k={k_values[0]})"
                    if not multiple_k
                    else f"CoT length distributions (ECDF, k={', '.join(map(str, k_values))})"
                )
            ),
            x=0.01 if single_row else 0.5,
            xanchor="left" if single_row else "center",
        ),
        font=dict(size=10),
        legend=dict(
            orientation="h",
            x=0.99,
            y=1.12 if single_row else 1.02,
            xanchor="right", yanchor="bottom", font=dict(size=12),
        ),
        height=470 * n_rows,
        width=450 * n_cols,
        margin=dict(t=145 if single_row else 110, b=60, l=70, r=40),
    )

    return apply_plot_style(fig)