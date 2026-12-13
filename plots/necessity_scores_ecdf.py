"""
Additional check for necessity scores: ECDFs, one panel per model-dataset combination, for a selected k.

Usage:
    from plots.necessity_scores_ecdf import run, run_components, run_both

    run("results").show()
    run_components("results", k=3).show()
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if __package__:
    from .metadata import dataset_model_display_name
    from .plots_style import apply_plot_style, subplot_grid
else:
    from metadata import dataset_model_display_name
    from plots_style import apply_plot_style, subplot_grid


METRIC_LABELS = {
    "delta": "Necessity score (Δ)",
    "d_k": "D_k (top-k drop)",
    "d_c": "D_c (control drop)",
}

LINE = {
    "delta": "#2CA02C",
    "d_k": "#4A90D9",
    "d_c": "#E08A3C",
}


def _panel_name(config: dict) -> str:
    return dataset_model_display_name(config.get("dataset", "?"), config.get("model", "?"))


def load_folder(folder: str = "results") -> pd.DataFrame:
    """Load necessity and drop scores."""
    paths = sorted(Path(folder).glob("*.json"))
    rows = []

    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        panel = _panel_name(doc.get("config") or {})
        for example in doc.get("examples", []):
            if example.get("skip"):
                continue

            for k, entry in (example.get("by_k") or {}).items():
                d_k = entry.get("d_k", entry.get("sc"))
                d_c = entry.get("d_c", entry.get("sr"))
                delta = entry.get("delta")
                if delta is None and d_k is not None and d_c is not None:
                    delta = d_k - d_c

                for metric, value in (("delta", delta), ("d_k", d_k), ("d_c", d_c)):
                    if value is not None:
                        rows.append({
                            "panel": panel,
                            "ex_id": example.get("id", ""),
                            "k": int(k),
                            "metric": metric,
                            "value": value,
                        })

    return pd.DataFrame(rows, columns=["panel", "ex_id", "k", "metric", "value"])


def _build_figure(
    df: pd.DataFrame,
    metrics: tuple[str, ...],
    k: int,
    n_cols: int,
    clip_q: float | None,
    print_summary: bool,
    single_row: bool = False,
) -> go.Figure:
    selected = df[(df["k"] == k) & df["metric"].isin(metrics)].copy()
    if selected.empty:
        available = sorted(df["k"].unique().tolist()) if not df.empty else []
        raise ValueError(f"no score values found for k={k}; available k values: {available}")
    if clip_q is not None and not 0.5 <= clip_q <= 1:
        raise ValueError("clip_q must be between 0.5 and 1")

    if print_summary:
        summary = (
            selected.groupby(["panel", "metric"])["value"]
            .agg(
                n="size",
                median="median",
                mean="mean",
                share_positive=lambda s: float((s > 0).mean()),
            )
            .round(3)
        )
        print(f"Score ECDF, k={k}\n{summary}\n")

    panels = sorted(selected["panel"].unique())
    n_rows, n_cols = subplot_grid(len(panels), n_cols, single_row)

    values = selected["value"].astype(float)
    if clip_q is None or clip_q == 1:
        lo, hi = float(values.min()), float(values.max())
    else:
        lo = float(values.quantile(1 - clip_q))
        hi = float(values.quantile(clip_q))
    pad = 0.05 * (hi - lo) if hi > lo else max(abs(lo), 1.0) * 0.05

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=panels,
        shared_yaxes=True,
        shared_xaxes="all",
        horizontal_spacing=0.08,
        vertical_spacing=0.16,
    )

    for i, panel in enumerate(panels):
        row, col = i // n_cols + 1, i % n_cols + 1
        panel_data = selected[selected["panel"] == panel]
        for metric in metrics:
            series = panel_data[panel_data["metric"] == metric].sort_values("value")
            if series.empty:
                continue
            x = series["value"].to_numpy(dtype=float)
            y = np.arange(1, len(x) + 1) / len(x)
            label = METRIC_LABELS[metric]
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    name=label,
                    legendgroup=metric,
                    showlegend=(i == 0),
                    line=dict(color=LINE[metric], width=2, shape="hv"),
                    customdata=series["ex_id"].astype(str).to_numpy(),
                    hovertemplate=(
                        f"{label}: %{{x:.3f}}<br>"
                        "Cumulative proportion: %{y:.1%}<br>"
                        "Example: %{customdata}<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )

    fig.add_vline(
        x=0,
        line=dict(color="#9CA3AF", dash="dash", width=1),
        annotation_text="No score change",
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
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.update_xaxes(title_text="Score", row=n_rows)
    title = "Necessity score ECDF" if metrics == ("delta",) else "D_k and D_c ECDF"
    fig.update_layout(
        title=dict(text=f"{title} (k={k})"),
        font=dict(size=10),
        legend=dict(
            orientation="h",
            x=1,
            y=1.02,
            xanchor="right",
            yanchor="bottom",
            font=dict(size=12),
        ),
        height=450 * n_rows,
        width=520 * n_cols,
        margin=dict(t=110, b=60, l=70, r=40),
    )
    return apply_plot_style(fig)


def run(
    folder: str = "results",
    k: int = 3,
    n_cols: int = 2,
    clip_q: float | None = None,
    print_summary: bool = True,
    print_numbers: bool | None = None,
    single_row: bool = False,) -> go.Figure:
    """Return the necessity-score ECDF"""
    should_print = print_summary if print_numbers is None else print_numbers
    return _build_figure(load_folder(folder), ("delta",), k, n_cols, clip_q, should_print, single_row)

def run_components(
    folder: str = "results",
    k: int = 3,
    n_cols: int = 2,
    clip_q: float | None = None,
    print_summary: bool = True,
    print_numbers: bool | None = None,
    single_row: bool = False,) -> go.Figure:
    """Return the D_k/D_c ECDF"""
    should_print = print_summary if print_numbers is None else print_numbers
    return _build_figure(load_folder(folder), ("d_k", "d_c"), k, n_cols, clip_q, should_print, single_row)

def run_both(
    folder: str = "results",
    k: int = 3,
    n_cols: int = 2,
    clip_q: float | None = None,
    print_summary: bool = True,
    print_numbers: bool | None = None,
    single_row: bool = False,) -> tuple[go.Figure, go.Figure]:
    """Build both ECDF figures after one load."""
    df = load_folder(folder)
    should_print = print_summary if print_numbers is None else print_numbers
    necessity = _build_figure(df, ("delta",), k, n_cols, clip_q, should_print, single_row)
    components = _build_figure(df, ("d_k", "d_c"), k, n_cols, clip_q, should_print, single_row)
    return necessity, components
