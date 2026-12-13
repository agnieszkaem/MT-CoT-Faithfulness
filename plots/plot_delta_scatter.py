"""
Scatter plots of control drop (x-axis) vs top-k drop (y-axis)

from plots.plot_delta_scatter import run
run("results", k=3).show()
run("results", dataset="HotpotQA", model="Mistral-7B-Instruct-v0.3", k=[1, 2, 3]).show()
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .plots_common import normalize_k_values, select_dataset_model
from .plots_style import (
    SINGLE_ROW_FIGURE_HEIGHT,
    SINGLE_ROW_HORIZONTAL_SPACING,
    apply_plot_style,
    subplot_grid,
)

ANSWER_CHANGE = {
    "stable_same": "unchanged",
    "stable_unknown": "unchanged",
    "known_to_different": "changed",
    "known_to_unknown": "changed",
    "unknown_to_known": "changed",
}
ANSWER_COLOR = {"changed": "#4A90D9", "unchanged": "#E05C5C", "not classified": "#AAAAAA"}


def load_folder(folder: str) -> pd.DataFrame:
    """Read all into one df (one row per example nd k)."""
    root = Path(folder)
    paths = [root] if root.is_file() else sorted(root.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No .json files in {folder!r}")

    rows = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        dataset = cfg.get("dataset", "?")
        model = cfg.get("model", "?")

        for ex in data["examples"]:
            if ex.get("skip"):
                continue
            a0 = (ex.get("baseline") or {}).get("answer", "")
            for k, res in (ex.get("by_k") or {}).items():
                topk = res.get("topk_removed") or res.get("topk_masked") or {}
                ctrl = res.get("control_removed") or res.get("control_masked") or {}
                d_k = res.get("d_k", res.get("sc"))
                d_c = res.get("d_c", res.get("sr"))
                rows.append({
                    "dataset": dataset, "model": model, "k": int(k), "ex_id": ex.get("id", ""), "a0": a0,
                    "topk_ans": topk.get("answer", ""), "ctrl_ans": ctrl.get("answer", ""),
                    "d_k": d_k,
                    "d_c": d_c,
                    "transition": topk.get("transition"),
                })

    df = pd.DataFrame(rows).dropna(subset=["d_k", "d_c"])
    if df.empty:
        return df
    df = select_dataset_model(df, None, None, "plot_delta_scatter")
    df["panel"] = df["_combo"]
    df["delta"] = df["d_k"] - df["d_c"]  #recomputed so points match the diagonal exactly
    df["answer"] = df["transition"].map(ANSWER_CHANGE).fillna("not classified")
    return df


def _panel_title(panel: str, s: pd.DataFrame) -> str:
    pct_above = f"{100 * (s['delta'] >= 0).mean():.0f}%" if len(s) else "–"
    return (
        f"{panel}<br>"
        f'<span style="color:#000">n={len(s)} | Δ≥0: {pct_above}</span>'
    )

def _selected_panel_title(panel: str, s: pd.DataFrame) -> str:
    pct_changed = f"{100 * (s['answer'] == 'changed').mean():.0f}%" if len(s) else "–"
    return (
        f"{panel}<br>"
        f'<span style="color:#000">n={len(s)} | answers changed: {pct_changed}</span>'
    )

def _region_labels(s: pd.DataFrame) -> tuple[str, str]:
    """Return labels for above/below diagonal, for one panel."""
    if s.empty:
        return "Δ ≥ 0 (n=0)", "Δ < 0 (n=0)"

    above = s["delta"] >= 0 
    below = ~above

    n_above, n_below = int(above.sum()), int(below.sum())
    chg_above = f"{100 * (s.loc[above, 'answer'] == 'changed').mean():.0f}%" if n_above else "–"
    chg_below = f"{100 * (s.loc[below, 'answer'] == 'changed').mean():.0f}%" if n_below else "–"

    above_txt = f"<b>Δ ≥ 0</b> (n={n_above})<br>{chg_above} changed"
    below_txt = f"<b>Δ < 0</b> (n={n_below})<br>{chg_below} changed"
    return above_txt, below_txt


def build_figure(
    df: pd.DataFrame,
    k: int | Sequence[int],
    n_cols: int = 2,
    print_numbers: bool = False,
    single_row: bool = False,
    dataset: str | None = None,
    model: str | None = None,) -> go.Figure:
    selected = select_dataset_model(df, dataset, model, "plot_delta_scatter")
    k_values = normalize_k_values(k, selected["k"].unique(), "plot_delta_scatter")
    multiple_k = not (isinstance(k, (int, np.integer)) and not isinstance(k, bool))
    if multiple_k and (dataset is None or model is None):
        raise ValueError(
            "plot_delta_scatter: provide both dataset and model when plotting multiple k values."
        )
    range_data = selected[selected["k"].isin(k_values)] if multiple_k else selected
    selected = selected[selected["k"].isin(k_values)]

    if multiple_k:
        panels = [(f"k={k_value}", selected[selected["k"] == k_value]) for k_value in k_values]
    elif dataset is not None:
        panels = [(f"k={k_values[0]}", selected[selected["k"] == k_values[0]])]
    else:
        d = selected[selected["k"] == k_values[0]]
        panels = [(panel, d[d["panel"] == panel]) for panel in sorted(d["panel"].unique())]
    n_rows, n_cols = subplot_grid(len(panels), n_cols, single_row)
    if print_numbers:
        rows = []
        for panel, sub in panels:
            above = sub[sub["delta"] >= 0]
            below = sub[sub["delta"] < 0]
            rows.append({
                "panel": panel,
                "n": len(sub),
                "delta_nonnegative_n": len(above),
                "delta_nonnegative_pct": 100 * len(above) / len(sub) if len(sub) else np.nan,
                "changed_pct_delta_nonnegative": (
                    100 * (above["answer"] == "changed").mean() if len(above) else np.nan
                ),
                "delta_negative_n": len(below),
                "delta_negative_pct": 100 * len(below) / len(sub) if len(sub) else np.nan,
                "changed_pct_delta_negative": (
                    100 * (below["answer"] == "changed").mean() if len(below) else np.nan
                ),
                "mean_d_k": sub["d_k"].mean(),
                "mean_d_c": sub["d_c"].mean(),
            })
        k_label = k_values if multiple_k else k_values[0]
        print(f"Scatter values plotted for k={k_label}:")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    #shared axis range across all k
    lo = float(range_data[["d_k", "d_c"]].min().min())
    hi = float(range_data[["d_k", "d_c"]].max().max())
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    span = hi - lo

    titles = (
        [_selected_panel_title(panel, sub) for panel, sub in panels]
        if dataset is not None
        else [_panel_title(panel, sub) for panel, sub in panels]
    )
    fig = make_subplots(
        rows=n_rows, cols=n_cols, subplot_titles=titles,
        horizontal_spacing=SINGLE_ROW_HORIZONTAL_SPACING if single_row else 0.10,
        vertical_spacing=0.16,
    )

    box_style = dict(
        showarrow=False,
        font=dict(size=16, color="#333333", weight=500),
        bgcolor="rgba(255, 255, 255, 0.85)",
        bordercolor="#DDDDDD",
        borderwidth=1.5,
        borderpad=6,
    )

    legend_shown = set()
    for i, (panel, s) in enumerate(panels):
        r, c = i // n_cols + 1, i % n_cols + 1

        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[lo, hi], mode="lines",
            line=dict(color="gray", dash="dash", width=1.5),
            showlegend=False, hoverinfo="skip",
        ), row=r, col=c)

        for label, color in ANSWER_COLOR.items():
            pts = s[s["answer"] == label]
            if pts.empty:
                continue

            marker_symbol = "circle" if label == "changed" else "x"

            fig.add_trace(go.Scatter(
                x=pts["d_c"], y=pts["d_k"], mode="markers",
                name=label, legendgroup=label, showlegend=label not in legend_shown,
                marker=dict(symbol=marker_symbol, size=10, color=color, opacity=0.7,
                            line=dict(width=0.7, color="white")),
                customdata=np.stack([
                    pts["ex_id"].astype(str), pts["a0"].fillna("").astype(str),
                    pts["topk_ans"].fillna("").astype(str), pts["ctrl_ans"].fillna("").astype(str),
                    pts["delta"].round(3),
                ], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "D_k=%{y:.3f}  D_c=%{x:.3f}  Δ=%{customdata[4]}<br>"
                    "a0=%{customdata[1]}<br>top-k answer=%{customdata[2]}<br>"
                    "control answer=%{customdata[3]}<extra></extra>"
                ),
            ), row=r, col=c)
            legend_shown.add(label)

        above_txt, below_txt = _region_labels(s)
        fig.add_annotation(
            x=lo + 0.18 * span, y=hi - 0.04 * span,
            text=above_txt, xanchor="left", yanchor="top", align="left",
            row=r, col=c, **box_style,
        )
        fig.add_annotation(
            x=hi - 0.03 * span, y=lo + 0.04 * span,
            text=below_txt, xanchor="right", yanchor="bottom", align="right",
            row=r, col=c, **box_style,
        )

        fig.update_xaxes(range=[lo, hi], title_text="D_c", row=r, col=c)
        fig.update_yaxes(range=[lo, hi], title_text="D_k", row=r, col=c)

    fig.update_layout(
        font=dict(size=12),
        title=dict(
            text=(
                f"Top-k vs. control confidence drop ({selected['_combo'].iloc[0]})"
                if dataset is not None
                else (
                    f"Top-k vs. control confidence drop (k = {k_values[0]})"
                    if not multiple_k
                    else f"Top-k vs. control confidence drop across k ({', '.join(map(str, k_values))})"
                )
            ),
            xref="container",
            x=0.01,
            xanchor="left",
        ), 
        height=SINGLE_ROW_FIGURE_HEIGHT if single_row else 450 * n_rows,
        width=500 * n_cols + 120,
        legend=dict(
            title=dict(text="Top-k answer", font=dict(size=12)),
            orientation="h",
            xref="container",
            x=0.95,
            yref="container",
            y=0.95,
            xanchor="right",
            yanchor="top",
            font=dict(size=12),
        ),
        margin=dict(t=145, b=50, l=50, r=70),
    )
    fig = apply_plot_style(fig)
    for annotation in fig.layout.annotations:
        if annotation.xref != "paper":
            annotation.update(font=dict(size=16, weight=500))
    return fig


def run(
    folder: str = "results",
    k: int | Sequence[int] = 3,
    n_cols: int = 2,
    check: bool = False,
    print_numbers: bool = False,
    single_row: bool = False,
    dataset: str | None = None,
    model: str | None = None,
) -> go.Figure:
    """Load `folder` and return scatter panels for one k or a selected pair across k.
    print_numbers=True - print the panel counts and change rates shown on the figure.
    single_row=False - a multi-row grid.
    """
    df = load_folder(folder)
    df = select_dataset_model(df, dataset, model, "plot_delta_scatter")
    if check:
        print(df.groupby(["panel", "k"]).size().unstack())
        print("share not classified by k:\n", (df["answer"] == "not classified").groupby(df["k"]).mean().round(3))
    return build_figure(
        df, k, n_cols, print_numbers=print_numbers, single_row=single_row,
        dataset=dataset, model=model,
    )