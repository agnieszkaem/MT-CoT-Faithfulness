"""Necessity score (Δ) distributions across k, one panel per dataset and model.

    from plots.plot_delta_boxplots import run
    run("results").show()
    run("results", exclude_baseline_unknown=True).show() # robustness check that excludes examples with baseline answers classified as unknown
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .plot_delta_vs_k_panels import load_folder
from .metadata import dataset_display_name, model_display_name
from .plots_style import BOXPLOT_VERTICAL_SPACING, apply_plot_style, subplot_grid

COLOR = "#4A90D9"
MEAN_COLOR = "#1F4E79"


def run(
    folder: str = "results", n_cols: int = 2, show_points: bool = True,
    exclude_baseline_unknown: bool = False, y_range: tuple[float, float] | None = None,
    print_numbers: bool = False, single_row: bool = False,) -> go.Figure:
    """Boxplots of Δ per k.
    exclude_baseline_unknown  drop examples whose baseline answer is UNKNOWN/EMPTY (robustness check).
    y_range                   fixed (low, high) for the y-axis.
    print_numbers             print per-panel and k distribution statistics.
    single_row                place all subplots on one row.
    """
    df = load_folder(folder, exclude_baseline_unknown=exclude_baseline_unknown)
    if df.empty:
        return go.Figure()
    if "panel" not in df.columns:
        df["panel"] = (
            df["dataset"].map(dataset_display_name)
            + " · "
            + df["model"].map(model_display_name)
        )
    if "ex_id" not in df.columns:
        df["ex_id"] = ""
    panels = sorted(df["panel"].unique())
    ks = sorted(df["k"].unique())
    n_rows, n_cols = subplot_grid(len(panels), n_cols, single_row)

    if print_numbers:
        summary = (
            df.groupby(["panel", "k"])["delta"]
            .agg(
                n="size",
                mean="mean",
                sd="std",
                min="min",
                q1=lambda values: values.quantile(0.25),
                median="median",
                q3=lambda values: values.quantile(0.75),
                max="max",
                negative_pct=lambda values: 100 * (values < 0).mean(),
            )
            .round(4)
        )
        print(summary.to_string())

    if y_range is None:
        lo, hi = float(df["delta"].min()), float(df["delta"].max())
        pad = 0.05 * (hi - lo)
        y_range = (lo - pad, hi + pad)

    fig = make_subplots(
        rows=n_rows, cols=n_cols, subplot_titles=panels,
        shared_yaxes=True, horizontal_spacing=0.06, vertical_spacing=BOXPLOT_VERTICAL_SPACING,
    )

    for i, panel in enumerate(panels):
        r, c = i // n_cols + 1, i % n_cols + 1
        d = df[df["panel"] == panel]
        means, labels = [], []

        for k in ks:
            s = d[d["k"] == k]
            labels.append(f"k={k}")
            means.append(s["delta"].mean())
            fig.add_trace(go.Box(
                y=s["delta"], x=[f"k={k}"] * len(s), hovertext=s["ex_id"].astype(str),
                boxpoints="all" if show_points else False, jitter=0.3, pointpos=0, hoveron="points",
                width=0.6, showlegend=False,
                line=dict(color=COLOR, width=1.5), fillcolor="rgba(74,144,217,0.2)",
                marker=dict(color=COLOR, size=3, opacity=0.3),
                hovertemplate="%{hovertext}<br>Δ=%{y:.3f}<extra></extra>",
            ), row=r, col=c)

        fig.add_trace(go.Scatter(
            x=labels, y=means, mode="markers", name="Mean Δ", showlegend=(i == 0),
            marker=dict(symbol="diamond", size=9, color=MEAN_COLOR, line=dict(color="white", width=1)),
            hovertemplate="%{x}<br>mean Δ=%{y:.3f}<extra></extra>",
        ), row=r, col=c)

    title = "Distribution of necessity scores across k"
    if exclude_baseline_unknown:
        title += "<br><sup>Examples with an UNKNOWN baseline answer excluded.</sup>"

    fig.add_hline(y=0, line=dict(color="#6B7280", dash="dash", width=1), row="all", col="all")
    fig.update_yaxes(range=list(y_range))
    fig.update_yaxes(title_text="Necessity score (Δ)", col=1)
    fig.update_xaxes(title_text="Sentences removed", row=n_rows)
    fig.update_layout(
        title=dict(text=title),
        font=dict(size=10),
        legend=dict(orientation="h", x=1, y=1.02, xanchor="right", yanchor="bottom", font=dict(size=11)),
        height=430 * n_rows, width=550 * n_cols,
        margin=dict(t=100, b=60, l=70, r=40),
    )
    return apply_plot_style(fig)