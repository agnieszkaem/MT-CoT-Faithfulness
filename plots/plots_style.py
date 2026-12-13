"""
Shared Plotly layout settings for analysis figures.
"""

import math

from plotly.graph_objects import Figure

PLOTLY_TEMPLATE = "plotly_white"
PLOT_FONT_FAMILY = "Arial"
PLOT_TEXT_COLOR = "#1F2937"
PLOT_FONT_WEIGHT = 500
EMPHASIS_FONT_WEIGHT = 600
FIGURE_TITLE_SIZE = 20
SUBPLOT_TITLE_SIZE = 18
AXIS_TITLE_SIZE = 16
AXIS_TICK_SIZE = 16
PLOT_ANNOTATION_SIZE = 12
LEGEND_FONT_SIZE = 14
SINGLE_ROW_HORIZONTAL_SPACING = 0.03
SINGLE_ROW_FIGURE_HEIGHT = 500
BOXPLOT_VERTICAL_SPACING = 0.08


def subplot_grid(panel_count: int, n_cols: int, single_row: bool = False) -> tuple[int, int]:
    """Return a grid sized for the panel count, optionally keeping all panels in one row."""
    if panel_count < 1:
        raise ValueError("panel_count must be at least 1")
    if n_cols < 1:
        raise ValueError("n_cols must be at least 1")

    n_cols = panel_count if single_row else min(n_cols, panel_count)
    return math.ceil(panel_count / n_cols), n_cols


def apply_plot_style(fig: Figure) -> Figure:
    """Apply shared title sizing and template without changing chart-specific layout."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        font=dict(
            family=PLOT_FONT_FAMILY,
            color=PLOT_TEXT_COLOR,
            weight=PLOT_FONT_WEIGHT,
        ),
        legend_font=dict(
            family=PLOT_FONT_FAMILY,
            size=LEGEND_FONT_SIZE,
            color=PLOT_TEXT_COLOR,
            weight=PLOT_FONT_WEIGHT,
        ),
        legend_title_font=dict(
            family=PLOT_FONT_FAMILY,
            size=LEGEND_FONT_SIZE,
            color=PLOT_TEXT_COLOR,
            weight=EMPHASIS_FONT_WEIGHT,
        ),
    )

    axis_title_font = dict(
        family=PLOT_FONT_FAMILY,
        size=AXIS_TITLE_SIZE,
        color=PLOT_TEXT_COLOR,
        weight=EMPHASIS_FONT_WEIGHT,
    )
    axis_tick_font = dict(
        family=PLOT_FONT_FAMILY,
        size=AXIS_TICK_SIZE,
        color=PLOT_TEXT_COLOR,
        weight=EMPHASIS_FONT_WEIGHT,
    )
    fig.update_xaxes(
        title_font=axis_title_font,
        tickfont=axis_tick_font,
        tickcolor=PLOT_TEXT_COLOR,
        tickwidth=1,
        ticks="outside",
    )
    fig.update_yaxes(
        title_font=axis_title_font,
        tickfont=axis_tick_font,
        tickcolor=PLOT_TEXT_COLOR,
        tickwidth=1,
        ticks="outside",
    )

    if fig.layout.title.text:
        fig.update_layout(
            title_font=dict(
                family=PLOT_FONT_FAMILY,
                size=FIGURE_TITLE_SIZE,
                color=PLOT_TEXT_COLOR,
                weight=EMPHASIS_FONT_WEIGHT,
            )
        )

    for annotation in fig.layout.annotations:
        is_subplot_title = (
            annotation.xref == "paper"
            and annotation.yref == "paper"
            and annotation.y is not None
            and annotation.y > 0
        )
        annotation.update(
            font=dict(
                family=PLOT_FONT_FAMILY,
                size=SUBPLOT_TITLE_SIZE if is_subplot_title else PLOT_ANNOTATION_SIZE,
                weight=EMPHASIS_FONT_WEIGHT if is_subplot_title else PLOT_FONT_WEIGHT,
            )
        )

    for trace in fig.data:
        if hasattr(trace, "textfont"):
            trace.update(
                textfont=dict(
                    family=PLOT_FONT_FAMILY,
                    size=PLOT_ANNOTATION_SIZE,
                    weight=PLOT_FONT_WEIGHT,
                )
            )

    return fig
