"""Dataset and model labels shared by plotting modules."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Iterable

import pandas as pd


def _unique_values(frames: Iterable[pd.DataFrame], column: str) -> list[str]:
    values: set[str] = set()
    for frame in frames:
        if column not in frame.columns:
            continue
        values.update(
            str(value).strip()
            for value in frame[column].dropna().unique()
            if str(value).strip()
        )
    return sorted(values)


def dataset_display_name(dataset: str) -> str:
    """Return the name from a config dataset ID."""
    value = str(dataset).strip().replace("\\", "/").rsplit("/", 1)[-1]
    canonical_names = {
        "hotpot_qa": "HotpotQA",
    }
    value = canonical_names.get(value.casefold(), value)
    return value or "Unknown dataset"


def model_display_name(model: str) -> str:
    """Return the short name from a model path or ID."""
    value = str(model).strip().replace("\\", "/").rsplit("/", 1)[-1]
    return value or "Unknown model"


def dataset_model_display_name(dataset: str, model: str) -> str:
    """Return a consistent dataset-model label for plot panels and legends."""
    return f"{dataset_display_name(dataset)} · {model_display_name(model)}"


def figure_metadata(frames: pd.DataFrame | Iterable[pd.DataFrame]) -> str:
    """Return a compact dataset/model label for a plot."""
    if isinstance(frames, pd.DataFrame):
        frame_list = [frames]
    else:
        frame_list = list(frames)

    dataset_values = _unique_values(frame_list, "dataset")
    if dataset_values:
        datasets = sorted({dataset_display_name(value) for value in dataset_values})
    else:
        datasets = sorted(
            {
                Path(value).stem
                for value in _unique_values(frame_list, "source_file")
            }
        )
    models = sorted({model_display_name(value) for value in _unique_values(frame_list, "model")})
    dataset_label = ", ".join(datasets) if datasets else "Unknown dataset"
    model_label = ", ".join(models) if models else "Unknown model"
    return f"Dataset: {dataset_label}  |  Model: {model_label}"


def add_figure_metadata(fig, frames: pd.DataFrame | Iterable[pd.DataFrame]):
    """Add a small dataset/model annotation and return *fig*."""
    fig.add_annotation(
        text=figure_metadata(frames),
        xref="paper",
        yref="paper",
        x=1,
        y=0,
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
        font=dict(size=10, color="#6B7280"),
    )
    return fig
