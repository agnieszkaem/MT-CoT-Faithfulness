"""
BERTScore of regenerated CoTs vs. the baseline CoT - for analysis chapter.

from plots.plots_bertscore import load_bertscore, plot_bertscore_by_k
df = load_bertscore("results")            # folder with results that store BERTScore values
plot_bertscore_by_k(df).show()            # boxplots showing full distributions

Robustness check (drop examples whose BASELINE answer is UNKNOWN/EMPTY):
    df = load_bertscore("results", exclude_baseline_unknown=True)
    plot_bertscore_by_k(df, title_note="Baseline-UNKNOWN examples excluded").show()
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if __package__:
    from .metadata import dataset_display_name, model_display_name
    from .plots_style import BOXPLOT_VERTICAL_SPACING, apply_plot_style, subplot_grid
else:  
    from metadata import dataset_display_name, model_display_name
    from plots_style import BOXPLOT_VERTICAL_SPACING, apply_plot_style, subplot_grid

SCHEMA_VERSION = "8.1"
CONDITIONS = ("topk_removed", "control_removed")
COND_LABEL = {"topk_removed": "Top-k", "control_removed": "Control"}
COND_COLOR = {"topk_removed": "#4A90D9", "control_removed": "#F5A623"}
METRIC_LABEL = {"f1": "F1", "p": "precision", "r": "recall"}
UNKNOWN_LABELS = ("UNKNOWN",)   

def _norm(text) -> str:
    return " ".join(str(text or "").split())


def load_bertscore(source, pattern: str = "*.json", exclude_baseline_unknown: bool = False) -> pd.DataFrame:
    """df: one row per file, example, k, condition."""
    import json

    if isinstance(source, (list, tuple)):
        paths = [Path(p) for p in source]
    else:
        src = Path(source)
        paths = sorted(src.glob(pattern)) if src.is_dir() else [src]
    if not paths:
        raise FileNotFoundError(f"No files found for {source!r} (pattern {pattern!r})")

    rows = []
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema_version") != SCHEMA_VERSION:
            print(f"  [skipped] {path.name}: schema {doc.get('schema_version')!r}")
            continue
        
        config = doc.get("config") or {}
        model = model_display_name(config.get("model", path.name))
        dataset = dataset_display_name(config.get("dataset", ""))
            
        for ex in doc.get("examples", []):
            baseline = ex.get("baseline") or {}
            base = _norm(baseline.get("reasoning"))
            baseline_category = baseline.get("category")
            for k_key, entry in (ex.get("by_k") or {}).items():
                for cond in CONDITIONS:
                    node = entry.get(cond) or {}
                    score = node.get("cot_bertscore")
                    if score is None:
                        continue
                    cand = _norm(node.get("reasoning"))
                    rows.append({
                        "source_file": path.name,
                        "model": model,
                        "dataset": dataset,
                        "ex_id": ex.get("id"),
                        "baseline_category": baseline_category,
                        "k": int(k_key),
                        "condition": cond,
                        "p": score.get("p"),
                        "r": score.get("r"),
                        "f1": score.get("f1"),
                        "identical": bool(base) and base == cand,
                        "word_ratio": len(cand.split()) / len(base.split()) if base else np.nan,
                    })
                    
    df = pd.DataFrame(rows)
    if df.empty:
        print("No BERTScore values found.")
        return df
        
    for col in ("p", "r", "f1"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if exclude_baseline_unknown:
        if df["baseline_category"].isna().all():
            raise ValueError("no baseline categories found in the files; cannot exclude")
        is_unknown = df["baseline_category"].isin(list(UNKNOWN_LABELS))
        per_example = df.drop_duplicates(["dataset", "model", "ex_id"])
        summary = (
            per_example.groupby(["dataset", "model"])["baseline_category"]
            .agg(examples="size", dropped=lambda s: int(s.isin(list(UNKNOWN_LABELS)).sum()))
            .assign(dropped_pct=lambda t: (100 * t["dropped"] / t["examples"]).round(1))
        )
        print("Excluded baseline-UNKNOWN examples:\n" + summary.to_string())
        missing = int(df["baseline_category"].isna().sum())
        if missing:
            print(f"Note: {missing} rows have no baseline category and were kept.")
        df = df[~is_unknown].copy()
        
    print(
        f"Loaded {len(df)} rows | datasets={sorted(df['dataset'].unique())} | "
        f"models={sorted(df['model'].unique())} | k={sorted(df['k'].unique())} | "
        f"excluded (no score): {int(df['f1'].isna().sum())}"
    )
    return df


#plot
def plot_bertscore_by_k(
    df: pd.DataFrame,
    metric: str = "f1",
    rescaled: bool = True,
    title_note: str = "",
    print_numbers: bool = False,
    single_row: bool = False,
) -> go.Figure:
    """BERTScore of regenerated vs. baseline CoT, top-k vs. control, across k.
    Panels: one row per dataset, one column per model. 
    rescaled - set False if the scores were computed with --no-rescale (hides the 0 line).
    title_note - optional subtitle, e.g. "Baseline-UNKNOWN examples excluded".
    print_numbers - print per-panel, k, and condition distribution statistics.
    single_row - place all subplots on one row.
    """
    if df.empty:
        return go.Figure()
    if metric not in METRIC_LABEL:
        raise ValueError(f"metric must be one of {list(METRIC_LABEL)}")

    if print_numbers:
        summary = (
            df.groupby(["dataset", "model", "k", "condition"])[metric]
            .agg(
                n="count",
                mean="mean",
                sd="std",
                min="min",
                q1=lambda values: values.quantile(0.25),
                median="median",
                q3=lambda values: values.quantile(0.75),
                max="max",
            )
            .round(4)
        )
        print(f"BERTScore {METRIC_LABEL[metric]} distributions plotted:")
        print(summary.to_string())

    datasets = sorted(df["dataset"].unique())
    models = sorted(df["model"].unique())
    k_vals = sorted(df["k"].unique())
    x_labels = [f"k={int(k)}" for k in k_vals]

    panel_count = len(datasets) * len(models)
    n_rows, n_cols = subplot_grid(panel_count, len(models), single_row)
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=[f"{d} · {m}" for d in datasets for m in models],
        shared_yaxes=True, horizontal_spacing=0.08, vertical_spacing=BOXPLOT_VERTICAL_SPACING,
    )

    for dataset_index, dataset in enumerate(datasets):
        for model_index, model in enumerate(models):
            panel_index = dataset_index * len(models) + model_index
            r, c = (1, panel_index + 1) if single_row else (dataset_index + 1, model_index + 1)
            panel = df[(df["dataset"] == dataset) & (df["model"] == model)]
            if panel.empty:
                continue
            for cond in CONDITIONS:
                sub = panel[panel["condition"] == cond]
                color = COND_COLOR[cond]
                show = panel_index == 0
                
                for k, label in zip(k_vals, x_labels):
                    vals = sub.loc[sub["k"] == k, metric].dropna()
                    if vals.empty:
                        continue
                    fig.add_trace(go.Box(
                        y=vals, x=[label] * len(vals), name=COND_LABEL[cond],
                        legendgroup=cond, showlegend=False, offsetgroup=cond,
                        boxmean=True, boxpoints=False,
                        marker_color=color, line=dict(color=color, width=1.4),
                    ), row=r, col=c)
                    
                fig.add_trace(go.Scatter(
                    x=[None], y=[None], mode="markers", name=COND_LABEL[cond],
                    legendgroup=cond, showlegend=show,
                    marker=dict(color=color, size=10, symbol="square"),
                ), row=r, col=c)
                    
            if rescaled:
                fig.add_hline(y=0, line=dict(color="lightgray", dash="dot", width=1), row=r, col=c)
                
            if r == n_rows:
                fig.update_xaxes(title_text="k", row=r, col=c)
            if c == 1:
                fig.update_yaxes(title_text=f"BERTScore {METRIC_LABEL[metric]}", row=r, col=c)

    title = "Similarity of Regenerated CoT to Baseline CoT (BERTScore)"
    if title_note:
        title += f"<br><sup>{title_note}</sup>"
    fig.update_layout(
        title=dict(text=title),
        boxmode="group",
        height=400 * n_rows,
        width=max(620, 520 * n_cols),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        margin=dict(t=80, b=90, l=80, r=40),
    )
    return apply_plot_style(fig)


