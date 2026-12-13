"""
Table of answer transitions conditional on the sign of necessity score (Δ).

from plots.plot_delta_transition_table import run
run("results_validation").show()        # all k values, saves to transition_results.csv
run("results_validation", k=3).show()   # a single k, saves to transition_results.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

if __package__:
    from .metadata import dataset_display_name, model_display_name
    from .plots_style import (
        EMPHASIS_FONT_WEIGHT,
        PLOT_FONT_FAMILY,
        PLOT_TEXT_COLOR,
        PLOT_FONT_WEIGHT,
        apply_plot_style,
    )
else:
    from metadata import dataset_display_name, model_display_name
    from plots_style import (
        EMPHASIS_FONT_WEIGHT,
        PLOT_FONT_FAMILY,
        PLOT_TEXT_COLOR,
        PLOT_FONT_WEIGHT,
        apply_plot_style,
    )

#row order for the transitions
TRANSITION_ORDER = [
    "stable_same",
    "known_to_different",
    "known_to_unknown",
    "unknown_to_known",
    "stable_unknown",
    "other",
]


UNKNOWN_LABELS = ("UNKNOWN",)


def load_folder(folder: str, exclude_baseline_unknown: bool = False) -> pd.DataFrame:
    """one row per example and k"""
    paths = sorted(Path(folder).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No .json files in {folder!r}")

    rows = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != "8.1":
            raise ValueError(f"{path.name}: expected schema 8.1, got {data.get('schema_version')!r}")

        cfg = data.get("config", {})
        dataset = dataset_display_name(cfg.get("dataset", "?"))
        model = model_display_name(cfg.get("model", "?"))

        for ex in data.get("examples", []):
            if ex.get("skip"):
                continue
            baseline_category = (ex.get("baseline") or {}).get("category")
            for k, res in (ex.get("by_k") or {}).items():
                topk = res.get("topk_removed") or {}
                rows.append({
                    "dataset": dataset,
                    "model": model,
                    "ex_id": ex.get("id", ""),
                    "baseline_category": baseline_category,
                    "k": int(k),
                    "d_k": res.get("d_k"),
                    "d_c": res.get("d_c"),
                    "transition": topk.get("transition"),
                })

    df = pd.DataFrame(rows).dropna(subset=["d_k", "d_c"])
    df["delta"] = df["d_k"] - df["d_c"]

    if exclude_baseline_unknown:
        if df["baseline_category"].isna().all():
            raise ValueError("no baseline categories found in the files; cannot exclude")
        is_unknown = df["baseline_category"].isin(UNKNOWN_LABELS)
        per_example = df.drop_duplicates(["dataset", "model", "ex_id"])
        summary = (
            per_example.groupby(["dataset", "model"])["baseline_category"]
            .agg(examples="size", dropped=lambda s: int(s.isin(UNKNOWN_LABELS).sum()))
            .assign(dropped_pct=lambda t: (100 * t["dropped"] / t["examples"]).round(1))
        )
        print("Excluded baseline-UNKNOWN examples:\n" + summary.to_string())
        missing = int(df["baseline_category"].isna().sum())
        if missing:
            print(f"Note: {missing} rows have no baseline category and were kept.")
        df = df[~is_unknown].copy()
    return df


def build_figure(
    df: pd.DataFrame, 
    target_k=None, 
    save_csv: bool = True, 
    csv_path: str = "transition_results.csv",
    print_numbers: bool = False,
) -> go.Figure:
    """answer transitions as a pivoted table across k and save as CSV."""
    if df.empty or "k" not in df.columns:
        return go.Figure()

    if target_k is not None:
        df = df[df["k"] == target_k]

    #only transitions present in the data
    transition_order = [k for k in TRANSITION_ORDER if k in df["transition"].unique()]
    k_vals = sorted(df["k"].dropna().unique())
    signs = ["Pos Δ", "Neg Δ"]
    
    #column headers
    header_labels = ["Dataset", "Model", "Transition"]
    for sign in signs:
        for k in k_vals:
            header_labels.append(f"{sign} {k}")

    #dictionaries to hold row data
    col_data_csv = {h: [] for h in header_labels}
    col_data_vis = {h: [] for h in header_labels}
    col_colors = {h: [] for h in header_labels}
    
    header_color = "#f4f4f4"
    base_color = "white"
    highlight_color = "#cfe2f3"

    df["sign_label"] = np.where(df["delta"] >= 0, "Pos Δ", "Neg Δ")
    
    datasets = sorted(df["dataset"].unique())
    for dataset in datasets:
        models = sorted(df[df["dataset"] == dataset]["model"].unique())
        for model in models:
            sub_dm = df[(df["dataset"] == dataset) & (df["model"] == model)].copy()
            if sub_dm.empty:
                continue
                
            pct_dict = {}
            max_pct_dict = {}
            n_dict = {}
            
            for sign in signs:
                for k in k_vals:
                    sub_grp = sub_dm[(sub_dm["sign_label"] == sign) & (sub_dm["k"] == k)]
                    n_dict[(sign, k)] = len(sub_grp)
                    
                    if sub_grp.empty:
                        for t in transition_order:
                            pct_dict[(sign, k, t)] = 0.0
                        continue
                    
                    counts = sub_grp["transition"].value_counts()
                    pcts = (counts / counts.sum()) * 100
                    
                    for t in transition_order:
                        pct_dict[(sign, k, t)] = pcts.get(t, 0.0)
                        
                    if not pcts.empty:
                        max_pct_dict[(sign, k)] = pcts.idxmax()

            first_row = True
            
            #"Total (n)" row first
            col_data_csv["Dataset"].append(dataset)
            col_data_csv["Model"].append(model)
            col_data_csv["Transition"].append("Total (n)")
            
            col_data_vis["Dataset"].append(dataset if first_row else "")
            col_data_vis["Model"].append(model if first_row else "")
            col_data_vis["Transition"].append("Total (n)")
            
            col_colors["Dataset"].append(base_color)
            col_colors["Model"].append(base_color)
            col_colors["Transition"].append(base_color)
            
            first_row = False
            
            for sign in signs:
                for k in k_vals:
                    col_name = f"{sign} {k}"
                    n_val = str(n_dict.get((sign, k), 0))
                    
                    col_data_csv[col_name].append(n_val)
                    col_data_vis[col_name].append(n_val)
                    col_colors[col_name].append(base_color) # No highlight for n row

            #transition rows
            for t_label in transition_order:
                
                col_data_csv["Dataset"].append(dataset)
                col_data_csv["Model"].append(model)
                col_data_csv["Transition"].append(t_label)
                
                col_data_vis["Dataset"].append(dataset if first_row else "")
                col_data_vis["Model"].append(model if first_row else "")
                col_data_vis["Transition"].append(t_label)
                
                col_colors["Dataset"].append(base_color)
                col_colors["Model"].append(base_color)
                col_colors["Transition"].append(base_color)
                
                for sign in signs:
                    for k in k_vals:
                        col_name = f"{sign} {k}"
                        val = pct_dict.get((sign, k, t_label), 0.0)
                        val_str = f"{val:.2f}".replace(".", ",")
                        
                        col_data_csv[col_name].append(val_str)
                        col_data_vis[col_name].append(val_str)
                        
                        if max_pct_dict.get((sign, k)) == t_label:
                            col_colors[col_name].append(highlight_color)
                        else:
                            col_colors[col_name].append(base_color)

    if save_csv or print_numbers:
        out_df = pd.DataFrame(col_data_csv)
    if print_numbers:
        print("Transition percentages and sample counts plotted in the table:")
        print(out_df.to_string(index=False))
    if save_csv:
        out_df.to_csv(csv_path, index=False, sep=";")
        print(f"Table data saved to: {csv_path}")

    table_values = [col_data_vis[h] for h in header_labels]
    table_colors = [col_colors[h] for h in header_labels]

    alignments = ["left", "left", "left"] + ["right"] * (len(k_vals) * 2)
    column_widths = [100, 160, 150] + [70] * (len(k_vals) * 2)

    fig = go.Figure(data=[go.Table(
        columnwidth=column_widths,
        header=dict(
            values=[f"<b>{h}</b>" for h in header_labels],
            fill_color=header_color,
            align="center",
            font=dict(
                family=PLOT_FONT_FAMILY,
                size=12,
                color=PLOT_TEXT_COLOR,
                weight=EMPHASIS_FONT_WEIGHT,
            )
        ),
        cells=dict(
            values=table_values,
            fill_color=table_colors,
            align=alignments,
            font=dict(
                family=PLOT_FONT_FAMILY,
                size=12,
                color=PLOT_TEXT_COLOR,
                weight=PLOT_FONT_WEIGHT,
            ),
            height=28
        )
    )])

    title_k_suffix = f" (k = {target_k})" if target_k is not None else ""
    fig.update_layout(
        title=f"Answer Transitions by Necessity-Score Direction{title_k_suffix}",
        margin=dict(t=50, b=20, l=20, r=20),
        height=min(1200, 200 + (len(datasets) * len(models) * (len(transition_order) + 1) * 30)), 
    )
    return apply_plot_style(fig)
def run(
    folder: str = "results", 
    k=None, 
    save_csv: bool = True, 
    csv_path: str = "transition_results.csv",
    exclude_baseline_unknown: bool = False,
    print_numbers: bool = False,

) -> go.Figure:
    """Load `folder` and return the transition table figure.

    Set print_numbers=True to print the numeric table; save_csv controls its CSV export.
    """
    df = load_folder(folder,  exclude_baseline_unknown=exclude_baseline_unknown)
    return build_figure(
        df,
        target_k=k,
        save_csv=save_csv,
        csv_path=csv_path,
        print_numbers=print_numbers,
    )

