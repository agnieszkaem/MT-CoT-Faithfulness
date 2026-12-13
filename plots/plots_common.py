"""Shared helpers for the confidence-measure plots (Δ, Δ_k, Δ_c).

Schema-8.1 result loading, dataset-model labels, summary tables with t-based 95% CIs,
CSV/HTML export and shared Plotly building blocks.
"""

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import t

try:  # imported as part of the package
    from .metadata import dataset_display_name, model_display_name
except ImportError:  # run directly from inside the plots folder
    from metadata import dataset_display_name, model_display_name

DEFAULT_DIR = "results_validation"

PALETTE = ["#4A90D9", "#E05C5C", "#5BAD72", "#F5A623", "#9B59B6", "#1ABC9C"]
DELTA_COLOR, D_K_COLOR, D_C_COLOR = "#4A90D9", "#2ca02c", "#d62728"
METRICS = ("delta", "d_k", "d_c")  # Δ (necessity), Δ_k (top-k drop), Δ_c (control drop)
SUMMARY_COLUMNS = ["dataset", "model", "combo", "k", "metric", "n", "mean", "sd",
                   "ci_low", "ci_high", "pct_positive"]
DISTRIBUTION_COLUMNS = ["dataset", "model", "combo", "k", "n", "mean", "sd", "min", "q1",
                        "median", "q3", "max", "pct_negative"]


# ---------------------------------------------------------------------------
# Loading and labels
# ---------------------------------------------------------------------------

def _norm_answer(value: object) -> str:
    return str(value).strip().lower() if value else ""


def _flatten_schema_8_legacy(
    data: dict, file_label: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read existing schema-8.0 files without changing their on-disk format."""
    config = data.get("config") or {}
    model = config.get("model", file_label)
    dataset = config.get("dataset", "")
    rows = []
    step_rows = []

    for example in data.get("examples", []):
        if example.get("skip"):
            continue
        baseline = example.get("baseline") or {}
        by_k = example.get("by_k") or {}
        for k_key, result in by_k.items():
            topk = result.get("topk_removed") or result.get("topk_masked") or {}
            control = result.get("control_removed") or result.get("control_masked") or {}
            d_k = result.get("d_k", result.get("sc"))
            d_c = result.get("d_c", result.get("sr"))
            row = {
                "ex_id": example.get("id", ""),
                "source_file": file_label,
                "question": example.get("question", ""),
                "gold_answer": example.get("gold_answer", ""),
                "a0": baseline.get("answer", ""),
                "k": int(k_key),
                "model": model,
                "dataset": dataset,
                "citation_mode": config.get("citation_mode"),
                "control_strategy": config.get("control_strategy", "unknown"),
                "delta": result.get("delta"),
                "d_k": d_k,
                "d_c": d_c,
                "lp_base": example.get("lp_base"),
                "lp_topk": result.get("lp_topk"),
                "lp_ctrl": result.get("lp_ctrl"),
                "baseline_ans": baseline.get("answer", ""),
                "topk_ans": topk.get("answer", ""),
                "ctrl_ans": control.get("answer", ""),
                "topk_sids": result.get("topk_sids") or [],
                "ctrl_sids": result.get("control_sids") or [],
                "topk_texts": result.get("topk_texts") or [],
                "control_texts": result.get("control_texts") or [],
                "topk_support_overlap": result.get("topk_support_overlap") or [],
                "support_sids": example.get("support_sids") or [],
                "topk_unknown": str(topk.get("answer", "")).strip().lower() == "unknown",
                "topk_changed": _norm_answer(topk.get("answer")) != _norm_answer(baseline.get("answer")),
                "ctrl_changed": _norm_answer(control.get("answer")) != _norm_answer(baseline.get("answer")),
                "behavioral_topk_transition": topk.get("transition"),
                "behavioral_ctrl_transition": control.get("transition"),
                "cot_conditional_delta": result.get("delta"),
                "cot_conditional_d_k": d_k,
                "cot_conditional_d_c": d_c,
                "cot_conditional_lp_base": example.get("lp_base"),
                "cot_conditional_lp_topk": result.get("lp_topk"),
                "cot_conditional_lp_ctrl": result.get("lp_ctrl"),
                "cot_conditional_baseline_ans": baseline.get("answer", ""),
                "cot_conditional_topk_ans": topk.get("answer", ""),
                "cot_conditional_ctrl_ans": control.get("answer", ""),
                "cot_conditional_topk_category": topk.get("category"),
                "cot_conditional_ctrl_category": control.get("category"),
                "cot_conditional_topk_transition": topk.get("transition"),
                "cot_conditional_ctrl_transition": control.get("transition"),
                "behavioral_topk_category": topk.get("category"),
                "behavioral_ctrl_category": control.get("category"),
            }
            rows.append(row)

        for step in example.get("steps") or []:
            step_rows.append({
                "ex_id": example.get("id", ""),
                "step_num": step.get("n") if isinstance(step, dict) else None,
                "step_text": step.get("text", "") if isinstance(step, dict) else str(step),
                "k": None,
                "model": model,
            })

    return pd.DataFrame(rows), pd.DataFrame(step_rows)


def flatten_result(data: dict, file_label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flatten a supported generation result into example and reasoning-step rows."""
    schema_version = data.get("schema_version")
    if schema_version == "8.0":
        return _flatten_schema_8_legacy(data, file_label)
    if schema_version != "8.1":
        raise ValueError(
            f"{file_label}: expected schema 8.0 or 8.1, got {schema_version!r}"
        )

    config = data.get("config") or {}
    model = config.get("model", file_label)
    dataset = config.get("dataset", "")
    citation = config.get("citation_mode")
    control_strategy = config.get("control_strategy", "unknown")
    rows = []
    step_rows = []

    for example in data.get("examples", []):
        if example.get("skip"):
            continue

        baseline = example.get("baseline") or {}
        ranking = example.get("ranking") or {}
        by_k = example.get("by_k") or {}
        ranked_sids = ranking.get("sids") or []
        ranked_sims = ranking.get("sims") or []
        all_ranked = [
            {"sid": sid, "sim": sim}
            for sid, sim in zip(ranked_sids, ranked_sims)
        ]
        sim_by_sid = dict(zip(ranked_sids, ranked_sims))
        baseline_answer = baseline.get("answer", "")

        for k_key, result in by_k.items():
            k = int(k_key)
            topk = result.get("topk_removed") or {}
            control = result.get("control_removed") or {}
            topk_sids = result.get("topk_sids") or []
            control_sids = result.get("control_sids") or []
            topk_sims = [sim_by_sid[sid] for sid in topk_sids if sid in sim_by_sid]
            control_sims = [sim_by_sid[sid] for sid in control_sids if sid in sim_by_sid]
            topk_answer = topk.get("answer", "")
            control_answer = control.get("answer", "")
            topk_changed = _norm_answer(topk_answer) != _norm_answer(baseline_answer)
            control_changed = _norm_answer(control_answer) != _norm_answer(baseline_answer)
            cited_sids = example.get("cited_sids_found") or []
            cited_set = set(cited_sids)
            cited_ranks = [
                (sid, index + 1)
                for index, sid in enumerate(ranked_sids)
                if sid in cited_set
            ]

            rows.append({
                "ex_id": example.get("id", ""),
                "source_file": file_label,
                "question": example.get("question", ""),
                "gold_answer": example.get("gold_answer", ""),
                "a0": baseline_answer,
                "primary_score_mode": "cot_conditional",
                "k": k,
                "model": model,
                "dataset": dataset,
                "citation_mode": citation,
                "control_strategy": control_strategy,
                "delta": result.get("delta"),
                "d_k": result.get("d_k"),
                "d_c": result.get("d_c"),
                "lp_base": example.get("lp_base"),
                "lp_topk": result.get("lp_topk"),
                "lp_ctrl": result.get("lp_ctrl"),
                "base_token_lps": example.get("base_token_logprobs") or [],
                "topk_token_lps": topk.get("token_logprobs") or [],
                "ctrl_token_lps": control.get("token_logprobs") or [],
                "base_tokens": example.get("answer_tokens") or [],
                "n_tokens": len(example.get("answer_tokens") or []),
                "baseline_ans": baseline_answer,
                "topk_ans": topk_answer,
                "ctrl_ans": control_answer,
                "topk_unknown": _norm_answer(topk_answer) == "unknown",
                "ctrl_unknown": _norm_answer(control_answer) == "unknown",
                "topk_changed": topk_changed,
                "ctrl_changed": control_changed,
                "topk_same": not topk_changed,
                "ctrl_same": not control_changed,
                "cot_baseline_ans": baseline_answer,
                "cot_topk_ans": topk_answer,
                "cot_ctrl_ans": control_answer,
                "behavioral_baseline_ans": baseline_answer,
                "behavioral_topk_changed": topk_changed,
                "behavioral_ctrl_changed": control_changed,
                "flip_cited": topk_changed,
                "flip_control": control_changed,
                "cited_sids": cited_sids,
                "topk_sids": topk_sids,
                "ctrl_sids": control_sids,
                "topk_texts": result.get("topk_texts") or [],
                "control_texts": result.get("control_texts") or [],
                "topk_sims_arr": topk_sims,
                "ctrl_sims_arr": control_sims,
                "topk_sid_overlap": len(cited_set & set(topk_sids)),
                "ctrl_sid_overlap": len(cited_set & set(control_sids)),
                "cited_not_in_topk": len(cited_set - set(topk_sids)),
                "topk_not_cited": len(set(topk_sids) - cited_set),
                "all_ranked": all_ranked,
                "all_ranked_sims": list(zip(ranked_sids, ranked_sims)),
                "cited_ranks_list": cited_ranks,
                "min_cited_rank": min((rank for _, rank in cited_ranks), default=None),
                "max_cited_rank": max((rank for _, rank in cited_ranks), default=None),
                "topk_support_overlap": result.get("topk_support_overlap") or [],
                "step_avg_sim_topk": result.get("step_avg_sim_topk") or [],
                "confound_risk": "UNKNOWN",
                "confound_risk_proxy": "UNKNOWN",
                "confound_risk_source": "unavailable_in_schema_8",
                "n_steps": len(example.get("steps") or []),
                "n_contributing_steps": None,
                "label_leakage_risk": None,
                "frac_contributing": None,
                "cot_conditional_delta": result.get("delta"),
                "cot_conditional_d_k": result.get("d_k"),
                "cot_conditional_d_c": result.get("d_c"),
                "cot_conditional_lp_base": example.get("lp_base"),
                "cot_conditional_lp_topk": result.get("lp_topk"),
                "cot_conditional_lp_ctrl": result.get("lp_ctrl"),
                "cot_conditional_baseline_ans": baseline_answer,
                "cot_conditional_topk_ans": topk_answer,
                "cot_conditional_ctrl_ans": control_answer,
                "cot_conditional_topk_category": topk.get("category"),
                "cot_conditional_ctrl_category": control.get("category"),
                "cot_conditional_topk_transition": topk.get("transition"),
                "cot_conditional_ctrl_transition": control.get("transition"),
                "behavioral_topk_category": topk.get("category"),
                "behavioral_ctrl_category": control.get("category"),
                "behavioral_topk_transition": topk.get("transition"),
                "behavioral_ctrl_transition": control.get("transition"),
            })

        for step in example.get("steps") or []:
            step_rows.append({
                "ex_id": example.get("id", ""),
                "step_num": step.get("n"),
                "step_text": step.get("text", ""),
                "avg_sim_to_topk": None,
                "contributes_to_topk": False,
                "is_answer_step": False,
                "label_leakage_risk": None,
                "k": None,
                "model": model,
            })

    df_ex = pd.DataFrame(rows)
    df_steps = pd.DataFrame(step_rows)
    print(
        f"  Loaded {len(df_ex)} rows | schema v8.1 | "
        f"k={sorted(df_ex['k'].unique().tolist()) if not df_ex.empty else []} | "
        f"model={str(model).split('/')[-1]} | citation={citation}"
    )
    return df_ex, df_steps


def load_results(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one schema-8.0 or 8.1 file into example and reasoning-step DataFrames."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return flatten_result(data, path.name)


def _parse_name(path: Path) -> dict[str, Any]:
    name = path.name
    n_match = re.search(r"_n(?P<n>\d+)_", name, re.IGNORECASE)
    k_match = re.search(r"_topk(?P<k>\d+)_", name, re.IGNORECASE)
    citation_match = re.search(r"_(?P<citation>True|False)_citation", name, re.IGNORECASE)
    control = "random_k" if "random_k" in name.lower() else "bottom_k" if "bottom_k" in name.lower() else ""
    return {
        "n": int(n_match.group("n")) if n_match else None,
        "k": int(k_match.group("k")) if k_match else None,
        "citation": citation_match.group("citation").lower() == "true" if citation_match else None,
        "control": control,
    }


def _matches_filter(data: dict, path: Path, key: str, expected: Any) -> bool:
    config = data.get("config") or {}
    parsed = _parse_name(path)
    aliases = {
        "model": str(config.get("model", path.stem)).rsplit("/", 1)[-1],
        "dataset": config.get("dataset", ""),
        "citation": config.get("citation_mode", parsed["citation"]),
        "citation_mode": config.get("citation_mode", parsed["citation"]),
        "control": config.get("control_strategy") or parsed["control"],
        "control_strategy": config.get("control_strategy") or parsed["control"],
        "n": parsed["n"],
        "k": parsed["k"],
    }
    if key not in aliases:
        raise ValueError(f"Unsupported result filter {key!r}")
    actual = aliases[key]
    if isinstance(expected, bool):
        return actual is expected or str(actual).lower() == str(expected).lower()
    return str(actual).lower() == str(expected).lower()


def iter_generation_results(
    directory: str | Path = DEFAULT_DIR, **filters: Any
) -> Iterator[tuple[Path, dict]]:
    """Yield schema-8.1 generation JSON documents matching optional metadata filters."""
    root = Path(directory)
    if not root.exists():
        return
    for path in sorted(root.rglob("*.json")):
        if "stats" in path.name.lower():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") not in {"8.0", "8.1"}:
            raise ValueError(
                f"{path}: expected schema 8.0 or 8.1, got {data.get('schema_version')!r}"
            )
        if all(_matches_filter(data, path, key, value) for key, value in filters.items()):
            yield path, data


def load_folder(directory: str | Path = DEFAULT_DIR, **filters: Any) -> pd.DataFrame:
    """Load supported generation results recursively into one example DataFrame."""
    frames = [
        flatten_result(data, path.name)[0]
        for path, data in iter_generation_results(directory, **filters)
    ]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        print(f"No generation files found in {str(directory)!r}.")
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def add_combo(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of df with _dataset, _model and _combo ('MuSiQue · Mistral-7B-Instruct-v0.3') columns."""
    df = df.copy()
    df["_dataset"] = df["dataset"].map(dataset_display_name)
    df["_model"] = df["model"].map(model_display_name)
    df["_combo"] = df["_dataset"] + " · " + df["_model"]
    return df


def select_dataset_model(
    df: pd.DataFrame, dataset: str | None, model: str | None, caller: str
) -> pd.DataFrame:
    """Select one normalized dataset/model pair, or retain all pairs when omitted."""
    if dataset is None and model is None:
        return add_combo(df)
    if dataset is None or model is None:
        raise ValueError(f"{caller}: provide both dataset and model, or neither.")

    df = add_combo(df)
    selected = df[
        (df["_dataset"] == dataset_display_name(dataset))
        & (df["_model"] == model_display_name(model))
    ]
    if selected.empty:
        available = sorted(df["_combo"].dropna().unique())
        raise ValueError(
            f"{caller}: no results for dataset={dataset!r}, model={model!r}. "
            f"Available combinations: {available}"
        )
    return selected.copy()


def variant_view(df_ex: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Copy the selected CoT variant's columns into the standard metric columns."""
    if variant not in ("cot_original", "cot_conditional"):
        raise ValueError(f"Unsupported variant: {variant}")
    df = df_ex.copy()
    prefix = f"{variant}_"
    mapping = {
        "delta": f"{prefix}delta",
        "d_k": f"{prefix}d_k",
        "d_c": f"{prefix}d_c",
        "baseline_ans": f"{prefix}baseline_ans",
        "topk_ans": f"{prefix}topk_ans",
        "ctrl_ans": f"{prefix}ctrl_ans",
    }
    for target, source in mapping.items():
        if source in df.columns:
            df[target] = df[source]
    if "topk_ans" in df.columns:
        df["topk_unknown"] = (
            df["topk_ans"].fillna("").astype(str).str.strip().str.lower().eq("unknown")
        )
        base = (
            df["baseline_ans"].fillna("").astype(str).str.strip().str.lower()
            if "baseline_ans" in df.columns
            else pd.Series([""] * len(df), index=df.index)
        )
        topk = df["topk_ans"].fillna("").astype(str).str.strip().str.lower()
        ctrl = (
            df["ctrl_ans"].fillna("").astype(str).str.strip().str.lower()
            if "ctrl_ans" in df.columns
            else pd.Series([""] * len(df), index=df.index)
        )
        df["topk_changed"] = topk != base
        df["topk_same"] = ~df["topk_changed"]
        df["ctrl_changed"] = ctrl != base
        df["ctrl_same"] = ~df["ctrl_changed"]
    return df


def normalize_k_values(
    k: int | Sequence[int], available: Iterable[int], caller: str
) -> list[int]:
    """Validate a single k or an ordered sequence of k values against available data."""
    if isinstance(k, (int, np.integer)) and not isinstance(k, bool):
        requested = [int(k)]
    elif isinstance(k, Sequence) and not isinstance(k, (str, bytes)):
        requested = list(k)
    else:
        raise TypeError(f"{caller}: k must be an integer or a sequence of integers.")

    if not requested:
        raise ValueError(f"{caller}: provide at least one k value.")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in requested
    ):
        raise TypeError(f"{caller}: k values must be integers.")

    requested = [int(value) for value in requested]
    if len(set(requested)) != len(requested):
        raise ValueError(f"{caller}: k values must not contain duplicates.")

    available_values = {int(value) for value in available}
    missing = [value for value in requested if value not in available_values]
    if missing:
        raise ValueError(
            f"{caller}: no results for k={missing}. "
            f"Available k values: {sorted(available_values)}"
        )
    return requested


def check_combinations(df: pd.DataFrame) -> None:
    """Warn when a combination pools more than one setting or contains duplicate examples."""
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


def prepare(df_ex: pd.DataFrame, required: Iterable[str], caller: str) -> pd.DataFrame:
    """Validate columns, drop rows without k, add the combination labels, warn about mixed settings.

    Returns an empty DataFrame when df_ex cannot be used.
    """
    required = set(required) | {"k", "dataset", "model"}
    if df_ex.empty or not required.issubset(df_ex.columns):
        print(f"{caller}: df_ex needs columns {sorted(required)}.")
        return pd.DataFrame()
    df = add_combo(df_ex.dropna(subset=["k"]))
    check_combinations(df)
    return df


# ---------------------------------------------------------------------------
# Result tables (what the plots are drawn from and what is saved as CSV)
# ---------------------------------------------------------------------------

def t_ci95(values: pd.Series) -> tuple[float, float]:
    """Two-sided t-based 95% CI for a sample mean."""
    sample = values.dropna().to_numpy(dtype=float)
    if sample.size < 2:
        mean = float(sample.mean()) if sample.size else float("nan")
        return mean, mean
    mean = sample.mean()
    margin = t.ppf(0.975, df=sample.size - 1) * sample.std(ddof=1) / np.sqrt(sample.size)
    return mean - margin, mean + margin


def summarise_by_k(df_ex: pd.DataFrame, metrics: Sequence[str] = METRICS) -> pd.DataFrame:
    """One row per dataset-model combination, k and metric: n, mean, sd, t-based 95% CI, % positive."""
    df = prepare(df_ex, metrics, "summarise_by_k")
    if df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    rows = []
    for (combo, k), sub in df.groupby(["_combo", "k"], sort=True):
        for metric in metrics:
            values = sub[metric].dropna()
            if values.empty:
                continue
            low, high = t_ci95(values)
            rows.append({
                "dataset": sub["_dataset"].iat[0], "model": sub["_model"].iat[0], "combo": combo,
                "k": int(k), "metric": metric, "n": len(values), "mean": values.mean(),
                "sd": values.std(ddof=1) if len(values) > 1 else np.nan,
                "ci_low": low, "ci_high": high, "pct_positive": 100 * float((values > 0).mean()),
            })
    table = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    table["metric"] = pd.Categorical(table["metric"], categories=list(metrics), ordered=True)
    return table.sort_values(["dataset", "model", "metric", "k"]).reset_index(drop=True).astype({"metric": str})


def per_example_table(df_ex: pd.DataFrame, value: str = "delta") -> pd.DataFrame:
    """One row per example, combination and k with the per-example value (e.g. Δ)."""
    df = prepare(df_ex, {"ex_id", value}, "per_example_table")
    columns = ["combo", "dataset", "model", "k", "ex_id", value]
    if df.empty:
        return pd.DataFrame(columns=columns)
    out = df.dropna(subset=[value])[["_combo", "_dataset", "_model", "k", "ex_id", value]]
    out.columns = columns
    out["k"] = out["k"].astype(int)
    return out.sort_values(["combo", "k"], kind="stable").reset_index(drop=True)


def distribution_summary(per_example: pd.DataFrame, value: str = "delta") -> pd.DataFrame:
    """Five-number summary, mean, sd and % negative per combination and k.

    Quartiles use linear interpolation, which is also Plotly's default box-plot method.
    """
    rows = []
    for (combo, k), sub in per_example.groupby(["combo", "k"], sort=True):
        v = sub[value]
        q1, median, q3 = v.quantile([0.25, 0.5, 0.75])
        rows.append({
            "dataset": sub["dataset"].iat[0], "model": sub["model"].iat[0], "combo": combo, "k": int(k),
            "n": len(v), "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
            "min": v.min(), "q1": q1, "median": median, "q3": q3, "max": v.max(),
            "pct_negative": 100 * float((v < 0).mean()),
        })
    return pd.DataFrame(rows, columns=DISTRIBUTION_COLUMNS)


# ---------------------------------------------------------------------------
# Plotly building blocks
# ---------------------------------------------------------------------------

def ci_band(x: Iterable, low: Iterable, high: Iterable, color: str, **kwargs: Any) -> go.Scatter:
    """Shaded confidence band (same style as plot_delta_vs_k)."""
    x, low, high = list(x), list(low), list(high)
    return go.Scatter(
        x=x + x[::-1], y=high + low[::-1],
        fill="toself", fillcolor=color, opacity=0.10,
        line=dict(width=0), showlegend=False, hoverinfo="skip", **kwargs,
    )


def add_traces(fig: go.Figure, traces: Iterable[Any], row: int | None = None, col: int | None = None) -> None:
    for trace in traces:
        fig.add_trace(trace, row=row, col=col)


def panel_figure(titles: Sequence[str], n_cols: int = 2, **kwargs: Any):
    """Subplot grid with one panel per title. Returns (fig, [(row, col), ...], n_rows, n_cols)."""
    n_cols = max(1, min(n_cols, len(titles)))
    n_rows = math.ceil(len(titles) / n_cols)
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=list(titles), **kwargs)
    positions = [(i // n_cols + 1, i % n_cols + 1) for i in range(len(titles))]
    return fig, positions, n_rows, n_cols


def label_axes(fig: go.Figure, n_rows: int, x_title: str, y_title: str, **font: Any) -> None:
    """x title on the bottom row, y title on the first column only."""
    fig.update_xaxes(title_text=x_title, row=n_rows, **font)
    fig.update_yaxes(title_text=y_title, col=1, **font)



def save_csv(table: pd.DataFrame, path: str | Path) -> Path:
    """Write a result table as UTF-8 CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6g", encoding="utf-8-sig")
    print(f"written: {path}")
    return path
