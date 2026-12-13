"""Answer-transition table (CSV), columns grouped by dataset and model.

Reads every schema 8.1 JSON file in a folder and counts the stored answer transitions
(by_k[k][<condition>]["transition"]) for top-k and control sentence removal.

Default layout (--layout compact), percentages only:
    rows     k > transition, plus one "n (valid examples)" row per k
    columns  dataset > model > condition (Top-k | Control)
    cells    share (%) of the valid examples of that dataset-model, condition and k
    Transitions that never occur anywhere are left out (use --keep-empty to show them).

--layout full gives the long version with counts and percentages:
    rows     condition > k > transition, columns dataset > model > metric (n | %)

Read a CSV back with pd.read_csv(path, header=[0, 1, 2], index_col=[0, 1])      (compact)
                  or pd.read_csv(path, header=[0, 1, 2], index_col=[0, 1, 2, 3]) (full).

Transitions are the labels stored in the files. Files that were not re-labelled keep the
labels written by the pipeline's classification step.

Usage:
    python plots/answer_transitions_table.py results
    python plots/answer_transitions_table.py results --decimals 2 --layout full --out answ_transitions_full.csv --tidy ans_trans_tidy.csv
    python plots/answer_transitions_table.py results --layout full --out answ_transitions_full.csv --tidy ans_trans_tidy.csv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = "8.1"
CONDITIONS = {"topk_removed": "top-k", "control_removed": "control"}
TRANSITIONS = {
    "stable_same": "stable_same",
    "known_to_different": "known_to_different",
    "known_to_unknown": "known_to_unknown",
    "unknown_to_known": "unknown_to_known",
    "stable_unknown": "stable_unknown",
}
ALL_ROW = "(all valid)"


def dataset_label(value: str) -> str:
    name = str(value).split("/")[-1]
    return {"hotpot_qa": "HotpotQA"}.get(name.casefold(), name or "Unknown dataset")


def model_label(value: str) -> str:
    return str(value).split("/")[-1] or "Unknown model"


def read_files(files: list[Path]) -> pd.DataFrame:
    rows = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        if doc.get("schema_version") != SCHEMA_VERSION:
            print(f"[SKIPPED] {path.name}: schema_version {doc.get('schema_version')!r}")
            continue
        config = doc.get("config", {})
        dataset, model = dataset_label(config.get("dataset")), model_label(config.get("model"))
        for ex in doc.get("examples", []):
            for k, entry in (ex.get("by_k") or {}).items():
                for condition in CONDITIONS:
                    transition = (entry.get(condition) or {}).get("transition")
                    if transition is None:
                        continue
                    rows.append({
                        "file": path.name, "dataset": dataset, "model": model,
                        "ex_id": ex.get("id"), "k": int(k),
                        "condition": condition, "transition": transition,
                    })
    return pd.DataFrame(rows)


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Several files for one dataset-model (e.g. original and NLI_ copies) would inflate the counts."""
    key = ["dataset", "model", "ex_id", "k", "condition"]
    duplicated = df.duplicated(key, keep="first")
    if duplicated.any():
        files = sorted(df.loc[duplicated, "file"].unique())
        print(f"WARNING: {int(duplicated.sum())} duplicate (dataset, model, example, k, condition) rows "
              f"dropped, keeping the first file in alphabetical order. Dropped from: {files}")
    return df[~duplicated]


def build_table(df: pd.DataFrame) -> pd.DataFrame:
    unknown = sorted(set(df["transition"]) - set(TRANSITIONS))
    if unknown:
        print(f"WARNING: unexpected transition labels (kept after the standard ones): {unknown}")
    transitions = list(TRANSITIONS) + unknown

    counts = (
        df.groupby(["condition", "k", "transition", "dataset", "model"]).size().rename("n").reset_index()
    )
    combos = sorted(df[["dataset", "model"]].drop_duplicates().itertuples(index=False, name=None))
    ks = sorted(df["k"].unique())

    blocks = {}
    for dataset, model in combos:
        sub = counts[(counts["dataset"] == dataset) & (counts["model"] == model)]
        wide = sub.pivot_table(index=["condition", "k"], columns="transition", values="n", aggfunc="sum", fill_value=0)
        wide = wide.reindex(
            pd.MultiIndex.from_product([list(CONDITIONS), ks], names=["condition", "k"]), fill_value=0
        ).reindex(columns=transitions, fill_value=0)
        total = wide.sum(axis=1)
        long_n = wide.stack().rename("n").reset_index()
        long_n.columns = ["condition", "k", "transition", "n"]
        totals = total.rename("n").reset_index().assign(transition=ALL_ROW)
        long_n = pd.concat([long_n, totals], ignore_index=True)
        denominator = long_n.merge(total.rename("total").reset_index(), on=["condition", "k"])["total"]
        long_n["%"] = (100 * long_n["n"] / denominator.where(denominator > 0)).round(2)
        blocks[(dataset, model)] = long_n.set_index(["condition", "k", "transition"])

    order = [(c, k, t) for c in CONDITIONS for k in ks for t in transitions + [ALL_ROW]]
    table = pd.concat(blocks, axis=1).reindex(order)
    table.columns = pd.MultiIndex.from_tuples(list(table.columns), names=["dataset", "model", "metric"])
    table = table.reindex(columns=pd.MultiIndex.from_tuples(
        [(d, m, metric) for d, m in combos for metric in ("n", "%")], names=table.columns.names))

    labels = [
        TRANSITIONS.get(t, t) if t != ALL_ROW else "All examples with a transition"
        for _, _, t in table.index
    ]
    table.index = pd.MultiIndex.from_tuples(
        [(CONDITIONS[c], k, t, label) for (c, k, t), label in zip(table.index, labels)],
        names=["condition", "k", "transition", "label"],
    )
    count_columns = [col for col in table.columns if col[2] == "n"]
    table[count_columns] = table[count_columns].astype("Int64")
    return table


SHORT_CONDITIONS = {"topk_removed": "Top-k", "control_removed": "Control"}
N_LABEL = "n (valid examples)"


def build_compact(df: pd.DataFrame, decimals: int = 2, keep_empty: bool = False) -> pd.DataFrame:
    """Percent-only table: rows k > transition (+ n row), columns dataset > model > condition."""
    keys = ["dataset", "model", "condition", "k"]
    counts = df.groupby(keys + ["transition"]).size().rename("n").reset_index()
    totals = df.groupby(keys).size().rename("total").reset_index()
    counts = counts.merge(totals, on=keys)
    counts["pct"] = 100 * counts["n"] / counts["total"]

    unexpected = sorted(set(df["transition"]) - set(TRANSITIONS))
    if unexpected:
        print(f"WARNING: unexpected transition labels (kept after the standard ones): {unexpected}")
    transitions = list(TRANSITIONS) + unexpected
    ks = sorted(df["k"].unique())
    combos = sorted(df[["dataset", "model"]].drop_duplicates().itertuples(index=False, name=None))
    columns = pd.MultiIndex.from_tuples(
        [(d, m, SHORT_CONDITIONS[c]) for d, m in combos for c in SHORT_CONDITIONS],
        names=["dataset", "model", "condition"],
    )

    pct = {(k, t, col): 0.0 for k in ks for t in transitions for col in columns}
    n_valid = {(k, col): 0 for k in ks for col in columns}
    for row in counts.itertuples(index=False):
        col = (row.dataset, row.model, SHORT_CONDITIONS[row.condition])
        pct[(row.k, row.transition, col)] = round(row.pct, decimals) if decimals else int(round(row.pct))
        n_valid[(row.k, col)] = int(row.total)

    if not keep_empty:
        empty = [t for t in transitions if all(pct[(k, t, col)] == 0 for k in ks for col in columns)]
        if empty:
            print(f"Left out (never occur): {empty}. Use --keep-empty to show them.")
        transitions = [t for t in transitions if t not in empty]

    index, values = [], []
    for k in ks:
        for t in transitions:
            index.append((k, TRANSITIONS.get(t, t)))
            values.append([pct[(k, t, col)] for col in columns])
        index.append((k, N_LABEL))
        values.append([n_valid[(k, col)] for col in columns])
    return pd.DataFrame(
        values, columns=columns, dtype=object,
        index=pd.MultiIndex.from_tuples(index, names=["k", "transition"]),
    )


def tidy_version(table: pd.DataFrame) -> pd.DataFrame:
    tidy = table.stack(["dataset", "model"], future_stack=True).reset_index()
    return tidy[["dataset", "model", "condition", "k", "transition", "label", "n", "%"]].sort_values(
        ["dataset", "model", "condition", "k"], kind="stable"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", default="results_validation")
    parser.add_argument("--out", default="answer_transitions.csv", help="CSV with grouped column headers")
    parser.add_argument("--layout", choices=("compact", "full"), default="compact",
                        help="compact: percentages only (default); full: counts and percentages")
    parser.add_argument("--decimals", type=int, default=2, help="decimals for percentages in the compact layout")
    parser.add_argument("--keep-empty", action="store_true", help="compact layout: keep transitions that never occur")
    parser.add_argument("--tidy", help="optional second CSV in long format (one row per cell, from the full table)")
    args = parser.parse_args(argv)

    files = sorted(p for p in Path(args.directory).glob("**/*.json") if p.is_file() and "stats" not in p.name.lower())
    if not files:
        print(f"No JSON files found in {args.directory!r}.", file=sys.stderr)
        return 1
    print(f"{len(files)} files in {args.directory}")

    df = read_files(files)
    if df.empty:
        print("No transitions found.", file=sys.stderr)
        return 1
    df = drop_duplicates(df)

    full = build_table(df)
    table = build_compact(df, args.decimals, args.keep_empty) if args.layout == "compact" else full
    table.to_csv(args.out, encoding="utf-8-sig")  # BOM so Excel shows → and Δ correctly
    print(f"written: {args.out}  ({args.layout} layout, {len(table)} rows x {table.shape[1]} columns)")
    if args.tidy:
        tidy_version(full).to_csv(args.tidy, index=False, encoding="utf-8-sig")
        print(f"written: {args.tidy}")

    totals = df.groupby(["dataset", "model"])["ex_id"].nunique()
    print("\nExamples per combination:")
    print(totals.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())