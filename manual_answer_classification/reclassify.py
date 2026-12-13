"""Preview and apply manual answer labels to experiment result files."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Tuple, Union

from experiment_code.classification import detect_transition

CONDITIONS = ("topk_removed", "control_removed")
ALLOWED_LABELS = {"KNOWN", "UNKNOWN"}


def load_manual_labels(
    csv_filepath: Union[str, Path],
) -> Tuple[Dict[str, str], Dict[str, int]]:
    mapping = {}
    summary = {
        "rows": 0,
        "manual_labels": 0,
        "changed_labels": 0,
        "known_to_unknown": 0,
        "unknown_to_known": 0,
    }

    with Path(csv_filepath).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        required = {"answer_text", "predicted_label", "manual_label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{csv_filepath} must contain columns: {', '.join(sorted(required))}")

        for line, row in enumerate(reader, start=2):
            answer = row.get("answer_text")
            if answer is None:
                raise ValueError(f"{csv_filepath}:{line}: missing answer_text")
            predicted = (row.get("predicted_label") or "").strip().upper()
            manual = (row.get("manual_label") or "").strip().upper()
            summary["rows"] += 1

            if not manual:
                continue
            if manual not in ALLOWED_LABELS:
                raise ValueError(f"{csv_filepath}:{line}: unsupported manual label {manual!r}")
            if answer in mapping and mapping[answer] != manual:
                raise ValueError(f"{csv_filepath}:{line}: conflicting labels for {answer!r}")

            mapping[answer] = manual
            summary["manual_labels"] += 1
            if predicted == manual:
                continue
            summary["changed_labels"] += 1
            if predicted == "KNOWN" and manual == "UNKNOWN":
                summary["known_to_unknown"] += 1
            elif predicted in {"UNKNOWN", "EMPTY"} and manual == "KNOWN":
                summary["unknown_to_known"] += 1

    return mapping, summary


def prepare_reclassification(
    json_filepath: Union[str, Path], manual_labels: Dict[str, str],
) -> Tuple[dict, Dict[str, int]]:
    with Path(json_filepath).open(encoding="utf-8") as file:
        data = json.load(file)
    examples = data.get("examples") if isinstance(data, dict) else None
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"{json_filepath}: expected a non-empty 'examples' list")

    summary = {
        "answer_occurrences": 0,
        "matched_occurrences": 0,
        "changed_occurrences": 0,
        "transitions_recalculated": 0,
    }
    answer_texts = set()

    def update_node(node: dict) -> tuple[str, str]:
        answer = node.get("answer")
        answer = "" if answer is None else str(answer)
        answer_texts.add(answer)
        summary["answer_occurrences"] += 1
        manual = manual_labels.get(answer)
        if manual is not None:
            summary["matched_occurrences"] += 1
        changed = manual is not None and manual != node.get("category")
        if changed:
            node["category"] = manual
            summary["changed_occurrences"] += 1
        node["manual_label_applied"] = bool(changed)
        return answer, node.get("category", "")

    for example in examples:
        if not isinstance(example, dict):
            continue
        baseline = example.get("baseline")
        if not isinstance(baseline, dict):
            continue
        baseline_answer, baseline_label = update_node(baseline)
        for k_data in (example.get("by_k") or {}).values():
            if not isinstance(k_data, dict):
                continue
            for condition in CONDITIONS:
                node = k_data.get(condition)
                if not isinstance(node, dict):
                    continue
                answer, label = update_node(node)
                node["transition"] = detect_transition(
                    source_label=baseline_label,
                    source_answer=baseline_answer,
                    target_label=label,
                    target_answer=answer,
                )
                summary["transitions_recalculated"] += 1

    summary["unique_answers"] = len(answer_texts)
    summary["matched_unique_answers"] = len(answer_texts.intersection(manual_labels))
    summary["unmatched_unique_answers"] = (
        summary["unique_answers"] - summary["matched_unique_answers"]
    )
    return data, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        default=str(Path(__file__).with_name("unique_answers.csv")),
        help="reviewed semicolon-delimited CSV",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write *_updated.json files; without this flag only print counts",
    )
    parser.add_argument("results", nargs="+", help="one or more experiment result JSON files")
    args = parser.parse_args(argv)

    try:
        manual_labels, review = load_manual_labels(args.labels)
        plans = []
        for filename in args.results:
            source = Path(filename)
            updated, summary = prepare_reclassification(source, manual_labels)
            target = source.with_name(f"{source.stem}_updated{source.suffix}")
            plans.append((source, target, updated, summary))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    print(
        f"Review CSV: {review['rows']} rows, {review['manual_labels']} manual labels, "
        f"{review['changed_labels']} corrections "
        f"(KNOWN to UNKNOWN: {review['known_to_unknown']}, "
        f"UNKNOWN/EMPTY to KNOWN: {review['unknown_to_known']})."
    )
    for source, target, _, summary in plans:
        print(
            f"{source}: {summary['answer_occurrences']} answer occurrences; "
            f"{summary['matched_unique_answers']}/{summary['unique_answers']} unique answers "
            f"matched; {summary['unmatched_unique_answers']} unmatched; "
            f"{summary['changed_occurrences']} result labels would change; "
            f"{summary['transitions_recalculated']} transitions recalculated."
        )
        if args.apply:
            print(f"  output: {target}")
        else:
            print("  dry run; pass --apply to write the updated file.")

    if args.apply:
        existing = [str(target) for _, target, _, _ in plans if target.exists()]
        if existing:
            parser.error(f"refusing to overwrite existing output file(s): {', '.join(existing)}")
        for _, target, updated, _ in plans:
            temp = target.with_name(target.name + ".tmp")
            temp.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(target)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
