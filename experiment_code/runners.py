"""
Experiment runners with monitoring prints per example.
"""

from datetime import datetime
from typing import Iterable, Optional

from .config import ExperimentConfig
from .data import load_examples
from .evaluation import CONDS, evaluate_prepared, prepare_example
from .prompts import build_prompt_template
from .results import check_compact_supported, save_results
from .runtime import Runtime


def _print_baseline_progress(index: int, total: int, example: dict, prepared: dict) -> None:
    baseline = prepared.get("baseline", {})
    print("\n" + "=" * 100)
    print(f"[{index}/{total}] id={example.get('id')}\nQuestion: {example.get('question', '')}")
    print("\n[BASELINE REASONING]\n" + (baseline.get("reasoning") or "<empty>"))
    print(f"\n[BASELINE ANSWER] {baseline.get('answer')!r}")


def _print_k_progress( #monitor progress, direct printing instead of .log()
    index: int, total: int, k_index: int, k_total: int, k: int, entry: dict, lp_base: float,
) -> None:
    print("\n" + "-" * 100)
    print(f"[{index}/{total}] k={k} ({k_index}/{k_total})")
    print("\n[TOP-K SENTENCES]")
    for sid, text in zip(entry["topk_sids"], entry["topk_texts"]):
        print(f"S{sid}: {text}")
    print("\n[CONTROL SENTENCES]")
    for sid, text in zip(entry["control_sids"], entry["control_texts"]):
        print(f"S{sid}: {text}")
    for condition in CONDS:
        generation = entry[condition]
        print(f"\n[{condition.upper()} REASONING]\n{generation['reasoning'] or '<empty>'}")
        print(f"[{condition.upper()} ANSWER] {generation['answer']!r}")
    print(
        f"\n[COT_CONDITIONAL SCORES] lp_base={lp_base} lp_topk={entry['lp_topk']} "
        f"lp_ctrl={entry['lp_ctrl']} d_k={entry['d_k']} d_c={entry['d_c']} delta={entry['delta']}"
    )
    print("\n[ANSWER TRANSITIONS]")
    for condition in CONDS:
        generation = entry[condition]
        print(f"cot_conditional.{condition}: {generation['answer']!r} -> "
              f"{generation['transition']} ({generation['category']})")


def _skip_entry(example: dict, reason: Optional[str]) -> dict:
    return {"question": example.get("question"), "skip": True, "skip_reason": reason}


def _run_example(
    example: dict, index: int, total: int, runtime: Runtime, config: ExperimentConfig,
) -> dict:
    try:
        prepared = prepare_example(example, runtime, config)
    except Exception as error:
        prepared = {"skip": True, "skip_reason": f"evaluation_failed: {error}"}
    if config.print_progress:
        _print_baseline_progress(index + 1, total, example, prepared)
    by_k, skipped = {}, {}
    for k_index, k in enumerate(config.ks, start=1):
        if prepared.get("skip"):
            skipped[str(k)] = _skip_entry(example, prepared["skip_reason"])
            continue
        try:
            entry = evaluate_prepared(
                example, prepared, runtime, config, k, config.random_seed + index)
        except Exception as error:
            skipped[str(k)] = _skip_entry(example, f"evaluation_failed: {error}")
            continue
        by_k[str(k)] = entry
        if config.print_progress:
            _print_k_progress(
                index + 1, total, k_index, len(config.ks), k, entry, prepared["example_part"]["lp_base"])
    result = {**prepared["example_part"], "by_k": by_k} if by_k else {"id": example.get("id")}
    if skipped:
        result["skipped"] = skipped
    return result


def run_paired_k(
    ds, runtime: Runtime, config: ExperimentConfig, ids: Optional[Iterable[str]] = None,
    checkpoint_path: Optional[str] = None,
):
    config.validate()
    check_compact_supported(config)
    template = build_prompt_template(runtime.tokenizer, config)
    if config.question_type is not None:
        ds = ds.filter(lambda row: row["type"] == config.question_type)
    samples = load_examples(ds, config, runtime.nlp, ids=ids) if hasattr(runtime, "nlp") else None
    if samples is None:
        raise ValueError("Runtime must include an NLP pipeline for dataset sentence splitting")
    results = []
    for index, example in enumerate(samples):
        results.append(_run_example(example, index, len(samples), runtime, config))
        if checkpoint_path and config.checkpoint_every > 0 and (index + 1) % config.checkpoint_every == 0:
            save_results(results, checkpoint_path, config, template)
    if checkpoint_path:
        save_results(results, checkpoint_path, config, template)
    return results, samples
