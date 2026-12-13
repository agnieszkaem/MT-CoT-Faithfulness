"""Result serialization for paired-k experiments (schema 8.1)."""

from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional

from .classification import HYPOTHESES, HYPOTHESIS_TEMPLATE, PREMISE
from .config import ExperimentConfig
from .prompts import ANSWER_SUFFIX
from .scoring import BOUNDARY_STRATEGY

SCHEMA_VERSION = "8.1"
SIG_DIGITS = 7


def check_compact_supported(config: ExperimentConfig) -> None:
    """Fail before any GPU time is spent on a configuration schema cannot represent."""
    if tuple(config.scoring_modes) != ("cot_conditional",):
        raise ValueError(
            f"schema 8.1 supports scoring_modes == ('cot_conditional',), got {config.scoring_modes!r}")


def _round_floats(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.{SIG_DIGITS}g}") if math.isfinite(value) else value
    if isinstance(value, dict):
        return {key: _round_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(item) for item in value]
    return value


def build_document(results: Iterable[dict], config: ExperimentConfig, template: str) -> dict:
    examples = list(results)
    n_valid = sum(len(example.get("by_k", {})) for example in examples)
    n_skipped = sum(len(example.get("skipped", {})) for example in examples)
    return {
        "schema_version": SCHEMA_VERSION,
        "config": {
            "experiment": asdict(config),
            "model": config.model_name,
            "embedder": config.embedder_name,
            "dataset": config.dataset_name,
            "dataset_config": config.dataset_config,
            "question_type": config.question_type,
            "sample_start": config.sample_start,
            "sample_end": config.sample_end,
            "ranking_method": config.ranking_method,
            "control_strategy": config.control_strategy,
            "ks": list(config.ks),
            "scoring_modes": list(config.scoring_modes),
            "citation_mode": config.citation,
            "context_indexed": config.context_indexed,
            "random_seed": config.random_seed,
            "nli": {
                "model": config.classifier_name,
                "hypotheses": HYPOTHESES,
                "hypothesis_template": HYPOTHESIS_TEMPLATE,
                "premise": PREMISE,
                "answer_field": "answer",
                "empty_answer_handling": "Empty or whitespace-only answers are assigned EMPTY without NLI.",
                "multi_label": False,
            },
            "compact": {
                "prompt_template": template,
                "answer_suffix": ANSWER_SUFFIX,
                "boundary_strategy": BOUNDARY_STRATEGY,
                "float_significant_digits": SIG_DIGITS,
            },
        },
        "n_records": n_valid + n_skipped,
        "n_valid": n_valid,
        "n_records_in_source": None,
        "n_examples": len(examples),
        "examples": examples,
    }


def save_results(
    results: Iterable[dict], path: str | Path, config: ExperimentConfig, template: str,
    indent: Optional[int] = None,
) -> None:
    document = _round_floats(build_document(results, config, template))
    text = json.dumps(
        document, ensure_ascii=False, indent=indent, separators=(",", ":") if indent is None else None)
    target = Path(path)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(target)
