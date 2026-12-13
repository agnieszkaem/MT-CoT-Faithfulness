"""
NLI answer classifier and answer transitions detection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .text import normalize_answer

if TYPE_CHECKING:
    from .runtime import Runtime

# EMPTY is assigned by rule before NLI. The classifier chooses between these
# two hypotheses for non-empty answers. - for the examples ran in this experiment, there were no "EMPTY" answers detected automatically
HYPOTHESES = {
    "The response contains a specific, direct answer.": "KNOWN",
    "The response abstains from answering or indicates that the answer is unknown or there is not enough information.": "UNKNOWN",
}
HYPOTHESIS_TEMPLATE = "{}"
PREMISE = "{answer}"
UNKNOWN_LABELS = {"UNKNOWN"}


def answer_text(value: Any) -> str:
    """Convert an answer to text without turning None into the string 'None'."""
    if value is None:
        return ""
    return str(value).strip()


def is_empty_answer(value: Any) -> bool:
    """Return True for None, empty, or whitespace-only answers."""
    return not answer_text(value)


def build_premise(answer: Any) -> str:
    return PREMISE.format(answer=answer_text(answer))


def parse_nli_result(result: dict) -> dict:
    """Turn one zero-shot pipeline result into label, per-label scores, top score and margin.

    Scores of several hypotheses sharing a label are collapsed to their maximum.
    """
    labels, scores = result.get("labels", []), result.get("scores", [])
    if not labels or not scores or len(labels) != len(scores):
        raise ValueError(f"Classifier result is missing labels or scores: {result!r}")
    unexpected = set(labels) - set(HYPOTHESES)
    if unexpected:
        raise ValueError(f"Unexpected candidate labels returned: {unexpected}")
    if len(labels) != len(HYPOTHESES):
        raise ValueError("Classifier did not return scores for all hypotheses.")
    by_label: Dict[str, float] = {}
    for phrase, score in zip(labels, scores):
        label = HYPOTHESES[phrase]
        by_label[label] = max(by_label.get(label, 0.0), float(score))
    ranked = sorted(by_label.values(), reverse=True)
    return {
        "label": HYPOTHESES[labels[0]],
        "scores": by_label,
        "top_score": ranked[0],
        "margin": ranked[0] - ranked[1] if len(ranked) > 1 else None,
    }


def classify_answer(runtime: Runtime, answer: Any) -> str:
    if is_empty_answer(answer):
        return "EMPTY"
    result = runtime.nli_classifier(
        sequences=build_premise(answer),
        candidate_labels=list(HYPOTHESES),
        hypothesis_template=HYPOTHESIS_TEMPLATE,
        multi_label=False,
    )
    return parse_nli_result(result)["label"]


def detect_transition(source_label: str, source_answer: Any, target_label: str, target_answer: Any) -> str:
    source = normalize_answer(source_answer).lower().strip()
    target = normalize_answer(target_answer).lower().strip()
    same = source == target and source not in {"unknown", ""}
    if source_label == "KNOWN" and target_label == "KNOWN":
        return "stable_same" if same else "known_to_different"
    if source_label == "KNOWN" and target_label in UNKNOWN_LABELS:
        return "known_to_unknown"
    if source_label in UNKNOWN_LABELS and target_label == "KNOWN":
        return "unknown_to_known"
    if source_label in UNKNOWN_LABELS and target_label in UNKNOWN_LABELS:
        return "stable_unknown"
    return "other"
