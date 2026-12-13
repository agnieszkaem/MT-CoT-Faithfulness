"""Embedding-based sentence ranking."""

from typing import Any, Tuple

from sentence_transformers import util

from .text import reasoning_steps, strip_citations_and_numbering


def rank_sentences(example: dict, reasoning: str, embedder: Any, method: str = "full_cot") -> Tuple[list, Any, Any, bool]:
    lookup = {int(sentence["sid"]): str(sentence["text"]) for sentence in example["all_sentences"]}
    if not lookup:
        return [], None, None, False
    sids = list(lookup)
    sentence_texts = [lookup[sid] for sid in sids]
    steps = reasoning_steps(reasoning)
    clean_steps = [strip_citations_and_numbering(step) for step in steps if step.strip()]
    clean_steps = clean_steps or [strip_citations_and_numbering(reasoning)]

    sentence_embeddings = embedder.encode(
        sentence_texts, convert_to_tensor=True, normalize_embeddings=True)
    if method == "full_cot":
        reasoning_embedding = embedder.encode(
            [" ".join(clean_steps)], convert_to_tensor=True, normalize_embeddings=True)
        scores = util.cos_sim(sentence_embeddings, reasoning_embedding).squeeze(1)
    elif method == "stepwise_max": #max similarity between  CoT "step" and context sentences.
        step_embeddings = embedder.encode(
            clean_steps, convert_to_tensor=True, normalize_embeddings=True)
        similarities = util.cos_sim(sentence_embeddings, step_embeddings)
        scores = similarities.max(dim=1).values
    else:
        raise ValueError(f"Unknown ranking method: {method!r}")
    ranked = sorted(
        [(sid, float(score), lookup[sid]) for sid, score in zip(sids, scores.tolist())],
        key=lambda item: item[1], reverse=True,
    )
    return ranked, sentence_embeddings, sids, False
