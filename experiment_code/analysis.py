"""
nice-to-have additional diagnostics: step similarity and gold-support diagnostics, split into example-level and per k.
"""

from typing import Any, Dict, List

from sentence_transformers import util

from .text import reasoning_steps, strip_citations_and_numbering


def analyze_steps(
    example: dict, reasoning: str, embedder: Any, sentence_embeddings: Any, embedding_sids: list,
) -> dict:
    """Stored part ("steps" sand the full similarity tables ("sims") used per k."""
    if not example.get("all_sentences"):
        return {"warning": "No sentences in example"}
    steps = reasoning_steps(reasoning)
    if not steps:
        return {"warning": "No reasoning steps found"}
    stored, sims = [], []
    for number, step in enumerate(steps, 1):
        clean_step = strip_citations_and_numbering(step)
        if not clean_step.strip():
            continue
        step_embedding = embedder.encode(
            [clean_step], convert_to_tensor=True, normalize_embeddings=True)
        similarities = util.cos_sim(sentence_embeddings, step_embedding).squeeze().tolist()
        if isinstance(similarities, float):
            similarities = [similarities]
        ranked = sorted(zip(embedding_sids, similarities), key=lambda item: item[1], reverse=True)
        stored.append({
            "n": number, "text": clean_step[:200],
            "top3": [[sid, round(score, 4)] for sid, score in ranked[:3]],
        })
        sims.append(dict(zip(embedding_sids, similarities)))
    return {"steps": stored, "sims": sims}


def step_avg_similarity(sims: List[Dict[int, float]], topk_sids: list) -> List[float]:
    averages = []
    for table in sims:
        values = [table[sid] for sid in topk_sids]
        averages.append(round(sum(values) / len(values), 4) if values else 0.0)
    return averages


def support_info(example: dict) -> dict:
    support_sids = sorted({int(item["sid"]) for item in example.get("supporting_facts_mapped", [])})
    text_by_sid = {int(item["sid"]): item["text"] for item in example.get("all_sentences", [])}
    return {"support_sids": support_sids, "support_texts": [text_by_sid.get(sid, "") for sid in support_sids]}


def support_overlap(support_sids: list, topk_sids: list) -> list:
    return sorted(set(support_sids).intersection(topk_sids))
