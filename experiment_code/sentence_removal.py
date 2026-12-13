"""
Sentence removal and control sentence selection.
"""

import random
from typing import Iterable, List, Optional, Set, Tuple


def sentence_lookup(example: dict) -> dict:
    return {int(sentence["sid"]): str(sentence["text"]) for sentence in example["all_sentences"]}


def remove_sentences_from_example(example: dict, sids_to_remove: Iterable[int]) -> dict:
    removed_sids = set(sids_to_remove)
    new_paragraphs = []
    new_all_sentences = []
    sid_mapping = {}
    new_sid = 1
    for paragraph in example["paragraphs"]:
        new_sentences = []
        for sentence in paragraph["sentences"]:
            original_sid = sentence["sid"]
            if original_sid in removed_sids:
                sid_mapping[original_sid] = None
                continue
            new_sentences.append({**sentence, "sid": new_sid, "original_sid": original_sid})
            new_all_sentences.append({
                "title": paragraph["title"], "text": sentence["text"],
                "local_sent_id": sentence.get("local_sent_id"),
                "sid": new_sid, "original_sid": original_sid,
            })
            sid_mapping[original_sid] = new_sid
            new_sid += 1
        if new_sentences:
            new_paragraphs.append({**paragraph, "sentences": new_sentences})
    return {
        **example,
        "paragraphs": new_paragraphs,
        "all_sentences": new_all_sentences,
        "_sid_mapping": sid_mapping,
        "_original_sids_removed": sorted(removed_sids),
    }


def _bottom_k(remaining: list, k: int) -> List[int]:
    return [sid for sid, _, _ in remaining[-k:]]


def _random_k(
    remaining: list,
    k: int,
    rng: random.Random,
    ceiling: float,
) -> List[int]:
    """Randomly sample k sentences, preferring lower-similarity candidates - lower than the last top-k (one with lowest similarity score within top-k selected pool) ."""
    safe_pool = [
        item for item in remaining
        if item[1] < ceiling
    ]

    pool = safe_pool if len(safe_pool) >= k else remaining

    return [sid for sid, _, _ in rng.sample(pool, k)]


def select_topk_and_control(
    ranked: list,
    k: int,
    strategy: str,
    seed: int,
    cited_sids: Optional[Set[int]] = None,
    exclude_cited: bool = False,
) -> Tuple[List[int], List[int], dict]:
    """Select top-k sentences and a non-overlapping control sample."""
    cited_sids = cited_sids or set()

    if len(ranked) < k:
        raise ValueError(
            f"Not enough sentences: need {k}, have {len(ranked)}"
        )

    topk = [sid for sid, _, _ in ranked[:k]]
    topk_set = set(topk)
    ceiling = ranked[k - 1][1]

    # Control candidates should be outside the top-k selection.
    pool = [
        item for item in ranked[k:]
        if not (exclude_cited and item[0] in cited_sids)
    ]

    if len(pool) < k:
        raise ValueError(
            f"Not enough control sentences: need {k}, have {len(pool)}"
        )

    rng = random.Random(seed)
    used_fallback = False

    if strategy == "random_k":
        safe_pool = [item for item in pool if item[1] < ceiling]
        used_fallback = len(safe_pool) < k
        control = _random_k(pool, k, rng, ceiling)
    elif strategy == "bottom_k":
        control = _bottom_k(pool, k)
    else:
        raise ValueError(f"Unknown control strategy: {strategy!r}")

    if topk_set.intersection(control):
        raise ValueError("Top-k and control sentences overlap")

    sim_map = {sid: sim for sid, sim, _ in ranked}

    info = {
        "strategy": strategy,
        "topk_sims": [sim_map[sid] for sid in topk],
        "topk_min_sim": ceiling,
        "control_sims": [sim_map[sid] for sid in control],
        "cited_sids_found": sorted(cited_sids),
        "used_fallback": used_fallback,
    }

    return topk, control, info