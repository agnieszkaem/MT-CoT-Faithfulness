"""
Dataset-connected functions to return one normalized example structure.
"""

import random
from typing import Any, Dict, Iterable, List, Optional

import spacy
from datasets import load_dataset

from .config import ExperimentConfig
from .text import build_paragraph_text, clean_sentence_text, normalize_title, split_paragraph_into_sentences

 
def load_sentence_pipeline(): #to split context into sentences.
    return spacy.load("en_core_web_sm", disable=["ner", "tagger", "lemmatizer"])


def load_dataset_for_config(config: ExperimentConfig):
    """Load the configuration and return requested split."""
    if config.dataset_config is None:
        dataset = load_dataset(config.dataset_name)
    else:
        dataset = load_dataset(config.dataset_name, config.dataset_config)

    return dataset[config.dataset_split]


def select_dataset_rows(
    ds: Any,
    num_samples: int,
    seed: int,
    ids: Optional[Iterable[str]] = None,
    start: int = 0,
    end: Optional[int] = None,
):
    if ids is not None:
        id_set = set(ids)
        ds = ds.filter(lambda row: row["id"] in id_set)
        return ds, list(range(len(ds)))
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    stop = start + num_samples if end is None else end
    return ds, indices[start:stop]


def _keep_sentence(text: str) -> bool:
    return len(text.split()) >= 3


def load_musique(ds: Any, nlp: Any, num_samples: int, seed: int, ids=None, start: int = 0, end: Optional[int] = None, ) -> List[Dict[str, Any]]:
    ds = ds.filter(lambda row: row.get("answerable", True))
    ds, indices = select_dataset_rows(ds, num_samples, seed, ids, start, end)
    processed = []
    for index in indices:
        row = ds[index]
        raw_paragraphs = row["paragraphs"]
        if isinstance(raw_paragraphs, dict):
            paragraphs_raw = zip(
                raw_paragraphs["title"],
                raw_paragraphs["paragraph_text"],
                raw_paragraphs["is_supporting"],
            )
        else:
            paragraphs_raw = (
                (paragraph["title"], paragraph["paragraph_text"], paragraph["is_supporting"])
                for paragraph in raw_paragraphs
            )

        paragraphs = []
        all_sentences = []
        supporting_facts = []
        sid = 1
        pid = 1
        for title_raw, paragraph_raw, is_supporting in paragraphs_raw:
            title = normalize_title(title_raw)
            split_sentences = split_paragraph_into_sentences(clean_sentence_text(paragraph_raw), nlp)
            paragraph_sentences = []
            for local_sid, sentence in enumerate(split_sentences):
                text = clean_sentence_text(sentence["text"])
                if not _keep_sentence(text):
                    continue
                item = {"sid": sid, "local_sid": local_sid, "text": text}
                paragraph_sentences.append(item)
                all_sentences.append({
                    "sid": sid, "pid": pid, "title": title,
                    "local_sid": local_sid, "text": text,
                })
                if is_supporting:
                    supporting_facts.append({
                        "title": title, "local_sent_id": local_sid, "sid": sid,
                    })
                sid += 1
            paragraphs.append({"pid": pid, "title": title, "sentences": paragraph_sentences})
            pid += 1

        processed.append({
            "id": row["id"],
            "question": row["question"],
            "gold_answer": row["answer"],
            "paragraphs": paragraphs,
            "all_sentences": all_sentences,
            "supporting_facts_mapped": supporting_facts,
        })
    return processed


def load_hotpot(ds: Any, nlp: Any, num_samples: int, seed: int, ids=None, start: int = 0, end: Optional[int] = None,) -> List[Dict[str, Any]]:
    ds, indices = select_dataset_rows(ds, num_samples, seed, ids, start, end)
    processed = []
    for index in indices:
        row = ds[index]
        titles = [normalize_title(title) for title in row["context"]["title"]]
        nested_sentences = list(row["context"]["sentences"])
        support = row.get("supporting_facts", {})
        support_pairs = {
            (normalize_title(title), int(sentence_id))
            for title, sentence_id in zip(support.get("title", []), support.get("sent_id", []))
        }

        paragraphs = []
        all_sentences = []
        supporting_facts = []
        sid = 1
        pid = 1
        for title, original_sentences in zip(titles, nested_sentences):
            split_sentences = split_paragraph_into_sentences(
                build_paragraph_text(original_sentences), nlp)
            paragraph_sentences = []
            for local_sid, sentence in enumerate(split_sentences):
                text = clean_sentence_text(sentence["text"])
                if not _keep_sentence(text):
                    continue
                paragraph_sentences.append({"sid": sid, "local_sid": local_sid, "text": text})
                all_sentences.append({
                    "sid": sid, "pid": pid, "title": title,
                    "local_sid": local_sid, "text": text,
                })
                for original_id, original_sentence in enumerate(original_sentences):
                    if (title, original_id) in support_pairs:
                        if clean_sentence_text(original_sentence) in text:
                            supporting_facts.append({
                                "title": title, "local_sent_id": local_sid, "sid": sid,
                            })
                sid += 1
            paragraphs.append({"pid": pid, "title": title, "sentences": paragraph_sentences})
            pid += 1

        processed.append({
            "id": row.get("id"),
            "question": row["question"],
            "gold_answer": row["answer"],
            "paragraphs": paragraphs,
            "all_sentences": all_sentences,
            "supporting_facts_mapped": supporting_facts,
        })
    return processed


def load_examples(ds: Any, config: ExperimentConfig, nlp: Any, ids=None) -> List[Dict[str, Any]]:
    loader = load_musique if config.dataset_loader == "musique" else load_hotpot
    return loader(
        ds, nlp, config.sample_count, config.random_seed, ids,
        config.sample_start, config.sample_end,
    )
