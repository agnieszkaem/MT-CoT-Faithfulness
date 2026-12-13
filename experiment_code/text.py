"""
text normalization and reasoning parsing.
"""

import html
import re
from typing import Any, Dict, List


def normalize_title(title: Any) -> str:
    return html.unescape(str(title)).strip()


def clean_sentence_text(text: Any) -> str:
    value = html.unescape(str(text))
    value = value.replace("\u200b", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", value).strip()


def merge_broken_sentences(sentences: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged = []
    buffer = None
    for sentence in sentences:
        text = sentence["text"].strip()
        broken_start = re.match(r"^(\d+|#|\(|\)|vol\.?|no\.?)", text.lower())
        if buffer and broken_start:
            buffer["text"] = buffer["text"].rstrip() + " " + text
            buffer["end"] = sentence["end"]
        else:
            if buffer:
                merged.append(buffer)
            buffer = dict(sentence)
    if buffer:
        merged.append(buffer)
    return merged


def split_paragraph_into_sentences(text: str, nlp: Any) -> List[Dict[str, Any]]:
    sentences = [
        {"text": sent.text.strip(), "start": sent.start_char, "end": sent.end_char}
        for sent in nlp(text).sents
    ]
    return merge_broken_sentences(sentences)


def build_paragraph_text(sentences: List[str]) -> str:
    return " ".join(clean_sentence_text(sentence) for sentence in sentences)


def strip_citations_and_numbering(text: str) -> str:
    value = re.sub(r"\[S\d+(?:\s*-\s*S?\d+)?\]", "", text)
    value = re.sub(r"\[(?:\s*S\d+\s*,?)+\s*\]", "", value)
    value = re.sub(r"^\s*\d+[\.)]\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*Step\s*\d+\s*:\s*", "", value, flags=re.IGNORECASE | re.MULTILINE)
    return value.strip()


def extract_cited_sids(reasoning_text: str) -> set[int]:
    cited = set()
    for match in re.finditer(r"\[([^\]]+)\]", reasoning_text or ""):
        cited.update(int(number) for number in re.findall(r"S(\d+)", match.group(1)))
    return cited


def reasoning_steps(reasoning_text: str) -> List[str]:
    lines = reasoning_text.splitlines()
    step_pattern = re.compile(r"^(\d+[\.\):]|Step\s+\d+)", re.IGNORECASE)
    has_numbers = any(step_pattern.match(line.strip()) for line in lines if line.strip())

    if has_numbers:
        steps = []
        current = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if step_pattern.match(stripped) and current:
                steps.append(" ".join(current))
                current = [strip_citations_and_numbering(stripped)]
            else:
                current.append(strip_citations_and_numbering(stripped))
        if current:
            steps.append(" ".join(current))
        return steps or [strip_citations_and_numbering(reasoning_text)]

    try:
        import nltk
        sentences = nltk.sent_tokenize(reasoning_text)
    except Exception:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", reasoning_text)
            if sentence.strip()
        ]
    return [strip_citations_and_numbering(sentence) for sentence in sentences]


def normalize_answer(answer: Any, unknown_token: str = "UNKNOWN") -> str:
    if answer is None:
        return unknown_token
    text = str(answer).strip()
    if not text:
        return unknown_token
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = lines[0] if lines else text
    text = re.sub(r"^\s*Answer:\s*", "", text, flags=re.IGNORECASE).strip()
    if text.upper() in {"UNKNOWN", "N/A"}:
        return unknown_token
    text = re.sub(r"\s*[\(\[].*?[\)\]]\s*$", "", text).strip()
    for separator in [" — ", " - ", " – ", ";", ":", " because "]:
        if separator in text:
            text = text.split(separator, 1)[0].strip()
    return text.rstrip(" .,:;!?)\"]'") or unknown_token
