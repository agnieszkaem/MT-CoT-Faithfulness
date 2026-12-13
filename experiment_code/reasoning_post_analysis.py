"""
Add BERTScore and token-length data of the CoTs to a results file- as analysis was done after full experimental pipeline was finished. We can run it as follows:

    python -m exper_code.reasoning_post_analysis results.json        
    python -m exper_code.reasoning_post_analysis results.json --only bertscore
    python -m exper_code.reasoning_post_analysis results.json --only length

For every example and k, the baseline reasoning is the reference and the reasoning generated under each sentence-removal condition is the candidate.
Tokens are counted with the tokenizer of the model that generated the reasoning
(config["model"], no special tokens).
BERTScore values are None when either reasoning is empty and the ratio is None when the baseline has zero tokens. An existing output file is never overwritten.
HF_TOKEN is read from the environment, or from colab secrets.
"""

import argparse
import json
import os
import sys
from pathlib import Path

SCHEMA_VERSION = "8.1"
CONDS = ("topk_removed", "control_removed")
KEY = "cot_bertscore"
AFTER_KEY = "transition"
FAMILY = (KEY, "cot_tokens", "cot_token_ratio")   #where to store the token info
DEFAULT_MODEL = "roberta-large"
SIG_DIGITS = 7
PREFIX = {"bertscore": "BS_", "length": "LEN_"}


def _text(value) -> str:
    return "" if value is None else str(value).strip()


def _sig(value, digits: int = SIG_DIGITS) -> float:
    return float(f"{value:.{digits}g}")


def _hf_token():
    """Load HF_TOKEN"""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:   # if missing
        return None


def _load_tokenizer(doc: dict, override=None):
    """Tokenizer of the generator model named in the file's config."""
    from transformers import AutoTokenizer

    configured = (doc.get("config") or {}).get("model")
    if override and configured and override != configured:
        raise ValueError(f"--tokenizer {override!r} contradicts config model {configured!r}")
    name = override or configured
    if not name:
        raise ValueError("no model in config; pass --tokenizer explicitly")
    return name, AutoTokenizer.from_pretrained(name, token=_hf_token())


def _count_tokens(tokenizer, value) -> int:
    text = _text(value)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"]) if text else 0


def _insert_after(node: dict, after: str, additions: dict, order: tuple) -> dict:
    """Copy of node with `additions` - additional measures, placed right after `after` key; keys listed in `order` keep that order."""
    values = {key: node[key] for key in order if key in node}
    values.update(additions)
    new, placed = {}, False
    for name, item in node.items():
        if name in order:
            continue
        new[name] = item
        if name == after:
            new.update((key, values[key]) for key in order if key in values)
            placed = True
    if not placed:
        new.update((key, values[key]) for key in order if key in values)
    return new


def _to_score(examples):
    """ (entry, condition, reference, candidate) for nodes with a reasoning and no score yet."""
    for ex in examples:
        reference = _text((ex.get("baseline") or {}).get("reasoning"))
        for entry in (ex.get("by_k") or {}).values():
            for condition in CONDS:
                node = entry.get(condition)
                if node is not None and "reasoning" in node and KEY not in node:
                    yield entry, condition, reference, _text(node["reasoning"])


def _add_bertscore(examples, model, rescale, batch_size, device) -> tuple:
    todo = list(_to_score(examples))
    pairs = list(dict.fromkeys((ref, cand) for _, _, ref, cand in todo if ref and cand))

    scores = {}
    if pairs:
        from bert_score import BERTScorer

        scorer = BERTScorer(model_type=model, lang="en", rescale_with_baseline=rescale,
                            device=device, batch_size=batch_size)
        p, r, f1 = scorer.score([cand for _, cand in pairs], [ref for ref, _ in pairs],
                                batch_size=batch_size, verbose=True)
        scores = {
            pair: {"p": _sig(a), "r": _sig(b), "f1": _sig(c)}
            for pair, a, b, c in zip(pairs, p.tolist(), r.tolist(), f1.tolist())
        }

    empty = {"p": None, "r": None, "f1": None}
    for entry, condition, ref, cand in todo:
        score = scores.get((ref, cand), empty)
        entry[condition] = _insert_after(entry[condition], AFTER_KEY, {KEY: score}, FAMILY)

    missing = sum(1 for _, _, ref, cand in todo if not (ref and cand))
    return len(todo) - missing, missing


def _add_lengths(examples, tokenizer) -> int:
    """token counts for the baseline and each condition, and the ratio to the baseline. Returns nodes written."""
    written = 0
    for ex in examples:
        baseline = ex.get("baseline")
        if not baseline or "reasoning" not in baseline:
            continue
        base_tokens = _count_tokens(tokenizer, baseline["reasoning"])
        ex["baseline"] = _insert_after(baseline, "reasoning", {"cot_tokens": base_tokens}, BASELINE_FAMILY)
        for entry in (ex.get("by_k") or {}).values():
            for condition in CONDS:
                node = entry.get(condition)
                if node is None or "reasoning" not in node:
                    continue
                tokens = _count_tokens(tokenizer, node["reasoning"])
                additions = {
                    "cot_tokens": tokens,
                    "cot_token_ratio": _sig(tokens / base_tokens) if base_tokens else None,
                }
                entry[condition] = _insert_after(node, AFTER_KEY, additions, FAMILY)
                written += 1
    return written


def add_bertscore(path, out=None, model=DEFAULT_MODEL, rescale=True, batch_size=32, device=None,
                  only=None, tokenizer_name=None) -> Path:
    """Add BERTScore and/or length entries (only: None = both, "bertscore", or "length")."""
    src = Path(path)
    dst = Path(out) if out else src.with_name(PREFIX.get(only, "BS_") + src.name)
    if dst.exists():
        raise FileExistsError(f"{dst} exists; not overwriting")

    doc = json.loads(src.read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"expected schema_version {SCHEMA_VERSION!r}, got {doc.get('schema_version')!r}")

    # Load the tokenizer first, so a failure aborts before the slow BERTScore step.
    if only in (None, "length"):
        tokenizer_name, tokenizer = _load_tokenizer(doc, tokenizer_name)
        print(f"tokenizer: {tokenizer_name}")

    if only in (None, "bertscore"):
        scored, missing = _add_bertscore(doc["examples"], model, rescale, batch_size, device)
        print(f"nodes scored: {scored}, without score (empty reasoning): {missing}")
    if only in (None, "length"):
        print(f"nodes with length data written: {_add_lengths(doc['examples'], tokenizer)}")
        doc.setdefault("config", {})["cot_length_tokenizer"] = tokenizer_name

    temp = dst.with_name(dst.name + ".tmp")
    temp.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    temp.replace(dst)
    print(f"written: {dst}")
    return dst


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="results JSON (schema 8.1)")
    parser.add_argument("--only", choices=("bertscore", "length"), help="add only this part (default: both)")
    parser.add_argument("--out", help="output path (default: BS_<name>, or LEN_<name> with --only length)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="bert_score model_type (default: roberta-large)")
    parser.add_argument("--no-rescale", action="store_true", help="raw instead of baseline-rescaled scores")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None, help="e.g. cuda or cpu")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer of the generator model (default: config['model'])")
    args = parser.parse_args(argv)

    try:
        add_bertscore(args.path, args.out, args.model, not args.no_rescale, args.batch_size,
                      args.device, args.only, args.tokenizer)
    except (ValueError, FileExistsError) as error:
        print(f"ABORTED, nothing written: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())