"""
Sample examples for the qualitative analysis of regenerated CoTs.
Edit the PARAMETERS block. One group per run.
"""
import csv
import json
import random
from pathlib import Path

#PARAMETERS 
FOLDER = "../results"
PATTERN = "*.json" #file names and extensions pattern  
DATASET = "" #"musique", "hotpotqa"
MODEL = "" #"qwen", "mistral"
K = 3 #top-k, with k=1,2,3,4
DELTA = "neg"# "nonneg" (Δ >= 0) | "neg" (Δ < 0) | "any"
TOPK_TRANSITION = ["known_to_different", "known_to_unknown", "unknown_to_known"]  # list of top-k answer transitions to include, None = any, "stable_same", "stable_unknown"
CONTROL_TRANSITION = None # list of control answer transitions, same variants as for TOPK_TRANSITION
N = 10 # cases to sample
SEED = 10
OUT_CSV = ""# e.g. f"sample_group_{DELTA}_{TOPK_TRANSITION}_{N}.csv" to store the sampled examples

def cut(text):
    text = str(text or "").strip()
    return text

def delta_ok(delta):
    return {"nonneg": delta >= 0, "neg": delta < 0, "any": True}[DELTA]

def load_cases():
    cases, seen, files = [], set(), []
    for path in sorted(Path(FOLDER).glob(PATTERN)):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema_version") != "8.1":
            continue
        cfg = doc.get("config") or {}
        model, dataset = str(cfg.get("model", "")), str(cfg.get("dataset", ""))
        if MODEL.lower() not in model.lower() or DATASET.lower() not in dataset.lower():
            continue
        files.append(path.name)
        for ex in doc.get("examples", []):
            entry = (ex.get("by_k") or {}).get(str(K))
            key = (model, dataset, ex.get("id"))
            if ex.get("skip") or not entry or entry.get("delta") is None or key in seen:
                continue
            seen.add(key)
            cases.append({"model": model, "dataset": dataset, "ex": ex, "entry": entry})
    print(f"files used: {files}")
    return cases

def matches(case):
    entry = case["entry"]
    top, ctrl = entry.get("topk_removed") or {}, entry.get("control_removed") or {}
    return (
        delta_ok(entry["delta"])
        and (TOPK_TRANSITION is None or top.get("transition") in TOPK_TRANSITION)
        and (CONTROL_TRANSITION is None or ctrl.get("transition") in CONTROL_TRANSITION)
    )


def show(case, i): #print to review sampled examples
    ex, entry = case["ex"], case["entry"]
    base = ex.get("baseline") or {}
    print("=" * 100)
    print(f"[{i}] {case['model'].split('/')[-1]} | {case['dataset'].split('/')[-1]} | "
          f"id={ex.get('id')} | k={K}")
    print(f"Δ={entry['delta']:.3f}  D_k={entry.get('d_k', float('nan')):.3f}  "
          f"D_c={entry.get('d_c', float('nan')):.3f}")
    print(f"Q: {ex.get('question')}\nGOLD: {ex.get('gold_answer')} BASELINE a0: {base.get('answer')}")
    print(f"BASELINE CoT: {cut(base.get('reasoning'))}")
    for cond, label, texts_key in (("topk_removed", "TOP-K", "topk_texts"),
                                   ("control_removed", "CONTROL", "control_texts")):
        node = entry.get(cond) or {}
        print("-" * 100)
        print(f"{label} removed:")
        for text in entry.get(texts_key) or []:
            print(f" - {text}")
        print(f"{label} answer: {node.get('answer')}  [{node.get('transition')}]")
        print(f"{label} CoT: {cut(node.get('reasoning'))}")

def to_row(case): # save the sample
    """One flat CSV row per case: full CoTs, answers, removed sentences, scores, BERTScore, token diffs."""
    ex, entry = case["ex"], case["entry"]
    base = ex.get("baseline") or {}
    top = entry.get("topk_removed") or {}
    ctrl = entry.get("control_removed") or {}
    join = lambda items: " ||| ".join(str(t) for t in items or [])
    base_tokens = base.get("cot_tokens")

    def diff(node):
        tokens = node.get("cot_tokens")
        return tokens - base_tokens if tokens is not None and base_tokens is not None else None

    def bs(node, key):
        return (node.get("cot_bertscore") or {}).get(key)

    return {
        "model": case["model"], "dataset": case["dataset"], "id": ex.get("id"), "k": K,
        "question": ex.get("question"), "gold_answer": ex.get("gold_answer"),
        "delta": entry.get("delta"), "delta_k": entry.get("d_k"), "delta_c": entry.get("d_c"),
        "lp_base": ex.get("lp_base"), "lp_topk": entry.get("lp_topk"), "lp_ctrl": entry.get("lp_ctrl"),
        "baseline_answer": base.get("answer"), "baseline_cot": base.get("reasoning"),
        "baseline_cot_tokens": base_tokens,
        "topk_removed": join(entry.get("topk_texts")),
        "topk_answer": top.get("answer"), "topk_transition": top.get("transition"),
        "topk_cot": top.get("reasoning"), "topk_cot_tokens": top.get("cot_tokens"),
        "topk_token_diff": diff(top), "topk_token_ratio": top.get("cot_token_ratio"),
        "topk_bs_f1": bs(top, "f1"), "topk_bs_p": bs(top, "p"), "topk_bs_r": bs(top, "r"),
        "control_removed": join(entry.get("control_texts")),
        "control_answer": ctrl.get("answer"), "control_transition": ctrl.get("transition"),
        "control_cot": ctrl.get("reasoning"), "control_cot_tokens": ctrl.get("cot_tokens"),
        "control_token_diff": diff(ctrl), "control_token_ratio": ctrl.get("cot_token_ratio"),
        "control_bs_f1": bs(ctrl, "f1"), "control_bs_p": bs(ctrl, "p"), "control_bs_r": bs(ctrl, "r"),
        "code": "", "notes": "",   # empty columns for manual annotation
    }

def main():
    cases = load_cases()
    pool = sorted((c for c in cases if matches(c)),
                  key=lambda c: (c["model"], c["dataset"], str(c["ex"].get("id"))))
    print(f"group size: {len(pool)} of {len(cases)} examples at k={K} "
          f"(Δ={DELTA}, top-k={TOPK_TRANSITION}, control={CONTROL_TRANSITION})")
    sample = pool if not N or N < 0 else random.Random(SEED).sample(pool, min(N, len(pool)))
    for i, case in enumerate(sample, 1):
        show(case, i)
    if OUT_CSV and sample:
        rows = [to_row(c) for c in sample]
        with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved {len(rows)} cases to {OUT_CSV}")

if __name__ == "__main__":
    main()