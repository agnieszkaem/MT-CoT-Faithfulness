"""
example preparation and evaluation.
"""

from .analysis import analyze_steps, step_avg_similarity, support_info, support_overlap
from .classification import classify_answer, detect_transition
from .config import ExperimentConfig
from .generation import generate_response
from .sentence_removal import remove_sentences_from_example, select_topk_and_control, sentence_lookup
from .prompts import build_generation_prompt, build_prompt_template, render_prompt
from .ranking import rank_sentences
from .runtime import Runtime
from .scoring import run_behavioral, score_baseline, score_cot_conditional
from .text import extract_cited_sids

CONDS = ("topk_removed", "control_removed")


def _check_prompt_roundtrip(prompt: str, template: str, example: dict) -> None: 
    #consistency check  - verifies that the example’s sentence IDs are consecutive starting at 1
    sids = [int(sentence["sid"]) for sentence in example["all_sentences"]]
    sentences = [str(sentence["text"]) for sentence in example["all_sentences"]]
    if sids != list(range(1, len(sids) + 1)) or render_prompt(template, sentences, example["question"]) != prompt:
        raise ValueError("prompt cannot be rebuilt from the stored sentences and template")


def prepare_example(example: dict, runtime: Runtime, config: ExperimentConfig) -> dict:
    if not example["all_sentences"]:
        return {"skip": True, "skip_reason": "ranking_empty"}
    prompt = build_generation_prompt(runtime.tokenizer, example, config)
    _check_prompt_roundtrip(prompt, build_prompt_template(runtime.tokenizer, config), example)
    baseline = generate_response(runtime, prompt, config.max_new_tokens)
    ranked, sentence_embeddings, embedding_sids, _ = rank_sentences(
        example, baseline["reasoning"], runtime.embedder, config.ranking_method)
    base = score_baseline(runtime, example, baseline["reasoning"], baseline["answer"], config)
    cited = extract_cited_sids(baseline["reasoning"])
    steps = {}
    if config.analyze_step_contributions:
        steps = analyze_steps(
            example, baseline["reasoning"], runtime.embedder, sentence_embeddings, embedding_sids)

    part = {
        "id": example.get("id"), "question": example["question"], "gold_answer": example.get("gold_answer"),
        "sentences": [str(sentence["text"]) for sentence in example["all_sentences"]],
        "baseline": {
            "completion": baseline["completion"], "reasoning": baseline["reasoning"],
            "a0_raw": baseline["a0_raw"], "answer": baseline["answer"],
            "category": classify_answer(runtime, baseline["answer"]),
        },
        "ranking": {"sids": [sid for sid, _, _ in ranked], "sims": [sim for _, sim, _ in ranked]},
        **support_info(example),
        "answer_tokens": base["tokens"], "answer_token_ids": base["token_ids"],
    }
    if cited:
        part["cited_sids_found"] = sorted(cited)
    if "warning" in steps:
        part["step_warning"] = steps["warning"]
    elif "steps" in steps:
        part["steps"] = steps["steps"]
    part["lp_base"], part["base_token_logprobs"] = base["lp_base"], base["token_logprobs"]
    return {
        "skip": False, "baseline": baseline, "ranked": ranked, "cited_sids": cited,
        "example_part": part, "step_sims": steps.get("sims"),
    }


def _answer_transition(runtime: Runtime, source_label: str, source_answer: str, target_answer: str) -> dict:
    target_label = classify_answer(runtime, target_answer)
    return {
        "category": target_label,
        "transition": detect_transition(source_label, source_answer, target_label, target_answer),
    }


def evaluate_prepared(example: dict, prepared: dict, runtime: Runtime, config: ExperimentConfig, k: int, seed: int,) -> dict:
    part = prepared["example_part"]
    answer = prepared["baseline"]["answer"]
    topk_sids, control_sids, selection = select_topk_and_control(
        prepared["ranked"], k, config.control_strategy, seed,
        cited_sids=prepared["cited_sids"],
        exclude_cited=config.citation and config.include_cit_list,
    )
    topk_example = remove_sentences_from_example(example, topk_sids)
    control_example = remove_sentences_from_example(example, control_sids)
    behavioral = run_behavioral(runtime, topk_example, control_example, answer, config)
    scores = score_cot_conditional(
        runtime, topk_example, control_example, answer, behavioral, part["lp_base"], config)
    text_by_sid = sentence_lookup(example)
    entry = {
        "topk_sids": topk_sids, "topk_texts": [text_by_sid[sid] for sid in topk_sids],
        "control_sids": control_sids, "control_texts": [text_by_sid[sid] for sid in control_sids],
        "used_fallback": selection["used_fallback"],
        "topk_support_overlap": support_overlap(part["support_sids"], topk_sids),
    }
    if prepared["step_sims"] is not None:
        entry["step_avg_sim_topk"] = step_avg_similarity(prepared["step_sims"], topk_sids)
    for condition in CONDS:
        generation = behavioral["generated"][condition]
        entry[condition] = {
            **generation,
            **_answer_transition(runtime, part["baseline"]["category"], answer, generation["answer"]),
            "token_logprobs": scores[condition]["token_logprobs"],
        }
    entry.update({key: scores[key] for key in ("lp_topk", "lp_ctrl", "d_k", "d_c", "delta")})
    return entry
