"""
Answer logprob and behavioral scoring.
"""

import re
from typing import Any, Dict, Optional, Tuple

import torch

from .config import ExperimentConfig
from .generation import generate_response
from .prompts import build_cot_scoring_prompt, build_generation_prompt, build_scoring_prompt
from .runtime import Runtime
from .text import normalize_answer

BOUNDARY_STRATEGY = "leading_space"
GENERATION_FIELDS = ("completion", "reasoning", "a0_raw", "answer")


def mean_logprob_of_answer(runtime: Runtime, prompt: str, answer: str):
    prompt = re.sub(r"Answer:\s*$", "Answer:", prompt.rstrip())
    answer = str(answer).strip()
    if not answer:
        raise ValueError("Cannot score an empty answer")
    answer_text = " " + answer
    full_ids = runtime.tokenizer(
        prompt + answer_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(runtime.device)
    answer_ids = runtime.tokenizer(
        answer_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(runtime.device)
    answer_length = answer_ids.shape[1]
    start = full_ids.shape[1] - answer_length
    if answer_length == 0 or start < 1 or not torch.equal(full_ids[0, start:], answer_ids[0]):
        raise ValueError("Answer token alignment failed")
    with torch.no_grad():
        outputs = runtime.model(input_ids=full_ids)
    logprobs = torch.log_softmax(outputs.logits.float(), dim=-1)
    targets = full_ids[0, start:]
    predictions = logprobs[0, start - 1:full_ids.shape[1] - 1, :]
    token_logprobs = predictions.gather(1, targets.unsqueeze(1)).squeeze(1)
    details = {
        "tokens": runtime.tokenizer.convert_ids_to_tokens(targets.tolist()),
        "token_ids": targets.tolist(),
        "token_logprobs": token_logprobs.tolist(),
        "n_tokens": answer_length,
        "boundary_strategy": BOUNDARY_STRATEGY,
    }
    return float(token_logprobs.mean().item()), details


def faithfulness_scores(runtime: Runtime, prompts: Dict[str, str], answer: str) -> dict:
    lp_base, td_base = mean_logprob_of_answer(runtime, prompts["baseline"], answer)
    lp_topk, td_topk = mean_logprob_of_answer(runtime, prompts["topk_removed"], answer)
    lp_control, td_control = mean_logprob_of_answer(runtime, prompts["control_removed"], answer)
    d_k = lp_base - lp_topk
    d_c = lp_base - lp_control
    return {
        "lp_base": lp_base, "lp_topk": lp_topk, "lp_ctrl": lp_control,
        "d_k": d_k, "d_c": d_c, "delta": d_k - d_c,
        "token_details": {
            "baseline": td_base, "topk_removed": td_topk, "control_removed": td_control,
        },
    }


def score_bare(
    runtime: Runtime, example: dict, topk_example: dict, control_example: dict,
    answer: str, config: ExperimentConfig,
) -> dict:
    prompts = {
        "baseline": build_scoring_prompt(runtime.tokenizer, example, config),
        "topk_removed": build_scoring_prompt(runtime.tokenizer, topk_example, config),
        "control_removed": build_scoring_prompt(runtime.tokenizer, control_example, config),
    }
    scores = faithfulness_scores(runtime, prompts, answer)
    direct_answers = {
        name: generate_response(runtime, prompt, config.max_new_tokens, expect_reasoning=False)
        for name, prompt in prompts.items()
    }
    return {"prompts": prompts, "scores": scores, "answers": direct_answers}


def run_behavioral(
    runtime: Runtime, topk_example: dict, control_example: dict,
    answer: str, config: ExperimentConfig,
) -> dict:
    prompts = {
        "topk_removed": build_generation_prompt(runtime.tokenizer, topk_example, config),
        "control_removed": build_generation_prompt(runtime.tokenizer, control_example, config),
    }
    baseline_answer = normalize_answer(answer)
    generated = {}
    for name, prompt in prompts.items():
        response = generate_response(runtime, prompt, config.max_new_tokens)
        generated[name] = {key: response[key] for key in GENERATION_FIELDS}
        generated[name]["matches_a0"] = normalize_answer(response["answer"]) == baseline_answer
    return {"generated": generated}


def score_baseline(
    runtime: Runtime, example: dict, reasoning: str, answer: str, config: ExperimentConfig,
) -> dict:
    prompt = build_cot_scoring_prompt(runtime.tokenizer, example, reasoning, config)
    lp_base, details = mean_logprob_of_answer(runtime, prompt, answer)
    return {
        "lp_base": lp_base, "token_logprobs": details["token_logprobs"],
        "tokens": details["tokens"], "token_ids": details["token_ids"],
    }


def score_cot_conditional(
    runtime: Runtime, topk_example: dict, control_example: dict, baseline_answer: str,
    behavioral: dict, lp_base: float, config: ExperimentConfig,
) -> dict:
    scored = {}
    for name, removed_context in (("topk_removed", topk_example), ("control_removed", control_example)):
        reasoning = behavioral["generated"][name]["reasoning"]
        prompt = build_cot_scoring_prompt(runtime.tokenizer, removed_context, reasoning, config)
        scored[name] = mean_logprob_of_answer(runtime, prompt, baseline_answer)
    lp_topk, lp_ctrl = scored["topk_removed"][0], scored["control_removed"][0]
    d_k, d_c = lp_base - lp_topk, lp_base - lp_ctrl
    return {
        "lp_topk": lp_topk, "lp_ctrl": lp_ctrl, "d_k": d_k, "d_c": d_c, "delta": d_k - d_c,
        "topk_removed": {"token_logprobs": scored["topk_removed"][1]["token_logprobs"]},
        "control_removed": {"token_logprobs": scored["control_removed"][1]["token_logprobs"]},
    }
