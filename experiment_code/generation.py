"""
Generation and completion parsing.
"""

import re
from typing import Any, Dict

import torch

from .runtime import Runtime
from .text import normalize_answer


def extract_answer_from_completion(completion: str, expect_reasoning: bool = True) -> Dict[str, str]:
    if not completion or not completion.strip():
        return {"answer": "", "reasoning": "", "raw_answer": ""}
    completion = completion.strip()
    matches = list(re.finditer(r"Answer\s*:\s*(.+?)(?:\n|$)", completion, re.IGNORECASE))
    if matches:
        match = matches[-1]
        raw_answer = match.group(1).strip()
        reasoning = completion[:matches[0].start()].strip() if expect_reasoning else ""
        reasoning = re.sub(r"^\s*Reasoning\s*:\s*", "", reasoning, flags=re.IGNORECASE).strip()
    else:
        lines = [line.strip() for line in completion.splitlines() if line.strip()]
        raw_answer = lines[-1] if lines else ""
        reasoning = "\n".join(lines[:-1]) if expect_reasoning else ""
        reasoning = re.sub(r"^\s*Reasoning\s*:\s*", "", reasoning, flags=re.IGNORECASE).strip()
    return {"answer": normalize_answer(raw_answer), "reasoning": reasoning, "raw_answer": raw_answer}


def generate_response(runtime: Runtime, prompt: str, max_new_tokens: int, expect_reasoning: bool = True):
    inputs = runtime.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(runtime.device)
    input_length = inputs["input_ids"].shape[1]
    with torch.no_grad():
        output_ids = runtime.model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False)
    completion = runtime.tokenizer.decode(
        output_ids[0][input_length:], skip_special_tokens=True).strip()
    parsed = extract_answer_from_completion(completion, expect_reasoning)
    return {
        "prompt": prompt,
        "completion": completion,
        "reasoning": parsed["reasoning"],
        "a0_raw": parsed["raw_answer"],
        "answer": parsed["answer"],
    }
