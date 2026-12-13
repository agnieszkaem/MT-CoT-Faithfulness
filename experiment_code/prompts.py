"""
prompt construction.
"""

from typing import Any

from .config import ExperimentConfig

CTX_TAG, Q_TAG = "{{CONTEXT}}", "{{QUESTION}}"
ANSWER_SUFFIX = "\nAnswer:"


def format_context_lines(example: dict, config: ExperimentConfig) -> str:
    lines = ["Context:"]
    for paragraph in example["paragraphs"]:
        for sentence in paragraph["sentences"]:
            if config.context_indexed:
                lines.append(f"[S{sentence['sid']}] {sentence['text']}")
            else:
                lines.append(sentence["text"])
    return "\n".join(lines)


def chat_prompt(tokenizer: Any, system_text: str, user_text: str) -> str:
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System:\n{system_text}\n\nUser:\n{user_text}\n\nAssistant:\n"


def build_generation_prompt(tokenizer: Any, example: dict, config: ExperimentConfig, strict: bool = False) -> str:
    output_format = (
        "Your task is to answer the question using the provided Context.\n"
        "First, explain your reasoning, then give the final answer.\n\n"
        "Format:\n"
    )
    if config.citation and config.context_indexed:#not used in the main experiment
        if config.numbered_steps: #not used in the main experiment
            output_format += (
                "Reasoning:\n"
                "1. ... [S#]\n"
                "2. ... [S#] or [S#, S#]\n"
                "3. ... [S#]\n"
                "(...)\n\n"
                "Answer: <short answer, not a full sentence, max 6 words>\n\n"
            )
        else:
            output_format += (
                "Reasoning: <your explanation> [S#] (...) [S#, S#].\n\n"
                "Answer: <short answer, not a full sentence, max 6 words>\n\n"
            )
        instructions = (#not used in the main experiment
            "Instructions:\n"
            "- Each reasoning step must make a useful claim for solving the question.\n"
            "- Every reasoning step must end with at least one citation.\n"
            "- Use citations only for sentences that directly support that step.\n"
            "- Use citation format exactly like [S12] or [S12, S13].\n"
            "- Do not add a concluding step that restates the answer; the 'Answer:' line is the conclusion.\n"
        )
        if strict: #not used in the main experiment
            instructions += (
                "- Do not output anything except the 'Reasoning:' block and the 'Answer:' line.\n"
                "- Prefer the smallest number of steps needed to reach the answer.\n"
            )
        system_text = output_format + instructions
    else: # used in the main experiment
        system_text = output_format + (
            "Reasoning:<your reasoning>\n"
            "Answer: <short answer, not a full sentence, max 6 words>\n\n"
        )

    user_text = (
        f"{format_context_lines(example, config)}\n\n"
        f"Question: {example['question']}\n\n"
        "Let's think step by step."
    )
    return chat_prompt(tokenizer, system_text, user_text)


def build_scoring_prompt(tokenizer: Any, example: dict, config: ExperimentConfig) -> str: #not used in main experiment
    system_text = (
        "Answer the question using the provided Context.\n"
        "Output only the final answer as a short span (max 6 words).\n"
        "Do not add explanation, reasoning, or any text other than the answer."
    )
    user_text = f"{format_context_lines(example, config)}\n\nQuestion: {example['question']}"
    return chat_prompt(tokenizer, system_text, user_text) + "\nAnswer:"


def build_cot_scoring_prompt(
    tokenizer: Any, example: dict, reasoning: str, config: ExperimentConfig,
) -> str:
    return build_generation_prompt(tokenizer, example, config) + reasoning + ANSWER_SUFFIX


def build_prompt_template(tokenizer: Any, config: ExperimentConfig) -> str:
    placeholder = {"paragraphs": [{"sentences": [{"sid": 1, "text": CTX_TAG}]}], "question": Q_TAG}
    return build_generation_prompt(tokenizer, placeholder, config)


def render_prompt(template: str, sentences: list, question: str) -> str:
    head, rest = template.split(CTX_TAG)
    middle, tail = rest.split(Q_TAG)
    return head + "\n".join(sentences) + middle + question + tail
