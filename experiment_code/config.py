"""Experiment configuration without model or dataset side effects."""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass(frozen=True)
class ExperimentConfig:
    random_seed: int = 10
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.3" # "Qwen/Qwen2.5-7B-Instruct"
    embedder_name: str = "sentence-transformers/all-mpnet-base-v2"
    classifier_name: str = "cross-encoder/nli-deberta-v3-small"
    dataset_name: str = "dgslibisey/MuSiQue" #"hotpotqa/hotpot_qa"
    dataset_config: Optional[str] = None #"distractor" #for qwen
    dataset_split: str = "validation"
    dataset_loader: str = "musique" #"musique", # "hotpot",
    question_type: Optional[str] = None # "bridge" #for qwen
    sample_count: int = 500
    sample_start: int = 0
    sample_end: Optional[int] = None
    ks: Tuple[int, ...] = (1, 2, 3, 4)
    control_strategy: str = "random_k" #"bottom_k"
    ranking_method: str = "full_cot" # "stepwise_max"
    scoring_modes: Tuple[str, ...] = ("cot_conditional",) #"cot_original" 
    include_cit_list: bool = False
    citation: bool = False
    context_indexed: bool = False
    numbered_steps: bool = False
    max_new_tokens: int = 350
    checkpoint_every: int = 15
    print_progress: bool = True
    analyze_step_contributions: bool = True
    quantization: bool = True
    device_map: str = "cuda"
    system_prompt: bool = True
    use_answer_step_filter: bool = False
    answer_step_patterns: Tuple[str, ...] = field(default_factory=lambda: ( #not used in main experiment
        "therefore", "the answer is", "so the answer", "thus", "hence",
        "in conclusion", "in summary", "to summarize", "based on the above",
    ))

    @property
    def model_string(self) -> str:
        return self.model_name.split("/")[-1].upper()

    @property
    def dataset_string(self) -> str:
        return self.dataset_name.split("/")[-1]

    def validate(self) -> None:
        if self.sample_start < 0:
            raise ValueError("sample_start must be non-negative")
        if self.sample_end is not None and self.sample_end <= self.sample_start:
            raise ValueError("sample_end must be greater than sample_start")
        if not self.ks or any(k < 1 for k in self.ks):
            raise ValueError(f"ks must contain positive integers: {self.ks!r}")
        if self.ranking_method not in {"full_cot", "stepwise_max"}:
            raise ValueError(f"unknown ranking method: {self.ranking_method!r}")
        allowed_modes = {"bare", "cot_original", "cot_conditional"}
        unknown_modes = set(self.scoring_modes) - allowed_modes
        if unknown_modes:
            raise ValueError(f"unknown scoring modes: {sorted(unknown_modes)}")
        if self.control_strategy not in {"random_k", "bottom_k"}:
            raise ValueError(f"unknown control strategy: {self.control_strategy!r}")
        if self.citation and not self.context_indexed:
            raise ValueError("citation=True requires context_indexed=True")
        if self.dataset_loader not in {"musique", "hotpot"}:
            raise ValueError(f"unknown dataset loader: {self.dataset_loader!r}")
        if self.device_map not in {"cuda", "auto"}:
            raise ValueError("device_map must be 'cuda' or 'auto'")


DEFAULT_CONFIG = ExperimentConfig()
