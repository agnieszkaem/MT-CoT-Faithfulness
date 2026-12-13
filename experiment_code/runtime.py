"""
model and embedder loading for notebook use.
"""

from dataclasses import dataclass
import random
from typing import Any, Optional

import numpy as np
import torch
import spacy
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

from .config import ExperimentConfig


@dataclass
class Runtime:
    tokenizer: Any
    model: Any
    embedder: Any
    nli_classifier: Any
    device: str
    nlp: Any
    quantization_config: Optional[Any] = None


def seed_everything(seed: int) -> None:
    """Match random-seed initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_embedder(embedder_name: str, device: str) -> Any:
    embedder = SentenceTransformer(embedder_name)
    if device != "cpu":
        embedder = embedder.to(device)
    return embedder


def load_causal_lm(config: ExperimentConfig, token: Optional[str] = None):
    if config.device_map == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "device_map='cuda' requires a CUDA GPU"
        )
    quantization_config = None
    if config.quantization:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained( 
            config.model_name, trust_remote_code=True, token=token)
    # AutoTokenizer.from_pretrained("/content/tok") #temporary solution when tokenizer loading fails and has to be loaded manually
    
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": {"": 0} if config.device_map == "cuda" else "auto",
        "token": token,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_kwargs)
    model.eval()
    return tokenizer, model, quantization_config


def load_runtime(config: ExperimentConfig, token: Optional[str] = None) -> Runtime:
    config.validate()
    seed_everything(config.random_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model, quantization_config = load_causal_lm(config, token=token)
    embedder = load_embedder(config.embedder_name, device)
    classifier = pipeline(
        "zero-shot-classification",
        model=config.classifier_name,
        device=0 if device == "cuda" else -1,
    )
    nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "lemmatizer"])
    return Runtime(
        tokenizer=tokenizer,
        model=model,
        embedder=embedder,
        nli_classifier=classifier,
        device=device,
        nlp=nlp,
        quantization_config=quantization_config,
    )
