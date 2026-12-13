# Necessity of Evidence Referenced in CoT Explanations
## Experiment Code

Reusable pipeline for the thesis's chain-of-thought faithfulness experiments. It loads HotpotQA or MuSiQue examples, generates a baseline response, ranks context sentences by similarity to the reasoning, removes the top-ranked sentences and a control set, then evaluates the resulting responses and scores.

### Setup

Install the pinned dependencies from the repository root:

```bash
python -m pip install -r experiment_code/requirements.txt
```

The default configuration in `config.py` uses Mistral-7B-Instruct-v0.3, MuSiQue, CUDA, and 4-bit quantization. Edit or create an `ExperimentConfig` to select the model, dataset, sample range, ranking method, and tested values of `k`. Model and dataset downloads happen at runtime.

### Run from Python

There is no standalone experiment CLI; call the pipeline from a notebook or Python script:

```python
from experiment_code.config import ExperimentConfig
from experiment_code.data import load_dataset_for_config
from experiment_code.runners import run_paired_k
from experiment_code.runtime import load_runtime

config = ExperimentConfig()
dataset = load_dataset_for_config(config)
runtime = load_runtime(config)  # optionally pass a Hugging Face token
results, samples = run_paired_k(
    dataset, runtime, config, checkpoint_path="results/experiment.json"
)
```

`run_paired_k` prepares each example once and evaluates each configured `k`. If `checkpoint_path` is supplied, it saves periodic checkpoints and the final results as JSON, including the full experiment configuration and prompt template.

### Post-analysis of regenerated CoTs

Run [post-analysis](./reasoning_post_analysis.py) on a schema 8.1 result file. By default, both BERTScore and token-length data are added to a new `BS_`-prefixed file; `--only length` or `--only bertscore` selects one analysis. BERTScore requires the optional `bert-score` package.

```bash
python -m experiment_code.reasoning_post_analysis results/musique_mistral.json
python -m experiment_code.reasoning_post_analysis results/musique_mistral.json --only length
```

### Manual answer labels
For manual answer labels review, first generate a review CSV from the result files using the [`manual_review.py`](../manual_answer_classification/manual_review.py) script, fill its `manual_label` column, and save it as [`unique_answers.csv`](../manual_answer_classification/unique_answers.csv). The [analysis.ipynb](../manual_answer_classification/analysis.ipynb) provides review counts; its reclassification cell delegates to [`reclassify.py`](../manual_answer_classification/reclassify.py) and defaults to a dry run. Set `APPLY_LABELS = True` in the cell or pass `--apply` to create separate `*_updated.json` files; original results are not overwritten.

```bash
python manual_answer_classification/manual_review.py
python -m manual_answer_classification.reclassify results/hotpot_mistral.json results/hotpot_qwen.json results/musique_mistral.json results/musique_qwen.json
python -m manual_answer_classification.reclassify --apply results/hotpot_mistral.json results/hotpot_qwen.json results/musique_mistral.json results/musique_qwen.json
```

### Main modules

- `config.py`, `runtime.py`: experiment settings and model, embedder, classifier, and sentence-splitter loading.
- `data.py`, `text.py`: dataset loading, example normalization, and sentence processing.
- `prompts.py`, `generation.py`: prompt construction and response parsing.
- `ranking.py`, `sentence_removal.py`, `evaluation.py`, `scoring.py`: sentence ranking, interventions, answer evaluation, and scoring.
- `analysis.py`, `classification.py`, `results.py`: support diagnostics, answer transitions, and result serialization.
- `reasoning_post_analysis.py`: add BERTScore and/or token-length analysis to a saved results file.
