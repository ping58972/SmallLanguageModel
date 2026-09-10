# Small Language Models: Architecture and Compute Experiments

> Coursework project for COMPSCI 689: Machine Learning (Fall 2025). This repository is a portfolio-friendly, reproducible record of the implementation and saved experiment artifacts. It contains no course handout or submitted report PDF.

## Why this project matters

Small language models are a useful way to study the trade-off between model capacity and training cost. This project implements four increasingly expressive next-token predictors, sweeps their hyperparameters, and records training curves, held-out metrics, approximate compute, and generated continuations.

The work moves from a per-token linear baseline to nonlinear MLP, self-attention, and Transformer models:

`token IDs -> token/position embeddings -> model backbone -> vocabulary logits`

For one position, the model produces logits `z` over a vocabulary of size `V`; the next-token probability is

`p(y = i | context) = exp(z_i) / sum_j exp(z_j)`.

Training minimizes average cross-entropy (negative log-likelihood):

`L = -(1/N) * sum_(n=1)^N log p(y_n | context_n)`.

Therefore, lower values are better. In the saved CSV files, the column named `test_ll` is this mean cross-entropy quantity; the original plot filenames and labels retain the assignment wording "log-likelihood."

## Implemented models

| Family | Implementation | Main configurable choices |
| --- | --- | --- |
| Linear predictor | `LinearLM` | embedding dimension, context length, optimizer, learning rate, batch size |
| MLP language model | `MLPLM` | embedding/hidden dimensions, 3+ layers, ReLU or GELU activation |
| Multi-head self-attention | `SelfAttentionLM` | embedding dimension, number of heads, context length |
| Multi-layer Transformer | `TransformerLM` | embedding dimension, encoder-block count, heads, MLP ratio |

All models output a tensor of logits with shape `(B, T, V)`, where `B` is batch size, `T` is context length, and `V` is vocabulary size. `train.py` applies cross-entropy to the flattened `(B*T, V)` logits and targets, then updates parameters with Adam or momentum SGD. CUDA is selected automatically when PyTorch detects it.

## Assignment deliverables mapped to repository evidence

### Tiny Shakespeare experiments

The character-level Tiny Shakespeare workflow sweeps each of the four model families. Its configuration is versioned in [`code/hyperparams.json`](code/hyperparams.json), and the experiment driver records:

- best observed configuration in [`report_src/tinyshakespeare_experiments/best.json`](report_src/tinyshakespeare_experiments/best.json);
- training-loss curves in `*_training_losses.png`;
- held-out metric vs. multiple hyperparameter settings, for example [`linear_ll_vs_3hps.png`](report_src/tinyshakespeare_experiments/linear_ll_vs_3hps.png), [`mlp_ll_vs_3hps.png`](report_src/tinyshakespeare_experiments/mlp_ll_vs_3hps.png), [`attention_ll_vs_3hps.png`](report_src/tinyshakespeare_experiments/attention_ll_vs_3hps.png), and [`transformer_ll_vs_4hps.png`](report_src/tinyshakespeare_experiments/transformer_ll_vs_4hps.png);
- held-out metric vs. approximate training FLOPs for every family and the combined [`all_lls_vs_flops.png`](report_src/tinyshakespeare_experiments/all_lls_vs_flops.png);
- a 100-character `HAMLET:` continuation in [`hamlet_output.txt`](report_src/tinyshakespeare_experiments/hamlet_output.txt); and
- per-run hyperparameters, losses, metric, compute estimate, elapsed time, and sample text in [`results.csv`](report_src/tinyshakespeare_experiments/results.csv).

The selected Tiny Shakespeare model is a Transformer with embedding size 64, 3 encoder layers, 4 attention heads, MLP ratio 4, context length 64, Adam (`lr=0.003`), cosine scheduling, and batch size 32. The saved best metric is `0.030887` under the repository's mean-cross-entropy convention.

### PTB and WikiText-2 runs

[`code/best_hyperparam.json`](code/best_hyperparam.json) defines the selected Transformer used by [`code/wordlevel_modeling.py`](code/wordlevel_modeling.py) for the two additional corpora. Saved artifacts include a loss curve, metric-vs-FLOPs plot, result CSV, best-configuration JSON, and requested-prompt continuation for each dataset:

- PTB: [`report_src/wordlevel_modeling/ptb/`](report_src/wordlevel_modeling/ptb/), prompt `the school announced that`
- WikiText-2: [`report_src/wordlevel_modeling/wikitext-2/`](report_src/wordlevel_modeling/wikitext-2/), prompt `The history of machine learning begins`

## Repository guide

| Path | Purpose |
| --- | --- |
| [`code/dataset.py`](code/dataset.py) | Reads `train.txt`, `valid.txt`, and `test.txt`; builds token-ID mappings and fixed-length next-token windows. |
| [`code/models.py`](code/models.py) | Canonical implementations of the four PyTorch model families. |
| [`code/train.py`](code/train.py) | Device selection, Adam/SGD construction, constant/cosine scheduling, training, evaluation, and autoregressive sampling. |
| [`code/utils.py`](code/utils.py) | CSV logging, approximate FLOPs estimator, and plotting helpers. |
| [`code/tinyshakespeare_experiments.py`](code/tinyshakespeare_experiments.py) | Runs the complete four-family Tiny Shakespeare sweep and writes figures/results. |
| [`code/wordlevel_modeling.py`](code/wordlevel_modeling.py) | Runs the selected Transformer configuration on PTB and WikiText-2 directories. |
| [`code/linear_predictor.py`](code/linear_predictor.py) | Standalone original linear-baseline experiment. |
| [`code/run_me.py`](code/run_me.py) | Recreates the full experiment sequence. |
| [`code/HW6.ipynb`](code/HW6.ipynb) | Notebook companion. |
| [`datasets/`](datasets/) | Versioned Tiny Shakespeare, PTB, and WikiText-2 text splits. |
| [`report_src/`](report_src/) | Versioned figures, CSV measurements, selected configurations, and generated samples. |

## Setup

Tested locally with Python 3.13 and PyTorch. Python 3.10+ is recommended; select the PyTorch wheel appropriate for your CPU, CUDA, or Apple Silicon environment from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/ping58972/SmallLanguageModel.git
cd SmallLanguageModel

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch matplotlib
```

## Run the experiments

Run commands from `code/`. The scripts use paths relative to that directory.

```bash
cd code

# All experiments: linear baseline, Tiny Shakespeare sweeps, then PTB and WikiText-2
python run_me.py

# Tiny Shakespeare four-family sweep only
python tinyshakespeare_experiments.py

# Standalone linear baseline only
python linear_predictor.py
```

The full run retrains every configured sweep and can take substantial time, particularly on CPU. It writes or overwrites figures and CSVs under `report_src/`. To change an experiment responsibly, edit `hyperparams.json` for Tiny Shakespeare or `best_hyperparam.json` for the PTB/WikiText-2 Transformer run, then record the revised configuration alongside the resulting artifacts.

### Reproducibility and compute estimate

Each run logs its hyperparameters, last loss at every epoch, wall-clock duration, held-out metric, and generated text. The repository's FLOPs proxy is

`F_approx = P * T`,

where `P` is the number of trainable parameters and `T` is the context length. For example, a model with `P = 172,786` and `T = 64` logs `F_approx = 172,786 * 64 = 11,058,304`. This is a relative parameter-context proxy, not a hardware-accurate total training-FLOPs count; it intentionally omits batch count, epochs, forward/backward multipliers, and attention's sequence-length-squared operations.

## Scope and interpretation notes

- The Tiny Shakespeare experiments are character-level, as required for the initial models.
- The PTB and WikiText-2 directories are included and the corresponding experiment artifacts are preserved. However, the shared current loader maps individual characters for every dataset; it does not yet split PTB or WikiText-2 into word tokens. The saved continuations should therefore be interpreted as character-level baselines on those corpora, not as a completed word-tokenized evaluation.
- `SelfAttentionLM` and `TransformerLM` currently use PyTorch attention modules without an explicit causal mask. A strict autoregressive language-model extension should add a causal attention mask before using these results as final benchmark claims.
- Saved figures are reproducible outputs from the current code. The README distinguishes their recorded measurements from a claim of state-of-the-art language-model quality.

## Resume-ready summary

Built a PyTorch small-language-model experimentation framework with linear, MLP, multi-head-attention, and Transformer baselines; automated hyperparameter sweeps, CUDA-aware training, loss/compute visualization, CSV experiment tracking, and prompt-conditioned generation across Tiny Shakespeare, PTB, and WikiText-2 text corpora.

## License and attribution

This repository contains coursework implementation and locally stored dataset splits. Respect the originating dataset licenses and course policies when reusing the materials. The assignment handout and report submission are deliberately not included in this public repository.

## Skills and technologies demonstrated

- Python and PyTorch model implementation.
- Character-level and corpus-based language-model experimentation.
- Linear, MLP, self-attention, and Transformer architecture design.
- Token/position embeddings, vocabulary logits, autoregressive sampling, and cross-entropy evaluation.
- Hyperparameter sweeps across embedding size, depth, attention heads, context length, optimizers, learning rates, and batch size.
- Adam, momentum SGD, constant/cosine scheduling, CUDA-aware device selection, and approximate compute analysis.
- Reproducible experiment drivers, CSV logging, plots, saved configurations, notebooks, and generated text artifacts.
- Software-engineering practices including modular Python files, command-line execution, virtual environments, and evidence-based interpretation of limitations.
