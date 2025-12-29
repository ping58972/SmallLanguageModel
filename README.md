# Mini-Project: Building a Small Language Model

Author: Nalongsone Danddank
Course: COMPSCI 689 Machine Learning, Fall, 2025
Instructor: Justin Domke

## Overview

This project trains a series of next-token language models, starting from a linear predictor through multilayer perceptrons, self-attention, and small transformers. Character-level experiments use Tiny Shakespeare, while word-level experiments adapt the same transformer backbone to WikiText-2 and Penn Treebank (PTB). Hyperparameter sweeps compare context length, embedding size, depth/width, attention heads, optimizers, schedulers, and batch sizes, with results logged to `report_src/` alongside plots and generated text samples.

## Dataset

- Tiny Shakespeare (~1 MB characters) at `datasets/tiny_shakespeare/` with `train.txt`, `valid.txt`, `test.txt`.
- WikiText-2 word-level corpus at `datasets/wikitext-2/` with the same split names.
- Penn Treebank word-level corpus at `datasets/ptb/` with matching split names.

## Models and Training

- Linear predictor: single embedding + linear projection (`code/linear_predictor.py`, also used inside `models.py`).
- Multilayer perceptron: 3+ layers with configurable activation, hidden size, and embeddings (`MLPLM`).
- Multi-head self-attention: single attention block with configurable heads and dimensions.
- Multi-layer transformer: configurable encoder depth, heads, and MLP ratio (`TransformerLM`).
- Hyperparameter sweeps for Tiny Shakespeare are defined in `code/hyperparams.json`. Word-level runs for PTB/WikiText-2 reuse the best Tiny Shakespeare transformer setting from `code/best_hyperparam.json`.
- Results: sweep outputs (CSV, plots, generated samples, and `best.json`) are written under `report_src/tinyshakespeare_experiments/` and `report_src/wordlevel_modeling/{ptb,wikitext-2}/`.

## Project Structure

- `code/`: training code, model definitions, data loader (`dataset.py`), utilities, and experiment drivers.
- `code/run_me.py`: orchestrates all experiments (linear baseline, Tiny Shakespeare sweeps, PTB and WikiText-2 transformer runs).
- `report_src/`: saved plots, CSVs, best hyperparameters, and generated text for each dataset.
- `datasets/`: local copies of Tiny Shakespeare, PTB, and WikiText-2 splits (no download script required).

## How to Compile and Run

1) Environment
   - Tested with Python 3.13.7.
   - Install deps: `pip install torch matplotlib`. GPU is auto-detected if available.
2) Run everything (all experiments + reports)
   - From repo root: `python code/run_me.py`
   - Outputs land in `report_src/` under the respective dataset subfolders.
3) Character-level Tiny Shakespeare sweeps only
   - `python code/tinyshakespeare_experiments.pyß`
   - Uses hyperparameters in `code/hyperparams.json`; saves plots/CSVs/generations to `report_src/tinyshakespeare_experiments/`.
4) Word-level PTB or WikiText-2 with best transformer HPs
   - Example PTB run:
     ```bash
     python - <<'PY'
     import wordlevel_modeling as w
     w.main(out_file_path="../report_src/wordlevel_modeling/ptb/",
            dataset_path="../datasets/ptb/",
            hps_path="best_hyperparam.json",
            prompt="the school announced that")
     PY
     ```
   - Swap `dataset_path` and `out_file_path` for WikiText-2; adjust `prompt` as desired.
5) Outputs
   - Training loss curves: `*_training_losses.png`; FLOPs vs. LL plots for each family; combined comparisons; `results.csv` for sweep logs; `hamlet_output.txt` or prompt-based generations per best model.

## Python Version and Environment

- Python: 3.13.7
- Key packages: `torch`, `matplotlib` (plus Python standard library dependencies listed in the scripts).
- Hardware: CPU/GPU both supported; CUDA is used automatically when available.
