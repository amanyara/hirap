# HiRAP

**Retrieval as Planning: Hierarchical Reinforcement Learning for Adaptive RAG under Resource Constraints**

## Overview

HiRAP models RAG as a Constrained Hierarchical MDP with:

- **Cognitive State Tracker** — estimates epistemic uncertainty ($u_t$), evidence consistency ($\phi_t$), and remaining budget ($b_t$)
- **Meta-Policy** ($\pi_h$) — selects strategy from `{direct, single, multi_hop, decompose}`
- **Tactical Policy** ($\pi_l$) — executes actions: `{rewrite, retrieve, compress, resolve, generate, stop}`
- **Lagrangian Constrained Training** — optimizes multi-objective reward under retrieval/latency/token constraints

## Installation

```bash
pip install -e .
```

## Project Structure

```
hirap/
├── pyproject.toml
├── configs/
│   ├── default.yaml           # All hyperparameters
│   ├── ds_zero2.json          # DeepSpeed ZeRO-2
│   └── ds_zero3_offload.json  # DeepSpeed ZeRO-3 (for 72B inference)
├── src/hirap/
│   ├── models/
│   │   ├── state_tracker.py   # Cognitive state: u_t, φ_t, b_t
│   │   ├── policy.py          # Hierarchical policy (meta + tactical)
│   │   ├── reward.py          # Multi-objective reward + Lagrangian
│   │   └── episode.py         # Episode runner
│   ├── retrieval/
│   │   ├── environment.py     # Dense + web retrieval
│   │   └── serve.py           # BGE FAISS server (FastAPI)
│   ├── training/
│   │   ├── generate_sft_data.py  # Phase 1a: 72B teacher distillation
│   │   ├── sft_train.py          # Phase 1b: SFT fine-tuning
│   │   └── grpo_train.py         # Phase 2: GRPO constrained RL
│   ├── evaluation/
│   │   └── evaluate.py        # Benchmark evaluation (8 datasets)
│   ├── data/
│   │   └── download_datasets.py
│   └── utils/
│       ├── metrics.py         # EM, F1, ROUGE-L
│       └── config.py
├── scripts/                   # PaddleCloud job submission
│   ├── submit.sh
│   ├── run.sh
│   ├── prepare_data.sh
│   ├── train_sft_data.sh
│   ├── train_sft.sh
│   ├── train_rl.sh
│   └── train_eval.sh
└── tests/
```

## Reproduction Steps

### 1. Data Preparation (local, no GPU)

```bash
# Download evaluation datasets
hirap-data --output_dir data/eval --prepare_train

# Build FAISS index (CPU)
python -m hirap.retrieval.environment --build_index \
    --corpus data/corpus/passages.jsonl \
    --output data/index/faiss.index
```

### 2. Phase 1a — Teacher Trajectory Generation (4×A100, ~1–2 days)

```bash
# Submit to PaddleCloud
bash scripts/submit.sh sft_data
```

Uses Qwen-2.5-72B-Instruct to generate 76K trajectories (50K kept after filtering).

### 3. Phase 1b — SFT Training (8×A100, ~12h)

```bash
bash scripts/submit.sh sft
```

Fine-tunes Qwen-2.5-7B-Instruct on 50K trajectories. 3 epochs, batch 128, lr 2e-5.

### 4. Phase 2 — Constrained RL (8×A100, ~3–5 days)

```bash
bash scripts/submit.sh rl
```

GRPO with Lagrangian constraints. 2000 iterations, group size 8, rollout batch 64.

### 5. Evaluation

```bash
bash scripts/submit.sh eval
```

Evaluates on NQ, TriviaQA, HotpotQA, MuSiQue, 2WikiMHQA, FRAMES, Bamboogle, FreshQA.

## Key Hyperparameters

| Parameter | Value |
|-----------|-------|
| Base model | Qwen-2.5-7B-Instruct |
| Teacher model | Qwen-2.5-72B-Instruct |
| SFT data | 50K trajectories |
| SFT epochs | 3 |
| RL iterations | 2000 |
| GRPO group size | 8 |
| Retrieval budget $B$ | 5 |
| Reward weights $(w_c, w_f, w_p)$ | (0.5, 0.3, 0.2) |
| Uncertainty samples $M$ | 3 |
| NLI model | DeBERTa-v3-large |
| Dense retriever | BGE-large-en-v1.5 |

## Citation

```bibtex
@inproceedings{hirap2025,
  title={Retrieval as Planning: Hierarchical Reinforcement Learning for Adaptive RAG under Resource Constraints},
  author={Anonymous},
  booktitle={EMNLP},
  year={2025}
}
```
