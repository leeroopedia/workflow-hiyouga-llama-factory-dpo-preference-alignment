# DPO Preference Alignment (LLaMA-Factory Workflow)

> Align a language model with human preferences using Direct Preference Optimization — no reward model required.

## Overview

### What is this?

This workflow takes a supervised fine-tuned (SFT) language model and aligns it with human preferences. Instead of the traditional RLHF pipeline (which requires training a separate reward model and running PPO), DPO directly optimizes the model to prefer human-chosen responses over rejected ones using a simple classification-style loss.

### Why use this?

Standard RLHF with PPO is complex: it needs a reward model, careful hyperparameter tuning, and is often unstable. DPO collapses the reward modeling and policy optimization into a single training step. You provide pairs of "good" and "bad" responses to the same prompt, and DPO adjusts the model to produce outputs more like the good ones. This makes preference alignment accessible without the infrastructure overhead of full RLHF.

### When to use this?

Use this workflow when you:
- Have an SFT-tuned model that needs better alignment with human values or style preferences
- Have a dataset of paired preferences (chosen vs. rejected responses)
- Want a simpler, more stable alternative to PPO-based RLHF

**Example use cases:**
- Making a chatbot less verbose and more helpful after SFT
- Aligning a coding assistant to prefer safe, well-documented code over terse solutions
- Reducing hallucinations by teaching the model to prefer grounded responses
- Fine-tuning tone: making responses more professional, friendly, or concise

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.4+ with CUDA support (GPU strongly recommended)
- 16GB+ GPU memory for 4B parameter models with LoRA

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-hiyouga-llama-factory-dpo-preference-alignment.git
cd workflow-hiyouga-llama-factory-dpo-preference-alignment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run DPO training with the default config (sigmoid DPO loss, LoRA)
python scripts/train.py --config config/default.yaml

# Use ORPO (reference-free, no separate reference model needed)
python scripts/train.py --config config/experiments/orpo.yaml

# Override specific parameters from the command line
python scripts/train.py --config config/default.yaml \
    --model_name_or_path meta-llama/Llama-3-8B-Instruct \
    --dataset data/dpo_en_demo.json \
    --pref_beta 0.05
```

---

## Project Structure

```
workflow-hiyouga-llama-factory-dpo-preference-alignment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                 # Default DPO training config
│   └── experiments/
│       ├── orpo.yaml                # ORPO (reference-free) config
│       └── simpo.yaml               # SimPO (length-normalized) config
├── src/
│   ├── data/
│   │   └── dataset.py               # Preference dataset loading & pairwise collation
│   ├── models/
│   │   └── loader.py                # Model/tokenizer loading, reference model creation
│   ├── training/
│   │   ├── losses.py                # DPO, ORPO, SimPO, IPO, Hinge loss functions
│   │   └── trainer.py               # Training loop with metrics and checkpointing
│   └── utils/
│       ├── config.py                # YAML config loading and validation
│       └── helpers.py               # Logging, seeding, device utilities
├── scripts/
│   ├── train.py                     # Main training entry point
│   └── evaluate.py                  # Evaluate preference accuracy of a checkpoint
├── data/
│   └── dpo_en_demo.json             # Sample preference dataset (3 examples)
└── tests/
    ├── test_losses.py               # Unit tests for loss functions
    └── test_config.py               # Unit tests for configuration
```

**Why this structure?** This follows standard ML training project conventions: `config/` for experiment reproducibility, `src/` organized by responsibility (data, models, training, utils), `scripts/` as user-facing entry points, and `tests/` for validation. Experiment-specific configs live in `config/experiments/` so you can track different DPO variants without editing the default.

---

## Configuration

All training parameters are set via YAML config files. CLI arguments override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local path to SFT-tuned model | `Qwen/Qwen3-4B-Instruct-2507` |
| `stage` | Training stage (must be `dpo`) | `dpo` |
| `finetuning_type` | Method: `lora`, `full`, or `freeze` | `lora` |
| `pref_loss` | Loss variant: `sigmoid`, `orpo`, `simpo`, `ipo`, `hinge` | `sigmoid` |
| `pref_beta` | Temperature for KL penalty (higher = stronger preference) | `0.1` |
| `pref_ftx` | Auxiliary SFT loss weight on chosen responses | `0.0` |
| `simpo_gamma` | Target reward margin for SimPO | `0.5` |
| `dpo_label_smoothing` | cDPO label smoothing (0 to 0.5) | `0.0` |
| `lora_rank` | LoRA adapter rank | `8` |
| `cutoff_len` | Maximum sequence length | `2048` |
| `learning_rate` | Peak learning rate | `5e-6` |
| `num_train_epochs` | Number of training epochs | `3.0` |
| `gradient_accumulation_steps` | Gradient accumulation steps | `8` |

### Loss Variants

| Loss | Reference Model? | Description |
|------|:-:|-------------|
| `sigmoid` | Yes | Standard DPO — `-log(sigmoid(beta * (log_ratio_chosen - log_ratio_rejected)))` |
| `hinge` | Yes | Max-margin variant of DPO |
| `ipo` | Yes | Squared loss, more stable for extreme log-ratio differences |
| `orpo` | No | Combines SFT loss with odds ratio preference loss |
| `simpo` | No | Length-normalized preference optimization with reward margin |

---

## Detailed Usage

### Step-by-Step Guide

The DPO workflow consists of six steps:

1. **Configuration** — Define the training job in a YAML file specifying the SFT-tuned base model, preference dataset, loss type, and hyperparameters.

2. **Argument Parsing** — The config is loaded and validated. The loss type determines whether a reference model is needed (`sigmoid`/`hinge`/`ipo` = yes, `orpo`/`simpo` = no).

3. **Pairwise Data Loading** — Preference data (chosen/rejected pairs per prompt) is loaded and tokenized. Prompt tokens are masked in the labels so the loss only applies to response tokens.

4. **Model & Reference Model Loading** — The SFT model is loaded (with LoRA injection if configured). For standard DPO, a frozen reference model provides baseline log-probabilities. For LoRA, the reference is the base model with the adapter disabled.

5. **DPO Training** — The trainer computes log-probs for chosen and rejected sequences under both models, then optimizes the preference loss. Metrics tracked: reward accuracy, reward margin, chosen/rejected rewards.

6. **Save** — The aligned model (or LoRA adapter) is saved. It can then be used for inference or exported.

### Dataset Format

The preference dataset is a JSON array in ShareGPT format:

```json
[
  {
    "conversations": [
      {"from": "human", "value": "Your prompt here"}
    ],
    "chosen": {
      "from": "gpt",
      "value": "The preferred response"
    },
    "rejected": {
      "from": "gpt",
      "value": "The less preferred response"
    }
  }
]
```

Alpaca format is also supported (set `dataset_format: alpaca` in config).

### Evaluation

After training, evaluate preference accuracy on a held-out set:

```bash
python scripts/evaluate.py \
    --config config/default.yaml \
    --checkpoint saves/dpo/checkpoint-final \
    --dataset data/dpo_en_demo.json \
    --output eval_results.json
```

### Advanced Options

```bash
# Full-parameter DPO (no LoRA, needs more GPU memory)
python scripts/train.py --config config/default.yaml \
    --finetuning_type full

# Add auxiliary SFT loss on chosen responses
# (helps prevent forgetting the SFT objective)
python scripts/train.py --config config/default.yaml \
    --pref_ftx 0.1

# Use label smoothing for robust cDPO
python scripts/train.py --config config/default.yaml \
    --dpo_label_smoothing 0.1
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All public functions have docstrings with Args/Returns documentation.

---

## References

- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) — The source framework this workflow is derived from
- [DPO Paper](https://arxiv.org/abs/2305.18290) — Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
- [ORPO Paper](https://arxiv.org/abs/2403.07691) — Hong et al., "ORPO: Monolithic Preference Optimization without Reference Model"
- [SimPO Paper](https://arxiv.org/abs/2405.14734) — Meng et al., "SimPO: Simple Preference Optimization with a Reference-Free Reward"
- [IPO Paper](https://arxiv.org/abs/2310.12036) — Azar et al., "A General Theoretical Paradigm to Understand Learning from Human Feedback"
- [TRL Library](https://github.com/huggingface/trl) — HuggingFace's Transformer Reinforcement Learning library

---

## License

This project is licensed under the Apache License 2.0 — see the [LLaMA-Factory license](https://github.com/hiyouga/LLaMA-Factory/blob/main/LICENSE) for details.
