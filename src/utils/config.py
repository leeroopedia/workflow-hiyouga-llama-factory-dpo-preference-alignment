"""
Configuration management for DPO preference alignment training.

Provides a structured configuration dataclass and YAML loading utilities
that mirror the LLaMA-Factory configuration system.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import yaml


@dataclass
class DPOConfig:
    """Configuration for DPO preference alignment training.

    Combines model, data, training, and DPO-specific parameters into
    a single configuration object loadable from YAML files.

    Attributes:
        model_name_or_path: HuggingFace model ID or local path to the SFT-tuned base model.
        trust_remote_code: Whether to trust remote code when loading the model.
        stage: Training stage, must be "dpo" for this workflow.
        finetuning_type: Parameter-efficient method: "lora", "full", or "freeze".
        lora_rank: Rank of LoRA adapter matrices.
        lora_alpha: Scaling factor for LoRA (default: 2 * lora_rank).
        lora_target: Comma-separated module names or "all" for all linear layers.
        lora_dropout: Dropout probability for LoRA layers.
        pref_beta: Temperature parameter (beta) for the DPO loss.
        pref_loss: DPO loss variant to use.
        pref_ftx: Weight for auxiliary SFT loss on chosen responses.
        simpo_gamma: Target reward margin for SimPO loss.
        dpo_label_smoothing: Label smoothing for robust cDPO.
        ref_model: Path to a separate reference model (None = use base model under LoRA).
        dataset: Name or path of the preference dataset.
        dataset_format: Format of the preference dataset.
        cutoff_len: Maximum sequence length for tokenization.
        max_samples: Maximum number of training samples (0 = no limit).
        output_dir: Directory for checkpoints and logs.
        num_train_epochs: Number of training epochs.
        per_device_train_batch_size: Batch size per device.
        gradient_accumulation_steps: Number of gradient accumulation steps.
        learning_rate: Peak learning rate.
        lr_scheduler_type: Learning rate scheduler type.
        warmup_ratio: Fraction of training steps for warmup.
        bf16: Whether to use bfloat16 mixed precision.
        fp16: Whether to use float16 mixed precision.
        logging_steps: Log metrics every N steps.
        save_steps: Save checkpoint every N steps.
        seed: Random seed for reproducibility.
        report_to: Logging backend (none, wandb, tensorboard).
    """

    # Model
    model_name_or_path: str = "Qwen/Qwen3-4B-Instruct-2507"
    trust_remote_code: bool = True

    # Method
    stage: str = "dpo"
    finetuning_type: Literal["lora", "full", "freeze"] = "lora"
    lora_rank: int = 8
    lora_alpha: Optional[int] = None
    lora_target: str = "all"
    lora_dropout: float = 0.0

    # DPO hyperparameters
    pref_beta: float = 0.1
    pref_loss: Literal["sigmoid", "hinge", "ipo", "orpo", "simpo"] = "sigmoid"
    pref_ftx: float = 0.0
    simpo_gamma: float = 0.5
    dpo_label_smoothing: float = 0.0
    ref_model: Optional[str] = None

    # Dataset
    dataset: str = "dpo_en_demo"
    dataset_format: Literal["sharegpt", "alpaca"] = "sharegpt"
    cutoff_len: int = 2048
    max_samples: int = 0

    # Training
    output_dir: str = "saves/dpo"
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 5e-6
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    bf16: bool = True
    fp16: bool = False
    logging_steps: int = 10
    save_steps: int = 500
    seed: int = 42
    report_to: str = "none"

    def __post_init__(self) -> None:
        if self.lora_alpha is None:
            self.lora_alpha = self.lora_rank * 2

        if self.stage != "dpo":
            raise ValueError(f"Stage must be 'dpo' for this workflow, got '{self.stage}'")

        if self.pref_loss not in ("sigmoid", "hinge", "ipo", "orpo", "simpo"):
            raise ValueError(
                f"Unsupported pref_loss '{self.pref_loss}'. "
                "Choose from: sigmoid, hinge, ipo, orpo, simpo"
            )

    @property
    def use_ref_model(self) -> bool:
        """Whether a separate reference model is required for the chosen loss type.

        ORPO and SimPO are reference-free methods; all others need a reference model
        to compute the KL divergence baseline.
        """
        return self.pref_loss not in ("orpo", "simpo")


def load_config(config_path: str) -> DPOConfig:
    """Load a DPOConfig from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A DPOConfig instance populated with values from the file.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    # Filter to only recognized fields
    valid_fields = {f.name for f in DPOConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in raw.items() if k in valid_fields}

    return DPOConfig(**filtered)
