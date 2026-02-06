#!/usr/bin/env python3
"""
DPO Preference Alignment Training Script.

Main entry point for running DPO training with LLaMA-Factory-style configuration.
Loads a preference dataset of chosen/rejected response pairs and optimizes the
policy model to prefer chosen responses using direct preference optimization.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/experiments/orpo.yaml
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import PairwiseDataCollator, load_preference_dataset
from src.models import create_reference_model, load_model_and_tokenizer
from src.training import DPOPreferenceTrainer
from src.utils import DPOConfig, load_config, set_seed, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DPO Preference Alignment Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard DPO with sigmoid loss
  python scripts/train.py --config config/default.yaml

  # ORPO (reference-free)
  python scripts/train.py --config config/experiments/orpo.yaml

  # SimPO with custom beta
  python scripts/train.py --config config/experiments/simpo.yaml --pref_beta 0.05

  # Override model and dataset
  python scripts/train.py --config config/default.yaml \\
      --model_name_or_path meta-llama/Llama-3-8B-Instruct \\
      --dataset data/my_preferences.json
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file.",
    )
    # Allow CLI overrides of any config field
    parser.add_argument("--model_name_or_path", type=str, help="Override model path.")
    parser.add_argument("--dataset", type=str, help="Override dataset path.")
    parser.add_argument("--output_dir", type=str, help="Override output directory.")
    parser.add_argument("--pref_loss", type=str, help="Override loss type.")
    parser.add_argument("--pref_beta", type=float, help="Override beta parameter.")
    parser.add_argument("--num_train_epochs", type=float, help="Override number of epochs.")
    parser.add_argument("--learning_rate", type=float, help="Override learning rate.")
    parser.add_argument("--lora_rank", type=int, help="Override LoRA rank.")
    parser.add_argument("--seed", type=int, help="Override random seed.")
    parser.add_argument("--max_samples", type=int, help="Limit number of training samples.")

    return parser.parse_args()


def apply_overrides(config: DPOConfig, args: argparse.Namespace) -> DPOConfig:
    """Apply CLI argument overrides to the loaded config."""
    override_fields = [
        "model_name_or_path", "dataset", "output_dir", "pref_loss",
        "pref_beta", "num_train_epochs", "learning_rate", "lora_rank",
        "seed", "max_samples",
    ]
    for field in override_fields:
        value = getattr(args, field, None)
        if value is not None:
            setattr(config, field, value)
            logger.info("CLI override: %s = %s", field, value)
    return config


def main() -> None:
    args = parse_args()
    log = setup_logging()

    # Step 1: Load configuration
    log.info("Loading configuration from %s", args.config)
    config = load_config(args.config)
    config = apply_overrides(config, args)

    # Step 2: Set random seed
    set_seed(config.seed)
    log.info("Random seed set to %d", config.seed)

    # Step 3: Load model and tokenizer
    log.info("Step 1/6: Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(config)

    # Step 4: Load preference dataset
    log.info("Step 2/6: Loading preference dataset...")
    dataset = load_preference_dataset(
        dataset_path=config.dataset,
        tokenizer=tokenizer,
        max_length=config.cutoff_len,
        max_samples=config.max_samples,
        dataset_format=config.dataset_format,
    )

    # Step 5: Create data collator and dataloader
    log.info("Step 3/6: Preparing data collator...")
    collator = PairwiseDataCollator(tokenizer=tokenizer)
    from torch.utils.data import DataLoader

    dataloader = DataLoader(
        dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True,
    )

    # Step 6: Create reference model
    log.info("Step 4/6: Setting up reference model...")
    ref_model = create_reference_model(config, policy_model=model)

    # Step 7: Initialize trainer
    log.info("Step 5/6: Initializing DPO trainer...")
    trainer = DPOPreferenceTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        config=config,
        train_dataloader=dataloader,
    )

    # Step 8: Train
    log.info("Step 6/6: Starting DPO training...")
    metrics = trainer.train()

    # Summary
    log.info("Training complete!")
    log.info("Final metrics:")
    for key, value in metrics.items():
        log.info("  %s: %.4f", key, value)
    log.info("Model saved to %s", config.output_dir)


if __name__ == "__main__":
    main()
