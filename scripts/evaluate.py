#!/usr/bin/env python3
"""
Evaluate a DPO-aligned model on a preference dataset.

Computes reward accuracy (how often the model assigns higher likelihood
to chosen over rejected responses) and reward margins.

Usage:
    python scripts/evaluate.py --config config/default.yaml --checkpoint saves/dpo/checkpoint-final
    python scripts/evaluate.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import PairwiseDataCollator, load_preference_dataset
from src.models import create_reference_model, load_model_and_tokenizer
from src.training.trainer import get_batch_logps
from src.utils import DPOConfig, load_config, set_seed, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a DPO-aligned model on preference data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint to evaluate.")
    parser.add_argument("--dataset", type=str, help="Override evaluation dataset path.")
    parser.add_argument("--max_samples", type=int, default=0, help="Limit eval samples.")
    parser.add_argument("--output", type=str, default=None, help="Path to save metrics JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging()

    config = load_config(args.config)
    if args.checkpoint:
        config.model_name_or_path = args.checkpoint
    if args.dataset:
        config.dataset = args.dataset
    if args.max_samples:
        config.max_samples = args.max_samples

    set_seed(config.seed)

    log.info("Loading model from %s", config.model_name_or_path)
    model, tokenizer = load_model_and_tokenizer(config)
    model.eval()

    log.info("Loading evaluation dataset from %s", config.dataset)
    dataset = load_preference_dataset(
        dataset_path=config.dataset,
        tokenizer=tokenizer,
        max_length=config.cutoff_len,
        max_samples=config.max_samples,
        dataset_format=config.dataset_format,
    )

    collator = PairwiseDataCollator(tokenizer=tokenizer)
    from torch.utils.data import DataLoader

    dataloader = DataLoader(
        dataset, batch_size=1, shuffle=False, collate_fn=collator
    )

    device = next(model.parameters()).device
    total_correct = 0
    total_examples = 0
    all_margins = []

    log.info("Running evaluation...")
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                use_cache=False,
            )
            logits = outputs.logits.float()
            all_logps, _ = get_batch_logps(logits, labels, average=True)

            batch_size = input_ids.size(0) // 2
            chosen_logps = all_logps[:batch_size]
            rejected_logps = all_logps[batch_size:]

            margin = (chosen_logps - rejected_logps).mean().item()
            correct = (chosen_logps > rejected_logps).sum().item()

            total_correct += correct
            total_examples += batch_size
            all_margins.append(margin)

    accuracy = total_correct / max(total_examples, 1)
    avg_margin = sum(all_margins) / max(len(all_margins), 1)

    metrics = {
        "accuracy": accuracy,
        "average_margin": avg_margin,
        "total_examples": total_examples,
        "total_correct": total_correct,
    }

    log.info("Evaluation results:")
    log.info("  Accuracy: %.4f (%d/%d)", accuracy, total_correct, total_examples)
    log.info("  Average margin: %.4f", avg_margin)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)
        log.info("Metrics saved to %s", args.output)


if __name__ == "__main__":
    main()
