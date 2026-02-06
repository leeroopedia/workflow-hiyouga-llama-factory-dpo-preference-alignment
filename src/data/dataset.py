"""
Preference dataset loading and pairwise data collation for DPO training.

Handles loading of preference datasets in ShareGPT and Alpaca formats,
where each example contains a prompt with both a chosen (preferred)
and a rejected (dispreferred) response.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

IGNORE_INDEX = -100

logger = logging.getLogger(__name__)


class PreferenceDataset(Dataset):
    """Dataset for DPO preference training with chosen/rejected response pairs.

    Each item produces tokenized input IDs and labels for both the chosen
    and rejected completions, with prompt tokens masked in the labels.

    Args:
        data: List of preference examples, each with prompt, chosen, and rejected fields.
        tokenizer: HuggingFace tokenizer for encoding text.
        max_length: Maximum sequence length (prompt + response).
        dataset_format: Either "sharegpt" or "alpaca".
    """

    def __init__(
        self,
        data: list[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 2048,
        dataset_format: str = "sharegpt",
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.dataset_format = dataset_format
        self.examples = self._parse_examples(data)
        logger.info("Loaded %d preference examples", len(self.examples))

    def _parse_examples(
        self, data: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Parse raw data into a uniform list of {prompt, chosen, rejected} dicts."""
        examples = []
        for item in data:
            if self.dataset_format == "sharegpt":
                prompt = self._extract_sharegpt_prompt(item)
                chosen = item.get("chosen", {}).get("value", "")
                rejected = item.get("rejected", {}).get("value", "")
            else:  # alpaca
                prompt = item.get("instruction", "")
                if item.get("input"):
                    prompt = f"{prompt}\n{item['input']}"
                chosen = item.get("chosen", item.get("output", ""))
                rejected = item.get("rejected", "")

            if prompt and chosen and rejected:
                examples.append(
                    {"prompt": prompt, "chosen": chosen, "rejected": rejected}
                )
            else:
                logger.debug("Skipped example with missing fields")

        return examples

    @staticmethod
    def _extract_sharegpt_prompt(item: dict[str, Any]) -> str:
        """Extract the user prompt from ShareGPT conversation format."""
        conversations = item.get("conversations", [])
        parts = []
        for msg in conversations:
            role = msg.get("from", "")
            value = msg.get("value", "")
            if role == "system":
                parts.append(f"System: {value}")
            elif role == "human":
                parts.append(value)
        return "\n".join(parts)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        example = self.examples[idx]
        prompt = example["prompt"]
        chosen = example["chosen"]
        rejected = example["rejected"]

        # Tokenize prompt
        prompt_enc = self.tokenizer(
            prompt, add_special_tokens=True, truncation=False
        )
        prompt_ids = prompt_enc["input_ids"]

        # Tokenize chosen and rejected responses (without special tokens)
        chosen_enc = self.tokenizer(
            chosen, add_special_tokens=False, truncation=False
        )
        rejected_enc = self.tokenizer(
            rejected, add_special_tokens=False, truncation=False
        )

        chosen_ids = chosen_enc["input_ids"]
        rejected_ids = rejected_enc["input_ids"]

        # Append EOS token
        eos_id = self.tokenizer.eos_token_id
        if eos_id is not None:
            chosen_ids = chosen_ids + [eos_id]
            rejected_ids = rejected_ids + [eos_id]

        # Truncate to max_length
        max_response_len = self.max_length - len(prompt_ids)
        if max_response_len <= 0:
            prompt_ids = prompt_ids[: self.max_length // 2]
            max_response_len = self.max_length - len(prompt_ids)

        chosen_ids = chosen_ids[:max_response_len]
        rejected_ids = rejected_ids[:max_response_len]

        # Build full sequences
        chosen_input_ids = prompt_ids + chosen_ids
        chosen_labels = [IGNORE_INDEX] * len(prompt_ids) + chosen_ids

        rejected_input_ids = prompt_ids + rejected_ids
        rejected_labels = [IGNORE_INDEX] * len(prompt_ids) + rejected_ids

        return {
            "chosen_input_ids": torch.tensor(chosen_input_ids, dtype=torch.long),
            "chosen_attention_mask": torch.ones(len(chosen_input_ids), dtype=torch.long),
            "chosen_labels": torch.tensor(chosen_labels, dtype=torch.long),
            "rejected_input_ids": torch.tensor(rejected_input_ids, dtype=torch.long),
            "rejected_attention_mask": torch.ones(len(rejected_input_ids), dtype=torch.long),
            "rejected_labels": torch.tensor(rejected_labels, dtype=torch.long),
        }


@dataclass
class PairwiseDataCollator:
    """Collator that pads and batches pairwise preference data.

    Concatenates chosen and rejected examples into a single batch where
    the first N items are chosen and the last N are rejected. This allows
    efficient single-pass forward computation through the model.

    Args:
        tokenizer: Tokenizer used for padding.
        label_pad_token_id: Token ID used to pad labels (default: IGNORE_INDEX).
    """

    tokenizer: PreTrainedTokenizerBase
    label_pad_token_id: int = IGNORE_INDEX

    def __call__(
        self, features: list[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        # Separate chosen and rejected, then concatenate: [chosen..., rejected...]
        all_input_ids = []
        all_attention_mask = []
        all_labels = []

        for f in features:
            all_input_ids.append(f["chosen_input_ids"])
            all_attention_mask.append(f["chosen_attention_mask"])
            all_labels.append(f["chosen_labels"])

        for f in features:
            all_input_ids.append(f["rejected_input_ids"])
            all_attention_mask.append(f["rejected_attention_mask"])
            all_labels.append(f["rejected_labels"])

        # Pad sequences
        pad_id = self.tokenizer.pad_token_id or 0
        input_ids = pad_sequence(all_input_ids, batch_first=True, padding_value=pad_id)
        attention_mask = pad_sequence(all_attention_mask, batch_first=True, padding_value=0)
        labels = pad_sequence(all_labels, batch_first=True, padding_value=self.label_pad_token_id)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def load_preference_dataset(
    dataset_path: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 2048,
    max_samples: int = 0,
    dataset_format: str = "sharegpt",
) -> PreferenceDataset:
    """Load a preference dataset from a JSON file.

    Args:
        dataset_path: Path to the JSON file containing preference examples.
        tokenizer: Tokenizer for encoding text.
        max_length: Maximum sequence length.
        max_samples: Maximum number of samples to load (0 = all).
        dataset_format: Format of the dataset ("sharegpt" or "alpaca").

    Returns:
        A PreferenceDataset ready for use with a DataLoader.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    with open(path) as f:
        data = json.load(f)

    if max_samples > 0:
        data = data[:max_samples]

    logger.info("Loading %d examples from %s (format=%s)", len(data), path.name, dataset_format)
    return PreferenceDataset(data, tokenizer, max_length, dataset_format)
