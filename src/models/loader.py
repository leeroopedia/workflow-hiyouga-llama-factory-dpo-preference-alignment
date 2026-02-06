"""
Model loading utilities for DPO preference alignment.

Handles loading the policy model (with optional LoRA adapters) and
creating a frozen reference model for the DPO loss computation.
"""

import copy
import logging
from typing import Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ..utils.config import DPOConfig

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(
    config: DPOConfig,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load the policy model and tokenizer for DPO training.

    For LoRA finetuning, a PEFT adapter is injected into the base model.
    For full finetuning, the entire model is returned as-is.

    Args:
        config: DPO training configuration.

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info("Loading tokenizer from %s", config.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Determine torch dtype
    dtype = torch.bfloat16 if config.bf16 else (torch.float16 if config.fp16 else torch.float32)

    logger.info("Loading model from %s (dtype=%s)", config.model_name_or_path, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
        torch_dtype=dtype,
        device_map="auto",
    )

    # Inject LoRA adapter if configured
    if config.finetuning_type == "lora":
        logger.info(
            "Injecting LoRA adapter (rank=%d, alpha=%d, target=%s)",
            config.lora_rank,
            config.lora_alpha,
            config.lora_target,
        )
        target_modules = (
            None if config.lora_target == "all" else config.lora_target.split(",")
        )
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model, tokenizer


def create_reference_model(
    config: DPOConfig,
    policy_model: Optional[PreTrainedModel] = None,
) -> Optional[PreTrainedModel]:
    """Create a frozen reference model for DPO loss computation.

    The reference model provides baseline log-probabilities. For standard
    DPO (sigmoid, hinge, ipo), a reference model is required. For ORPO
    and SimPO, no reference model is needed.

    When using LoRA, the reference is computed by disabling the adapter
    on the policy model (no separate model needed). When using full
    finetuning, a separate frozen copy of the base model is loaded.

    Args:
        config: DPO training configuration.
        policy_model: The policy model (used for LoRA-based reference).

    Returns:
        Frozen reference model, or None for reference-free methods.
    """
    if not config.use_ref_model:
        logger.info(
            "Loss type '%s' is reference-free; skipping reference model",
            config.pref_loss,
        )
        return None

    # If a separate ref_model path is specified, load it
    if config.ref_model is not None:
        logger.info("Loading separate reference model from %s", config.ref_model)
        dtype = torch.bfloat16 if config.bf16 else (torch.float16 if config.fp16 else torch.float32)
        ref_model = AutoModelForCausalLM.from_pretrained(
            config.ref_model,
            trust_remote_code=config.trust_remote_code,
            torch_dtype=dtype,
            device_map="auto",
        )
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad = False
        return ref_model

    # For LoRA: the reference is the base model under the adapter
    # (the trainer disables the adapter to get reference logprobs)
    if config.finetuning_type == "lora":
        logger.info("Using adapter's base model as reference (LoRA mode)")
        return None

    # For full finetuning: create a frozen copy
    if policy_model is not None:
        logger.info("Creating frozen copy of policy model as reference")
        ref_model = copy.deepcopy(policy_model)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad = False
        return ref_model

    raise ValueError(
        "Full finetuning requires either a ref_model path or the policy_model "
        "to create a reference copy."
    )
