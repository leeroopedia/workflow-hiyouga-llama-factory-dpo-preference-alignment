"""
DPO Preference Trainer.

Orchestrates the DPO training loop: computes log-probabilities for
chosen and rejected responses under both the policy and reference models,
then optimizes the preference loss to increase the gap between them.

This is a simplified, standalone implementation inspired by the
CustomDPOTrainer in LLaMA-Factory and TRL's DPOTrainer.
"""

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase, get_scheduler

from ..data.dataset import IGNORE_INDEX
from ..utils.config import DPOConfig
from .losses import (
    hinge_dpo_loss,
    ipo_loss,
    orpo_loss,
    sigmoid_dpo_loss,
    simpo_loss,
)

logger = logging.getLogger(__name__)


def get_batch_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence log-probabilities from model logits.

    Args:
        logits: Model output logits of shape (batch, seq_len, vocab).
        labels: Token IDs with IGNORE_INDEX for masked positions.
        average: If True, return average log-prob per token instead of sum.

    Returns:
        Tuple of (log_probs, valid_lengths) where log_probs has shape (batch,).
    """
    # Shift so that token n predicts token n+1
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    # Compute per-token log probs
    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(
        log_probs, dim=2, index=shift_labels.unsqueeze(2).clamp(min=0)
    ).squeeze(2)

    # Mask out ignored positions
    mask = shift_labels != IGNORE_INDEX
    per_token_logps = per_token_logps * mask

    valid_length = mask.sum(dim=-1)

    if average:
        return per_token_logps.sum(dim=-1) / valid_length.clamp(min=1), valid_length
    return per_token_logps.sum(dim=-1), valid_length


class DPOPreferenceTrainer:
    """Trainer for DPO preference alignment.

    Manages the training loop, loss computation, reference model handling,
    checkpointing, and metric logging.

    Args:
        model: The policy model to be optimized.
        ref_model: Frozen reference model (None for reference-free methods or LoRA).
        tokenizer: Tokenizer (used for saving).
        config: DPO training configuration.
        train_dataloader: DataLoader for preference training data.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        ref_model: Optional[PreTrainedModel],
        tokenizer: PreTrainedTokenizerBase,
        config: DPOConfig,
        train_dataloader: DataLoader,
    ) -> None:
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.config = config
        self.train_dataloader = train_dataloader
        self.device = next(model.parameters()).device

        # Freeze reference model
        if self.ref_model is not None:
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad = False

        # Select loss function
        self.loss_fn = self._get_loss_fn()

    def _get_loss_fn(self):
        """Return the appropriate loss function based on config."""
        loss_map = {
            "sigmoid": sigmoid_dpo_loss,
            "hinge": hinge_dpo_loss,
            "ipo": ipo_loss,
            "orpo": orpo_loss,
            "simpo": simpo_loss,
        }
        fn = loss_map.get(self.config.pref_loss)
        if fn is None:
            raise ValueError(f"Unknown loss type: {self.config.pref_loss}")
        return fn

    def _compute_logps(
        self,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a forward pass and extract chosen/rejected log-probabilities.

        The batch is structured as [chosen_0, ..., chosen_N, rejected_0, ..., rejected_N],
        so we split at the midpoint.
        """
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )
        logits = outputs.logits.float()

        average = self.config.pref_loss in ("ipo", "orpo", "simpo")
        all_logps, valid_length = get_batch_logps(logits, labels, average=average)

        batch_size = input_ids.size(0) // 2
        chosen_logps = all_logps[:batch_size]
        rejected_logps = all_logps[batch_size:]
        return chosen_logps, rejected_logps

    def _compute_reference_logps(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute log-probabilities under the reference model."""
        if not self.config.use_ref_model:
            return None, None

        if self.ref_model is not None:
            ref_model = self.ref_model
            context = nullcontext()
        else:
            # LoRA mode: disable adapter to get base model logprobs
            ref_model = self.model
            context = self.model.disable_adapter()

        with torch.no_grad(), context:
            ref_chosen_logps, ref_rejected_logps = self._compute_logps(
                ref_model, input_ids, attention_mask, labels
            )
        return ref_chosen_logps, ref_rejected_logps

    def _compute_loss(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the DPO loss and tracking metrics for a single batch."""
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)

        # Policy forward pass
        policy_chosen_logps, policy_rejected_logps = self._compute_logps(
            self.model, input_ids, attention_mask, labels
        )

        # Reference forward pass
        ref_chosen_logps, ref_rejected_logps = self._compute_reference_logps(
            input_ids, attention_mask, labels
        )

        # Compute loss
        if self.config.pref_loss in ("orpo", "simpo"):
            kwargs = {"beta": self.config.pref_beta}
            if self.config.pref_loss == "simpo":
                kwargs["gamma"] = self.config.simpo_gamma
            losses, chosen_rewards, rejected_rewards = self.loss_fn(
                policy_chosen_logps, policy_rejected_logps, **kwargs
            )
        else:
            losses, chosen_rewards, rejected_rewards = self.loss_fn(
                policy_chosen_logps,
                policy_rejected_logps,
                ref_chosen_logps,
                ref_rejected_logps,
                beta=self.config.pref_beta,
                **({"label_smoothing": self.config.dpo_label_smoothing}
                   if self.config.pref_loss == "sigmoid" else {}),
            )

        # Optional auxiliary SFT loss on chosen responses
        loss = losses.mean()
        if self.config.pref_ftx > 0:
            batch_size = input_ids.size(0) // 2
            chosen_logps_avg = policy_chosen_logps
            if self.config.pref_loss not in ("ipo", "orpo", "simpo"):
                # Re-compute average for the SFT loss
                outputs = self.model(
                    input_ids=input_ids[:batch_size],
                    attention_mask=attention_mask[:batch_size],
                    return_dict=True,
                    use_cache=False,
                )
                chosen_logps_avg, _ = get_batch_logps(
                    outputs.logits.float(), labels[:batch_size], average=True
                )
            sft_loss = -chosen_logps_avg.mean()
            loss = loss + self.config.pref_ftx * sft_loss

        # Metrics
        accuracy = (chosen_rewards > rejected_rewards).float().mean().item()
        metrics = {
            "loss": loss.item(),
            "rewards/chosen": chosen_rewards.mean().item(),
            "rewards/rejected": rejected_rewards.mean().item(),
            "rewards/accuracy": accuracy,
            "rewards/margin": (chosen_rewards - rejected_rewards).mean().item(),
        }

        return loss, metrics

    def train(self) -> dict[str, float]:
        """Run the full DPO training loop.

        Returns:
            Dictionary of aggregated training metrics.
        """
        config = self.config
        total_steps = (
            len(self.train_dataloader)
            * int(config.num_train_epochs)
            // config.gradient_accumulation_steps
        )

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=config.learning_rate,
        )
        scheduler = get_scheduler(
            config.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=int(total_steps * config.warmup_ratio),
            num_training_steps=total_steps,
        )

        self.model.train()
        global_step = 0
        accumulated_loss = 0.0
        all_metrics: dict[str, list[float]] = {
            "loss": [],
            "rewards/chosen": [],
            "rewards/rejected": [],
            "rewards/accuracy": [],
            "rewards/margin": [],
        }

        logger.info("Starting DPO training")
        logger.info("  Loss type: %s", config.pref_loss)
        logger.info("  Beta: %.4f", config.pref_beta)
        logger.info("  Epochs: %.1f", config.num_train_epochs)
        logger.info("  Batch size: %d", config.per_device_train_batch_size)
        logger.info("  Gradient accumulation: %d", config.gradient_accumulation_steps)
        logger.info("  Total optimization steps: %d", total_steps)
        logger.info("  Reference model: %s", "yes" if config.use_ref_model else "no (reference-free)")

        for epoch in range(int(config.num_train_epochs)):
            logger.info("Epoch %d/%d", epoch + 1, int(config.num_train_epochs))

            for step, batch in enumerate(self.train_dataloader):
                loss, metrics = self._compute_loss(batch)
                loss = loss / config.gradient_accumulation_steps
                loss.backward()
                accumulated_loss += loss.item()

                for k, v in metrics.items():
                    all_metrics[k].append(v)

                if (step + 1) % config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % config.logging_steps == 0:
                        avg_loss = accumulated_loss / config.logging_steps
                        logger.info(
                            "Step %d/%d | loss=%.4f | accuracy=%.4f | margin=%.4f | lr=%.2e",
                            global_step,
                            total_steps,
                            avg_loss,
                            metrics["rewards/accuracy"],
                            metrics["rewards/margin"],
                            scheduler.get_last_lr()[0],
                        )
                        accumulated_loss = 0.0

                    if config.save_steps > 0 and global_step % config.save_steps == 0:
                        self._save_checkpoint(global_step)

        # Final save
        self._save_checkpoint("final")

        # Return averaged metrics
        return {k: sum(v) / len(v) if v else 0.0 for k, v in all_metrics.items()}

    def _save_checkpoint(self, step_or_label) -> None:
        """Save model checkpoint to output directory."""
        output_path = Path(self.config.output_dir) / f"checkpoint-{step_or_label}"
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info("Saving checkpoint to %s", output_path)

        # Save model
        self.model.save_pretrained(str(output_path))
        self.tokenizer.save_pretrained(str(output_path))
