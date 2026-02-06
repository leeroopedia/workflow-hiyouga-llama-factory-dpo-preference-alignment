"""
DPO loss functions and their variants.

Implements the core preference optimization losses used to align language
models with human preferences. Each loss operates on the log-probabilities
of chosen and rejected responses under the policy and reference models.

References:
    - DPO: https://arxiv.org/abs/2305.18290
    - ORPO: https://arxiv.org/abs/2403.07691
    - SimPO: https://arxiv.org/abs/2405.14734
    - IPO: https://arxiv.org/abs/2310.12036
"""

from typing import Optional

import torch
import torch.nn.functional as F


def sigmoid_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standard DPO loss with sigmoid activation.

    Computes: -log(sigmoid(beta * (log_ratio_chosen - log_ratio_rejected)))
    where log_ratio = log(pi(y|x)) - log(pi_ref(y|x))

    Args:
        policy_chosen_logps: Log-probs of chosen responses under policy.
        policy_rejected_logps: Log-probs of rejected responses under policy.
        reference_chosen_logps: Log-probs of chosen responses under reference model.
        reference_rejected_logps: Log-probs of rejected responses under reference model.
        beta: Temperature parameter controlling KL penalty strength.
        label_smoothing: cDPO label smoothing parameter (0 to 0.5).

    Returns:
        Tuple of (losses, chosen_rewards, rejected_rewards).
    """
    chosen_logratios = policy_chosen_logps - reference_chosen_logps
    rejected_logratios = policy_rejected_logps - reference_rejected_logps
    logits = beta * (chosen_logratios - rejected_logratios)

    if label_smoothing > 0:
        # Robust cDPO: interpolate between DPO and reverse-DPO
        losses = (
            -F.logsigmoid(logits) * (1 - label_smoothing)
            - F.logsigmoid(-logits) * label_smoothing
        )
    else:
        losses = -F.logsigmoid(logits)

    chosen_rewards = beta * chosen_logratios.detach()
    rejected_rewards = beta * rejected_logratios.detach()

    return losses, chosen_rewards, rejected_rewards


def orpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ORPO (Odds Ratio Preference Optimization) loss.

    Combines SFT loss on chosen responses with an odds ratio preference
    loss. Reference-free: does not require a separate reference model.

    loss = -log(pi(y_w|x)) + beta * -log(sigmoid(log_odds))

    Args:
        policy_chosen_logps: Average log-probs of chosen responses.
        policy_rejected_logps: Average log-probs of rejected responses.
        beta: Weight for the odds ratio component.

    Returns:
        Tuple of (losses, chosen_rewards, rejected_rewards).
    """
    log_odds = (policy_chosen_logps - policy_rejected_logps) - (
        torch.log1p(-torch.exp(policy_chosen_logps))
        - torch.log1p(-torch.exp(policy_rejected_logps))
    )
    sft_loss = -policy_chosen_logps
    odds_ratio_loss = -F.logsigmoid(log_odds)
    losses = sft_loss + beta * odds_ratio_loss

    chosen_rewards = beta * policy_chosen_logps.detach()
    rejected_rewards = beta * policy_rejected_logps.detach()

    return losses, chosen_rewards, rejected_rewards


def simpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    gamma: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SimPO (Simple Preference Optimization) loss.

    Length-normalized preference optimization without a reference model.
    Uses a target reward margin gamma to calibrate the preference gap.

    loss = -log(sigmoid(beta * (chosen_logps - rejected_logps - gamma/beta)))

    Args:
        policy_chosen_logps: Length-normalized average log-probs of chosen responses.
        policy_rejected_logps: Length-normalized average log-probs of rejected responses.
        beta: Temperature parameter.
        gamma: Target reward margin.

    Returns:
        Tuple of (losses, chosen_rewards, rejected_rewards).
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    gamma_logratios = gamma / beta
    logits = pi_logratios - gamma_logratios
    losses = -F.logsigmoid(beta * logits)

    chosen_rewards = beta * policy_chosen_logps.detach()
    rejected_rewards = beta * policy_rejected_logps.detach()

    return losses, chosen_rewards, rejected_rewards


def hinge_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hinge loss variant of DPO.

    Uses a hinge (max-margin) loss instead of the sigmoid.

    Args:
        policy_chosen_logps: Log-probs of chosen responses under policy.
        policy_rejected_logps: Log-probs of rejected responses under policy.
        reference_chosen_logps: Log-probs of chosen responses under reference.
        reference_rejected_logps: Log-probs of rejected responses under reference.
        beta: Temperature parameter.

    Returns:
        Tuple of (losses, chosen_rewards, rejected_rewards).
    """
    chosen_logratios = policy_chosen_logps - reference_chosen_logps
    rejected_logratios = policy_rejected_logps - reference_rejected_logps
    logits = beta * (chosen_logratios - rejected_logratios)
    losses = torch.relu(1.0 - logits)

    chosen_rewards = beta * chosen_logratios.detach()
    rejected_rewards = beta * rejected_logratios.detach()

    return losses, chosen_rewards, rejected_rewards


def ipo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """IPO (Identity Preference Optimization) loss.

    Uses a squared loss instead of the log-sigmoid, avoiding the
    instabilities of the sigmoid for extreme log-ratio differences.

    Args:
        policy_chosen_logps: Average log-probs of chosen responses under policy.
        policy_rejected_logps: Average log-probs of rejected responses under policy.
        reference_chosen_logps: Average log-probs of chosen responses under reference.
        reference_rejected_logps: Average log-probs of rejected responses under reference.
        beta: Temperature parameter.

    Returns:
        Tuple of (losses, chosen_rewards, rejected_rewards).
    """
    chosen_logratios = policy_chosen_logps - reference_chosen_logps
    rejected_logratios = policy_rejected_logps - reference_rejected_logps
    logits = chosen_logratios - rejected_logratios
    losses = (logits - 1.0 / (2.0 * beta)) ** 2

    chosen_rewards = beta * chosen_logratios.detach()
    rejected_rewards = beta * rejected_logratios.detach()

    return losses, chosen_rewards, rejected_rewards
