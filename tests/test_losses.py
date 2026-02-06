"""Tests for DPO loss functions."""

import torch
import pytest

from src.training.losses import (
    sigmoid_dpo_loss,
    orpo_loss,
    simpo_loss,
    hinge_dpo_loss,
    ipo_loss,
)


@pytest.fixture
def logps():
    """Sample log-probabilities for testing."""
    return {
        "policy_chosen": torch.tensor([-1.0, -0.5, -0.8]),
        "policy_rejected": torch.tensor([-2.0, -1.5, -1.8]),
        "ref_chosen": torch.tensor([-1.2, -0.7, -1.0]),
        "ref_rejected": torch.tensor([-2.2, -1.7, -2.0]),
    }


def test_sigmoid_dpo_loss_shape(logps):
    losses, chosen_r, rejected_r = sigmoid_dpo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
        logps["ref_chosen"],
        logps["ref_rejected"],
    )
    assert losses.shape == (3,)
    assert chosen_r.shape == (3,)
    assert rejected_r.shape == (3,)


def test_sigmoid_dpo_loss_positive(logps):
    """DPO loss should be non-negative."""
    losses, _, _ = sigmoid_dpo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
        logps["ref_chosen"],
        logps["ref_rejected"],
    )
    assert (losses >= 0).all()


def test_sigmoid_dpo_chosen_reward_higher(logps):
    """When policy prefers chosen more than reference does, chosen reward > rejected."""
    _, chosen_r, rejected_r = sigmoid_dpo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
        logps["ref_chosen"],
        logps["ref_rejected"],
    )
    assert (chosen_r > rejected_r).all()


def test_orpo_loss_shape(logps):
    losses, chosen_r, rejected_r = orpo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
    )
    assert losses.shape == (3,)


def test_simpo_loss_shape(logps):
    losses, chosen_r, rejected_r = simpo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
    )
    assert losses.shape == (3,)


def test_hinge_loss_shape(logps):
    losses, _, _ = hinge_dpo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
        logps["ref_chosen"],
        logps["ref_rejected"],
    )
    assert losses.shape == (3,)


def test_ipo_loss_shape(logps):
    losses, _, _ = ipo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
        logps["ref_chosen"],
        logps["ref_rejected"],
    )
    assert losses.shape == (3,)


def test_label_smoothing_changes_loss(logps):
    """Label smoothing should produce a different loss value."""
    loss_no_smooth, _, _ = sigmoid_dpo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
        logps["ref_chosen"],
        logps["ref_rejected"],
        label_smoothing=0.0,
    )
    loss_smooth, _, _ = sigmoid_dpo_loss(
        logps["policy_chosen"],
        logps["policy_rejected"],
        logps["ref_chosen"],
        logps["ref_rejected"],
        label_smoothing=0.1,
    )
    assert not torch.allclose(loss_no_smooth, loss_smooth)
