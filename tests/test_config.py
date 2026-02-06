"""Tests for configuration loading and validation."""

import pytest
import tempfile
from pathlib import Path

import yaml

from src.utils.config import DPOConfig, load_config


def test_default_config():
    config = DPOConfig()
    assert config.stage == "dpo"
    assert config.pref_beta == 0.1
    assert config.pref_loss == "sigmoid"
    assert config.lora_alpha == 16  # 2 * lora_rank(8)


def test_use_ref_model_sigmoid():
    config = DPOConfig(pref_loss="sigmoid")
    assert config.use_ref_model is True


def test_use_ref_model_orpo():
    config = DPOConfig(pref_loss="orpo")
    assert config.use_ref_model is False


def test_use_ref_model_simpo():
    config = DPOConfig(pref_loss="simpo")
    assert config.use_ref_model is False


def test_invalid_stage():
    with pytest.raises(ValueError, match="Stage must be 'dpo'"):
        DPOConfig(stage="sft")


def test_invalid_loss():
    with pytest.raises(ValueError, match="Unsupported pref_loss"):
        DPOConfig(pref_loss="invalid")


def test_load_config_from_yaml():
    data = {
        "model_name_or_path": "test-model",
        "stage": "dpo",
        "pref_beta": 0.2,
        "pref_loss": "orpo",
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        f.flush()
        config = load_config(f.name)

    assert config.model_name_or_path == "test-model"
    assert config.pref_beta == 0.2
    assert config.pref_loss == "orpo"
    assert config.use_ref_model is False


def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")
