"""Tests for train.py's base-model detection and checkpoint retirement."""

import json
import os

import train


def _write(path, name, obj):
    with open(os.path.join(path, name), "w") as f:
        json.dump(obj, f)


def test_meta_file_wins(tmp_path):
    _write(tmp_path, "config.json", {"model_type": "qwen2"})
    _write(tmp_path, train.META_FILE, {"base_model": "Qwen/Qwen3-0.6B-Base"})
    assert train.checkpoint_base_model(str(tmp_path)) == "Qwen/Qwen3-0.6B-Base"


def test_legacy_qwen2_checkpoint_is_recognised(tmp_path):
    _write(tmp_path, "config.json", {"model_type": "qwen2"})
    assert train.checkpoint_base_model(str(tmp_path)) == "Qwen/Qwen2.5-0.5B"


def test_unknown_checkpoint_returns_none(tmp_path):
    _write(tmp_path, "config.json", {"model_type": "llama"})
    assert train.checkpoint_base_model(str(tmp_path)) is None


def test_retire_moves_base_files_but_keeps_cursor(tmp_path):
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    for name in ["model.safetensors", "config.json", "ewc_state.pt", "trainer_state.pt"]:
        (ckpt / name).write_text("x")
    _write(ckpt, "dataset_state.json", {"processed_items": 123})

    train.retire_checkpoint(str(ckpt), "Qwen/Qwen2.5-0.5B")

    retired = tmp_path / "checkpoint_retired"
    assert (retired / "model.safetensors").exists()
    assert (retired / "ewc_state.pt").exists()
    assert not (ckpt / "model.safetensors").exists()
    assert (ckpt / "dataset_state.json").exists()
