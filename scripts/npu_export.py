"""Compile the Meridian.AI checkpoint for the Snapdragon X Hexagon NPU.

Produces an onnxruntime-genai bundle (``ctx.onnx`` / ``iter.onnx`` at w8a16 for the NPU,
small embedding + LM-head graphs, tokenizer, ``genai_config.json``) using Microsoft's
Windows ML CLI, whose Qwen3 recipe is why Meridian's base model is Qwen3. Run the result
with ``scripts/npu_chat.py``.

This is a one-time build step, not inference: it exports the graph and quantizes the
weights to 8-bit (a short calibration pass is part of quantization). Day-to-day use of the
model then runs on the NPU.

Usage (from an environment that has winml-cli; see docs/npu.md):

    python scripts/npu_export.py --from-hub               # latest hourly checkpoint
    python scripts/npu_export.py --checkpoint ./checkpoint
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

REPO_ID = "meridianal/FinAI"

# Files onnxruntime-genai needs; training-only files (ewc_state.pt, trainer_state.pt,
# comet keys, dataset cursor) are left behind.
INFERENCE_FILES = [
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
]

# Model families Windows ML has an NPU bundle recipe for.
SUPPORTED_MODEL_TYPES = {"qwen3"}


def download_checkpoint(dest: str) -> str:
    from huggingface_hub import snapshot_download

    print(f"[INFO] Downloading {REPO_ID}/checkpoint -> {dest}")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=dest,
        allow_patterns=[f"checkpoint/{f}" for f in INFERENCE_FILES],
        token=os.getenv("HF_TOKEN"),
        max_workers=2,
    )
    return os.path.join(dest, "checkpoint")


def stage_checkpoint(src: str, staging: str) -> None:
    """Copy just the inference files into a clean folder for the exporter."""
    cfg_path = os.path.join(src, "config.json")
    if not os.path.exists(cfg_path) or not os.path.exists(os.path.join(src, "model.safetensors")):
        sys.exit(f"[FAIL] {src} has no config.json / model.safetensors")
    with open(cfg_path) as f:
        model_type = json.load(f).get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        sys.exit(
            f"[FAIL] Checkpoint model_type is {model_type!r}; Windows ML's NPU bundle recipe "
            f"supports {sorted(SUPPORTED_MODEL_TYPES)}. A Qwen2.5 checkpoint (from before "
            "v1.1.0) cannot be compiled; wait for the first Qwen3 training run to land."
        )
    if os.path.exists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    for name in INFERENCE_FILES:
        if os.path.exists(os.path.join(src, name)):
            shutil.copy2(os.path.join(src, name), os.path.join(staging, name))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--checkpoint", default="./checkpoint", help="local checkpoint folder")
    src.add_argument("--from-hub", action="store_true", help=f"pull the latest from {REPO_ID}")
    ap.add_argument("--out", default="./npu_bundle", help="output bundle directory")
    ap.add_argument("--winml", default="winml", help="path to the winml executable")
    ap.add_argument("--rebuild", action="store_true", help="ignore cached build stages")
    args = ap.parse_args()

    checkpoint = download_checkpoint("./npu_src_download") if args.from_hub else args.checkpoint
    staging = os.path.abspath("./npu_src")
    stage_checkpoint(checkpoint, staging)

    cmd = [
        args.winml, "build",
        "-m", staging,
        "-o", os.path.abspath(args.out),
        "--export-type", "optimized",  # the onnxruntime-genai NPU bundle recipe
        "--ep", "qnn",
        "--device", "npu",
    ]  # fmt: skip
    if args.rebuild:
        cmd.append("--rebuild")
    print("[INFO] " + " ".join(cmd))
    env = dict(os.environ, WINML_TELEMETRY=os.getenv("WINML_TELEMETRY", "0"))
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        sys.exit(f"[FAIL] winml build exited with {result.returncode}")
    print(f"\n[OK] NPU bundle written to {args.out}")
    print(f"     Try it: python scripts/npu_chat.py --bundle {args.out}")


if __name__ == "__main__":
    main()
