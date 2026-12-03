"""Meridian.AI Training Script.

Orchestrates:
 1. Model initialization / checkpoint resume (or a deliberate switch to a new base model)
 2. Finance-focused data pipeline
 3. Continual training with EWC
 4. Checkpoint saving for HuggingFace upload
"""

import json
import multiprocessing
import os
import shutil
import signal
import time
import traceback

try:
    import comet_ml  # noqa: F401
except Exception:
    pass

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

from meridian.data.pipeline import create_dataloader, create_smoke_dataloader
from meridian.model import build_smoke_model
from meridian.training.trainer import MeridianTrainer, TrainingConfig

load_dotenv()

# Windows multiprocessing fix
if os.name == "nt":
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

# The base model every checkpoint descends from. Qwen3-0.6B-Base replaced Qwen2.5-0.5B in
# v1.1.0: it is markedly stronger at the same scale (MMLU 52.8 vs 47.5, GSM8K 59.6 vs 41.6
# per the Qwen3 technical report), stays a plain dense transformer (fast on CPU, unlike the
# hybrid linear-attention Qwen3.5), and is the family Windows ML can compile for the
# Snapdragon Hexagon NPU (see scripts/npu_export.py).
DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B-Base"

# Written next to the weights so a run knows which base a checkpoint came from.
META_FILE = "meridian_meta.json"

# Checkpoints saved before META_FILE existed are identified by config.json's model_type.
LEGACY_MODEL_TYPES = {"qwen2": "Qwen/Qwen2.5-0.5B"}

# Files that belong to a specific base model and must not survive a base switch.
BASE_SPECIFIC_FILES = [
    "model.safetensors",
    "pytorch_model.bin",
    "config.json",
    "generation_config.json",
    "trainer_state.pt",
    "ewc_state.pt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    META_FILE,
]


def sigterm_handler(signum, frame):
    print("\n[CRITICAL] Received SIGTERM! Triggering graceful shutdown...")
    raise KeyboardInterrupt()


signal.signal(signal.SIGTERM, sigterm_handler)


def hf_load_with_retry(build, label: str, max_attempts: int = 5):
    """Run an HF ``from_pretrained`` loader with backoff, then fall back to cache.

    HuggingFace frequently returns HTTP 429 (rate limit) to shared GitHub Actions
    IPs. ``build(offline)`` constructs the object; we retry the online path with
    exponential backoff, and as a last resort load from the local HF cache
    (``local_files_only=True``) — which succeeds whenever a previous run cached
    the base model/tokenizer.
    """
    delay = 4
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            return build(False)
        except Exception as e:  # noqa: BLE001 — we genuinely want to retry on anything
            last_err = e
            msg = str(e)
            rate = "429" in msg or "Too Many Requests" in msg or "couldn't connect" in msg
            kind = "rate-limit/connection" if rate else "error"
            print(f"  [WARN] {label} load attempt {attempt}/{max_attempts} failed ({kind}).")
            if attempt < max_attempts:
                print(f"  [INFO] Retrying {label} in {delay}s...")
                time.sleep(delay)
                delay = min(delay * 2, 60)
    try:
        print(f"  [INFO] {label}: Hub unreachable — trying local HF cache (offline)...")
        return build(True)
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] {label}: local cache fallback failed ({e}).")
        raise last_err


def checkpoint_base_model(checkpoint_path: str):
    """Return the base model id a local checkpoint descends from, or None if unknown."""
    meta_path = os.path.join(checkpoint_path, META_FILE)
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                return json.load(f).get("base_model")
        except Exception:
            pass
    cfg_path = os.path.join(checkpoint_path, "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path) as f:
                return LEGACY_MODEL_TYPES.get(json.load(f).get("model_type"))
        except Exception:
            pass
    return None


def retire_checkpoint(checkpoint_path: str, old_base: str) -> None:
    """Move a checkpoint from another base model aside so this run starts clean.

    The files go to ``<checkpoint>/../checkpoint_retired/`` locally; on the Hub the old
    weights stay in the repo's git history, so nothing is unrecoverable.
    """
    retired = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "checkpoint_retired")
    os.makedirs(retired, exist_ok=True)
    moved = []
    for name in BASE_SPECIFIC_FILES:
        src = os.path.join(checkpoint_path, name)
        if os.path.exists(src):
            shutil.move(src, os.path.join(retired, name))
            moved.append(name)
    print(f"  [SWITCH] Retired {len(moved)} files from the {old_base} checkpoint -> {retired}")


def main():
    base_model = os.getenv("BASE_MODEL", DEFAULT_BASE_MODEL)
    print("=" * 70)
    print("  MeridianAI v1.1.0 — Finance LLM continual training")
    print(f"  Base model: {base_model} | Adafactor + EWC")
    print("=" * 70)

    # FAST_MODE is for quick debugging (keeps the real model, but avoids heavy pipelines)
    if os.getenv("FAST_MODE", "0") == "1":
        os.environ.setdefault("USE_LIGHT_DATASETS", "1")
        os.environ.setdefault("MAX_STEPS", "5")
        os.environ.setdefault("BATCH_SIZE", "1")
        os.environ.setdefault("GRAD_ACCUM", "1")
        os.environ.setdefault("BLOCK_SIZE", "32")
        os.environ.setdefault("MAX_BYTES", str(2 * 1024 * 1024))
        os.environ.setdefault("USE_EWC", "0")
        os.environ.setdefault("EWC_SAMPLES", "0")
        os.environ.setdefault("FREE_OPTIMIZER_BEFORE_FISHER", "1")
        os.environ.setdefault("SKIP_FISHER", "1")
        os.environ.setdefault("DEBUG_STEPS", "0")

    smoke_test = os.getenv("SMOKE_TEST", "0") == "1"
    checkpoint_path = os.getenv("CHECKPOINT_PATH", "./checkpoint")
    state_path = "dataset_state.json"

    # ── Smoke Test Mode ──────────────────────────────────────────────────
    if smoke_test:
        print("\n[MODE] Smoke Test — verifying training plumbing works\n")
        vocab_size = 4096
        model = build_smoke_model(vocab_size=vocab_size)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Smoke model params: {total_params:,}")

        dl = create_smoke_dataloader(
            vocab_size=vocab_size,
            batch_size=int(os.getenv("BATCH_SIZE", "2")),
            block_size=int(os.getenv("BLOCK_SIZE", "64")),
        )

        train_config = TrainingConfig(
            batch_size=int(os.getenv("BATCH_SIZE", "2")),
            gradient_accumulation_steps=1,
            max_steps=int(os.getenv("MAX_STEPS", "10")),
            total_steps=int(os.getenv("MAX_STEPS", "10")),
            learning_rate=5e-4,
            output_dir=checkpoint_path,
            save_steps=int(os.getenv("MAX_STEPS", "10")),
            use_ewc=False,
        )

        trainer = MeridianTrainer(model, dl, train_config)
        trainer.train()
        print("\n[OK] Smoke test passed!")
        return

    # ── Full Training Mode ───────────────────────────────────────────────
    print("\n[MODE] Full Training — Hourly Continual Learning\n")

    # 1. Dataset cursor. It indexes the data stream, not the model, so it survives a base
    # switch: a new base continues through the curriculum rather than replaying it.
    processed_items = 0
    found_items = []
    for sp in [os.path.join(checkpoint_path, "dataset_state.json"), state_path]:
        if os.path.exists(sp):
            try:
                with open(sp, "r") as f:
                    val = json.load(f).get("processed_items", 0)
                found_items.append(val)
                print(f"  Found state in {sp}: {val}")
            except Exception:
                pass
    if found_items:
        processed_items = max(found_items)
        print(f"  Resuming from maximum dataset index: {processed_items}")
    else:
        print("  No dataset state found, starting from 0.")

    # 2. Precision. float32 is the default because the CI runners (AMD EPYC, no
    # AVX512-BF16/AMX) emulate bfloat16 in software: measured 20x slower than fp32
    # (docs/benchmarks/2026-08-12-sweep-final.md). Only use bf16 on hardware with native
    # support.
    requested_dtype = os.getenv("DTYPE", "float32").lower()
    dtype = torch.bfloat16 if requested_dtype in {"bf16", "bfloat16"} else torch.float32
    print(f"\n[INFO] Base model: {base_model} | dtype: {dtype}")

    # 3. Resume, or start from the base model.
    hf_token = os.getenv("HF_TOKEN")
    model = None
    has_weights = any(
        os.path.exists(os.path.join(checkpoint_path, f))
        for f in ("model.safetensors", "pytorch_model.bin")
    )
    if has_weights:
        ckpt_base = checkpoint_base_model(checkpoint_path)
        if ckpt_base is not None and ckpt_base != base_model:
            print(
                f"  [SWITCH] Checkpoint was trained from {ckpt_base}, but BASE_MODEL is "
                f"{base_model}. Starting fresh from the new base."
            )
            retire_checkpoint(checkpoint_path, ckpt_base)
        else:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    checkpoint_path, dtype=dtype, low_cpu_mem_usage=True
                )
                print("  [OK] Checkpoint loaded - continuing training")
            except Exception as e:
                print(f"  [FAIL] Checkpoint load failed ({e}); starting from base model.")
                model = None
    else:
        print(f"  No checkpoint weights in {checkpoint_path}.")
    model_loaded = model is not None

    if model is None:
        print(f"  Loading pre-trained model {base_model} from HuggingFace...")

        def _build_model(offline: bool):
            kwargs = dict(dtype=dtype, low_cpu_mem_usage=True, local_files_only=offline)
            if hf_token:
                kwargs["token"] = hf_token
            return AutoModelForCausalLM.from_pretrained(base_model, **kwargs)

        model = hf_load_with_retry(_build_model, label=f"base model {base_model}")

    # 4. Freeze the (tied) embedding / LM-head matrix. On Qwen3-0.6B it is 156M of the
    # 596M parameters: freezing it skips ~0.6 GB of fp32 gradients plus the
    # vocab x hidden weight-gradient GEMM every step, and keeps the token geometry the base
    # model learned from 36T tokens fixed, which is the single largest source of drift.
    if os.getenv("FREEZE_EMBEDDINGS", "1") == "1":
        emb = model.get_input_embeddings()
        emb.weight.requires_grad_(False)
        out = model.get_output_embeddings()
        if out is not None and out.weight is not emb.weight:
            out.weight.requires_grad_(False)
        print("  [OK] Embeddings frozen (FREEZE_EMBEDDINGS=1)")

    if hasattr(model, "config"):
        model.config.use_cache = False  # no KV cache needed while training

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,} total | {trainable:,} trainable")

    # 5. Tokenizer — from the checkpoint when resuming (no Hub call), else from the base.
    tok_source = checkpoint_path if model_loaded else os.getenv("TOKENIZER_ID", base_model)
    if not os.path.exists(os.path.join(tok_source, "tokenizer_config.json")) and model_loaded:
        tok_source = os.getenv("TOKENIZER_ID", base_model)
    print(f"  Loading tokenizer from {tok_source}...")

    def _build_tokenizer(offline: bool):
        kwargs = {"local_files_only": offline}
        if hf_token:
            kwargs["token"] = hf_token
        return AutoTokenizer.from_pretrained(tok_source, **kwargs)

    tokenizer = hf_load_with_retry(_build_tokenizer, label=f"tokenizer {tok_source}")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 6. Data pipeline + training configuration
    block_size = int(os.getenv("BLOCK_SIZE", "768"))
    batch_size = int(os.getenv("BATCH_SIZE", "1"))
    max_bytes = int(os.getenv("MAX_BYTES", str(15 * 1024 * 1024)))
    max_steps = int(os.getenv("MAX_STEPS", "50"))
    train_config = TrainingConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=int(os.getenv("GRAD_ACCUM", "8")),
        max_steps=max_steps,
        total_steps=int(os.getenv("TOTAL_STEPS", "100000")),
        learning_rate=float(os.getenv("LEARNING_RATE", "3e-5")),
        output_dir=checkpoint_path,
        save_steps=int(os.getenv("SAVE_STEPS", "50")),
        log_steps=int(os.getenv("LOG_STEPS", "5")),
        use_ewc=os.getenv("USE_EWC", "1") == "1",
        ewc_lambda=float(os.getenv("EWC_LAMBDA", "200.0")),
        ewc_samples=int(os.getenv("EWC_SAMPLES", "20")),
    )
    # Fetch exactly the examples this run can consume, then close the dataset streams so
    # their Arrow buffers don't grow under the model during training (PREFETCH_DATA=0
    # streams live instead, as before v1.1.0).
    prefetch = 0
    if os.getenv("PREFETCH_DATA", "1") == "1":
        prefetch = max_steps * train_config.gradient_accumulation_steps * batch_size
    dataloader = create_dataloader(
        tokenizer,
        batch_size=batch_size,
        block_size=block_size,
        skip_items=processed_items,
        max_bytes=max_bytes,
        prefetch=prefetch,
    )

    # 7. Trainer (+ restore step counter when resuming the same base)
    trainer = MeridianTrainer(model, dataloader, train_config)
    initial_global_step = 0
    if model_loaded and trainer.load_checkpoint(checkpoint_path):
        initial_global_step = trainer.global_step
        print(f"  [OK] Trainer state restored (global step {initial_global_step})")

    # 8. Train
    print(f"\n{'=' * 20} STARTING TRAINING RUN {'=' * 20}")
    print(f"  Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n  Training interrupted.")
    except Exception as e:
        print(f"\n  ERROR during training: {e}")
        traceback.print_exc()

    # 9. Save weights, tokenizer, base-model marker, dataset cursor
    print(f"\n  Saving checkpoint to {checkpoint_path}...")
    trainer.save_checkpoint(checkpoint_path, skip_optimizer=True)
    tokenizer.save_pretrained(checkpoint_path)
    # transformers saves extra_special_tokens as a list on Qwen tokenizers, but the spec
    # requires a dict. Patch the saved file to prevent load errors.
    tok_cfg_path = os.path.join(checkpoint_path, "tokenizer_config.json")
    if os.path.exists(tok_cfg_path):
        with open(tok_cfg_path) as f:
            tok_cfg = json.load(f)
        if isinstance(tok_cfg.get("extra_special_tokens"), list):
            tok_cfg["extra_special_tokens"] = {}
            with open(tok_cfg_path, "w") as f:
                json.dump(tok_cfg, f, indent=2)
            print("  [FIX] Patched tokenizer_config.json extra_special_tokens list -> dict")
    with open(os.path.join(checkpoint_path, META_FILE), "w") as f:
        json.dump({"base_model": base_model, "dtype": str(dtype).replace("torch.", "")}, f)

    items_processed = (
        (trainer.global_step - initial_global_step)
        * train_config.gradient_accumulation_steps
        * train_config.batch_size
    )
    processed_items += items_processed
    print(f"\n  [INFO] Processed {items_processed:,} data items in this run.")
    print(f"  [INFO] Advancing global dataset index to {processed_items:,}.")
    for sp in [state_path, os.path.join(checkpoint_path, "dataset_state.json")]:
        with open(sp, "w") as f:
            json.dump({"processed_items": processed_items}, f)
    print(f"  [OK] Dataset state saved (total processed: {processed_items:,})")
    print("\n  TRAINING RUN COMPLETE.")


if __name__ == "__main__":
    main()
