"""Meridian.AI Trainer — CPU-optimized continual training engine.

Key features:
 - Memory-aware adaptive batch sizing (auto-detects available RAM)
 - Cosine annealing with warm restarts (perfect for hourly runs)
 - Gradient clipping + gradient accumulation
 - Comet ML experiment tracking
 - EWC continual learning integration
 - Checkpoint save/resume with full optimizer state
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import psutil
import torch
import torch.nn as nn

try:
    from comet_ml import ExistingExperiment, Experiment

    HAS_COMET = True
except ImportError:
    HAS_COMET = False

from meridian.training.ewc import ElasticWeightConsolidation, fisher_window


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    # Core
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_steps: int = 200
    total_steps: int = 100_000

    # Optimizer
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.06

    # Scheduler: Cosine with warm restarts
    # Each hourly run is a "restart" — LR warms up then decays
    min_lr_ratio: float = 0.1

    # Saving
    output_dir: str = "./checkpoint"
    save_steps: int = 50
    log_steps: int = 5

    # EWC
    use_ewc: bool = True
    ewc_lambda: float = 100.0
    ewc_samples: int = 20

    # Experiment tracking
    project_name: str = "meridian-ai"
    experiment_name: str = "hourly-train"


class MeridianTrainer:
    """CPU-optimized training engine for Meridian.AI."""

    def __init__(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        config: TrainingConfig,
    ):
        self.model = model
        self.dataloader = dataloader
        self.config = config

        # Gradient checkpointing trades compute for memory: it re-runs the forward
        # pass during backward to avoid storing activations. That's a win for large
        # batches/long sequences, but for a ~0.6B model at batch=1/block=256 the
        # activations are only a few hundred MB while the recompute ~doubles an
        # already-slow CPU backward — which on the 16GB runner meant a single
        # optimizer step couldn't finish before the RAM guard tripped (0 items
        # trained). Default OFF here; gate behind GRADIENT_CHECKPOINTING=1 for the
        # rare case of a larger model / longer context where memory is the binding
        # constraint.
        use_grad_ckpt = os.getenv("GRADIENT_CHECKPOINTING", "0") == "1"
        if use_grad_ckpt and hasattr(self.model, "gradient_checkpointing_enable"):
            try:
                self.model.gradient_checkpointing_enable()
                if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
                    self.model.config.use_cache = False
                print("[INFO] Gradient checkpointing enabled")
            except Exception as e:
                print(f"[WARN] Failed to enable gradient checkpointing: {e}")
        else:
            print("[INFO] Gradient checkpointing disabled (faster CPU backward)")

        # Optimizer
        # NOTE: AdamW is memory-heavy on CPU for large models (m/v states ~= 2x params).
        # For 16GB GitHub runners, allow switching to Adafactor to reduce optimizer-state RAM.
        optimizer_name = os.getenv("OPTIMIZER", "adamw").strip().lower()
        if optimizer_name == "adafactor":
            from transformers.optimization import Adafactor

            self.optimizer = Adafactor(
                self.model.parameters(),
                lr=config.learning_rate,
                relative_step=False,
                scale_parameter=True,
                warmup_init=False,
                weight_decay=config.weight_decay,
                clip_threshold=1.0,
            )
            print("[INFO] Optimizer: Adafactor (low-memory)")
        else:
            # Optimizer: AdamW with decoupled weight decay
            param_groups = self._get_param_groups()
            self.optimizer = torch.optim.AdamW(
                param_groups,
                lr=config.learning_rate,
                betas=(0.9, 0.95),  # Llama-3 style betas
                weight_decay=config.weight_decay,
                fused=False,  # CPU doesn't support fused
            )
            print("[INFO] Optimizer: AdamW")

        # State
        self.global_step = 0
        self.run_step = 0
        self.best_loss = float("inf")

        # EWC for continual learning
        self.ewc: Optional[ElasticWeightConsolidation] = None
        if config.use_ewc:
            self.ewc = ElasticWeightConsolidation(model, config.ewc_lambda)
            ewc_path = os.path.join(config.output_dir, "ewc_state.pt")
            if os.path.exists(ewc_path):
                if self.ewc.load(ewc_path):
                    print("[OK] Loaded EWC state from previous run")
                else:
                    print("[WARN] EWC state incompatible with current model — deleting stale file")
                    os.remove(ewc_path)

        # Comet ML — by default resume ONE persistent experiment across hourly runs so the
        # loss/perplexity graphs form a single continuous curve over global_step (instead of
        # one fragment per run). Set COMET_CONTINUOUS=0 to create a fresh experiment each run.
        self.experiment: Optional[Experiment] = None
        if HAS_COMET and os.getenv("COMET_API_KEY"):
            api_key = os.getenv("COMET_API_KEY")
            continuous = os.getenv("COMET_CONTINUOUS", "1") == "1"
            key_file = os.path.join(config.output_dir, "comet_experiment.json")
            prev_key = None
            if continuous and os.path.exists(key_file):
                try:
                    with open(key_file) as f:
                        prev_key = json.load(f).get("experiment_key")
                except Exception:
                    prev_key = None

            # Try to resume the previous experiment for a continuous graph.
            if prev_key:
                try:
                    self.experiment = ExistingExperiment(
                        api_key=api_key, previous_experiment=prev_key
                    )
                    print(f"[OK] Resumed Comet experiment {prev_key[:9]} (continuous graph)")
                except Exception as e:
                    print(f"[WARN] Could not resume Comet experiment ({e}); starting a new one.")
                    self.experiment = None

            # Otherwise (or on failure) create a fresh experiment and remember its key.
            if self.experiment is None:
                try:
                    self.experiment = Experiment(
                        api_key=api_key,
                        project_name=config.project_name,
                        auto_metric_logging=False,
                    )
                    self.experiment.set_name(config.experiment_name)
                    self.experiment.log_parameters(
                        {
                            "batch_size": config.batch_size,
                            "grad_accum": config.gradient_accumulation_steps,
                            "max_steps": config.max_steps,
                            "lr": config.learning_rate,
                            "ewc": config.use_ewc,
                        }
                    )
                    if continuous:
                        try:
                            os.makedirs(config.output_dir, exist_ok=True)
                            with open(key_file, "w") as f:
                                json.dump({"experiment_key": self.experiment.get_key()}, f)
                        except Exception as e:
                            print(f"[WARN] Could not persist Comet experiment key: {e}")
                except Exception as e:
                    print(f"[WARN] Comet ML init failed: {e}")

    def _get_param_groups(self) -> list:
        """Separate parameters for weight decay (skip biases & norms)."""
        decay_params = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "norm" in name or "bias" in name or "embed" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        return [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def _get_lr(self, step: int) -> float:
        """Cosine annealing with warm-up for this training run."""
        warmup_steps = int(self.config.max_steps * self.config.warmup_ratio)
        min_lr = self.config.learning_rate * self.config.min_lr_ratio

        if step < warmup_steps:
            return self.config.learning_rate * (step + 1) / (warmup_steps + 1)

        progress = (step - warmup_steps) / max(1, self.config.max_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (self.config.learning_rate - min_lr) * cosine

    def _update_lr(self, step: int) -> float:
        lr = self._get_lr(step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _log_memory(self) -> None:
        mem = psutil.virtual_memory()
        print(f"  Memory: {mem.used / 1e9:.1f}GB / {mem.total / 1e9:.1f}GB ({mem.percent}% used)")

    def _memory_guard(self) -> bool:
        """Return True if training should stop to avoid OOM."""
        if os.getenv("HARD_RAM_GUARD", "0") != "1":
            return False
        max_gb = float(os.getenv("MAX_RAM_GB", "0"))
        max_pct = float(os.getenv("MAX_RAM_PCT", "0"))
        if max_gb <= 0 and max_pct <= 0:
            return False

        mem = psutil.virtual_memory()
        used_gb = mem.used / 1e9
        if (max_gb > 0 and used_gb >= max_gb) or (max_pct > 0 and mem.percent >= max_pct):
            print(
                f"\n[GUARD] Memory limit reached ({used_gb:.1f}GB, {mem.percent:.1f}%). "
                "Stopping early; Fisher + checkpoint are still saved."
            )
            return True
        return False

    def _soft_cap_should_throttle(self) -> bool:
        soft_gb = float(os.getenv("SOFT_RAM_GB", "0"))
        soft_pct = float(os.getenv("SOFT_RAM_PCT", "0"))
        if soft_gb <= 0 and soft_pct <= 0:
            return False
        mem = psutil.virtual_memory()
        used_gb = mem.used / 1e9
        return (soft_gb > 0 and used_gb >= soft_gb) or (soft_pct > 0 and mem.percent >= soft_pct)

    def _truncate_batch(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        new_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if new_len <= 0:
            return input_ids, labels, attention_mask
        if input_ids.dim() == 2 and input_ids.size(1) > new_len:
            input_ids = input_ids[:, -new_len:]
            labels = labels[:, -new_len:]
            if attention_mask is not None and attention_mask.dim() == 2:
                attention_mask = attention_mask[:, -new_len:]
        return input_ids, labels, attention_mask

    def train(self) -> None:
        """Execute training loop."""
        debug = os.getenv("DEBUG_STEPS", "0") == "1"

        def dprint(msg: str) -> None:
            if debug:
                print(msg)

        print(f"\n{'=' * 70}")
        print("  MERIDIAN.AI TRAINING ENGINE")
        print(
            f"  Steps: {self.config.max_steps} | BS: {self.config.batch_size} "
            f"| Accum: {self.config.gradient_accumulation_steps}"
        )
        print(f"  LR: {self.config.learning_rate} | Global step: {self.global_step}")
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  Parameters: {total_params:,} total | {trainable_params:,} trainable")
        self._log_memory()
        print(f"{'=' * 70}\n")

        self.model.train()
        accumulated_loss = 0.0
        accumulated_ewc_loss = 0.0
        tokens_processed = 0
        start_time = time.time()

        initial_loss_val = None
        final_loss_val = None

        data_iter = iter(self.dataloader)
        first_batch_logged = False
        stopped_by_guard = False
        # Recent training windows, reused for Fisher estimation after the loop. Reopening
        # the ~25 data streams just to draw 20 batches doubled pipeline RAM (measured
        # 15.1 GB of 16.8 GB on the runner) and estimated Fisher on unrelated data.
        fisher_cache: deque = deque(maxlen=max(1, self.config.ewc_samples))

        import gc

        try:
            # GC cadence at the micro-step level. The HF streaming pipeline opens
            # ~27 datasets at once and each advance pulls Parquet row-groups into
            # Arrow memory. Python frees them but doesn't always collect promptly,
            # so on slow CPU backwards memory could creep to the guard before the
            # first optimizer step ran any gc. Collect every N micro-steps so the
            # creep is bounded regardless of when (or if) an optimizer step commits.
            micro_gc_every = int(os.getenv("GC_EVERY_MICROSTEPS", "4"))

            # Wall-clock budget (minutes). Checked only at optimizer-step boundaries so a
            # run never stops with half-accumulated gradients. Stopping here falls through
            # to Fisher computation + the caller's save — unlike CI's outer `timeout`,
            # which kills the process and loses the whole run.
            budget_s = float(os.getenv("TRAIN_TIME_BUDGET_MIN", "0")) * 60.0

            for micro_step in range(
                self.config.max_steps * self.config.gradient_accumulation_steps
            ):
                if (
                    budget_s > 0
                    and micro_step % self.config.gradient_accumulation_steps == 0
                    and time.time() - start_time >= budget_s
                ):
                    print(
                        f"\n[BUDGET] {budget_s / 60:.0f}-min training budget reached after "
                        f"{self.run_step} steps. Stopping cleanly to save."
                    )
                    break
                if micro_gc_every > 0 and micro_step > 0 and (micro_step % micro_gc_every == 0):
                    gc.collect()
                if self._memory_guard():
                    stopped_by_guard = True
                    break
                # Get batch
                try:
                    dprint(f"  [DEBUG] Micro-step {micro_step}: Fetching batch...")
                    batch = next(data_iter)
                    dprint(f"  [DEBUG] Micro-step {micro_step}: Batch received.")
                except StopIteration:
                    print("[INFO] Dataset exhausted. Ending training.")
                    break

                input_ids = batch["input_ids"]
                attention_mask = batch.get("attention_mask")
                labels = batch.get("labels")
                if labels is None:
                    labels = input_ids

                if isinstance(input_ids, list):
                    input_ids = torch.stack(input_ids)
                if isinstance(labels, list):
                    labels = torch.stack(labels)
                if attention_mask is not None and isinstance(attention_mask, list):
                    attention_mask = torch.stack(attention_mask)

                # Hard-guard: check again after batch materialization (optional)
                if self._memory_guard():
                    stopped_by_guard = True
                    break

                # Soft RAM cap: dynamically reduce sequence length instead of stopping the run.
                # This reduces activation memory and keeps the process alive on 16GB runners.
                if self._soft_cap_should_throttle():
                    original_len = int(input_ids.shape[1]) if input_ids.dim() == 2 else -1
                    min_len = int(os.getenv("MIN_THROTTLE_SEQ_LEN", "128"))
                    new_len = (
                        max(min_len, int(original_len * 0.75)) if original_len > 0 else original_len
                    )
                    if original_len > 0 and new_len < original_len:
                        print(
                            f"[THROTTLE] RAM high. Truncating seq_len {original_len} -> {new_len} (micro_step={micro_step})"
                        )
                        input_ids, labels, attention_mask = self._truncate_batch(
                            input_ids, labels, attention_mask, new_len
                        )
                        gc.collect()

                # Forward pass
                try:
                    # Hard-guard: check right before forward (optional)
                    if self._memory_guard():
                        stopped_by_guard = True
                        break

                    dprint(f"  [DEBUG] Micro-step {micro_step}: Starting forward pass...")
                    outputs = self.model(
                        input_ids=input_ids, attention_mask=attention_mask, labels=labels
                    )
                    loss = outputs.loss
                    dprint(
                        f"  [DEBUG] Micro-step {micro_step}: Forward pass complete. Loss: {loss.item():.4f}"
                    )
                except Exception as e:
                    print(f"[ERROR] ERROR during forward pass: {e}")
                    continue

                if loss is None:
                    continue

                if not first_batch_logged:
                    initial_loss_val = loss.item()
                    print(f"\n  [CASCADE CHECK] Initial Loss of this run: {initial_loss_val:.4f}")
                    first_batch_logged = True
                    # Log an immediate datapoint so the Comet graph is never empty, even
                    # if the run stalls or is killed before completing an optimizer step.
                    if self.experiment:
                        try:
                            self.experiment.log_metric(
                                "loss", initial_loss_val, step=self.global_step
                            )
                            self.experiment.log_metric(
                                "initial_loss", initial_loss_val, step=self.global_step
                            )
                        except Exception as e:
                            print(f"[WARN] Comet initial-loss log failed: {e}")

                # Check for NaN loss
                if torch.isnan(loss):
                    print(f"Warning: G] Step {self.run_step}: Loss is NaN. Skipping batch.")
                    self.optimizer.zero_grad()
                    continue

                # Scale for gradient accumulation
                scaled_loss = loss / self.config.gradient_accumulation_steps

                # Hard-guard right before backward: this is where peak RAM hits, and a
                # kernel OOM-kill here (exit 143) can't be caught in Python. If memory is
                # already over the cap entering backward, stop gracefully and checkpoint
                # instead of being killed mid-pass.
                if self._memory_guard():
                    del scaled_loss, outputs, loss
                    stopped_by_guard = True
                    break

                try:
                    dprint("  [DEBUG] Starting main backward pass...")
                    scaled_loss.backward()
                    dprint("  [DEBUG] Main backward pass complete.")
                except Exception as e:
                    print(f"[ERROR] ERROR during backward pass: {e}")
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
                finally:
                    # Free computation graph & intermediate tensors immediately
                    del scaled_loss, outputs

                # Apply EWC gradients manually (extreme memory optimization)
                if self.ewc is not None and self.ewc._initialized:
                    try:
                        dprint("  [DEBUG] Applying manual EWC gradients...")
                        # Scale EWC grad by accumulation steps to match main grad
                        self.ewc.apply_gradients(
                            self.model, scale=1.0 / self.config.gradient_accumulation_steps
                        )
                        dprint("  [DEBUG] Manual EWC gradients applied.")
                    except Exception as e:
                        print(f"[ERROR] Failed to apply manual EWC gradients: {e}")

                if self.ewc is not None:
                    window = fisher_window(input_ids, labels, attention_mask)
                    if window is not None:
                        fisher_cache.append(window)

                accumulated_loss += loss.item()
                del loss
                tokens_processed += input_ids.numel()
                del input_ids, labels
                if attention_mask is not None:
                    del attention_mask

                # Optimizer step
                if (micro_step + 1) % self.config.gradient_accumulation_steps == 0:
                    dprint(f"  [DEBUG] Step {self.run_step}: Starting optimization step...")

                    # Compute EWC penalty once per optimizer step (not per micro-step)
                    current_ewc_loss = 0.0
                    if self.ewc is not None and self.ewc._initialized:
                        try:
                            dprint("  [DEBUG] Computing EWC penalty (no_grad)...")
                            current_ewc_loss = self.ewc.penalty_value(self.model)
                        except Exception as e:
                            print(f"[WARN] EWC penalty calculation failed: {e}")
                    accumulated_ewc_loss += current_ewc_loss

                    # Gradient clipping. clip_grad_norm_ already scans every gradient to
                    # compute the total norm, so we reuse that result instead of a separate
                    # full-parameter isnan scan: a non-finite norm means some grad is NaN/inf,
                    # so we skip the step (this also catches inf, which the old scan missed).
                    dprint(f"  [DEBUG] Step {self.run_step}: Clipping gradients...")
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )
                    if not torch.isfinite(grad_norm):
                        print(
                            f"Warning: Step {self.run_step}: non-finite gradients "
                            f"(norm={grad_norm}). Skipping step."
                        )
                        self.optimizer.zero_grad(set_to_none=True)
                        accumulated_loss = 0.0
                        accumulated_ewc_loss = 0.0
                        continue
                    dprint(f"  [DEBUG] Step {self.run_step}: Grad norm: {grad_norm:.3f}")

                    # Update LR
                    lr = self._update_lr(self.run_step)

                    dprint(f"  [DEBUG] Step {self.run_step}: Optimizer step...")
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    dprint(f"  [DEBUG] Step {self.run_step}: Optimization complete.")

                    # GC can be very slow on CPU; make it configurable.
                    gc_every = int(os.getenv("GC_EVERY_STEPS", "5"))
                    if gc_every > 0 and (self.run_step % gc_every == 0):
                        gc.collect()

                    self.global_step += 1
                    self.run_step += 1
                    avg_loss = (
                        accumulated_loss + accumulated_ewc_loss
                    ) / self.config.gradient_accumulation_steps
                    final_loss_val = avg_loss

                    # Metric logging: every optimizer step so the loss curve is dense even
                    # for short or stalling runs. Console printing stays on log_steps cadence.
                    elapsed = time.time() - start_time
                    tps = tokens_processed / elapsed if elapsed > 0 else 0
                    ppl = math.exp(min(avg_loss, 20.0))  # cap to avoid overflow
                    ewc_component = accumulated_ewc_loss / self.config.gradient_accumulation_steps
                    grad_norm_val = (
                        grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
                    )

                    if self.experiment:
                        try:
                            self.experiment.log_metrics(
                                {
                                    "loss": avg_loss,
                                    "ewc_loss": ewc_component,
                                    "perplexity": ppl,
                                    "lr": lr,
                                    "grad_norm": grad_norm_val,
                                    "tokens_per_sec": tps,
                                    "global_step": self.global_step,
                                },
                                step=self.global_step,
                            )
                        except Exception as e:
                            print(f"[WARN] Comet metric log failed: {e}")

                    if self.run_step % self.config.log_steps == 0:
                        self._log_memory()
                        print(
                            f"  Step {self.run_step:>5}/{self.config.max_steps} "
                            f"| Global {self.global_step:>6} "
                            f"| Loss: {avg_loss:.4f} "
                            f"| PPL: {ppl:.2f} "
                            f"| LR: {lr:.2e} "
                            f"| Grad: {grad_norm_val:.3f} "
                            f"| Time: {elapsed:.0f}s "
                            f"| {tps:.0f} tok/s"
                        )

                    if avg_loss < self.best_loss:
                        self.best_loss = avg_loss

                    accumulated_loss = 0.0
                    accumulated_ewc_loss = 0.0

                    # Save checkpoint
                    if self.run_step % self.config.save_steps == 0:
                        skip_opt = os.getenv("SKIP_OPTIMIZER_SAVE", "0") == "1"
                        self.save_checkpoint(self.config.output_dir, skip_optimizer=skip_opt)

                    if self._memory_guard():
                        stopped_by_guard = True
                        break

                    if self.run_step >= self.config.max_steps:
                        break
        except KeyboardInterrupt:
            print("\n[INTERRUPT] Training stopped by user. Saving progress...")
            skip_opt = os.getenv("SKIP_OPTIMIZER_SAVE", "0") == "1"
            self.save_checkpoint(self.config.output_dir, skip_optimizer=skip_opt)
            if self.experiment:
                self.experiment.end()
            return

        # Compute Fisher for EWC (for next run)
        if self.ewc is not None and os.getenv("SKIP_FISHER", "0") != "1":
            import gc

            # Explicitly delete lingering loop variables to free up large gradient graphs
            try:
                del data_iter, batch, input_ids, attention_mask, labels, outputs, loss, scaled_loss
            except NameError:
                pass

            # Free up memory before heavy Fisher computation
            self.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Optional: free optimizer memory before Fisher compute on low-RAM machines
            if os.getenv("FREE_OPTIMIZER_BEFORE_FISHER", "1") == "1":
                try:
                    del self.optimizer
                except Exception:
                    pass
                gc.collect()

            print("\n[EWC] Computing Fisher Information Matrix for next run...")
            self._log_memory()
            fisher_source = list(fisher_cache) if fisher_cache else self.dataloader
            self.ewc.compute_fisher(self.model, fisher_source, self.config.ewc_samples)
            ewc_path = os.path.join(self.config.output_dir, "ewc_state.pt")
            os.makedirs(self.config.output_dir, exist_ok=True)
            self.ewc.save(ewc_path)
            print("[OK] Fisher matrix saved for continual learning")
            self._log_memory()

        elapsed = time.time() - start_time
        best_ppl = math.exp(min(self.best_loss, 20.0))
        print(f"\n{'=' * 70}")
        print("  TRAINING COMPLETE" + (" (stopped early by RAM guard)" if stopped_by_guard else ""))
        print(
            f"  Steps: {self.run_step} | Time: {elapsed:.0f}s | Best loss: {self.best_loss:.4f} (PPL {best_ppl:.2f})"
        )
        if initial_loss_val is not None:
            final_print_val = final_loss_val if final_loss_val is not None else initial_loss_val
            diff = final_print_val - initial_loss_val
            init_ppl = math.exp(min(initial_loss_val, 20.0))
            final_ppl = math.exp(min(final_print_val, 20.0))
            print(
                f"  Initial loss: {initial_loss_val:.4f} (PPL {init_ppl:.2f}) | "
                f"Final loss: {final_print_val:.4f} (PPL {final_ppl:.2f}) | Δ: {diff:+.4f}"
            )
        print(f"  Tokens processed: {tokens_processed:,}")
        print(f"{'=' * 70}\n")

        if self.experiment:
            self.experiment.log_metrics(
                {"final_loss": self.best_loss, "final_perplexity": best_ppl},
                step=self.global_step,
            )
            self.experiment.end()

    def save_checkpoint(self, path: str, skip_optimizer: bool = False) -> None:
        """Save model + optimizer + trainer state."""
        os.makedirs(path, exist_ok=True)

        # Save model
        # Default: HF save_pretrained (used on Actions/Linux)
        # Local Windows can hit mmap locking issues; allow forcing a torch.save bin path.
        if os.getenv("FORCE_BIN_SAVE", "0") == "1":
            if hasattr(self.model, "config"):
                self.model.config.save_pretrained(path)
            torch.save(self.model.state_dict(), os.path.join(path, "pytorch_model.bin"))
        else:
            self.model.save_pretrained(path, safe_serialization=True)
            # Remove stale pytorch_model.bin if a safetensors file was written
            stale_bin = os.path.join(path, "pytorch_model.bin")
            if os.path.exists(stale_bin) and os.path.exists(
                os.path.join(path, "model.safetensors")
            ):
                os.remove(stale_bin)
                print("  [SAVE] Removed stale pytorch_model.bin (safetensors is canonical)")

        # Save trainer state
        # The optimizer state is 2GB+, so we allow skipping it for fast testing
        trainer_state = {
            "global_step": self.global_step,
            "run_step": self.run_step,
            "best_loss": self.best_loss,
        }

        if not skip_optimizer:
            print(f"  [SAVE] Checkpoint (including 2GB+ optimizer) -> {path}")
            trainer_state["optimizer_state_dict"] = self.optimizer.state_dict()
        else:
            print(f"  [SAVE] Checkpoint (weights only, skipping 2GB optimizer) -> {path}")

        torch.save(trainer_state, os.path.join(path, "trainer_state.pt"))

    def load_checkpoint(self, path: str) -> bool:
        """Load optimizer + trainer state from checkpoint."""
        state_path = os.path.join(path, "trainer_state.pt")
        if not os.path.exists(state_path):
            return False

        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            self.global_step = state.get("global_step", 0)
            self.run_step = 0  # Reset run step for new run
            self.best_loss = state.get("best_loss", float("inf"))

            if "optimizer_state_dict" in state:
                try:
                    self.optimizer.load_state_dict(state["optimizer_state_dict"])
                    print(f"  [OK] Optimizer state restored (global step {self.global_step})")
                except Exception as e:
                    print(f"  [WARN] Optimizer state mismatch, reinitializing: {e}")

            return True
        except Exception as e:
            print(f"  [FAIL] Failed to load trainer state: {e}")
            return False
