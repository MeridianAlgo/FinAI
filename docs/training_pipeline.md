# Training Pipeline

Meridian.AI trains once an hour on a GitHub-hosted `ubuntu-latest` runner (4 vCPU AMD EPYC
7763, 16 GB RAM, no GPU). Each run resumes the checkpoint from the Hub, trains for up to 60
minutes, and pushes the result back. Nothing persists on the runner between runs: the model
lives on the Hub, and the data cursor lives in git.

Workflow: [.github/workflows/train.yml](../.github/workflows/train.yml). Entry point:
[train.py](../train.py).

---

## Execution flow

### 1. Pull checkpoint

`snapshot_download` fetches `checkpoint/**` from `meridianal/FinAI`, with 8 attempts and
capped exponential backoff, because shared Actions IPs get HTTP 429 from the Hub. A failed
pull **aborts the job**. The alternative would be training from scratch and overwriting the
good checkpoint. A repo with no checkpoint at all is accepted only when
`ALLOW_FRESH_START=1`.

### 2. Resume, or switch base model (`train.py`)

`train.py` decides which base the checkpoint came from:

1. `checkpoint/meridian_meta.json` → `base_model` (written by every run since v1.1.0), else
2. `config.json` → `model_type` (`qwen2` ⇒ `Qwen/Qwen2.5-0.5B`, for older checkpoints).

| Checkpoint base vs `BASE_MODEL` | What happens |
|:---|:---|
| Same (or unknown) | Load the weights; restore `global_step` from `trainer_state.pt` |
| Different | **Base switch.** Weights, config, tokenizer, `trainer_state.pt` and `ewc_state.pt` move to `checkpoint_retired/`; training starts from `BASE_MODEL`; `global_step` restarts at 0 |
| No weights | Start from `BASE_MODEL` |

The dataset cursor (`dataset_state.json`) is kept across a base switch, so a new base model
continues through the data curriculum instead of replaying it. On the Hub, the retired
weights stay in the repo's git history.

### 3. Model setup

- **dtype**: `DTYPE`, default `float32`. The runner CPU has no AVX512-BF16 or AMX, so
  PyTorch emulates bfloat16 in software: measured **1.0 tok/s** for the old 494M model in
  bf16, and fp32 is 20x faster on the same hardware
  ([benchmarks](benchmarks/2026-08-12-sweep-final.md)).
- **Frozen embeddings** (`FREEZE_EMBEDDINGS=1`): Qwen3-0.6B ties its input embedding to
  its LM head; that 151,936 × 1,024 matrix (156M params) is frozen. The forward pass is
  unchanged, but backward skips its weight gradient. That saves ~0.6 GB of fp32 gradients
  plus a vocab-sized GEMM per step, and pins the token geometry the base learned.
- **No KV cache** while training (`use_cache=False`); gradient checkpointing is off by
  default (`GRADIENT_CHECKPOINTING=0`): at block 256 it saves little memory and roughly
  doubles backward time on CPU.

### 4. Data (`meridian/data/pipeline.py`)

25 HuggingFace datasets are streamed, never downloaded in full. Each example is drawn from a
dataset chosen at random **in proportion to its weight** (renormalised over the datasets
that loaded; seeded per run):

| Dataset | Weight | Content |
|:---|---:|:---|
| `gbharti/finance-alpaca` | 26% | Finance Q&A |
| `sujet-ai/Sujet-Finance-Instruct-177k` | 18% | Finance instructions |
| `nvidia/OpenMathInstruct-2` | 15% | Math reasoning (heavy; see below) |
| `HuggingFaceFW/fineweb-edu` | 12% | General text (**excluded on CI**: row-groups too large for 16 GB) |
| `yahma/alpaca-cleaned` | 5% | General instructions |
| `FinGPT/fingpt-sentiment-train` | 4% | News sentiment |
| FinanceMTEB suite + others | ~20% | Sentiment, ESG, FOMC, FinQA, TAT-QA, fraud, FLS, … |

Every item becomes a `(prompt, completion)` pair:

```
### Instruction:            ┐
{instruction / template}    │ prompt  → labels = -100 (not trained on)
                            │
### Response:               ┘
{answer}<|endoftext|>       ← completion → trained on, including the EOS token
```

Plain-text items have an empty prompt and are trained on in full. Two rules that changed in
v1.1.0:

- **Answer-only loss** (`LOSS_ON_PROMPT=0`). Gradient on the instruction header and the
  question text teaches nothing useful and pulls the model away from its base.
- **EOS is trained.** Qwen's `pad_token_id` *equals* its `eos_token_id`. The old pipeline
  built labels and attention masks with `ids == pad_id`, which also masked every real EOS,
  so the model never learned to stop. Masks are now built from sequence lengths.

Templated classification items with no label are dropped (they used to teach the model to
answer with nothing). Items whose prompt fills the whole block are dropped too.

> **Mix bug fixed in v1.1.0.** The old round-robin gave each dataset `max(1, int(weight*10))`
> slots, so ~20 classification sets at weight 0.01 got a slot each, the same as datasets
> weighted 10–20x higher. One-word sentiment labels were ~78% of samples, and
> `finance-alpaca` (26%) got 7%. Combined with answer-only loss, the first dry run's model
> answered "Explain compound interest briefly." with `positive`.

Each run shuffles with a seed derived from the cursor (`processed_items % 100000`), so
consecutive runs see different samples without paying for `dataset.skip(N)`. Intake is
capped at `MAX_BYTES` per run. At most `MAX_HEAVY_CONCURRENT` heavy datasets stream at
once, rotated per run, because their multi-GB Parquet row-groups dominated RAM.

### 5. Train (`meridian/training/trainer.py`)

- **Optimizer**: Adafactor (factored second moments: tiny state, unlike AdamW's 2× params).
- **Effective batch**: `BATCH_SIZE × GRAD_ACCUM` = 1 × 8.
- **LR**: per-run linear warmup (6% of `MAX_STEPS`) then cosine to 10% of peak; peak `3e-5`.
- **Gradient clipping** at 1.0; a non-finite norm skips the step.
- **EWC** (below) adds its gradient every micro-step and its penalty to the logged loss.
- **Time budget** (`TRAIN_TIME_BUDGET_MIN=60`): checked at optimizer-step boundaries. When
  reached, the loop exits normally, so Fisher is computed and the checkpoint saved. The
  workflow's outer `timeout 4800` is only a backstop; hitting it kills the process and
  loses the run.

### 6. EWC (`meridian/training/ewc.py`)

After training, the diagonal Fisher information is estimated on the last `EWC_SAMPLES`
training micro-batches, kept in memory during the loop. Each is cropped to the
`FISHER_SEQ_LEN` tokens ending at its last supervised token, because cropping the start
would keep only masked prompt tokens and give a NaN loss. Non-finite samples are skipped.
Reopening the data streams for Fisher, as before, doubled pipeline memory (15.1 GB peak
measured). Only the top `FISHER_TOP_K_RATIO` (8%) of entries
are kept, together with those weights' current values, in `ewc_state.pt`. The next run
adds `λ/2 · Σ F_i (θ_i − θ*_i)²` with `λ = EWC_LAMBDA` (200), anchoring the weights
that mattered most. Frozen parameters are skipped. A state file that doesn't match the
model (e.g. after a base switch) is dropped.

### Dry runs

`workflow_dispatch` with **`dry_run: true`** runs the whole job with production settings but
skips the Hub upload, the git sync and the failure issue. Use it on a branch to validate a
config change before it touches the live checkpoint:

```bash
gh workflow run train.yml --ref my-branch -f dry_run=true -f time_budget_min=60
```

### 7. Save, upload, smoke test, sync

`checkpoint/` gets `model.safetensors`, config, tokenizer, `trainer_state.pt` (step
counter only; optimizer state is skipped to save upload time), `ewc_state.pt`,
`meridian_meta.json` and `dataset_state.json`. It is uploaded to the Hub. The workflow then
greedy-decodes two finance prompts as a collapse check, and commits `dataset_state.json` to
`main`.

---

## Memory (16 GB runner, fp32, Qwen3-0.6B)

A run needs only `MAX_STEPS × GRAD_ACCUM × BATCH_SIZE` examples (1,600 at the CI
defaults, a few MB of token ids). So `train.py` **prefetches** exactly that many, then
closes every dataset stream and returns Arrow's and glibc's freed memory to the OS before
the first forward pass (`PREFETCH_DATA=1`, the default; `0` streams live as before).

Measured on CI (`psutil` `used`):

| Point | Streaming live ([dry run 1](https://github.com/MeridianAlgo/FinAI/actions/runs/47029741584), [2](https://github.com/MeridianAlgo/FinAI/actions/runs/47035794388)) | Prefetched ([dry run 3](https://github.com/MeridianAlgo/FinAI/actions/runs/47037717733)) |
|:---|---:|---:|
| Model loaded | 4.0 GB | 3.9 GB |
| Data fetch peak | n/a | 9.4 GB, then 4.3 GB after streams close |
| Training | 13.0 → 14.5 GB, creeping; guard tripped in run 2 | **7.5–8.0 GB, flat** |
| Fisher | 15.1 GB (reopened streams) | 8.0 GB |
| Throughput | 20–27 tok/s | **70 tok/s** |

The streams' Arrow row-groups were the memory, and competing with them for memory
bandwidth was most of the slowdown. The guards stay as a backstop: the **soft cap**
(`SOFT_RAM_GB` 14.0 / `SOFT_RAM_PCT` 84) truncates sequences, and the **hard guard**
(`MAX_RAM_GB` 14.5) stops the loop at once. Fisher is then still computed and the
checkpoint saved. `MALLOC_ARENA_MAX=2` limits glibc arena fragmentation.

---

## Throughput

| Setup | tok/s on the runner | Source |
|:---|---:|:---|
| v1.0.x: Qwen2.5-0.5B, bf16, batch 1, accum 2 | **1.0** | Measured (Comet, benchmark control) |
| v1.1.0, streaming live during training | 27 | Measured (dry run 1) |
| v1.1.0: Qwen3-0.6B, fp32, embeddings frozen, accum 8, prefetched data | **70** | Measured (dry run 3, steady state) |

That is ~16.7 s per optimizer step. 130 steps (148k tokens) took 36 minutes, so the
60-minute budget commits ~200 steps, about 50x the tokens of a v1.0.x run.

---

## Environment variables

CI values are in `train.yml`; defaults apply when unset.

### Model & run

| Variable | Default | CI | Meaning |
|:---|:---|:---|:---|
| `BASE_MODEL` | `Qwen/Qwen3-0.6B-Base` | same | Base model id; a change triggers a base switch |
| `TOKENIZER_ID` | `BASE_MODEL` | – | Tokenizer override (fresh starts only) |
| `DTYPE` | `float32` | `float32` | `bfloat16` only on CPUs with native bf16 |
| `FREEZE_EMBEDDINGS` | `1` | `1` | Freeze tied embedding / LM head |
| `MAX_STEPS` | `50` | `200` | Max optimizer steps per run |
| `PREFETCH_DATA` | `1` | `1` | Fetch the run's examples up front, close streams before training |
| `TRAIN_TIME_BUDGET_MIN` | `0` (off) | `60` | Clean stop after N minutes |
| `BATCH_SIZE` | `1` | `1` | Sequences per micro-step |
| `GRAD_ACCUM` | `8` | `8` | Micro-steps per optimizer step |
| `LEARNING_RATE` | `3e-5` | `3e-5` | Peak LR |
| `TOTAL_STEPS` | `100000` | same | Recorded for reference |
| `BLOCK_SIZE` | `256` | `256` | Max tokens per example |
| `OPTIMIZER` | `adamw` | `adafactor` | `adafactor` or `adamw` |
| `GRADIENT_CHECKPOINTING` | `0` | `0` | Recompute activations in backward |
| `SAVE_STEPS` / `LOG_STEPS` | `50` / `5` | – | Mid-run save / console log cadence |
| `CHECKPOINT_PATH` | `./checkpoint` | – | Local checkpoint dir |

### Data

| Variable | Default | CI | Meaning |
|:---|:---|:---|:---|
| `LOSS_ON_PROMPT` | `0` | `0` | `1` = also train on prompt tokens |
| `MAX_BYTES` | 15 MB | 25 MB | Text intake per run |
| `SHUFFLE_BUFFER` | `128` | `128` | Streaming shuffle look-ahead, per dataset |
| `MAX_HEAVY_CONCURRENT` | `1` | `1` | Heavy datasets streamed at once (0 = no cap) |
| `EXCLUDE_DATASETS` | – | `HuggingFaceFW/fineweb-edu` | Comma-separated names to skip |
| `USE_LIGHT_DATASETS` | `0` | `0` | Small dataset subset (debugging) |

### EWC

| Variable | Default | CI | Meaning |
|:---|:---|:---|:---|
| `USE_EWC` | `1` | `1` | Enable EWC |
| `EWC_LAMBDA` | `200` | `200` | Penalty strength |
| `EWC_SAMPLES` | `20` | `20` | Recent training micro-batches used for Fisher |
| `FISHER_SEQ_LEN` | `64` | `64` | Tokens per Fisher window (ending at the answer) |
| `FISHER_TOP_K_RATIO` | `0.08` | `0.08` | Fraction of Fisher entries kept |
| `SKIP_FISHER` | `0` | `0` | Skip Fisher (next run has no EWC anchor) |
| `FREE_OPTIMIZER_BEFORE_FISHER` | `1` | `1` | Free optimizer RAM first |

### Memory guards & housekeeping

| Variable | Default | CI | Meaning |
|:---|:---|:---|:---|
| `HARD_RAM_GUARD` | `0` | `1` | Enable the hard stop |
| `MAX_RAM_GB` / `MAX_RAM_PCT` | off | `14.5` / – | Hard-stop thresholds |
| `SOFT_RAM_GB` / `SOFT_RAM_PCT` | off | `14.0` / `84` | Sequence-truncation thresholds |
| `MALLOC_ARENA_MAX` | glibc default | `2` | Limit malloc arenas (RSS creep) |
| `MIN_THROTTLE_SEQ_LEN` | `128` | `64` | Floor for truncation |
| `GC_EVERY_STEPS` / `GC_EVERY_MICROSTEPS` | `5` / `4` | `2` / `4` | Python GC cadence |
| `SKIP_OPTIMIZER_SAVE` | `0` | `1` | Don't save optimizer state mid-run |
| `FORCE_BIN_SAVE` | `0` | – | Save `pytorch_model.bin` (Windows mmap workaround) |
| `COMET_API_KEY` / `COMET_CONTINUOUS` | – / `1` | secret / `1` | Experiment tracking; one experiment across runs |
| `DEBUG_STEPS` | `0` | `0` | Verbose per-micro-step logging |
| `FAST_MODE` / `SMOKE_TEST` | `0` | – | Quick debug run / tiny random model |

---

## Failure handling

- **>50 `[ERROR]` lines or a fatal pattern** (`RuntimeError`, `FATAL`, NaN): the workflow
  opens or comments on a `training-failure` GitHub issue. The checkpoint is still uploaded.
- **NaN loss / non-finite grads**: that batch or step is skipped.
- **Exit 143** (SIGTERM, usually a backward-pass OOM): the guards check between
  micro-steps and cannot catch a spike *inside* `backward()`. Lower `BLOCK_SIZE` or
  `SOFT_RAM_GB`.
- **Hub 429**: loads retry with backoff, then fall back to the `HF_HOME` cache, which
  `actions/cache` persists.

## Running locally

```bash
SMOKE_TEST=1 python train.py                       # tiny random model, no downloads
FAST_MODE=1 python train.py                        # real model, 5 steps, tiny blocks
HF_TOKEN=... TRAIN_TIME_BUDGET_MIN=30 python train.py
```

Training a 0.6B model needs a CUDA GPU or a fast x86 CPU. On a Snapdragon X laptop, leave
training to CI and use the NPU for inference ([npu.md](npu.md)).
