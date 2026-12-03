# Meridian.AI — Changelog

All notable changes across training versions are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

> **Versioning note (2026-06-05):** `v1.0.0` is the first **production** release.
> Every version below it (`6.0.1`, `6.0.0`, `5.1.x`, `5.0.0`, `4.0.0`, `3.0.0`, `2.0.0`,
> and the original `0.1.0` prototype) was a **pre-production test / research iteration**.
> The corresponding git tags (`v1.0.0-smollm2`, `v2.0.0-qwen`, `v5.1.0`, `v5.1.1`,
> `v6.0.0`) have been **deleted** — they were experimental checkpoints, not releases.
> History is preserved below for the engineering audit trail.

---

## [1.2.0] — 2026-12-03 — Newer datasets, 768-token examples, FinanceMTEB fixes

### Changed — dataset mix

Re-chosen from the Hub's 2025–26 releases by measuring candidates on shuffled samples
(answer length in Qwen3 tokens, structure, licence). See
[training_pipeline.md](training_pipeline.md#why-these-v120-december-2026) for the candidates
that were rejected and why.

| Dataset | Share | |
|:---|---:|:---|
| `Josephgflowers/Finance-Instruct-500k` (2025, Apache-2.0) | 57% | **new**: replaces finance-alpaca (2023) and Sujet (2024, included inside it) |
| `HuggingFaceTB/smoltalk2` smol-magpie-ultra (2025, Apache-2.0) | 26% | **new**: replaces alpaca-cleaned (2023) and OpenMathInstruct-2 |
| 7 FinanceMTEB labelled sets | 17% | kept, fixed (below) |

Removed: fineweb-edu, FinGPT sentiment, nickmuchi/financial-classification, synthetic PII.
9 datasets stream instead of 21, and none is "heavy".

- **`BLOCK_SIZE` 256 → 768.** Modern instruction answers have a median of ~450 tokens: at
  256, only 3% of Finance-Instruct-500k fit, so nearly every answer was cut off before its
  EOS. At 768, 96% fit.
- **`DROP_TRUNCATED=1`**: instruction examples that don't fit are skipped, not truncated, so
  every trained answer ends with EOS (800/800 measured).
- **Chat-format datasets** (`messages_field`): first user turn → first reply, `<think>`
  stripped, tool-call rows skipped.

### Fixed — FinanceMTEB

- 12 of 19 entries had **never produced an example**. Some read a missing `text` column (it
  is `sentence`). FinQA, TAT-QA, AlphaFin, FinTruthQA and TradeTheEvent are retrieval
  qrels with no text.
- **Scrambled labels.** A shared `{0: negative, 1: neutral, 2: positive}` map was applied to
  sets whose codes differ: FinSent (`0` = neutral, `2` = negative) was fully inverted, and FiQA
  taught every positive example as "neutral". ESG answered `3`, and FLS trained as
  unlabelled text. All kept sets now use their `label_text` column. FOMC stance and FLS
  train for the first time.

### Verified on CI ([dry run 47149780926](https://github.com/MeridianAlgo/FinAI/actions/runs/47149780926))

60-minute budget reached cleanly after 68 steps (168k tokens, **46 tok/s**). RAM was flat at
**9.1–9.8 GB** with 0 throttles, data prefetch took 59 s, and Fisher and the save completed.
Both smoke prompts passed.

---

## [1.1.0] — 2026-12-02 — Qwen3 base, 20x faster training, NPU inference

> **Breaking for the Hub checkpoint:** the first CI run on this version detects that
> `checkpoint/` was trained from Qwen2.5-0.5B, retires it, and restarts from
> `Qwen/Qwen3-0.6B-Base` (`global_step` resets to 0; the data cursor is kept). The old
> weights remain in the Hub repo's git history.

### Changed — base model: Qwen2.5-0.5B → Qwen3-0.6B-Base

- Stronger at the same scale (base models, Qwen3 technical report): MMLU 47.5 → 52.8, GSM8K
  41.6 → 59.6, pretraining 18T → 36T tokens.
- Still a plain dense transformer. Qwen3.5-0.8B-Base was rejected because 18 of its 24
  layers are Gated-DeltaNet linear attention with no fused CPU kernels, it carries an unused
  vision tower, and Windows ML has no NPU recipe for it.
- Windows ML's NPU bundle recipe covers the `qwen3` family, which is what makes on-device
  NPU inference possible (below).
- The old fine-tune was not worth preserving. After ~37k steps (~19M tokens) it scored
  87.5% on the finance QA probe against base Qwen2.5's 91.7%.
- `BASE_MODEL` is now configurable. `checkpoint/meridian_meta.json` records the base a
  checkpoint came from; a mismatch triggers a clean switch and moves the old files to
  `checkpoint_retired/`.

### Fixed — the model was never trained to stop

- Qwen's `pad_token_id` equals its `eos_token_id`, and the pipeline built labels and
  attention masks with `ids == pad_id`. So **every real EOS token was masked out of the
  loss and the attention**, and the model never learned to end an answer. That is why
  inference needed `repetition_penalty=1.3` and `no_repeat_ngram_size=3`. Masks are now
  built from sequence lengths, in both the pipeline and the collate function.
- Templated classification items with no label used to train "answer with nothing";
  they are now dropped.

### Changed — training quality

- **Answer-only loss** (`LOSS_ON_PROMPT=0`): prompt tokens get label `-100`.
- **Effective batch 2 → 8** (`GRAD_ACCUM` 2 → 8): batch-1/2 updates had grad norms ~170
  and were eroding base knowledge. Affordable now that steps are ~20x faster.
- **Frozen tied embeddings** (`FREEZE_EMBEDDINGS=1`): 156M fewer trainable params, ~0.6 GB
  fewer fp32 gradients, less drift.
- **LR 5e-5 → 3e-5** to match the larger batch and the stronger base.

### Performance — ~20x training throughput

- **`DTYPE` bfloat16 → float32** in `train.yml`. The runner's EPYC 7763 has no
  AVX512-BF16/AMX, so bf16 was emulated in software: measured 1.0 tok/s, with fp32 20x
  faster (benchmark of 2026-08-12). **Measured on CI: 27 tok/s** for Qwen3-0.6B in fp32,
  **70 tok/s** with prefetched data.
- **Clean time budget** (`TRAIN_TIME_BUDGET_MIN=60`): the trainer stops at a step boundary
  and still computes Fisher and saves. Before, the workflow's `timeout 4800` killed the
  process and lost the run. `MAX_STEPS` 150 → 200 as an upper bound.
- Removed `train.py`'s own gradient-checkpointing toggle (it defaulted *on*, contradicting
  the trainer's documented *off* default); `GRADIENT_CHECKPOINTING` is now read in one place.

### Added — Snapdragon X NPU inference

- `scripts/npu_export.py` compiles a checkpoint into a w8a16 onnxruntime-genai bundle for
  the Hexagon NPU via `winml build --export-type optimized --ep qnn --device npu`.
- `scripts/npu_chat.py` chats or runs the finance QA eval on the NPU (onnxruntime-genai +
  `onnxruntime-qnn` in native ARM64 Python). It refuses to run unless the NPU is actually
  the target; there is no CPU fallback.
- `meridian/finance_qa.py`: the QA probe set, shared by `evaluate_model.py` and the NPU
  runner.
- `docs/npu.md`: setup, verification status and pitfalls.

### Fixed — found by the CI dry run

The first full dry run of 1.1.0 on the real runner ([run 47029741584](https://github.com/MeridianAlgo/FinAI/actions/runs/47029741584))
measured **27 tok/s** (up from 1.0) and completed 80 steps, Fisher and save in 40 minutes.
It also surfaced three problems, fixed before release:

- **The data mix ignored its weights.** The round-robin gave each dataset
  `max(1, int(weight*10))` slots, so ~20 classification sets at weight 0.01 got as many slots
  as datasets weighted 10–20x higher. One-word labels were ~78% of samples, and with
  answer-only loss the model answered "Explain compound interest briefly." with
  `positive`. Datasets are now sampled in proportion to their weights.
- **Fisher peaked at 15.1 GB of 16.8 GB.** It reopened every data stream to draw 20 batches,
  and it cropped each batch to its *first* 64 tokens, which under answer-only loss are all
  masked prompt (a NaN loss). Fisher now uses the last 20 training micro-batches, cropped to
  the window ending at the answer, and skips non-finite samples.
- **The soft RAM cap fired on 298 batches for nothing.** RSS is a ~13 GB baseline (model +
  pipeline), not activation peaks, so truncating sequences didn't lower it. The soft cap
  moved to 14.0 GB (just under the 14.5 GB hard guard), and `MALLOC_ARENA_MAX=2` was added
  against the ~0.03 GB/min creep. A hard-guard stop now still computes Fisher and saves,
  instead of returning without an EWC anchor.
- **Streaming during training filled RAM.** Dry run 2 had the fixes above, and both smoke
  prompts answered properly ("Compound interest is a financial concept where..."). But RSS
  climbed 13.0 → 14.5 GB in 6 minutes and the hard guard stopped it after 16 steps. That
  was a clean stop: Fisher and the save still ran. `train.py` now prefetches the run's
  examples (`MAX_STEPS × GRAD_ACCUM`), closes the streams and releases Arrow and glibc
  memory before training. Dry run 3: **RAM 7.5–8.0 GB flat, 70 tok/s, 130 steps in 36
  min**, loss 3.23 → 1.33, both smoke prompts OK.
- `MAX_STEPS` 80 → 200, so the 60-minute budget is the binding limit.
- `train.yml` gained `dry_run` and `time_budget_min` dispatch inputs. A dry run trains with
  production settings but skips the Hub upload, git sync and failure issue.

### Docs

- README, model card, `architecture.md`, `training_pipeline.md` and `setup_and_usage.md`
  rewritten. The previous versions still described a custom Sparse-MoE model that was
  deleted in `d17560d1`, Qwen2.5 specs, and CI values that no longer matched `train.yml`.
- Complete environment-variable reference in `training_pipeline.md`.

### Tests

- New: EOS is supervised and attended, prompt masking, the `LOSS_ON_PROMPT` flag, dropping
  unlabeled template items and over-long prompts, collate padding, the time budget, the
  base-switch helpers, weighted sampling (fails on the old round-robin with a 0.50 share),
  the Fisher window, Fisher still being saved after a RAM-guard stop, and prefetch
  (exact count, streams closed, replayable).

---

## [1.0.2] — 2026-06-05 — Observability

> **Fixes empty/sparse Comet loss graphs.** Audit of the Comet project showed many runs
> logged **0 or 1 loss points**, so the graphs were effectively blank.

### Fixed — loss graphs not rendering

- **Root cause:** loss was only logged every `log_steps` (5) optimizer steps, and many runs
  either died before the first log (OOM/429) or stalled after a handful of steps — so Comet
  received 0–1 points and drew no curve. Each hourly run was also a *separate* Comet
  experiment, so there was no continuous training curve across runs.
- **Fixes:**
  - **Log metrics every optimizer step** (not every 5) so the curve is dense even for short
    or stalling runs. Console printing stays on the `log_steps` cadence to avoid log spam.
  - **Always log an initial datapoint** at the first forward pass (`[CASCADE CHECK]`), so a
    run that's killed before completing a step still contributes a point.
  - **Continuous experiment** — by default the trainer now *resumes one persistent Comet
    experiment* across hourly runs (key stored in `checkpoint/comet_experiment.json`, which
    round-trips through HF). Loss/perplexity now form a single continuous curve over
    `global_step`. Set `COMET_CONTINUOUS=0` for the old per-run behaviour.
  - **Added `ewc_loss`** as its own metric; `tokens_per_sec` is now logged every step so
    throughput stalls are visible on a graph.
  - `log_steps` is configurable via `LOG_STEPS`.

### Known issue (surfaced, not yet fixed)

- Some runs complete only ~5–7 optimizer steps in the 80-minute window (vs ~120 for healthy
  runs) — a throughput collapse, most likely dataset-stream stalls. It's now visible via the
  per-step `tokens_per_sec` metric and is the next thing to investigate.

---

## [1.0.1] — 2026-06-05 — Hotfix

> **Hotfix:** the hourly CI run kept dying with HuggingFace **HTTP 429 (Too Many Requests)**
> while downloading the `Qwen/Qwen2.5-0.5B` base model.

### Fixed — CI training killed by HF 429 rate limiting

- **Root cause:** when the checkpoint pull didn't land a local `model.safetensors`,
  `train.py` re-downloaded the **base model from HuggingFace on every run**. Shared GitHub
  Actions IPs get aggressively rate-limited, so `config.json` HEAD requests returned 429,
  exhausted the 5 built-in retries, and the run crashed with `OSError: couldn't connect`.
  Nothing persisted the base model between runs, so every hour hammered the Hub again.
- **Fixes:**
  - **Persistent HF cache** — the workflow now caches `HF_HOME` (`actions/cache`, key
    `hf-cache-qwen2.5-0.5b-v1`). The base model + tokenizer download once and are reused;
    when HF returns 429, transformers transparently falls back to the cached copy instead
    of failing.
  - **Resilient loaders in `train.py`** — base-model and tokenizer loads now pass `HF_TOKEN`,
    retry with exponential backoff (`hf_load_with_retry`), and finally fall back to the local
    cache (`local_files_only=True`).
  - **Tokenizer prefers the checkpoint** — when a tokenizer is present in `./checkpoint`, it
    loads from there (zero Hub calls) instead of re-fetching from Qwen every run.
  - **Checkpoint pull retries** — `snapshot_download` now retries 3× with backoff.
  - Added `HF_HUB_DOWNLOAD_TIMEOUT=60` to the training job.

---

## [1.0.0] — 2026-06-05 — **Production**

> **First production release.** Promotes the continually-trained Qwen2.5-0.5B finance model
> out of the test phase, and fixes the hourly CI run that was dying with `exit code 143`.

### Fixed — CI training killed with exit code 143 (SIGTERM)

- **Root cause:** the hourly run was being SIGTERM-killed (`128 + 15 = 143`) by the GitHub
  Actions runner during the **first backward pass**. The log signature was output that
  stopped immediately after `[CASCADE CHECK] Initial Loss of this run: ...` — the forward
  pass succeeded, but backprop pushed peak RAM past the ~16 GB runner ceiling. Because the
  kill hit the whole step process tree, the workflow's `exit 0` safety net never ran, so the
  step surfaced 143 instead of a clean early-stop.
- **Why the guards missed it:** `_memory_guard()` / soft-throttle only evaluate *between*
  micro-steps, so they cannot intercept a memory spike that happens *inside* a single
  `backward()` call. The `BLOCK_SIZE` jump `256 → 512` in v6.0.0 is what started tripping
  this intermittently on 16 GB runners.
- **Fix:** lowered the per-step activation peak and made throttling more aggressive:
  - `BLOCK_SIZE` `512 → 384`
  - `SOFT_RAM_GB` `12.5 → 11.0` (sequence truncation kicks in earlier)
  - `MAX_RAM_GB` `14.5 → 14.0` (more headroom before the hard guard)

### Changed

- Version banner in `train.py` updated to `v1.0.0 (Production)`.
- README version badge → `1.0.0 Production`; added a **Training Status & Observability**
  section (live signals, how to read a run, current trajectory) and an exit-143
  troubleshooting entry.

### Docs & Repository Layout

- `README.md`, `docs/training_pipeline.md`, and `docs/setup_and_usage.md` updated to v1.0.0
  defaults.
- **Split the GitHub README from the HuggingFace model card.** The root `README.md` no
  longer carries YAML frontmatter (which GitHub rendered as an ugly metadata table at the
  top of the repo page). A dedicated `MODEL_CARD.md` now carries the frontmatter and is what
  CI uploads to HuggingFace as the model card.
- **Moved `CHANGELOG.md` → `docs/CHANGELOG.md`** so all documentation lives under `docs/`.
- **Removed the `examples/` directory** — the inference/usage snippets in `README.md` and
  `docs/setup_and_usage.md` cover the same ground.
- `scripts/` retained: the CI seed job runs `scripts/seed_hf_repo.py`, and the others are
  referenced operational/diagnostic tooling.

---

## [6.0.1] — 2026-05-26

> **Hotfix batch:** Four critical fixes discovered after v6.0.0 deploy.

### Changes

#### Critical — Training Throughput (was 5 steps/run, target 120+)
- **Replace `.skip()` with `.shuffle(seed)` in FinanceDataPipeline** — The previous approach called `dataset.skip(N)` on each streaming dataset, which downloads and discards thousands of items before yielding training examples. With `processed_items=67,720`, this took ~70 minutes per run — leaving only ~5 actual training steps in the 80-minute timeout window. New approach: each run derives a shuffle seed from the `processed_items` counter so different runs sample different dataset regions without the skip overhead. Training throughput: ~5 steps/run → ~120+ steps/run.

#### Critical — EWC State File Size (1.88 GB → ~158 MB)
- **Fix EWC pruning: top-K-ratio by Fisher magnitude** — The previous `FISHER_THRESHOLD` per-element check kept entire parameter tensors if ANY element exceeded the threshold — resulting in all 494M parameters being retained (1.88 GB file). New approach: keep top 8% of parameters by total Fisher magnitude (`FISHER_TOP_K_RATIO=0.08`). Result: ~39.5M params kept, ~158 MB EWC state file.

#### High — Broken Dataset
- **Replace `mhenrichsen/alpaca_data_cleaned` → `yahma/alpaca-cleaned`** — The `mhenrichsen/alpaca_data_cleaned` dataset was removed from HuggingFace Hub, causing a `[FAIL]` on every training run. `yahma/alpaca-cleaned` is the canonical maintained version of the same Alpaca cleaned dataset.

#### Medium — CI Fixes
- **Fix `delete_patterns` prefix in Upload Checkpoint step** — The `upload_folder(path_in_repo='checkpoint', delete_patterns=['checkpoint/pytorch_model.bin', ...])` was silently failing because huggingface_hub matches patterns relative to `path_in_repo`. Corrected to `['pytorch_model.bin', ...]`.
- **Add generation smoke test** — After each upload, run 2 finance prompts and log response quality (token count, uniqueness ratio). Catches silent generation failures before the next run builds on a broken checkpoint.

---

## [6.0.0] — 2026-05-26

> **Goal:** Fix factual accuracy failures, increase context window, reduce EWC overconstraint, shrink EWC state file from 1.88 GB to <200 MB, and improve per-run training throughput.

### Changes

#### Training Pipeline
- **BLOCK_SIZE: 256 → 512** — Doubles the context window per training sample. The current 256-token limit prevents the model from learning multi-step financial reasoning (e.g. DCF calculations, full option-pricing derivations).
- **MAX_BYTES: 15 MB → 25 MB** — More data per hourly run. At 15 MB the model processes ~240 examples per run; 25 MB raises this to ~400.
- **MAX_STEPS: 150 (unchanged)** — With BLOCK_SIZE doubling from 256 → 512, each step is ~2× more compute-intensive. Keeping MAX_STEPS at 150 maintains a comfortable margin within the 90-minute CI runner timeout (~60 min estimated).
- **EWC_LAMBDA: 500.0 → 75.0** — The current lambda=500 is overly conservative and has likely been slowing knowledge acquisition. Fisher estimates from only 5 samples at 500× strength overconstrain updates. Reducing to 75 balances retention with plasticity.
- **EWC_SAMPLES: 5 → 20** — The 5-sample Fisher estimate is too noisy. 20 samples gives a stable diagonal approximation without significant RAM overhead.
- **FISHER_THRESHOLD: 1e-4 → 5e-4** — The current threshold leaves the EWC state file at 1.88 GB (larger than the model itself at 942 MB). Raising the threshold to 5e-4 will prune ~80% of low-signal entries and bring EWC state down to ~200 MB.
- **GRAD_ACCUM: 8 → 4** — Reduces effective batch size, which can help with generalization on diverse finance tasks at the cost of slightly noisier gradients.

#### Dataset Curriculum
- **Add `yahma/alpaca-cleaned`** (weight 0.05) — Cleaned instruction-following data to improve response format consistency.
- **Reduce `nvidia/OpenMathInstruct-2` weight: 0.25 → 0.15** — Math instruction data is less critical than finance-specific factual data. The current 25% weight is too high given the factual errors observed.
- **Increase `sujet-ai/Sujet-Finance-Instruct-177k` weight: 0.12 → 0.18** — This is the highest-quality finance instruction dataset in the mix; increasing its share improves answer quality.

#### Architecture (Custom meridian/ module)
- **Fix NumeracyEncoder heuristic** — Current implementation uses `input_ids % 32` which is token-ID modulo, completely unrelated to actual numeric magnitude. New approach: detect digit tokens using the tokenizer vocabulary, assign magnitude buckets based on actual decoded numeric values.
- **Document architecture/training split clearly** — The custom `MeridianForCausalLM` is a research reference implementation, not what is trained in CI. This will be clearly marked in code, README, and docs.

#### Code Quality
- **Remove duplicate model.safetensors + pytorch_model.bin on HF** — Both files exist (totaling ~1.88 GB) because the CI `delete_patterns` fix was never applied retroactively. Cleanup script added.
- **Perplexity tracked per run** — Add validation perplexity logging to CI output and Comet ML so training progress is quantitatively visible.
- **Generation smoke test in CI** — After uploading, run 2 finance prompts and assert response length > 50 tokens to catch silent generation failures.

---

## [5.1.0] — 2026-02-26 to 2026-05-26 (3-month window)

> **Status: Active — 3 months of hourly training completed**

### Summary (Diagnostic — 2026-05-26)
- **Total items processed:** 64,464
- **Model perplexity on finance text:** 6.78 (excellent)
- **Generation quality (surface):** Good — coherent, on-topic responses
- **Generation quality (factual):** Needs improvement — specific factual errors detected (see Issues)

### What Worked
- Hourly CI pipeline ran reliably for 3 months without human intervention
- EWC (Elastic Weight Consolidation) successfully prevented catastrophic forgetting — early financial knowledge is retained
- Model produces coherent, formatted `### Instruction: / ### Response:` completions
- Perplexity of 6.78 on finance text indicates strong language modeling on finance domain
- Low repetition rate (0%) across all test prompts
- No NaN loss explosions or OOM failures in recent runs (RAM guard + soft throttle working)
- Dataset curriculum mix (25+ finance datasets) provides good topic diversity

### Issues Found

#### Critical — Factual Errors
- **Black-Scholes misattribution**: Model attributes the Black-Scholes model to "William Stanley J. Sharpe" rather than Fischer Black and Myron Scholes (1973). Sharpe created the Sharpe Ratio. This is a concrete factual error.
- **Compound interest arithmetic error**: For $10,000 at 5% over 10 years, the correct answer is $16,288.95. The model generates incorrect intermediate values, suggesting OpenMathInstruct training hasn't correctly transferred to finance math.
- **Dollar-cost averaging label confusion**: Model uses non-standard acronym "CDAC" for dollar-cost averaging, suggesting label noise in training data.

#### High — Architecture Mismatch
- **Custom SMoE never trained**: The `meridian/` module (MeridianForCausalLM with SMoE, GQA, RoPE, SwiGLU) exists in the codebase but is **never used** by `train.py`. The training pipeline fine-tunes `Qwen/Qwen2.5-0.5B` (standard Qwen2ForCausalLM). The README previously implied the custom arch was the trained model.
- **README / architecture.md now clarifies this**, but the headline features (SMoE, custom GQA) are attributes of the research module, not the deployed checkpoint.

#### High — EWC State File Size
- **EWC state: 1,884 MB** — The Fisher matrix state file is larger than the model weights (942 MB). With `FISHER_THRESHOLD=1e-4`, too many low-value entries are retained.
- **Impact**: GitHub Actions runners have 16 GB RAM. Loading a 1.88 GB EWC file + 942 MB model at training start consumes 2.82 GB before any training activations.

#### Medium — Duplicate Model Files on HuggingFace
- Both `model.safetensors` (942.3 MB) and `pytorch_model.bin` (942.4 MB) exist in the HuggingFace checkpoint. This wastes ~942 MB of storage on HF and causes confusion about which is canonical.
- Root cause: the CI `delete_patterns` flag for pytorch_model.bin was added but didn't remove the existing file.

#### Medium — Hyperparameter Constraints
- `BLOCK_SIZE=256` limits the model to seeing only 256 tokens of context during training. Finance documents (10-K filings, earnings reports, multi-step calculations) require longer context.
- `EWC_LAMBDA=500` with only `EWC_SAMPLES=5` gives a noisy Fisher estimate at very high regularization — may be slowing learning in recent months.

#### Low — Stale Script References
- `scripts/evaluate_model.py` references `HuggingFaceTB/SmolLM2-360M` as the base model comparison target (wrong — project migrated to Qwen2.5-0.5B).
- `scripts/hf_download_and_test.py` defaults to `hpcai-tech/openmoe-base` instead of `meridianal/FinAI`.
- `scripts/nuke_repo.py` references `MeridianAlgo/FinAI-Lite` (wrong repo).

#### Low — Repository Cleanliness
- `timing_test.py` (root-level debug script) committed to repo.
- `scripts/check_comet.py`, `scripts/find_workspace.py`, `scripts/check_cascade.py` contain hardcoded Comet API keys and are dev-only utilities.
- `.cometml-runs/` binary artifact tracked in git.
- `docs/examples/` duplicates the top-level `examples/` directory.

---

## [5.0.0] — 2025-12-01 (approx.)

### Changed
- **Base model upgraded: GPT-2 / SmolLM2-360M → Qwen/Qwen2.5-0.5B** — Significantly larger and more capable backbone. Qwen2.5 has stronger pre-training on code and math, making it a better foundation for finance+math reasoning.
- **Optimizer switched to AdaFactor** — AdamW's optimizer state (~2× params = ~1 GB) was exceeding GitHub Actions RAM limits. AdaFactor's factored second-moment approximation reduces optimizer RAM by ~80%.
- **EWC lambda increased: 100 → 500** — Increased conservatism to prevent catastrophic forgetting with the new larger model.
- **Tokenizer: GPT-2 (50,257 tokens) → Qwen2.5 (151,665 tokens)** — Much larger vocabulary improves sub-word representation, especially for numbers and finance terminology.
- **Architecture module updated**: `meridian/model/` custom SMoE updated to match Qwen2.5 tokenizer vocabulary size (151,665).

### Added
- Hard RAM guard (emergency save + exit at 14.5 GB)
- Soft RAM throttle (sequence truncation at 12.5 GB / 80%)
- `SKIP_OPTIMIZER_SAVE` flag to avoid saving 2 GB optimizer state to HuggingFace
- `FREE_OPTIMIZER_BEFORE_FISHER` flag to free optimizer RAM before Fisher computation

---

## [4.0.0] — 2025-10-01 (approx.)

### Changed
- **Base model: SmolLM2-135M → SmolLM2-360M** — Increased model capacity for better finance reasoning.
- **EWC added**: First integration of Elastic Weight Consolidation for continual learning.
- **Dataset curriculum expanded** to 25+ HuggingFace finance datasets.
- **CI: GitHub Actions hourly training** established and stabilized.

### Added
- `meridian/training/ewc.py` — Fisher Information Matrix computation and EWC penalty
- `sujet-ai/Sujet-Finance-Instruct-177k` dataset (12% weight)
- `FinGPT/fingpt-sentiment-train` dataset
- Weighted dataset mixing with round-robin iteration
- Gradient checkpointing for memory efficiency

---

## [3.0.0] — 2025-08-01 (approx.)

### Changed
- **Architecture redesign**: `meridian/model/` introduced with custom SMoE Transformer.
  - Sparse Mixture-of-Experts (8 experts, top-2 routing)
  - Grouped Query Attention (GQA)
  - RoPE position embeddings (theta=500,000)
  - SwiGLU feed-forward
  - RMSNorm
  - Financial Numeracy Encoding
- **Training split**: Custom `MeridianForCausalLM` used for smoke tests; `AutoModelForCausalLM` (HF pretrained) used for hourly CI training.
- **Load-balancing aux loss** (Switch Transformer style) added to MoE router.

### Added
- `meridian/model/configuration.py` — `MeridianConfig(PretrainedConfig)`
- `meridian/model/modeling.py` — Full Meridian SMoE implementation
- `SMOKE_TEST=1` mode for CI architecture verification
- Comet ML experiment tracking integration

---

## [2.0.0] — 2025-06-01 (approx.)

### Changed
- **Base model: DistilGPT-2 → SmolLM2-135M** — First move to a modern, instruction-following capable backbone.
- **Training data**: Expanded from 3 datasets to 10 finance-focused datasets.
- **Instruction format**: Standardized `### Instruction: / ### Response:` template.

### Added
- `meridian/data/pipeline.py` — `FinanceDataPipeline` streaming curriculum
- Shuffle-seed dataset sampling for continual training diversity (skip-ahead replaced in v6.0.1)
- `dataset_state.json` persisted to git for cross-run seed derivation
- NaN loss detection and batch skipping

---

## [0.1.0] — 2025-03-01 (approx.) — *prototype (was tagged 1.0.0)*

### Initial Prototype
- Proof-of-concept finance LLM with hourly CI training on GitHub Actions.
- Base model: DistilGPT-2
- Training data: `gbharti/finance-alpaca`, `HuggingFaceFW/fineweb-edu`, `FinanceMTEB/financial_phrasebank`
- Simple trainer: AdamW, no gradient accumulation, no EWC
- Basic checkpoint save/load via HuggingFace Hub
