# Running Meridian.AI on a Snapdragon X NPU

Meridian.AI can run locally on the **Qualcomm Hexagon NPU** in Snapdragon X Elite / X Plus
laptops. Microsoft's [Windows ML CLI](https://microsoft.github.io/winml-cli/) compiles the
model once into an NPU bundle. onnxruntime-genai then runs every prompt on the NPU through
Qualcomm's QNN execution provider, not on the CPU.

## What the NPU can and cannot do

| Job | NPU? | Where it runs |
|:---|:---|:---|
| **Inference / chat** | Yes | Hexagon NPU, 8-bit weights / 16-bit activations (w8a16) |
| **Finance QA eval** | Yes | `scripts/npu_chat.py --eval` |
| **Training** | **No** | GitHub Actions (see [training_pipeline.md](training_pipeline.md)) |

The Hexagon NPU is an inference accelerator: its runtime (QNN) executes compiled, quantized
graphs and has no backward pass or optimizer. No framework (PyTorch, ONNX Runtime training,
QNN) can train on it, and PyTorch has no Adreno GPU backend on Windows either. Training
stays on CI, and the laptop runs what CI produces.

## Why the base model is Qwen3

Windows ML ships a one-command NPU recipe for the **Qwen3** decoder family (`qwen3`
model type). Qwen2.5 has no recipe, and Qwen3.5's hybrid linear-attention layers have none
either. Meridian moved to `Qwen/Qwen3-0.6B-Base` in v1.1.0 partly for this reason (and
partly because it is a much stronger base; see the [CHANGELOG](CHANGELOG.md)). A
checkpoint from before v1.1.0 (Qwen2.5) cannot be compiled for the NPU.

## Setup

Two Python environments are needed. The build tools ship for x64 Python, and NPU access
needs native ARM64 Python. [uv](https://docs.astral.sh/uv/) manages both;
`pip install uv` if you don't have it.

```powershell
# 1. Build environment (x64 Python under emulation): exports + quantizes the model
uv venv --python cpython-3.13-windows-x86_64-none .venv-x64
uv pip install --python .venv-x64\Scripts\python.exe winml-cli

# 2. Runtime environment (native ARM64 Python): runs the model on the NPU
uv venv --python cpython-3.13-windows-aarch64-none .venv-arm64
uv pip install --python .venv-arm64\Scripts\python.exe onnxruntime-genai onnxruntime-qnn
```

`onnxruntime-qnn` is a plugin package that bundles Qualcomm's QNN/HTP libraries
(including the Hexagon V73 backend the X Elite uses), so it needs no SDK install and no
Windows ML catalog download. Requirements: Windows 11 24H2+ and a current Qualcomm NPU
driver.

> **Install pitfalls (both hit while setting this up):**
> - Use Python **3.13** for the build venv, not 3.14. `winml-cli` 0.4.0 pins scipy 1.15.3,
>   which has no 3.14 wheel, so the install tries to compile scipy from source and fails.
> - Don't install `winml-cli` into the ARM64 venv. Its `pyarrow` dependency has no
>   Windows-ARM64 wheel, so the install fails.

## 1. Build the NPU bundle (one time per checkpoint)

```powershell
# Latest hourly checkpoint from the Hub
.venv-x64\Scripts\python.exe scripts\npu_export.py --from-hub --winml .venv-x64\Scripts\winml.exe

# ...or a local checkpoint folder
.venv-x64\Scripts\python.exe scripts\npu_export.py --checkpoint .\checkpoint --winml .venv-x64\Scripts\winml.exe
```

This copies only the inference files (weights, config, tokenizer) into `npu_src/`, then runs:

```
winml build -m npu_src -o npu_bundle --export-type optimized --ep qnn --device npu
```

The result, `npu_bundle/`, holds the prefill and decode graphs for the NPU (`ctx.onnx`,
`iter.onnx`, w8a16), small CPU-side embedding and LM-head graphs, the tokenizer, and
`genai_config.json`. Building is a compile step: it exports the graph and quantizes the
weights, including a short calibration pass. It is not a run of the model.

## 2. Run it on the NPU

```powershell
.venv-arm64\Scripts\python.exe scripts\npu_chat.py                     # interactive
.venv-arm64\Scripts\python.exe scripts\npu_chat.py -p "What is a bond's duration?"
.venv-arm64\Scripts\python.exe scripts\npu_chat.py --eval              # 24-question finance QA
```

The first load compiles the graphs for the NPU and can take a few minutes.

`npu_chat.py` **will not run the model on the CPU.** It exits with an error unless all three
of these hold:

1. The interpreter is native ARM64. x64 Python under emulation cannot reach the NPU.
2. The QNN provider registers and exposes a device of type `NPU`.
3. The bundle's `genai_config.json` routes the decoder graphs to QNN.

## Troubleshooting

- **`This Python is not native ARM64`.** You ran `npu_chat.py` with the x64 build venv, or
  with a system Python installed as x64 (check: `python -c "import sys; print(sys.version)"`
  shows `AMD64`). Use `.venv-arm64`.
- **`exposes no NPU device`.** The QNN plugin loaded but found no Hexagon NPU. Update the
  Qualcomm NPU driver from Windows Update or the OEM.
- **`model_type 'qwen2'` error from `npu_export.py`.** The checkpoint predates v1.1.0. Wait
  for the first Qwen3 training run to upload, or point `npu_export.py --checkpoint` at a
  local copy of `Qwen/Qwen3-0.6B-Base` to try the toolchain.
- **Windows ML catalog route.** Windows ML can also supply the QNN provider through its
  provider catalog (the `windowsml` package, `EpCatalog`). On the test machine (Insider
  build 26300) the catalog listed `QNNExecutionProvider` as `NotPresent`, and
  `ensure_ready()` timed out twice downloading it. `onnxruntime-qnn` avoids that dependency.
- **Answers run on past the question.** The model is trained on the `### Instruction / ###
  Response` format. `npu_chat.py` stops at EOS or when the model starts a new
  `### Instruction`.

## Status

Checked on a Snapdragon X Elite (X1E78100), Windows 11 build 26300:

- **Verified.** In the ARM64 venv, `onnxruntime-qnn` 2.8.0 registers `QNNExecutionProvider`
  with onnxruntime 1.32 / onnxruntime-genai 0.20, and exposes the Hexagon **NPU** (and Adreno
  GPU) as devices. `npu_chat.py`'s startup checks pass on ARM64 and correctly refuse x64
  Python. `winml-cli` 0.4.0 installs in the x64 venv and detects the NPU. `winml inspect`
  resolves both `Qwen/Qwen3-0.6B-Base` and a local Qwen3 checkpoint folder through the same
  export pipeline. The `--export-type optimized --ep qnn --device npu` flags match the CLI's
  own `build --help`.
- **Not yet run.** A full bundle build of a fine-tuned Meridian checkpoint, and an NPU
  generation from it. No Qwen3 checkpoint exists until the first v1.1.0 CI run uploads one.
