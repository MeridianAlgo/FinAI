"""Run Meridian.AI on the Snapdragon X Hexagon NPU.

Loads a bundle built by ``scripts/npu_export.py`` with onnxruntime-genai, through the
Qualcomm QNN execution provider from the ``onnxruntime-qnn`` plugin package. It refuses to
run unless the QNN provider exposes an NPU device and the bundle routes its transformer
graphs to QNN, so there is no silent CPU fallback.

Needs a *native ARM64* Python (see docs/npu.md):

    pip install onnxruntime-genai onnxruntime-qnn

    python scripts/npu_chat.py                          # interactive prompt
    python scripts/npu_chat.py -p "What is a bond's duration?"
    python scripts/npu_chat.py --eval                   # finance QA score, on the NPU

The first load compiles the graphs for the NPU and can take a few minutes.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meridian.finance_qa import FINANCE_QA, PROMPT_TEMPLATE, grade_answer  # noqa: E402

QNN_EP = "QNNExecutionProvider"


def fail(msg: str) -> None:
    sys.exit(f"[FAIL] {msg}")


def register_qnn():
    """Register the QNN plugin with onnxruntime + genai; return the genai module."""
    if platform.machine().upper() not in {"ARM64", "AARCH64"} or "AMD64" in sys.version:
        fail(
            "This Python is not native ARM64 (x64 under emulation cannot reach the NPU). "
            "Use the ARM64 venv from docs/npu.md."
        )
    try:
        import onnxruntime as ort
        import onnxruntime_genai as og
        import onnxruntime_qnn
    except ImportError as e:
        fail(f"{e.name} is missing: pip install onnxruntime-genai onnxruntime-qnn")

    lib = os.path.join(onnxruntime_qnn.LIB_DIR_FULL_PATH, "onnxruntime_providers_qnn.dll")
    ort.register_execution_provider_library(QNN_EP, lib)
    og.register_execution_provider_library(QNN_EP, lib)
    npus = [d for d in ort.get_ep_devices() if d.ep_name == QNN_EP and d.device.type.name == "NPU"]
    if not npus:
        fail("The QNN provider loaded but exposes no NPU device. Update the Qualcomm NPU driver.")
    return og


def check_bundle_targets_npu(bundle: str) -> None:
    """The transformer stages must be configured for QNN, otherwise they would run on CPU."""
    cfg_path = os.path.join(bundle, "genai_config.json")
    if not os.path.exists(cfg_path):
        fail(f"{bundle} is not a bundle. Build one: python scripts/npu_export.py")
    with open(cfg_path) as f:
        decoder = json.load(f).get("model", {}).get("decoder", {})
    if "qnn" not in json.dumps(decoder).lower():
        fail(
            f"{cfg_path} does not route the decoder to QNN, so it would run on the CPU. "
            "Rebuild with scripts/npu_export.py (it passes --ep qnn --device npu)."
        )


class NpuModel:
    def __init__(self, bundle: str):
        og = register_qnn()
        check_bundle_targets_npu(bundle)
        t0 = time.time()
        self.og = og
        self.model = og.Model(og.Config(bundle))  # per-stage providers come from the bundle
        self.tokenizer = og.Tokenizer(self.model)
        print(f"[OK] Loaded {bundle} on the Hexagon NPU in {time.time() - t0:.1f}s")

    def answer(self, question: str, max_new_tokens: int, stream: bool = False) -> str:
        params = self.og.GeneratorParams(self.model)
        # max_length is left to the bundle: its static NPU graphs have a fixed KV length.
        params.set_search_options(do_sample=False, repetition_penalty=1.1)
        gen = self.og.Generator(self.model, params)
        gen.append_tokens(self.tokenizer.encode(PROMPT_TEMPLATE.format(question=question)))
        decoder = self.tokenizer.create_stream()
        text = ""
        for _ in range(max_new_tokens):
            if gen.is_done():  # EOS or KV buffer full
                break
            gen.generate_next_token()
            piece = decoder.decode(gen.get_next_tokens()[0])
            text += piece
            if stream:
                print(piece, end="", flush=True)
            # The Instruction/Response format has no stop token besides EOS; stop if the
            # model starts a new turn on its own.
            if "### Instruction" in text:
                break
        if stream:
            print()
        return text.split("### Instruction")[0].strip()


def run_eval(npu: NpuModel, max_new_tokens: int) -> None:
    correct = 0
    t0 = time.time()
    for i, (question, rubric) in enumerate(FINANCE_QA, 1):
        reply = npu.answer(question, max_new_tokens)
        ok = grade_answer(reply, rubric)
        correct += ok
        print(f"  [{'PASS' if ok else 'FAIL'}] Q{i}: {question}\n         A: {reply[:140]}")
    n = len(FINANCE_QA)
    print(f"\n  Finance QA on NPU: {correct}/{n} = {correct / n:.1%} ({time.time() - t0:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", default="./npu_bundle")
    ap.add_argument("-p", "--prompt", help="answer one question and exit")
    ap.add_argument("--eval", action="store_true", help="score the finance QA probe set")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()

    npu = NpuModel(args.bundle)
    if args.eval:
        run_eval(npu, min(args.max_new_tokens, 64))
    elif args.prompt:
        npu.answer(args.prompt, args.max_new_tokens, stream=True)
    else:
        print("Meridian.AI on the NPU. Empty line to quit.")
        while q := input("\n> ").strip():
            npu.answer(q, args.max_new_tokens, stream=True)


if __name__ == "__main__":
    main()
