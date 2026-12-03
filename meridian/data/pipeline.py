"""Finance-Focused Data Pipeline.

Shuffle-seed-based dataset mixing with finance, math, and general knowledge.
Uses streaming to avoid downloading massive datasets. Each training run derives
a shuffle seed from the processed_items counter so it samples a different region
of each dataset without sequential .skip() overhead (which downloads thousands
of items before yielding a single training example).

Dataset mix (v6.0.0 weights):
 - 26% gbharti/finance-alpaca        (financial Q&A instructions)
 - 18% sujet-ai/Sujet-Finance-Instruct-177k  (high-quality finance instruct)
 - 15% nvidia/OpenMathInstruct-2     (math reasoning for quantitative finance)
 - 12% HuggingFaceFW/fineweb-edu    (general knowledge foundation)
 - 05% yahma/alpaca-cleaned               (general instruction format)
 - ~24% FinanceMTEB + FinGPT + misc  (sentiment, ESG, fraud, FLS, events, etc.)

Weights rebalanced in v6.0.0:
 - Reduced OpenMathInstruct 0.25→0.15 (math training caused factual confusion)
 - Increased Sujet-Finance-Instruct 0.12→0.18 (highest quality finance instruct)
 - Added yahma/alpaca-cleaned 0.05 (improves response format consistency)
"""

from __future__ import annotations

import gc
import itertools
import os
import random
import time
from typing import Iterator, Optional

import torch

# ponytail: datasets imported lazily in _load_one so smoke tests / create_smoke_dataloader
# don't require the heavy dep just to import this module.


class FinanceDataPipeline:
    """Streaming data pipeline with finance-focused curriculum mixing.

    Yields tokenized examples from multiple datasets with configurable
    mixing ratios. Supports skip-ahead for continual training resume.
    """

    # Dataset configurations: (name, config, text_field, weight)
    DATASETS = [
        {
            "name": "gbharti/finance-alpaca",
            "config": None,
            "split": "train",
            "text_field": "output",  # Financial instructions
            "instruction_field": "instruction",
            "weight": 0.26,
        },
        {
            "name": "nvidia/OpenMathInstruct-2",
            "config": None,
            "split": "train_1M",
            "text_field": "generated_solution",
            "instruction_field": "problem",
            "weight": 0.15,
            # "heavy": multi-GB Parquet row-groups. Only a capped number of heavy
            # datasets stream concurrently (see MAX_HEAVY_CONCURRENT) to bound RAM.
            "heavy": True,
        },
        {
            "name": "HuggingFaceFW/fineweb-edu",
            "config": "default",
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.12,
            "heavy": True,
        },
        {
            "name": "FinanceMTEB/financial_phrasebank",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following financial sentence.\n\nSentence:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/FinSent",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following sentence.\n\nSentence:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/OpenFinDataSentiment",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following financial text.\n\nText:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/FiQA_ABSA",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) expressed in the following finance-related text.\n\nText:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/SemEva2017_Headline",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following headline.\n\nHeadline:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/ESG",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "prompt_template": "Given the following text, classify it into the appropriate ESG-related category.\n\nText:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/FOMC",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.008,
        },
        {
            "name": "FinanceMTEB/FinancialFraud",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "prompt_template": "Determine whether the following case description indicates potential financial fraud. Answer with a short label.\n\nText:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/Complaints",
            "config": None,
            "split": "test",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "prompt_template": "Classify the product/category for the following financial complaint.\n\nComplaint:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/FLS",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.008,
        },
        {
            "name": "FinanceMTEB/FinFE",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.008,
        },
        {
            "name": "FinanceMTEB/FinEvaSentiment",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following text.\n\nText:\n{text}",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/FinChinaSentiment",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following text.\n\nText:\n{text}",
            "weight": 0.008,
        },
        {
            "name": "FinanceMTEB/TradeTheEventNews",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.008,
        },
        {
            "name": "FinanceMTEB/TradeTheEventEncyclopedia",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.008,
        },
        {
            "name": "FinanceMTEB/AlphaFin",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.008,
        },
        {
            "name": "FinanceMTEB/FinTruthQA",
            "config": None,
            "split": "train",
            "text_field": "answer",
            "instruction_field": "question",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/FinQA",
            "config": None,
            "split": "train",
            "text_field": "answer",
            "instruction_field": "question",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/TATQA",
            "config": None,
            "split": "train",
            "text_field": "answer",
            "instruction_field": "question",
            "weight": 0.010,
        },
        {
            "name": "FinanceMTEB/synthetic_pii_finance_en",
            "config": None,
            "split": "test",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.006,
        },
        {
            "name": "sujet-ai/Sujet-Finance-Instruct-177k",
            "config": None,
            "split": "train",
            "text_field": "answer",
            "instruction_field": "user_prompt",
            "weight": 0.18,
        },
        {
            "name": "FinGPT/fingpt-sentiment-train",
            "config": None,
            "split": "train",
            "text_field": "input",
            "instruction_field": None,
            "label_field": "output",
            "label_map": None,
            "prompt_template": "What is the sentiment of this news? Answer with: negative, neutral, or positive.\n\nNews:\n{text}",
            "weight": 0.04,
        },
        {
            "name": "nickmuchi/financial-classification",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "labels",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of this financial text.\n\nText:\n{text}",
            "weight": 0.02,
        },
        # High-quality general instruction-following — added v6.0.0 for format consistency
        {
            "name": "yahma/alpaca-cleaned",
            "config": None,
            "split": "train",
            "text_field": "output",
            "instruction_field": "instruction",
            "weight": 0.05,
        },
    ]

    LIGHT_DATASETS = [
        {
            "name": "gbharti/finance-alpaca",
            "config": None,
            "split": "train",
            "text_field": "output",
            "instruction_field": "instruction",
            "weight": 0.40,
        },
        {
            "name": "yahma/alpaca-cleaned",
            "config": None,
            "split": "train",
            "text_field": "output",
            "instruction_field": "instruction",
            "weight": 0.20,
        },
        {
            "name": "FinanceMTEB/financial_phrasebank",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following financial sentence.\n\nSentence:\n{text}",
            "weight": 0.06,
        },
        {
            "name": "FinanceMTEB/FinSent",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following sentence.\n\nSentence:\n{text}",
            "weight": 0.06,
        },
        {
            "name": "FinanceMTEB/OpenFinDataSentiment",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following financial text.\n\nText:\n{text}",
            "weight": 0.06,
        },
        {
            "name": "FinanceMTEB/FiQA_ABSA",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) expressed in the following finance-related text.\n\nText:\n{text}",
            "weight": 0.05,
        },
        {
            "name": "FinanceMTEB/SemEva2017_Headline",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following headline.\n\nHeadline:\n{text}",
            "weight": 0.05,
        },
        {
            "name": "FinanceMTEB/FinancialFraud",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "prompt_template": "Determine whether the following case description indicates potential financial fraud. Answer with a short label.\n\nText:\n{text}",
            "weight": 0.05,
        },
        {
            "name": "FinanceMTEB/Complaints",
            "config": None,
            "split": "test",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "prompt_template": "Classify the product/category for the following financial complaint.\n\nComplaint:\n{text}",
            "weight": 0.05,
        },
        {
            "name": "FinanceMTEB/FOMC",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.04,
        },
        {
            "name": "FinanceMTEB/ESG",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "prompt_template": "Given the following text, classify it into the appropriate ESG-related category.\n\nText:\n{text}",
            "weight": 0.04,
        },
        {
            "name": "FinanceMTEB/FLS",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.04,
        },
        {
            "name": "FinanceMTEB/FinFE",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.04,
        },
        {
            "name": "FinanceMTEB/FinEvaSentiment",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following text.\n\nText:\n{text}",
            "weight": 0.05,
        },
        {
            "name": "FinanceMTEB/FinChinaSentiment",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "label",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of the following text.\n\nText:\n{text}",
            "weight": 0.04,
        },
        {
            "name": "FinanceMTEB/TradeTheEventNews",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.03,
        },
        {
            "name": "FinanceMTEB/TradeTheEventEncyclopedia",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.03,
        },
        {
            "name": "FinanceMTEB/AlphaFin",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.03,
        },
        {
            "name": "FinanceMTEB/FinTruthQA",
            "config": None,
            "split": "train",
            "text_field": "answer",
            "instruction_field": "question",
            "weight": 0.04,
        },
        {
            "name": "FinanceMTEB/FinQA",
            "config": None,
            "split": "train",
            "text_field": "answer",
            "instruction_field": "question",
            "weight": 0.04,
        },
        {
            "name": "FinanceMTEB/TATQA",
            "config": None,
            "split": "train",
            "text_field": "answer",
            "instruction_field": "question",
            "weight": 0.04,
        },
        {
            "name": "FinanceMTEB/synthetic_pii_finance_en",
            "config": None,
            "split": "test",
            "text_field": "text",
            "instruction_field": None,
            "weight": 0.02,
        },
        {
            "name": "sujet-ai/Sujet-Finance-Instruct-177k",
            "config": None,
            "split": "train",
            "text_field": "answer",
            "instruction_field": "user_prompt",
            "weight": 0.12,
        },
        {
            "name": "FinGPT/fingpt-sentiment-train",
            "config": None,
            "split": "train",
            "text_field": "input",
            "instruction_field": None,
            "label_field": "output",
            "label_map": None,
            "prompt_template": "What is the sentiment of this news? Answer with: negative, neutral, or positive.\n\nNews:\n{text}",
            "weight": 0.04,
        },
        {
            "name": "nickmuchi/financial-classification",
            "config": None,
            "split": "train",
            "text_field": "text",
            "instruction_field": None,
            "label_field": "labels",
            "label_map": {0: "negative", 1: "neutral", 2: "positive"},
            "prompt_template": "Classify the sentiment (negative/neutral/positive) of this financial text.\n\nText:\n{text}",
            "weight": 0.02,
        },
    ]

    def __init__(
        self,
        tokenizer,
        block_size: int = 512,
        skip_items: int = 0,
        max_bytes_per_run: int = 50 * 1024 * 1024,  # 50MB per hourly run
    ):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.skip_items = skip_items
        # Derive a shuffle seed from skip_items so each "epoch" sees different data.
        # This replaces the old sequential .skip() approach which required downloading
        # and discarding thousands of streaming items (70+ min overhead per run).
        self.shuffle_seed = skip_items % 100_000
        self.max_bytes_per_run = max_bytes_per_run
        # Streaming-shuffle look-ahead buffer PER dataset. With ~25 datasets opened at
        # once, a large buffer multiplies: each one pulls that many items (and their
        # backing Parquet row-groups) into Arrow memory, so buffer_size=2000 grew RSS by
        # ~4.4GB after only 80 items and OOM-killed the 16GB CPU runner. Keep it small.
        self.shuffle_buffer = max(1, int(os.getenv("SHUFFLE_BUFFER", "128")))
        # A few datasets (fineweb-edu, OpenMathInstruct-2) have multi-GB Parquet
        # row-groups. Streaming all of them at once was the dominant RAM term that
        # filled the 16GB runner. Cap how many "heavy" datasets stream concurrently;
        # which heavy ones are active rotates per run (seeded by shuffle_seed), so the
        # full curriculum is still covered across hourly runs. 0 = no cap.
        self.max_heavy_concurrent = int(os.getenv("MAX_HEAVY_CONCURRENT", "1"))
        self.items_processed = 0
        # Train on the answer only (standard SFT) unless LOSS_ON_PROMPT=1. Computing loss
        # on the "### Instruction:" header and the question text spends gradient on
        # memorising prompts, which is pure drift away from the base model's knowledge.
        self.loss_on_prompt = os.getenv("LOSS_ON_PROMPT", "0") == "1"
        self.datasets = (
            self.LIGHT_DATASETS if int(os.getenv("USE_LIGHT_DATASETS", "0")) == 1 else self.DATASETS
        )
        # Some datasets simply don't fit a given runner. fineweb-edu is built from huge
        # web-document Parquet shards with very large row-groups; HF streaming decodes a
        # whole row-group into Arrow at once, so even ONE fineweb-edu stream spikes RAM
        # past the 16GB CPU runner's guard within ~1 min (runs that rotated to it trained
        # only 2-3 steps before stopping, vs ~50 for OpenMathInstruct-2). Exclude such
        # datasets by name here; re-enable trivially on a larger runner by clearing the env.
        exclude = {n.strip() for n in os.getenv("EXCLUDE_DATASETS", "").split(",") if n.strip()}
        if exclude:
            kept = [d for d in self.datasets if d["name"] not in exclude]
            dropped = [d["name"] for d in self.datasets if d["name"] in exclude]
            if dropped:
                print(f"  [INFO] Excluding datasets (EXCLUDE_DATASETS): {dropped}")
            self.datasets = kept

    def _load_stream(self, ds_config: dict):
        """Load a streaming dataset with retries."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                kwargs = {
                    "path": ds_config["name"],
                    "split": ds_config["split"],
                    "streaming": True,
                }
                if ds_config["config"]:
                    kwargs["name"] = ds_config["config"]

                from datasets import load_dataset

                dataset = load_dataset(**kwargs)
                return dataset
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"  Retry {attempt + 1} for {ds_config['name']}: {e}")
                    time.sleep(5)
                else:
                    print(f"  [FAIL] Failed to load {ds_config['name']}: {e}")
                    return None

    def _format_text(self, item: dict, ds_config: dict) -> str:
        """Format a dataset item into a single training string (prompt + completion)."""
        prompt, completion = self._format_parts(item, ds_config)
        return prompt + completion

    def _format_parts(self, item: dict, ds_config: dict) -> tuple[str, str]:
        """Split a dataset item into ``(prompt, completion)``.

        Instruction datasets yield the ``### Instruction / ### Response`` header as the
        prompt and the answer (plus EOS) as the completion, so the loss can be computed on
        the answer only. Plain-text datasets yield ``("", text + eos)``: every token is
        trained on. An empty completion means the item has nothing to learn from.
        """
        instruction = ""
        if ds_config.get("instruction_field") and ds_config["instruction_field"] in item:
            instruction = item[ds_config["instruction_field"]]

        text = item.get(ds_config.get("text_field", ""), "")
        if not isinstance(text, str):
            text = str(text) if text else ""

        label_field = ds_config.get("label_field")
        label_map = ds_config.get("label_map")
        prompt_template = ds_config.get("prompt_template")

        label_value = None
        if label_field and label_field in item:
            label_value = item[label_field]
            if label_map and isinstance(label_value, int) and label_value in label_map:
                label_value = label_map[label_value]

        eos = self.tokenizer.eos_token or ""

        if prompt_template and text:
            instr = prompt_template.format(text=text)
            # A templated item with no label has no answer to learn: drop it rather than
            # teaching the model to answer every classification prompt with an empty string.
            if label_value is None or label_value == "":
                return "", ""
            return f"### Instruction:\n{instr}\n\n### Response:\n", f"{label_value}{eos}"

        if instruction and text:
            return f"### Instruction:\n{instruction}\n\n### Response:\n", f"{text}{eos}"
        if text:
            return "", f"{text}{eos}"
        return "", ""

    def encode_example(self, prompt: str, completion: str) -> Optional[dict]:
        """Tokenize one ``(prompt, completion)`` pair into an unpadded training example.

        Labels are ``-100`` on prompt tokens (unless ``loss_on_prompt``), so the model is
        graded only on what it should *say*. The attention mask and labels are built from
        the real sequence length, never by comparing ids to ``pad_token_id``: Qwen's pad
        token *is* its EOS token, so an id comparison would also mask every EOS and the
        model would never learn to stop. Returns ``None`` if no token is supervised.
        """
        tok = self.tokenizer
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"] if prompt else []
        completion_ids = tok(completion, add_special_tokens=False)["input_ids"]
        ids = (prompt_ids + completion_ids)[: self.block_size]
        n_prompt = min(len(prompt_ids), len(ids))
        if not ids:
            return None

        input_ids = torch.tensor(ids, dtype=torch.long)
        labels = input_ids.clone()
        if not self.loss_on_prompt:
            labels[:n_prompt] = -100
        if int((labels != -100).sum()) == 0:
            return None  # prompt filled the whole block; nothing left to learn
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
        }

    def _select_datasets(self) -> list:
        """Return the datasets to stream this run, capping concurrent heavy ones.

        Heavy datasets have multi-GB Parquet row-groups; streaming all of them at
        once exhausts the 16GB CPU runner. We keep every light dataset and admit at
        most ``max_heavy_concurrent`` heavy ones, rotating which by a per-run seed so
        all heavy data is still seen across hourly runs.
        """
        heavy = [d for d in self.datasets if d.get("heavy")]
        light = [d for d in self.datasets if not d.get("heavy")]
        if self.max_heavy_concurrent <= 0 or len(heavy) <= self.max_heavy_concurrent:
            return self.datasets
        rng = random.Random(self.shuffle_seed)
        rng.shuffle(heavy)
        selected_heavy = heavy[: self.max_heavy_concurrent]
        if selected_heavy:
            print(
                "  [INFO] Heavy-dataset cap: streaming "
                f"{[d['name'] for d in selected_heavy]} this run (of {len(heavy)} heavy)"
            )
        # Preserve original ordering for the rest of the pipeline's weighted round-robin.
        keep = set(id(d) for d in light) | set(id(d) for d in selected_heavy)
        return [d for d in self.datasets if id(d) in keep]

    def stream(self) -> Iterator[dict]:
        """Yield tokenized examples from mixed datasets."""
        # Load all dataset streams
        streams = []
        for ds_config in self._select_datasets():
            dataset = self._load_stream(ds_config)
            if dataset is not None:
                # Shuffle with a seed derived from the run's position counter.
                # This gives each hourly run a different data sample without the
                # O(skip_items) sequential download overhead of dataset.skip().
                # buffer_size is kept small (see __init__) because ~25 concurrent streams
                # multiply it into multi-GB Arrow row-group memory on the CPU runner.
                try:
                    dataset = dataset.shuffle(
                        seed=self.shuffle_seed, buffer_size=self.shuffle_buffer
                    )
                except Exception:
                    pass  # Some datasets may not support shuffle; use as-is
                streams.append((iter(dataset), ds_config))
                print(f"  [OK] Loaded {ds_config['name']} (weight: {ds_config['weight']})")

        if not streams:
            print("  [FAIL] No datasets loaded! Falling back to synthetic data.")
            yield from self._synthetic_fallback()
            return

        total_bytes = 0
        # Weighted random sampling over the open streams, so each dataset's share of
        # examples matches its configured weight (renormalised over what loaded). The old
        # round-robin gave each dataset max(1, int(weight * 10)) slots, which flattened
        # the mix: ~20 tiny classification sets at weight 0.01 each got a slot, the same
        # as datasets weighted 10-20x higher, so one-word sentiment labels were ~78% of
        # samples and finance-alpaca (26%) got 7%. Seeded for reproducible runs.
        rng = random.Random(self.shuffle_seed)
        active = list(range(len(streams)))

        while active:
            weights = [streams[i][1]["weight"] for i in active]
            stream_idx = rng.choices(active, weights=weights)[0]
            stream_iter, ds_config = streams[stream_idx]

            try:
                item = next(stream_iter)
            except StopIteration:
                active.remove(stream_idx)
                continue

            prompt, completion = self._format_parts(item, ds_config)
            if not completion.strip():
                continue

            text_bytes = len((prompt + completion).encode("utf-8"))
            if total_bytes + text_bytes > self.max_bytes_per_run:
                print(f"  [INFO] Byte limit reached ({total_bytes / 1e6:.1f}MB). Ending.")
                return

            example = self.encode_example(prompt, completion)
            if example is None:
                continue
            example["processed_idx"] = self.skip_items + self.items_processed
            yield example

            total_bytes += text_bytes
            self.items_processed += 1

    def _synthetic_fallback(self) -> Iterator[dict]:
        """Generate synthetic data if all datasets fail to load."""
        vocab_size = self.tokenizer.vocab_size
        for i in range(100):
            input_ids = torch.randint(0, vocab_size, (self.block_size,))
            yield {
                "input_ids": input_ids,
                "attention_mask": torch.ones(self.block_size, dtype=torch.long),
                "labels": input_ids.clone(),
                "processed_idx": i,
            }
            self.items_processed += 1


class _IterableDataset(torch.utils.data.IterableDataset):
    """Wraps a generator into a PyTorch IterableDataset."""

    def __init__(self, gen_fn):
        self.gen_fn = gen_fn

    def __iter__(self):
        return self.gen_fn()


def _rss_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().used / 1e9
    except Exception:
        return float("nan")


def _release_freed_memory() -> None:
    """Hand memory freed by closed streams back to the OS (best effort).

    Arrow keeps decoded Parquet buffers in its own pool, and glibc keeps freed heap
    pages; both would otherwise stay in RSS and count against the RAM guards.
    """
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def prefetch_examples(pipeline: "FinanceDataPipeline", n: int) -> list:
    """Pull ``n`` tokenized examples, then close every dataset stream.

    Streaming ~25 datasets *while* training let Arrow row-group memory grow under the
    model: measured 13.0 -> 14.5 GB in 6 minutes on the 16 GB runner, which tripped the
    RAM guard after 16 steps. A run needs only ``max_steps x grad_accum x batch``
    examples (~1k sequences, a few MB of token ids), so fetch them up front and free the
    streams before the first forward pass.
    """
    t0, before = time.time(), _rss_gb()
    gen = pipeline.stream()
    examples = list(itertools.islice(gen, n))
    peak = _rss_gb()
    gen.close()  # runs the generator's cleanup: every stream iterator is dropped
    del gen
    _release_freed_memory()
    print(
        f"  [DATA] Prefetched {len(examples):,} examples in {time.time() - t0:.0f}s; "
        f"streams closed. RSS {before:.1f} -> {peak:.1f} GB (peak) -> {_rss_gb():.1f} GB"
    )
    return examples


def create_dataloader(
    tokenizer,
    batch_size: int = 2,
    block_size: int = 512,
    skip_items: int = 0,
    max_bytes: int = 15 * 1024 * 1024,
    prefetch: int = 0,
) -> torch.utils.data.DataLoader:
    """Create the finance-focused training DataLoader.

    With ``prefetch > 0`` the first ``prefetch`` examples are materialised and the
    streams closed before training (see :func:`prefetch_examples`); iterating the loader
    again (e.g. for a Fisher fallback) replays the same examples without network access.
    """
    pipeline = FinanceDataPipeline(
        tokenizer=tokenizer,
        block_size=block_size,
        skip_items=skip_items,
        max_bytes_per_run=max_bytes,
    )

    if prefetch > 0:
        examples = prefetch_examples(pipeline, prefetch)
        dataset = _IterableDataset(lambda: iter(examples))
    else:
        dataset = _IterableDataset(pipeline.stream)

    def collate_fn(batch):
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        if pad_id is None:
            pad_id = 0

        # Find max length in this batch (cap to block_size, pad to multiple of 8)
        max_len = 0
        for ex in batch:
            length = int(ex["input_ids"].numel())
            if length > max_len:
                max_len = length
        max_len = min(int(block_size), max_len)
        max_len = max(1, ((max_len + 7) // 8) * 8)
        max_len = min(int(block_size), max_len)

        input_ids_out = []
        attn_out = []
        labels_out = []
        processed_idx_out = []
        for ex in batch:
            ids = ex["input_ids"][:max_len]
            labels = ex["labels"][:max_len]
            attn = ex.get("attention_mask")
            attn = torch.ones_like(ids) if attn is None else attn[:max_len]
            pad_amt = max_len - int(ids.numel())
            if pad_amt > 0:
                # Pad the mask with 0 by position: deriving it from `ids != pad_id` would
                # also zero real EOS tokens, because Qwen's pad id equals its EOS id.
                ids = torch.nn.functional.pad(ids, (0, pad_amt), value=pad_id)
                labels = torch.nn.functional.pad(labels, (0, pad_amt), value=-100)
                attn = torch.nn.functional.pad(attn, (0, pad_amt), value=0)

            input_ids_out.append(ids)
            labels_out.append(labels)
            attn_out.append(attn)
            if "processed_idx" in ex:
                processed_idx_out.append(ex["processed_idx"])

        out = {
            "input_ids": torch.stack(input_ids_out, dim=0),
            "attention_mask": torch.stack(attn_out, dim=0),
            "labels": torch.stack(labels_out, dim=0),
        }
        if processed_idx_out:
            out["processed_idx"] = torch.tensor(processed_idx_out, dtype=torch.long)
        return out

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate_fn,
    )


def create_smoke_dataloader(
    vocab_size: int, batch_size: int, block_size: int
) -> torch.utils.data.DataLoader:
    """Create a synthetic dataloader for CI smoke tests."""

    def gen():
        for _ in range(500):
            input_ids = torch.randint(0, vocab_size, (block_size,), dtype=torch.long)
            yield {
                "input_ids": input_ids,
                "attention_mask": torch.ones(block_size, dtype=torch.long),
                "labels": input_ids.clone(),
            }

    dataset = _IterableDataset(gen)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
    )
