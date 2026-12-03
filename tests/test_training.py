"""Tests for the training system."""

import pytest
import torch

from meridian.data.pipeline import create_smoke_dataloader
from meridian.model import build_smoke_model
from meridian.training.ewc import ElasticWeightConsolidation
from meridian.training.trainer import MeridianTrainer, TrainingConfig


@pytest.fixture
def small_setup():
    vocab_size = 500
    model = build_smoke_model(
        vocab_size=vocab_size, hidden_size=64, num_layers=2, max_position_embeddings=64
    )
    dataloader = create_smoke_dataloader(vocab_size, batch_size=2, block_size=32)
    return model, dataloader, vocab_size


class TestTrainer:
    def test_training_reduces_loss(self, small_setup, tmp_path):
        model, dataloader, _ = small_setup

        train_config = TrainingConfig(
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=30,
            total_steps=30,
            learning_rate=5e-3,
            output_dir=str(tmp_path),
            save_steps=30,
            use_ewc=False,
            log_steps=30,
        )

        # Get initial loss
        model.eval()
        with torch.no_grad():
            batch = next(iter(dataloader))
            outputs = model(input_ids=batch["input_ids"], labels=batch["labels"])
            initial_loss = outputs.loss.item()

        # Train
        model.train()
        trainer = MeridianTrainer(model, dataloader, train_config)
        trainer.train()

        # Check loss decreased
        assert trainer.best_loss < initial_loss

    def test_checkpoint_save_load(self, small_setup, tmp_path):
        model, dataloader, _ = small_setup
        train_config = TrainingConfig(
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=5,
            total_steps=5,
            output_dir=str(tmp_path),
            save_steps=5,
            use_ewc=False,
        )

        trainer = MeridianTrainer(model, dataloader, train_config)
        trainer.global_step = 42
        trainer.save_checkpoint(str(tmp_path))

        trainer2 = MeridianTrainer(model, dataloader, train_config)
        success = trainer2.load_checkpoint(str(tmp_path))
        assert success
        assert trainer2.global_step == 42


class TestEWC:
    def test_ewc_penalty(self, small_setup):
        model, dataloader, _ = small_setup
        ewc = ElasticWeightConsolidation(model, ewc_lambda=10.0)
        ewc.compute_fisher(model, dataloader, max_samples=5)

        # Modify parameters
        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn_like(param) * 0.01)

        penalty = ewc.penalty_value(model)
        assert penalty > 0

    def test_ewc_save_load(self, small_setup, tmp_path):
        model, dataloader, _ = small_setup
        ewc = ElasticWeightConsolidation(model)
        ewc.compute_fisher(model, dataloader, max_samples=5)

        path = str(tmp_path / "ewc.pt")
        ewc.save(path)

        ewc2 = ElasticWeightConsolidation(model)
        ewc2.load(path)
        assert ewc2._initialized


class _ToyTokenizer:
    """Whitespace tokenizer whose pad id equals its EOS id, like Qwen's."""

    eos_token = "<eos>"
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        vocab = {"<eos>": 0}
        ids = []
        for word in text.replace("<eos>", " <eos> ").split():
            ids.append(vocab.get(word, 1 + (sum(map(ord, word)) % 400)))
        return {"input_ids": ids}


class TestPipelineLabels:
    def _pipeline(self, monkeypatch, loss_on_prompt="0", block_size=64):
        from meridian.data.pipeline import FinanceDataPipeline

        monkeypatch.setenv("LOSS_ON_PROMPT", loss_on_prompt)
        return FinanceDataPipeline(_ToyTokenizer(), block_size=block_size)

    def test_eos_is_trained_and_prompt_is_masked(self, monkeypatch):
        pipe = self._pipeline(monkeypatch)
        spec = {"instruction_field": "q", "text_field": "a"}
        prompt, completion = pipe._format_parts({"q": "what is beta", "a": "market risk"}, spec)
        ex = pipe.encode_example(prompt, completion)
        n_prompt = len(_ToyTokenizer()(prompt)["input_ids"])

        assert (ex["labels"][:n_prompt] == -100).all()
        # The final token is EOS (id 0 == pad id) and must be supervised and attended.
        assert ex["input_ids"][-1].item() == 0
        assert ex["labels"][-1].item() == 0
        assert ex["attention_mask"].all()

    def test_loss_on_prompt_flag(self, monkeypatch):
        pipe = self._pipeline(monkeypatch, loss_on_prompt="1")
        ex = pipe.encode_example("### Instruction:\nq\n\n### Response:\n", "a <eos>")
        assert (ex["labels"] != -100).all()

    def test_unlabeled_template_item_is_dropped(self, monkeypatch):
        pipe = self._pipeline(monkeypatch)
        spec = {"text_field": "t", "label_field": "y", "prompt_template": "Classify: {text}"}
        assert pipe._format_parts({"t": "stocks rose"}, spec) == ("", "")

    def test_prompt_filling_block_yields_nothing(self, monkeypatch):
        pipe = self._pipeline(monkeypatch, block_size=4)
        assert pipe.encode_example("a b c d e f", "answer <eos>") is None

    def test_collate_keeps_eos_attention(self, monkeypatch):
        from meridian.data.pipeline import create_dataloader

        tok = _ToyTokenizer()
        dl = create_dataloader(tok, batch_size=2, block_size=64)
        short = {
            "input_ids": torch.tensor([5, 6, 0]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([-100, 6, 0]),
        }
        long = {
            "input_ids": torch.tensor([5, 6, 7, 8, 9, 0]),
            "attention_mask": torch.ones(6, dtype=torch.long),
            "labels": torch.tensor([5, 6, 7, 8, 9, 0]),
        }
        batch = dl.collate_fn([short, long])
        # Real EOS at position 2 stays attended; padding after it does not.
        assert batch["attention_mask"][0, 2].item() == 1
        assert batch["attention_mask"][0, 3:].sum().item() == 0
        assert (batch["labels"][0, 3:] == -100).all()


class TestTimeBudget:
    def test_budget_stops_training_early(self, small_setup, tmp_path, monkeypatch):
        model, dataloader, _ = small_setup
        monkeypatch.setenv("TRAIN_TIME_BUDGET_MIN", "0.0001")  # ~6 ms
        cfg = TrainingConfig(
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=500,
            total_steps=500,
            output_dir=str(tmp_path),
            save_steps=1000,
            use_ewc=False,
        )
        trainer = MeridianTrainer(model, dataloader, cfg)
        trainer.train()
        assert trainer.run_step < 500


class TestSamplingWeights:
    def test_mix_follows_configured_weights(self, monkeypatch):
        """One dataset at 0.26 next to two at 0.01 must get ~93% of samples.

        The old round-robin gave each dataset max(1, int(w * 10)) slots: 2 vs 1 vs 1,
        i.e. 50%, which is how one-word classification sets came to dominate training.
        """
        from meridian.data.pipeline import FinanceDataPipeline

        pipe = FinanceDataPipeline(_ToyTokenizer(), block_size=16, max_bytes_per_run=10**9)
        pipe.datasets = [
            {"name": n, "split": "train", "config": None, "text_field": "t", "weight": w}
            for n, w in [("big", 0.26), ("tiny1", 0.01), ("tiny2", 0.01)]
        ]
        monkeypatch.setattr(pipe, "_load_stream", lambda cfg: [{"t": cfg["name"]}] * 5000)
        big_id = _ToyTokenizer()("big")["input_ids"][0]
        stream = pipe.stream()
        firsts = [int(next(stream)["input_ids"][0]) for _ in range(2000)]
        share = sum(f == big_id for f in firsts) / len(firsts)
        assert 0.89 < share < 0.96  # expected 0.26 / 0.28 = 0.929


class TestFisherWindow:
    def test_window_ends_at_last_supervised_token(self):
        from meridian.training.ewc import fisher_window

        ids = torch.arange(100).unsqueeze(0)
        labels = torch.full_like(ids, -100)
        labels[0, 90:96] = ids[0, 90:96]  # answer near the end, then padding
        w = fisher_window(ids, labels, max_len=16)
        assert w["input_ids"].shape[1] == 16
        assert int(w["input_ids"][0, -1]) == 95
        assert (w["labels"] != -100).sum() == 6

    def test_unsupervised_batch_is_skipped(self):
        from meridian.training.ewc import fisher_window

        ids = torch.arange(10).unsqueeze(0)
        assert fisher_window(ids, torch.full_like(ids, -100)) is None


class TestGuardStillSavesFisher:
    def test_ram_guard_stop_computes_fisher(self, small_setup, tmp_path, monkeypatch):
        import os

        model, dataloader, _ = small_setup
        monkeypatch.setenv("HARD_RAM_GUARD", "1")
        monkeypatch.setenv("MAX_RAM_PCT", "0.01")  # trips immediately
        cfg = TrainingConfig(
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=10,
            total_steps=10,
            output_dir=str(tmp_path),
            save_steps=100,
            use_ewc=True,
            ewc_samples=3,
        )
        trainer = MeridianTrainer(model, dataloader, cfg)
        trainer.train()
        assert trainer.run_step == 0
        assert os.path.exists(tmp_path / "ewc_state.pt")


class TestPrefetch:
    def test_prefetch_materialises_exact_count_and_closes_streams(self, monkeypatch):
        from meridian.data import pipeline as pl

        closed = []

        def fake_stream(cfg):
            def gen():
                try:
                    for _ in range(10_000):
                        yield {"t": "word"}
                finally:
                    closed.append(cfg["name"])

            return gen()

        monkeypatch.setattr(
            pl.FinanceDataPipeline,
            "DATASETS",
            [{"name": "a", "split": "train", "config": None, "text_field": "t", "weight": 1.0}],
        )
        monkeypatch.setattr(
            pl.FinanceDataPipeline, "_load_stream", lambda self, cfg: fake_stream(cfg)
        )
        dl = pl.create_dataloader(_ToyTokenizer(), batch_size=1, block_size=16, prefetch=37)

        assert closed == ["a"]  # stream closed before training starts
        assert sum(1 for _ in dl) == 37
        assert sum(1 for _ in dl) == 37  # replayable (Fisher fallback)


class TestChatFormatAndTruncation:
    def _pipe(self, block=64):
        from meridian.data.pipeline import FinanceDataPipeline

        return FinanceDataPipeline(_ToyTokenizer(), block_size=block, max_bytes_per_run=10**9)

    def test_first_exchange_strips_think_and_later_turns(self):
        pipe = self._pipe()
        cfg = {"name": "x", "messages_field": "messages"}
        item = {
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": "What is beta?"},
                {"role": "assistant", "content": "<think>\nlong musing\n</think>\nMarket risk."},
                {"role": "user", "content": "And alpha?"},
                {"role": "assistant", "content": "Excess return."},
            ]
        }
        prompt, completion = pipe._format_parts(item, cfg)
        assert prompt == "### Instruction:\nWhat is beta?\n\n### Response:\n"
        assert completion.startswith("Market risk.") and "musing" not in completion
        assert "alpha" not in prompt + completion

    def test_tool_call_rows_are_skipped(self):
        pipe = self._pipe()
        cfg = {"name": "x", "messages_field": "messages"}
        item = {
            "messages": [
                {"role": "user", "content": "Price of AAPL?"},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "quote"}]},
                {"role": "tool", "content": "190"},
                {"role": "assistant", "content": "190"},
            ]
        }
        assert pipe._format_parts(item, cfg) == ("", "")

    def test_answers_that_do_not_fit_are_dropped_not_truncated(self, monkeypatch):
        monkeypatch.setenv("DROP_TRUNCATED", "1")
        pipe = self._pipe(block=16)
        assert pipe.encode_example("### Instruction:\nq\n\n### Response:\n", "a " * 4) is not None
        assert pipe.encode_example("### Instruction:\nq\n\n### Response:\n", "a " * 40) is None
        # Plain text has no answer to finish, so it is still truncated to the block.
        ex = pipe.encode_example("", "word " * 40)
        assert ex is not None and len(ex["input_ids"]) == 16

    def test_drop_truncated_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("DROP_TRUNCATED", "0")
        pipe = self._pipe(block=16)
        ex = pipe.encode_example("### Instruction:\nq\n\n### Response:\n", "a " * 40)
        assert ex is not None and len(ex["input_ids"]) == 16


class TestDatasetConfigs:
    def test_classification_sets_use_label_text(self):
        """Integer label codes differ per FinanceMTEB set; only label_text is reliable."""
        from meridian.data.pipeline import FinanceDataPipeline

        for d in FinanceDataPipeline.DATASETS:
            if d.get("prompt_template"):
                assert d["label_field"] == "label_text", d["name"]

    def test_string_label_map_is_applied(self):
        from meridian.data.pipeline import FinanceDataPipeline

        pipe = FinanceDataPipeline(_ToyTokenizer(), block_size=64)
        cfg = {
            "name": "x",
            "text_field": "text",
            "label_field": "label_text",
            "label_map": {"not-fls": "not a forward-looking statement"},
            "prompt_template": "Classify:\n{text}",
        }
        _, completion = pipe._format_parts(
            {"text": "Revenue was $5m.", "label_text": "not-fls"}, cfg
        )
        assert completion.startswith("not a forward-looking statement")
