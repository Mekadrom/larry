from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from larry.common.model.adversarial import AdversarialHead
from larry.common.model.pretrained import EMA_WEIGHTS_FILE
from larry.common.training.ema import ModelEMA
from larry.common.training.trainers import TrainerBase
from larry.common.training.viz_callbacks import VizCallback
from tests.helpers.metrics import RecordingMetrics
from tests.unit.common.model.test_adversarial import LinearDiscriminator
from tests.unit.common.training.toy_training import ToyTrainer, resume_toy, toy_trainer, train_toy


def _linear(value: float) -> nn.Linear:
    layer = nn.Linear(1, 1, bias=False)
    nn.init.constant_(layer.weight, value)
    return layer


def _set(layer: nn.Linear, value: float) -> None:
    with torch.no_grad():
        layer.weight.fill_(value)


def _shadow(ema: ModelEMA) -> float:
    return float(ema.shadow["weight"])


def test_each_update_moves_the_average_by_one_minus_the_decay() -> None:
    layer = _linear(0.0)
    ema = ModelEMA(layer, decay=0.5)

    _set(layer, 4.0)
    ema.update(1)
    assert _shadow(ema) == pytest.approx(2.0)

    _set(layer, 8.0)
    ema.update(2)
    assert _shadow(ema) == pytest.approx(5.0)


def test_the_average_copies_the_weights_until_its_start_step() -> None:
    layer = _linear(0.0)
    ema = ModelEMA(layer, decay=0.9, start_step=2)

    _set(layer, 3.0)
    ema.update(2)
    assert _shadow(ema) == pytest.approx(3.0)

    _set(layer, 13.0)
    ema.update(3)
    assert _shadow(ema) == pytest.approx(4.0)


def test_sparse_updates_compound_the_decay_over_the_skipped_steps() -> None:
    layer = _linear(0.0)
    ema = ModelEMA(layer, decay=0.5, update_every=2)

    _set(layer, 8.0)
    ema.update(1)
    assert _shadow(ema) == 0.0

    ema.update(2)
    assert _shadow(ema) == pytest.approx(6.0)


def test_the_average_is_kept_in_float32_whatever_the_parameters_dtype() -> None:
    layer = _linear(1.0).to(torch.bfloat16)

    assert ModelEMA(layer, decay=0.5).shadow["weight"].dtype == torch.float32


def test_excluded_and_frozen_parameters_are_not_averaged() -> None:
    model = nn.ModuleDict({"generator": nn.Linear(8, 8), "frozen": nn.Linear(8, 8)})
    model["frozen"].requires_grad_(False)
    model["adversarial"] = AdversarialHead(LinearDiscriminator())

    ema = ModelEMA(model, decay=0.5, excluded=TrainerBase.discriminator_parameters(model))

    assert set(ema.shadow) == {"generator.weight", "generator.bias"}


def test_applied_weights_are_swapped_in_and_restored_even_after_an_error() -> None:
    layer = _linear(0.0)
    ema = ModelEMA(layer, decay=0.5)
    _set(layer, 4.0)
    ema.update(1)

    with pytest.raises(RuntimeError), ema.applied():
        assert float(layer.weight.detach()) == pytest.approx(2.0)
        raise RuntimeError

    assert float(layer.weight.detach()) == 4.0


def test_saved_averages_load_back_and_mismatches_are_refused(tmp_path: Path) -> None:
    layer = _linear(0.0)
    ema = ModelEMA(layer, decay=0.5)
    _set(layer, 4.0)
    ema.update(1)
    ema.save(tmp_path)

    restored = ModelEMA(_linear(9.0), decay=0.5)
    assert restored.load(tmp_path) and _shadow(restored) == pytest.approx(2.0)
    assert not ModelEMA(_linear(0.0), decay=0.5).load(tmp_path / "missing")
    with pytest.raises(ValueError, match="don't match"):
        ModelEMA(nn.Linear(1, 1), decay=0.5).load(tmp_path)


@pytest.mark.parametrize("decay", [1.0, -0.1])
def test_decays_outside_zero_to_one_are_refused(decay: float) -> None:
    with pytest.raises(ValueError, match="decay"):
        ModelEMA(_linear(0.0), decay=decay)


class RecordingViz(VizCallback):
    def __init__(self, trainer: Any, viz_steps: int) -> None:
        super().__init__(trainer, viz_steps)
        self.seen: list[tuple[float, float]] = []

    def viz(self, step: int) -> None:
        weight = float(self.trainer.unwrapped_model.linear.weight)
        self.seen.append((weight, float(self.trainer.ema.shadow["linear.weight"])))


class VizToyTrainer(ToyTrainer):
    def make_viz_callback(self, viz_steps: int) -> VizCallback:
        self.recording_viz = RecordingViz(self, viz_steps)
        return self.recording_viz


def test_the_trainer_checkpoints_its_average_and_resumes_it(tmp_path: Path) -> None:
    first = train_toy(tmp_path / "a", max_steps=4, save_steps=4, ema_decay=0.5, lr=0.1)
    checkpoint = tmp_path / "a" / "checkpoint-4"
    saved = load_file(str(checkpoint / EMA_WEIGHTS_FILE))

    assert set(saved) == {"linear.weight", "linear.bias"}
    assert torch.equal(saved["linear.weight"], first.ema.shadow["linear.weight"].cpu())
    assert not torch.equal(saved["linear.weight"], first.unwrapped_model.linear.weight.detach().cpu())

    resumed = resume_toy(checkpoint, tmp_path / "b", max_steps=4, save_steps=4, ema_decay=0.5, lr=0.1)
    assert torch.equal(resumed.ema.shadow["linear.weight"].cpu(), saved["linear.weight"])


def test_resuming_without_a_saved_average_starts_it_from_the_loaded_weights(tmp_path: Path) -> None:
    first = train_toy(tmp_path / "a", max_steps=3, save_steps=3, lr=0.1)
    assert first.ema is None and not (tmp_path / "a" / "checkpoint-3" / EMA_WEIGHTS_FILE).exists()

    resumed = resume_toy(tmp_path / "a" / "checkpoint-3", tmp_path / "b", max_steps=3, ema_decay=0.5, lr=0.1)

    assert torch.equal(resumed.ema.shadow["linear.weight"], first.unwrapped_model.linear.weight.detach())


def test_eval_logs_the_average_beside_the_trained_weights(tmp_path: Path) -> None:
    metrics = RecordingMetrics(str(tmp_path))
    trainer = toy_trainer(ToyTrainer, metrics, max_steps=2, eval_steps=2, ema_decay=0.5, lr=0.1)
    trainer.run()

    assert {"eval/loss", "eval_ema/loss"} <= set(metrics.scalars)
    assert metrics.scalars["eval/loss"] != metrics.scalars["eval_ema/loss"]

    plain = RecordingMetrics(str(tmp_path / "plain"))
    toy_trainer(ToyTrainer, plain, max_steps=2, eval_steps=2, ema_decay=0.5, ema_eval=False, lr=0.1).run()
    assert "eval/loss" in plain.scalars and not any(tag.startswith("eval_ema/") for tag in plain.scalars)


@pytest.mark.parametrize("ema_viz", [True, False])
def test_viz_sees_the_average_when_asked_and_training_keeps_its_own_weights(tmp_path: Path, ema_viz: bool) -> None:
    trainer = train_toy(tmp_path, VizToyTrainer, max_steps=2, viz_steps=2, ema_decay=0.5, ema_viz=ema_viz, lr=0.1)

    (weight, shadow), = trainer.recording_viz.seen
    assert (weight == shadow) is ema_viz
    assert float(trainer.unwrapped_model.linear.weight) != shadow


def test_eval_releases_cached_gpu_memory_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = toy_trainer(ToyTrainer, RecordingMetrics(str(tmp_path)), max_steps=1)
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(trainer, "evaluate_weights", lambda split: calls.append(split) or torch.tensor(0.0))

    trainer.evaluate()

    assert calls == ["empty_cache", "eval"]
