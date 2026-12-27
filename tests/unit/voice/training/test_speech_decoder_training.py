import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from datasets import Dataset

from larry.voice.config.criterion.voice_criterion_configs import SpeechDecoderCriterionConfig
from larry.voice.config.data.voice_data_configs import TTSSourceConfig
from larry.voice.criteria.flow_matching import SpeechDecoderCriterion
from larry.voice.data.dataloading.indexed_speech_dataset import IndexedTTSDataset
from larry.voice.evaluation.vocoding import MelVocoder
from larry.voice.model.vocoder import LarryVocoder
from larry.voice.training.voice_trainers import SpeechDecoderTrainer
from larry.voice.training.voice_viz_callbacks import SpeechDecoderVizCallback
from tests.helpers.voice import TINY_VOCODER, clip_columns, source_configs, tiny_speech_decoder
from tests.helpers.voice_training import WaveformRecordingMetrics, echo_probe, eval_trainer


def _source(name: str, seconds: list[float], with_f0: bool = False) -> Dataset:
    columns: dict[str, list[Any]] = {
        **clip_columns(name, seconds, frequency=220, frequency_step=70),
        "unit_ids": [[(i * 7 + k) % 81 for k in range(int(s * 25))] for i, s in enumerate(seconds)],
        "speaker_id": [f"s{i % 2}" for i in range(len(seconds))],
    }
    if with_f0:
        frames = [int(s * 16_000) // 320 + 1 for s in seconds]
        columns["f0"] = [[0.0 if k % 5 == 0 else 180.0 + 10 * (k % 3) for k in range(n)] for n in frames]
        columns["aperiodicity"] = [[[0.2] * 8 for _ in range(n)] for n in frames]
    return Dataset.from_dict(columns)


def _trainer(with_f0: bool = False, **model_overrides: Any) -> tuple[SpeechDecoderTrainer, WaveformRecordingMetrics]:
    configs = source_configs(TTSSourceConfig)
    sources = [_source("a", [1.2, 0.6], with_f0), _source("b", [0.9], with_f0)]
    dataset = IndexedTTSDataset(configs, sources, [None, None], 16_000, random_references=False)
    model = tiny_speech_decoder(**model_overrides)
    return eval_trainer(
        SpeechDecoderTrainer,
        model,
        configs,
        dataset,
        unwrapped_model=model,
        criterion=SpeechDecoderCriterion(SpeechDecoderCriterionConfig()),
        train_state=SimpleNamespace(global_step=0),
        _pending_tokens=0,
    )


def _eval_batch(trainer: SpeechDecoderTrainer) -> dict[str, torch.Tensor]:
    dataset = trainer.eval_loader.dataset
    return trainer.make_collate_fn()([dataset[k] for k in range(len(dataset))])


def test_eval_loss_terms_are_per_row_and_grouped_by_source() -> None:
    trainer, _ = _trainer()
    trainer.model.eval()
    batch = _eval_batch(trainer)

    with torch.no_grad():
        output = trainer.eval_forward_pass(batch)

    model_output = output.model_output
    terms = output.terms
    assert set(terms) == {"flow", "prior", "kl"}
    assert all(term.sums.shape == (3,) for term in terms.values())
    elements = model_output.mask.sum(dim=1) * 80
    expected_flow = trainer.criterion.sample_losses(model_output, model_output.targets) / elements
    assert torch.allclose(terms["flow"].sums, expected_flow)
    assert terms["prior"].counts.tolist() == (model_output.frame_mask.sum(dim=1) * 80).tolist()
    assert (terms["flow"].weight, terms["prior"].weight, terms["kl"].weight) == (1.0, 1.0, 0.0)
    assert [ids.tolist() for ids in trainer.eval_group_ids(batch)] == [[0, 0, 1]]
    assert torch.isfinite(output.loss)


def test_training_loss_includes_the_kl_term_after_warmup() -> None:
    trainer, _ = _trainer()
    trainer.model.train()
    batch = _eval_batch(trainer)
    trainer.train_state.global_step = 10_000

    step = trainer._forward_pass(batch)

    output, loss = step.model_output, step.loss
    criterion = trainer.criterion
    prior = criterion.config.prior_weight * criterion.prior_loss(output)
    kl = criterion.config.kl_weight * output.kl.mean()
    assert float(loss) == pytest.approx(float(criterion.flow_loss(output) + prior + kl))


def test_tokens_are_counted_at_mel_rate() -> None:
    trainer, _ = _trainer()
    batch = _eval_batch(trainer)

    trainer.count_tokens(batch)

    assert trainer._pending_tokens == int(batch["unit_id_lengths"].sum()) * 4


def test_viz_logs_a_comparison_per_example_and_restores_training_mode() -> None:
    trainer, metrics = _trainer()
    trainer.model.train()
    callback = SpeechDecoderVizCallback(trainer, viz_steps=10, generation_steps=2)

    callback.viz(10)

    assert sorted(metrics.figures) == [
        "viz/0/a/no_f0/comparison", "viz/1/a/no_f0/comparison", "viz/2/b/no_f0/comparison",
    ]
    assert {"viz/0/a/no_f0/mel_l1", "viz/no_f0/mel_l1"} <= set(metrics.scalars)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.scalars.values())
    assert trainer.model.training


def test_viz_renders_true_flat_and_no_f0_versions_when_the_data_has_f0() -> None:
    trainer, metrics = _trainer(with_f0=True)
    callback = SpeechDecoderVizCallback(trainer, viz_steps=10, generation_steps=2)

    callback.viz(10)

    assert {f"viz/{name}/mel_l1" for name in ("true_f0", "true_contour", "no_f0", "flat_f0")} <= set(metrics.scalars)
    assert "viz/2/b/flat_f0/comparison" in metrics.figures
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.scalars.values())


def _vocalized_callback(
        with_f0: bool, **model_overrides: Any,
) -> tuple[SpeechDecoderVizCallback, WaveformRecordingMetrics]:
    trainer, metrics = _trainer(with_f0=with_f0, **model_overrides)
    torch.manual_seed(1)
    vocoder = MelVocoder(LarryVocoder(TINY_VOCODER).eval(), steps=2)
    probe = echo_probe(trainer.eval_loader.dataset, ["a", "b"], trainer.make_collate_fn())
    callback = SpeechDecoderVizCallback(trainer, viz_steps=10, generation_steps=2, vocoder=vocoder, intelligibility=probe)
    return callback, metrics


def test_viz_vocalizes_each_variant_and_logs_the_real_audio_once() -> None:
    callback, metrics = _vocalized_callback(with_f0=True)

    callback.viz(10)
    first = set(metrics.audio)
    metrics.audio.clear()
    callback.viz(20)

    variants = ("true_f0", "true_contour", "no_f0", "flat_f0")
    logged_once = (*variants, "original", "vocoded")
    assert {f"viz/{i}/{s}/{v}/audio" for i, s in ((0, "a"), (2, "b")) for v in logged_once} <= first
    assert set(metrics.audio) == {f"viz/{i}/{s}/{v}/audio" for i, s in ((0, "a"), (1, "a"), (2, "b")) for v in variants}


def test_viz_scores_each_variant_against_the_vocoded_real_mels() -> None:
    callback, metrics = _vocalized_callback(with_f0=True)
    recognizer = callback.intelligibility.recognizers[0]

    callback.viz(10)
    after_first = len(recognizer.batches)
    callback.viz(20)

    assert len(recognizer.batches) - after_first == 4 * 2
    assert metrics.scalars["viz/intelligibility/echo/wer_original"] == 0
    for name in ("vocoded", "true_f0", "true_contour", "no_f0", "flat_f0"):
        assert f"viz/intelligibility/echo/wer_{name}/b" in metrics.scalars
    for name in ("original", "true_f0", "true_contour", "no_f0", "flat_f0"):
        assert f"viz/intelligibility/echo/cer_gap_{name}" in metrics.scalars
    assert "viz/intelligibility/echo/wer_gap_vocoded" not in metrics.scalars


def test_true_f0_viz_keeps_the_clips_own_pitch_while_true_contour_uses_the_predicted_range() -> None:
    trainer, _ = _trainer(with_f0=True)
    callback = SpeechDecoderVizCallback(trainer, viz_steps=10, generation_steps=2)
    batch = _eval_batch(trainer)
    f0 = batch["f0"]
    f0[0] = torch.where(f0[0] > 0, torch.full_like(f0[0], 240.0), f0[0])

    variants = callback.prosody_variants(batch, torch.device("cpu"))

    assert variants["true_f0"]["log_f0_mean"][0].item() == pytest.approx(math.log(240.0))
    assert "log_f0_mean" not in variants["true_contour"]
    assert torch.equal(variants["true_contour"]["f0"], variants["true_f0"]["f0"])


def test_references_are_another_clip_of_the_same_speaker_cropped_on_the_unit_grid() -> None:
    configs = source_configs(TTSSourceConfig)
    sources = [_source("a", [1.2, 0.6, 0.9, 0.5], with_f0=True), _source("b", [0.9], with_f0=True)]
    dataset = IndexedTTSDataset(
        configs, sources, [None, None], 16_000, reference_max_seconds=0.7, random_references=False,
    )

    items = [dataset[k] for k in range(len(dataset))]

    assert torch.equal(items[0]["reference_waveform"], items[2]["waveform"][:8 * 1280])
    assert items[0]["reference_unit_ids"] == items[2]["unit_ids"][:8]
    assert torch.equal(items[0]["reference_f0"], items[2]["f0"][:8 * 4])
    assert torch.equal(items[1]["reference_waveform"], items[3]["waveform"])
    assert items[1]["reference_unit_ids"] == items[3]["unit_ids"]
    assert torch.equal(items[4]["reference_waveform"], items[4]["waveform"][:8 * 1280])


def test_random_reference_crops_keep_audio_units_and_f0_aligned() -> None:
    configs = source_configs(TTSSourceConfig)
    dataset = IndexedTTSDataset(
        configs, [_source("a", [2.0, 2.0, 2.0], with_f0=True), _source("b", [0.9])], [None, None], 16_000,
        reference_max_seconds=0.5,
    )
    partner = dataset[2]
    starts = set()

    for _ in range(10):
        item = dataset[0]
        units = item["reference_unit_ids"]
        start = next(i for i in range(len(partner["unit_ids"])) if partner["unit_ids"][i:i + len(units)] == units)
        starts.add(start)
        audio = partner["waveform"][start * 1280:(start + len(units)) * 1280]
        assert torch.equal(item["reference_waveform"], audio)
        assert torch.equal(item["reference_f0"], partner["f0"][start * 4:(start + len(units)) * 4])

    assert len(starts) > 1

def test_random_references_never_pick_the_clip_itself_when_the_speaker_has_others() -> None:
    configs = source_configs(TTSSourceConfig)
    dataset = IndexedTTSDataset(configs, [_source("a", [0.3] * 6), _source("b", [0.3])], [None, None], 16_000)

    for _ in range(20):
        for k in range(6):
            item = dataset[k]
            assert not torch.equal(item["reference_waveform"], item["waveform"])


def test_infill_models_render_prompted_variants_that_return_only_the_continuation() -> None:
    trainer, metrics = _trainer(with_f0=True, infill_enabled=True)
    callback = SpeechDecoderVizCallback(trainer, viz_steps=10, generation_steps=2, prompt_fraction=0.5)
    batch = _eval_batch(trainer)
    decoder = trainer.unwrapped_model.eval()

    with torch.no_grad():
        generations = callback.generate(decoder, batch, torch.device("cpu"))
    split = callback.prompt_units(batch["unit_id_lengths"])

    assert torch.equal(generations["prompted"].mel_lengths, 4 * (batch["unit_id_lengths"] - split))
    assert torch.equal(generations["prompted_reference"].mel_lengths, 4 * batch["unit_id_lengths"])

    callback.viz(10)
    for name in ("prompted", "prompted_reference"):
        assert f"viz/{name}/mel_l1" in metrics.scalars
        assert f"viz/2/b/{name}/comparison" in metrics.figures

def test_models_without_infill_render_no_prompted_variant() -> None:
    trainer, metrics = _trainer(with_f0=True)

    SpeechDecoderVizCallback(trainer, viz_steps=10, generation_steps=2).viz(10)

    assert not any("prompted" in tag for tag in (*metrics.scalars, *metrics.figures))


def test_intelligibility_scores_the_reference_prompt_but_not_the_same_clip_continuation() -> None:
    callback, metrics = _vocalized_callback(with_f0=True, infill_enabled=True)
    recognizer = callback.intelligibility.recognizers[0]

    callback.viz(10)
    after_first = len(recognizer.batches)
    callback.viz(20)

    assert len(recognizer.batches) - after_first == 5 * 2
    assert {"viz/0/a/prompted/audio", "viz/0/a/prompted_reference/audio"} <= set(metrics.audio)
    scored = [tag for tag in metrics.scalars if tag.startswith("viz/intelligibility")]
    assert any("prompted_reference" in tag for tag in scored)
    assert not any("prompted" in tag.replace("prompted_reference", "") for tag in scored)

def test_viz_without_a_vocoder_cannot_score_intelligibility() -> None:
    trainer, _ = _trainer()
    probe = echo_probe(trainer.eval_loader.dataset, ["a", "b"], trainer.make_collate_fn())

    with pytest.raises(ValueError, match="vocoder"):
        SpeechDecoderVizCallback(trainer, viz_steps=10, intelligibility=probe)


def test_training_with_f0_adds_the_range_term_and_uses_true_f0_only_during_warmup() -> None:
    trainer, _ = _trainer(with_f0=True)
    trainer.model.train()
    batch = _eval_batch(trainer)
    seen: list[bool] = []
    forward = trainer.model.forward
    trainer.model.forward = lambda *a, **k: seen.append(k["use_true_f0"]) or forward(*a, **k)

    output = trainer._forward_pass(batch)
    trainer.train_state.global_step = trainer.unwrapped_model.config.true_f0_steps

    trainer._forward_pass(batch)
    assert "f0_range" in (output.terms or {})
    assert seen == [True, False]
