
import pytest
import torch
from datasets import Dataset

from larry.voice.data.dataloading.indexed_speech_dataset import IndexedSpeechDataset
from larry.voice.data.dataloading.voice_dataloading import WaveformCollator
from larry.voice.features.world import WorldFeatures
from larry.voice.training.voice_trainers import VocoderTrainer
from larry.voice.training.voice_viz_callbacks import VocoderVizCallback
from tests.helpers.voice import clip_columns, source_configs, tiny_vocoder
from tests.helpers.voice_training import WaveformRecordingMetrics, echo_probe, eval_trainer


def _dataset(name: str, seconds: list[float]) -> Dataset:
    return Dataset.from_dict(clip_columns(name, seconds, frequency=200, frequency_step=90))


def _callback(probe: bool = False) -> tuple[VocoderVizCallback, WaveformRecordingMetrics]:
    configs = source_configs()
    dataset = IndexedSpeechDataset(configs, [_dataset("a", [1.3, 0.6]), _dataset("b", [0.9])], [None, None], 16_000)
    trainer, metrics = eval_trainer(VocoderTrainer, tiny_vocoder(), configs, dataset)
    intelligibility = echo_probe(dataset, ["a", "b"], WaveformCollator()) if probe else None
    callback = VocoderVizCallback(
        trainer, viz_steps=10, generation_steps=2, step_sweep=(1, 2), intelligibility=intelligibility
    )
    return callback, metrics


def test_viz_logs_audio_figures_and_scalars_for_every_example() -> None:
    callback, metrics = _callback()

    callback.viz(10)

    assert sorted(metrics.figures) == ["viz/0/a/comparison", "viz/1/a/comparison", "viz/2/b/comparison"]
    assert {t for t in metrics.audio if t.endswith("/real")} == {"viz/0/a/real", "viz/1/a/real", "viz/2/b/real"}
    assert {"viz/0/a/mel_l1", "viz/0/a/mel_l1_high_band", "viz/0/a/loudness_db_delta"} <= set(metrics.scalars)
    assert {"viz/mel_l1_by_steps/1", "viz/mel_l1_by_steps/2"} <= set(metrics.scalars)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.scalars.values())


def test_real_and_generated_audio_have_matching_trimmed_lengths() -> None:
    callback, metrics = _callback()

    callback.viz(10)

    for i, source in ((0, "a"), (1, "a"), (2, "b")):
        assert len(metrics.audio[f"viz/{i}/{source}/real"]) == len(metrics.audio[f"viz/{i}/{source}/generated"])


def test_reference_audio_is_logged_once_and_generations_are_seeded() -> None:
    callback, metrics = _callback()

    callback.viz(10)
    first = metrics.audio["viz/0/a/generated"].clone()
    metrics.audio.clear()
    callback.viz(20)

    assert not any(t.endswith("/real") for t in metrics.audio)
    assert torch.equal(metrics.audio["viz/0/a/generated"], first)


def test_viz_restores_training_mode() -> None:
    callback, _ = _callback()
    callback.trainer.model.train()

    callback.viz(10)

    assert callback.trainer.model.training


def test_viz_logs_world_metrics_with_averages() -> None:
    callback, metrics = _callback()

    callback.viz(10)

    assert {"viz/0/a/vuv_error", "viz/0/a/aperiodicity_l1", "viz/vuv_error", "viz/aperiodicity_l1"} <= set(
        metrics.scalars
    )
    assert not any("pesq" in tag for tag in metrics.scalars)


def test_viz_scores_regenerated_audio_against_the_originals_transcribed_once() -> None:
    callback, metrics = _callback(probe=True)
    recognizer = callback.intelligibility.recognizers[0]

    callback.viz(10)
    after_first = len(recognizer.batches)
    callback.viz(20)

    assert len(recognizer.batches) - after_first == 2
    assert metrics.scalars["viz/intelligibility/echo/wer_original"] == 0
    assert {"viz/intelligibility/echo/wer_gap_generated", "viz/intelligibility/echo/cer_generated/b"} <= set(
        metrics.scalars
    )
    assert callback.trainer.model.training


def test_viz_logs_excitation_metrics_per_clip_overall_and_per_source(monkeypatch: pytest.MonkeyPatch) -> None:
    callback, metrics = _callback()
    analyze = callback.world.analyze

    def all_voiced(waveform: torch.Tensor) -> WorldFeatures:
        features = analyze(waveform)
        features.f0[:] = 200.0
        return features

    monkeypatch.setattr(callback.world, "analyze", all_voiced)

    callback.viz(10)

    for name in ("pulse_sharpness_real", "pulse_sharpness_gap", "cpp_generated", "cpp_gap"):
        assert {f"viz/0/a/{name}", f"viz/{name}", f"viz/{name}/a", f"viz/{name}/b"} <= set(metrics.scalars)

    assert metrics.scalars["viz/cpp_gap/a"] == pytest.approx(
        metrics.scalars["viz/cpp_generated/a"] - metrics.scalars["viz/cpp_real/a"]
    )


def test_viz_logs_reference_metrics_overall_and_per_source() -> None:
    callback, metrics = _callback()

    callback.viz(10)

    for name in ("m_stft", "lsd"):
        assert {f"viz/0/a/{name}", f"viz/{name}", f"viz/{name}/a", f"viz/{name}/b"} <= set(metrics.scalars)
        assert metrics.scalars[f"viz/{name}"] > 0
