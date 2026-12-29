from pathlib import Path

import numpy as np
import pytest
import torch

from larry.multimodal.config.training.trainer_configs import MultimodalVizConfig
from larry.multimodal.data.dataloading.dataloading import PretrainingMultimodalCollator
from larry.multimodal.model.multimodal_model import LarryMultimodalGenerator, VoiceProsody
from larry.multimodal.training.multimodal_viz_callbacks import (
    ImageSynthesisVizCallback,
    MultimodalVizCallbacks,
    TextContinuationVizCallback,
    UnitVocalizer,
    VoiceSynthesisVizCallback,
    distinct_n,
    latent_preview,
    longest_run_fraction,
    repeated_fraction,
    token_f1,
)
from larry.voice.model.speech_decoder import SpeechDecoderModel
from larry.voice.model.vocoder import LarryVocoder
from tests.helpers.multimodal_builders import ALL_TASKS, tiny_trainer
from tests.helpers.voice import TINY_VOCODER, tiny_speech_decoder_config

TASK_METRICS = {
    "text_only": {"eos_rate", "new_tokens", "repeated_4gram", "reference_prefix_match", "distinct_2"},
    "voice_text": {"eos_rate", "length_ratio", "wer", "cer"},
    "image_text": {"token_f1", "eos_rate", "length_ratio", "distinct_2"},
    "text_voice": {"eov_rate", "length_ratio", "unit_error_rate", "unique_units", "repeated_4gram", "longest_run"},
    "text_image": {
        "channel_mean_error", "channel_std_ratio_error", "relative_mse", "seed_diversity", "round_trip_f1",
    },
}


def _vocalizing_config(tmp_path: Path) -> MultimodalVizConfig:
    torch.manual_seed(0)
    SpeechDecoderModel(tiny_speech_decoder_config()).save_pretrained(tmp_path / "decoder")
    LarryVocoder(TINY_VOCODER).save_pretrained(tmp_path / "vocoder")
    return MultimodalVizConfig(
        examples_per_source=1, vocoder_steps=2,
        speech_decoder_model_path=str(tmp_path / "decoder"), vocoder_model_path=str(tmp_path / "vocoder"),
    )


def test_token_f1_counts_shared_words_case_and_punctuation_free() -> None:
    assert token_f1("A cat, on a mat!", "a cat on a mat") == 1.0
    assert token_f1("a dog", "a cat") == pytest.approx(0.5)
    assert token_f1("", "a cat") == 0.0


def test_repetition_metrics_separate_varied_from_looping_sequences() -> None:
    assert repeated_fraction([1, 2, 3, 4, 5, 6], 2) == 0.0
    assert repeated_fraction([1, 2, 1, 2, 1, 2], 2) == pytest.approx(1 - 2 / 5)
    assert longest_run_fraction([3, 3, 3, 1]) == 0.75
    assert distinct_n([[1, 2, 3], [1, 2, 3]], 2) == 0.5


def test_latent_previews_are_rgb_images_in_unit_range() -> None:
    preview = latent_preview(torch.randn(16, 4, 6) * 5)

    assert preview.shape == (4, 6, 3)
    assert preview.min() == 0.0 and preview.max() == 1.0
    assert latent_preview(torch.randn(1, 2, 2)).shape == (2, 2, 3)


def test_each_task_in_the_eval_mixture_gets_its_callback_and_logs_its_metrics(
        collator: PretrainingMultimodalCollator, tmp_path: Path,
) -> None:
    trainer = tiny_trainer(collator, tmp_path, ALL_TASKS)
    callbacks = MultimodalVizCallbacks(trainer, 1, MultimodalVizConfig(examples_per_source=1, max_new_tokens=6))

    callbacks.viz(1)

    assert {callback.task for callback in callbacks.callbacks} == set(ALL_TASKS)
    for task, names in TASK_METRICS.items():
        logged = {tag.split("/")[-1] for tag in trainer.metrics.scalars if tag.startswith(f"viz/{task}/")}
        assert names <= logged, (task, names - logged)
    assert all(np.isfinite(value) for value in trainer.metrics.scalars.values())
    assert trainer.accelerator.unwrap_model(trainer.model).training


def test_only_tasks_with_eval_sources_are_visualized(collator: PretrainingMultimodalCollator, tmp_path: Path) -> None:
    trainer = tiny_trainer(collator, tmp_path, ["text_voice", "text_only"])

    callbacks = MultimodalVizCallbacks(trainer, 1, MultimodalVizConfig())

    assert [type(c) for c in callbacks.callbacks] == [TextContinuationVizCallback, VoiceSynthesisVizCallback]


def test_text_continuation_shows_prompt_generation_and_reference(
        collator: PretrainingMultimodalCollator, tmp_path: Path,
) -> None:
    trainer = tiny_trainer(collator, tmp_path, ["text_only"])

    TextContinuationVizCallback(trainer, 1, MultimodalVizConfig(examples_per_source=2, max_new_tokens=4)).viz(1)

    texts = [text for tag, text, _ in trainer.metrics.text if tag.endswith("/continuation")]
    assert len(texts) == 2
    assert all("**prompt:**" in t and "**generated:**" in t and "**reference:**" in t for t in texts)
    assert trainer.metrics.scalars["viz/text_only/new_tokens"] <= 4


def test_voice_synthesis_is_heard_back_and_vocalized_when_decoders_are_configured(
        collator: PretrainingMultimodalCollator, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _vocalizing_config(tmp_path)
    trainer = tiny_trainer(collator, tmp_path, ["text_voice", "voice_text"])
    callback = VoiceSynthesisVizCallback(trainer, 1, config, UnitVocalizer(config, torch.device("cpu")))
    # always emit a couple of units and then <eov>, so there is something to vocalize and hear back
    eov = callback.trainer.accelerator.unwrap_model(trainer.model).config.voice_coda_config.vocab_size - 1
    script = iter([3, 5, eov] * 4)
    sample = LarryMultimodalGenerator.sample
    monkeypatch.setattr(
        LarryMultimodalGenerator, "sample",
        lambda self, logits, head: next(script) if head == "voice" else sample(self, logits, head),
    )

    callback.viz(1)
    callback.viz(2)

    audio_tags = [tag for tag, _ in trainer.metrics.audio]
    assert sum(tag.endswith("/generated") for tag in audio_tags) == 2
    assert sum(tag.endswith("/reference") for tag in audio_tags) == 1
    assert any(tag.endswith("/mels") for tag, _ in trainer.metrics.figures)
    assert "viz/text_voice/round_trip_wer" in trainer.metrics.scalars
    assert trainer.metrics.scalars["viz/text_voice/eov_rate"] == 1.0
    assert any("**heard back:**" in text for _, text, _ in trainer.metrics.text)


def test_voice_callbacks_share_one_vocalizer_that_loads_on_first_use(
        collator: PretrainingMultimodalCollator, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _vocalizing_config(tmp_path)
    trainer = tiny_trainer(collator, tmp_path, ["text_voice", "voice_text"])
    loads: list[str] = []
    for cls in (SpeechDecoderModel, LarryVocoder):
        load = cls.from_pretrained
        monkeypatch.setattr(
            cls, "from_pretrained", lambda path, load=load, **kwargs: loads.append(path) or load(path, **kwargs)
        )

    callbacks = MultimodalVizCallbacks(trainer, 1, config).callbacks
    vocalizers = {id(callback.vocalizer) for callback in callbacks}

    assert len(callbacks) == 2 and len(vocalizers) == 1 and None not in {c.vocalizer for c in callbacks}
    assert loads == []

    vocalization = callbacks[0].vocalizer.audio(torch.tensor([1, 2, 3]))
    callbacks[1].vocalizer.audio(torch.tensor([4, 5]))

    assert sorted(loads) == sorted([str(tmp_path / "decoder"), str(tmp_path / "vocoder")])
    assert vocalization.waveform.dim() == 1 and vocalization.mels.dim() == 2
    assert vocalization.frame_seconds == TINY_VOCODER.hop_length / TINY_VOCODER.sample_rate


def test_vocalizer_passes_the_predicted_contour_voicing_and_aperiodicity(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocalizer = UnitVocalizer(_vocalizing_config(tmp_path), torch.device("cpu"))
    generate, seen = vocalizer.decoder.generate, {}
    monkeypatch.setattr(
        vocalizer.decoder, "generate", lambda *a, **kw: seen.update(kw) or generate(*a, steps=kw["steps"]),
    )
    prosody = VoiceProsody(
        voiced=torch.tensor([0.9, 0.2, 0.7, 0.6]),
        contour=torch.tensor([1.5, -0.5, -1.0, 0.25]),
        aperiodicity=torch.rand(4, 8),
    )

    vocalizer.audio(torch.tensor([1, 2]), prosody)

    assert torch.equal(seen["contour"], prosody.contour[None])
    assert torch.equal(seen["voiced"], torch.tensor([[1.0, 0.0, 1.0, 1.0]]))
    assert torch.equal(seen["aperiodicity"], prosody.aperiodicity[None])


def test_image_synthesis_samples_differ_by_seed(collator: PretrainingMultimodalCollator, tmp_path: Path) -> None:
    trainer = tiny_trainer(collator, tmp_path, ["text_image"])

    ImageSynthesisVizCallback(trainer, 1, MultimodalVizConfig(examples_per_source=1, image_steps=2)).viz(1)

    assert trainer.metrics.scalars["viz/text_image/seed_diversity"] > 0
    assert "viz/text_image/round_trip_f1" not in trainer.metrics.scalars
