import contextlib
import dataclasses
from types import SimpleNamespace
from typing import Any

import torch

from larry.voice.config.evaluation.evaluation_configs import IntelligibilityConfig
from larry.voice.config.evaluation.recognizer_configs import SpeechRecognizerConfig
from larry.voice.config.training.voice_trainer_configs import MelAugmentConfig
from larry.voice.criteria.flow_matching import VocoderCriterion
from larry.voice.data.dataloading.indexed_speech_dataset import IndexedSpeechDataset
from larry.voice.evaluation.intelligibility import IntelligibilityScorer
from larry.voice.evaluation.speech_recognition import SpeechRecognizer
from larry.voice.model.vocoder import LarryVocoder
from larry.voice.training.intelligibility_probe import IntelligibilityProbe
from larry.voice.training.voice_trainers import VocoderTrainer
from tests.helpers.common import uninitialized


class WaveformRecordingMetrics:
    def __init__(self) -> None:
        self.audio: dict[str, torch.Tensor] = {}
        self.figures: list[str] = []
        self.scalars: dict[str, float] = {}

    def add_audio(self, tag: str, waveform: torch.Tensor, step: int, **kwargs: Any) -> None:
        self.audio[tag] = waveform

    def add_figure(self, tag: str, figure: Any, step: int, **kwargs: Any) -> None:
        self.figures.append(tag)

    def add_scalar(self, tag: str, value: float, step: int, **kwargs: Any) -> None:
        self.scalars[tag] = value


@dataclasses.dataclass(kw_only=True)
class EchoRecognizerConfig(SpeechRecognizerConfig):
    name: str = "echo"
    batch_size: int = 2


class EchoRecognizer(SpeechRecognizer[EchoRecognizerConfig]):
    def __init__(self, config: EchoRecognizerConfig, device: torch.device) -> None:
        super().__init__(config, device)
        self.batches: list[tuple[tuple[int, ...], list[int]]] = []

    def transcribe_batch(self, waveforms: torch.Tensor, waveform_lengths: torch.Tensor) -> list[str]:
        self.batches.append((tuple(waveforms.shape), waveform_lengths.tolist()))
        return [f"LEN {n}" for n in waveform_lengths.tolist()]


def echo_probe(
        dataset: IndexedSpeechDataset, names: list[str], collate_fn: Any, per_source: int = 2,
) -> IntelligibilityProbe:
    return IntelligibilityProbe(
        [EchoRecognizer(EchoRecognizerConfig(), torch.device("cpu"))],
        IntelligibilityScorer(str.lower),
        dataset,
        names,
        collate_fn,
        IntelligibilityConfig(clips_per_source=per_source, batch_size=2),
    )


def cpu_accelerator(**overrides: Any) -> SimpleNamespace:
    return SimpleNamespace(**{
        "is_main_process": True,
        "device": torch.device("cpu"),
        "unwrap_model": lambda m: m,
        "autocast": contextlib.nullcontext,
        **overrides,
    })


def vocoder_trainer(
        model: LarryVocoder, criterion: VocoderCriterion, mel_augment: MelAugmentConfig | None = None, step: int = 0,
) -> VocoderTrainer:
    return uninitialized(
        VocoderTrainer,
        _model=model,
        unwrapped_model=model,
        _config=SimpleNamespace(mel_augment=mel_augment or MelAugmentConfig()),
        criterion=criterion,
        accelerator=cpu_accelerator(),
        train_state=SimpleNamespace(global_step=step),
    )


def eval_trainer[T](
        trainer_type: type[T], model: torch.nn.Module, configs: list[Any], dataset: IndexedSpeechDataset,
        **attributes: Any,
) -> tuple[T, WaveformRecordingMetrics]:
    metrics = WaveformRecordingMetrics()
    trainer = uninitialized(
        trainer_type,
        _model=model,
        _config=SimpleNamespace(mixture_config=SimpleNamespace(eval_sources=configs)),
        metrics=metrics,
        eval_loader=SimpleNamespace(dataset=dataset),
        accelerator=cpu_accelerator(),
        **attributes,
    )
    return trainer, metrics
