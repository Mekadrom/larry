import dataclasses
from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset

from larry.text.tokenizer.text_tokenizer import TextTokenizer
from larry.voice.config.data.voice_data_configs import ASRSourceConfig, SpeechSourceConfig
from larry.voice.config.model.voice_model_configs import (
    LarryVocoderConfig,
    SpeechDecoderModelConfig,
    SpeechEncoderModelConfig,
)
from larry.voice.data.dataloading.indexed_speech_dataset import IndexedASRDataset
from larry.voice.data.preprocessing import voice_mappers
from larry.voice.model.speech_decoder import SpeechDecoderModel
from larry.voice.model.speech_encoder import SpeechEncoderModel
from larry.voice.model.vocoder import LarryVocoder
from larry.voice.model.voice_models import LarryVocoderOutput, SpeechEncoderModelOutput
from tests.helpers.audio import wav_audio

LETTERS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TINY_VOCODER = LarryVocoderConfig(d_model=32, d_inner=64, n_layers=2)


class CharTokenizer(TextTokenizer):
    def __init__(self, alphabet: str = LETTERS) -> None:
        self.alphabet = alphabet

    def encode(self, text: str) -> list[int]:
        return [self.alphabet.index(c) for c in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.alphabet[i] for i in token_ids)

    def vocab_size(self) -> int:
        return len(self.alphabet)

    def id_to_piece(self, token_id: int) -> str:
        return self.alphabet[token_id]


def tiny_speech_encoder_config(vocab_size: int, **overrides: Any) -> SpeechEncoderModelConfig:
    return SpeechEncoderModelConfig(**{
        "d_model": 32,
        "n_heads": 4,
        "n_query_groups": 4,
        "rotary_embedding_dim": 8,
        "n_encoder1_layers": 2,
        "n_premerge_layers": 1,
        "n_encoder2_layers": 1,
        "vocab_size": vocab_size,
        **overrides,
    })


def tiny_speech_encoder(vocab_size: int, **overrides: Any) -> SpeechEncoderModel:
    torch.manual_seed(0)
    return SpeechEncoderModel(tiny_speech_encoder_config(vocab_size, **overrides))


def ctc_output(log_probs: torch.Tensor, frame_lengths: torch.Tensor) -> SpeechEncoderModelOutput:
    return SpeechEncoderModelOutput(
        logits=log_probs,
        ctc_log_probs={"encoder2_norm": log_probs},
        frame_lengths=frame_lengths,
        ctc_lengths=frame_lengths,
        unit_ids=torch.zeros(frame_lengths.shape[0], log_probs.shape[1], dtype=torch.long),
        mels=torch.zeros(frame_lengths.shape[0], 100, 4 * log_probs.shape[1]),
        mel_lengths=4 * frame_lengths,
    )


def toy_source() -> ASRSourceConfig:
    return ASRSourceConfig(name="toy", index_path="toy")


def clip_dataset(clips: list[tuple[str, float]], **kwargs: Any) -> IndexedASRDataset:
    index = Dataset.from_dict({
        "audio": [wav_audio(seconds, path=f"{chr(ord('a') + i)}.wav") for i, (_, seconds) in enumerate(clips)],
        "text_normalized": [text for text, _ in clips],
        "duration_s": [seconds for _, seconds in clips],
    })
    return IndexedASRDataset([toy_source()], [index], [None], sample_rate=16000, **kwargs)


def saved_speech_encoder(path: Path, monkeypatch: pytest.MonkeyPatch, config: SpeechEncoderModelConfig) -> str:
    torch.manual_seed(0)
    SpeechEncoderModel(config).save_pretrained(path)
    monkeypatch.setitem(voice_mappers._ENCODERS, str(path), SpeechEncoderModel.from_pretrained(path))
    return str(path)


def tiny_speech_decoder_config(**overrides: object) -> SpeechDecoderModelConfig:
    return SpeechDecoderModelConfig(**{
        "d_model": 64,
        "speaker_encoder_channels": 16,
        "speaker_encoder_layers": 1,
        "n_heads": 4,
        "n_query_groups": 4,
        "rotary_embedding_dim": 16,
        "speaker_dim": 8,
        "n_encoder_layers": 1,
        "n_backbone_layers": 2,
        "fsq_levels": [3, 3, 3, 3],
        "mel_mean": -2.0,
        "mel_std": 1.5,
        **overrides,
    })


def tiny_speech_decoder(**overrides: object) -> SpeechDecoderModel:
    torch.manual_seed(0)
    return SpeechDecoderModel(tiny_speech_decoder_config(**overrides))


def speech_decoder_batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "unit_ids": torch.randint(0, 81, (2, 25), generator=generator),
        "unit_id_lengths": torch.tensor([25, 18]),
        "waveforms": torch.randn(2, 16_000, generator=generator) * 0.1,
        "waveform_lengths": torch.tensor([16_000, 11_000]),
        "reference_waveforms": torch.randn(2, 12_000, generator=generator) * 0.1,
        "reference_lengths": torch.tensor([12_000, 8_000]),
    }


def speech_decoder_speakers(model: SpeechDecoderModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return model.speaker_vectors(batch["reference_waveforms"], batch["reference_lengths"])


def tiny_vocoder(**overrides: Any) -> LarryVocoder:
    torch.manual_seed(0)
    return LarryVocoder(dataclasses.replace(TINY_VOCODER, **overrides))


def with_active_output[M: SpeechDecoderModel | LarryVocoder](model: M, std: float = 0.1) -> M:
    torch.nn.init.normal_(model.backbone.out.weight, std=std)
    return model


def backbone_arguments(model: SpeechDecoderModel | LarryVocoder, index: int) -> list[Any]:
    seen: list[Any] = []
    forward = model.backbone.forward
    model.backbone.forward = lambda *args: seen.append(args[index]) or forward(*args)  # type: ignore[method-assign]
    return seen


def tone_batch(tones: list[tuple[float, float]], last_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    t = torch.arange(16_000) / 16_000
    waveforms = torch.stack([amplitude * torch.sin(2 * torch.pi * frequency * t) for amplitude, frequency in tones])
    waveforms[-1, last_length:] = 0
    return waveforms, torch.tensor([16_000] * (len(tones) - 1) + [last_length])


def vocoder_forward(
        model: LarryVocoder, waveforms: torch.Tensor, lengths: torch.Tensor, /, **model_kwargs: Any,
) -> tuple[LarryVocoderOutput, dict[str, torch.Tensor]]:
    mels, mel_lengths = model.frontend(waveforms, lengths)
    batch = {"waveforms": waveforms, "waveform_lengths": lengths, "mels": mels, "mel_lengths": mel_lengths}
    return model(model.codec.encode(waveforms), mels, mel_lengths, **model_kwargs), batch


def source_ids_and_durations(sizes: list[int], seconds: list[tuple[float, float]]) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    source_ids, durations = [], []
    for s, (n, (low, high)) in enumerate(zip(sizes, seconds, strict=True)):
        source_ids.append(torch.full((n,), s, dtype=torch.long))
        durations.append(low + (high - low) * torch.rand(n, generator=generator, dtype=torch.float64))
    return torch.cat(source_ids), torch.cat(durations)


def clip_columns(
        name: str, seconds: list[float], frequency: float = 300, frequency_step: float = 0,
) -> dict[str, list[Any]]:
    return {
        "id": [f"{name}{i}" for i in range(len(seconds))],
        "audio": [wav_audio(s, frequency=frequency + frequency_step * i) for i, s in enumerate(seconds)],
        "duration_s": seconds,
        "text_normalized": [f"LEN {int(s * 16_000)}" for s in seconds],
    }


def source_configs[C: SpeechSourceConfig](config_type: type[C] = SpeechSourceConfig, names: str = "ab") -> list[C]:
    return [config_type(name=name, index_path=name) for name in names]
