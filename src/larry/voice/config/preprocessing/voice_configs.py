import dataclasses
from typing import Literal

from larry.common.config.config import Config
from larry.common.config.data.preprocessing.preprocessor_configs import PreprocessorConfig


@dataclasses.dataclass(kw_only=True)
class SampleRateConfig(Config):
    """Provides a config with a sample rate."""

    sample_rate: int = 16000


@dataclasses.dataclass(kw_only=True)
class MelsConfig(SampleRateConfig):
    n_fft: int = 640
    n_mels: int = 80
    hop_length: int = 160


@dataclasses.dataclass(kw_only=True)
class VoiceConfig(PreprocessorConfig, SampleRateConfig):
    """Superclass for all voice preprocessor configs."""


@dataclasses.dataclass(kw_only=True)
class AlignerConfig(SampleRateConfig):
    """Helper dataclass for configuring an aligner that wraps an alignment model."""

    stride: int = 320
    model_id: str = "facebook/wav2vec2-large-960h-lv60-self"
    telomere_size: int = 400
    chunk_seconds: float = 30.0
    overlap_seconds: float = 3.0
    emission_batch_size: int = 8
    wildcard_penalty: float = 1.0


@dataclasses.dataclass(kw_only=True)
class WorldConfig(SampleRateConfig):
    f0_method: Literal["harvest", "dio"] = "harvest"
    f0_floor: float = 50.0
    f0_ceil: float = 800.0
    hop_length: int = 160
    n_aperiodicity_bands: int = 8


@dataclasses.dataclass(kw_only=True)
class ExcitationConfig(SampleRateConfig):
    hop_length: int = 160
    lpc_window: int = 512
    lpc_order: int = 18
    lpc_regularization: float = 1e-4
    residual_trim: int = 32
    cepstrum_window: int = 1024
    f0_floor: float = 60.0
    f0_ceil: float = 400.0
    min_peak: float = 1e-3


@dataclasses.dataclass(kw_only=True)
class ReferenceMetricsConfig(SampleRateConfig):
    stft_fft_sizes: list[int] = dataclasses.field(default_factory=lambda: [1024, 2048, 512])
    stft_hop_sizes: list[int] = dataclasses.field(default_factory=lambda: [120, 240, 50])
    stft_win_lengths: list[int] = dataclasses.field(default_factory=lambda: [600, 1200, 240])
    stft_eps: float = 1e-8
    lsd_n_fft: int = 512
    lsd_hop_length: int = 256
    lsd_eps: float = 1e-10


@dataclasses.dataclass(kw_only=True)
class TranscriptConfig(Config):
    """Configures a transcript parser."""


@dataclasses.dataclass(kw_only=True)
class SCOTUSTranscriptConfig(TranscriptConfig):
    """Configures the SCOTUSTranscript parser class specifically."""

    max_note_lines: int = 4
