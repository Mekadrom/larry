import dataclasses
import math
from typing import Literal

from larry.common.config.config import Config
from larry.common.config.model.model_configs import (
    FlowMatchingConfig,
    LarryConditionalEncoderBlockModuleConfig,
    LLMBlockModuleConfig,
    ModelConfig,
    VocabularyConfig,
)
from larry.voice.config.preprocessing.voice_configs import MelsConfig


@dataclasses.dataclass(kw_only=True)
class VoiceModelConfig(ModelConfig, MelsConfig):
    """Superclass for voice model configs, setting global defaults."""


@dataclasses.dataclass(kw_only=True)
class SpeechEncoderDecoderModelConfig(VoiceModelConfig, LLMBlockModuleConfig):
    fsq_levels: list[int] = dataclasses.field(default_factory=lambda: [8, 8, 8, 6, 5])
    fsq_eps: float = 1e-3

    @property
    def n_units(self) -> int:
        return math.prod(self.fsq_levels)


@dataclasses.dataclass(kw_only=True)
class SpeechEncoderModelConfig(SpeechEncoderDecoderModelConfig, LLMBlockModuleConfig, VocabularyConfig):
    """Uses ``SpeechTokenizerModelConfig`` and ``LLMBlockModuleConfig`` to configure ``SpeechTokenizerEncoderModel``."""

    n_fft: int = 400
    n_mels: int = 100

    subsampler_stride: int = 2

    d_model: int = 1024

    n_encoder1_layers: int = 6
    n_premerge_layers: int = 3
    frame_merge: int = 2
    fsmn_kernel_size: int = 31
    merged_fsmn_kernel_size: int = 15
    n_encoder2_layers: int = 6
    ctc_upsample: int = 1

    vocab_size: int = 512

    attention_dropout_p: float = 0.0
    proj_dropout_p: float = 0.0
    mlp_dropout_p: float = 0.0

    n_spec_freq_masks: int = 2
    spec_freq_width: int = 27
    n_spec_time_masks: int = 10
    spec_time_fraction: float = 0.05

    enable_fsq_ctc_head: bool = False

    weight_init: Literal["pytorch", "scaled_normal"] = "pytorch"
    init_std: float = 0.02


@dataclasses.dataclass(kw_only=True)
class SpeechDecoderModelConfig(
    SpeechEncoderDecoderModelConfig, LarryConditionalEncoderBlockModuleConfig, FlowMatchingConfig
):
    """Uses ``SpeechTokenizerModelConfig`` and ``LLMBlockModuleConfig`` to configure ``SpeechDecoderModel``."""

    d_model: int = 1024
    speaker_dim: int = 192
    speaker_encoder_channels: int = 256
    speaker_encoder_layers: int = 4
    speaker_encoder_kernel_size: int = 5
    speaker_prior_momentum: float = 0.01
    n_encoder_layers: int = 4
    n_backbone_layers: int = 4
    hop_length: int = 320
    unit_upsample: int = 4

    is_causal: bool = False
    attention_dropout_p: float = 0.0
    proj_dropout_p: float = 0.0
    mlp_dropout_p: float = 0.0

    mel_mean: float = 0.0
    mel_std: float = 1.0

    cfg_dropout_rate: float = 0.1

    full_context_rate: float = 0.5
    training_chunk_units: list[int] = dataclasses.field(default_factory=lambda: [6, 12, 25])

    infill_enabled: bool = False
    infill_min_fraction: float = 0.7
    infill_max_fraction: float = 1.0

    prosody_conditioning: bool = True
    harmonic_mode: Literal["comb", "sinusoid"] = "comb"
    n_harmonics: int = 8
    comb_sharpness: float = 8.0
    use_aperiodicity: bool = True
    n_aperiodicity_bands: int = 8
    f0_dropout_rate: float = 0.1
    f0_range_hidden_dim: int = 256
    true_f0_steps: int = 10_000
    speaker_logvar_init: float = -6.0


@dataclasses.dataclass(kw_only=True)
class MultiPeriodDiscriminatorConfig(Config):
    periods: list[int] = dataclasses.field(default_factory=lambda: [2, 3, 5, 7, 11])
    channels: list[int] = dataclasses.field(default_factory=lambda: [32, 128, 512, 1024, 1024])
    kernel_size: int = 5
    stride: int = 3


@dataclasses.dataclass(kw_only=True)
class ComplexMultiResolutionDiscriminatorConfig(Config):
    window_lengths: list[int] = dataclasses.field(default_factory=lambda: [1024, 512, 256])
    hop_fraction: float = 0.25
    bands: list[list[float]] = dataclasses.field(
        default_factory=lambda: [[0.0, 0.1], [0.1, 0.25], [0.25, 0.5], [0.5, 0.75], [0.75, 1.0]]
    )
    channels: int = 32


@dataclasses.dataclass(kw_only=True)
class VocoderDiscriminatorConfig(Config):
    multi_period: MultiPeriodDiscriminatorConfig | None = dataclasses.field(
        default_factory=MultiPeriodDiscriminatorConfig
    )
    complex_resolution: ComplexMultiResolutionDiscriminatorConfig | None = dataclasses.field(
        default_factory=ComplexMultiResolutionDiscriminatorConfig
    )
    rows: int = 64
    segment_samples: int = 16384
    fake_source: Literal["one_step", "sampled"] = "one_step"
    sampling_steps: list[int] = dataclasses.field(default_factory=lambda: [4])
    gradient_steps: int | None = None
    sway_coefficient: float | None = -1.0

    def __post_init__(self) -> None:
        if isinstance(self.multi_period, dict):
            self.multi_period = MultiPeriodDiscriminatorConfig(**self.multi_period)

        if isinstance(self.complex_resolution, dict):
            self.complex_resolution = ComplexMultiResolutionDiscriminatorConfig(**self.complex_resolution)

        if self.multi_period is None and self.complex_resolution is None:
            raise ValueError("a vocoder discriminator needs at least one of multi_period or complex_resolution")


@dataclasses.dataclass(kw_only=True)
class LarryVocoderConfig(VoiceModelConfig, FlowMatchingConfig):
    """Configures ``LarryVocoder`` models."""

    hop_length: int = 320
    stft_n_fft: int = 640
    stft_hop_length: int = 160

    d_model: int = 512
    d_inner: int = 1536
    n_layers: int = 6

    stft_alpha: float = 0.5
    stft_scale: float = 1.0
    istft_chunk_rows: int = 128
    xt_shortcut: bool = False
    discriminator: VocoderDiscriminatorConfig | None = None

    def __post_init__(self) -> None:
        if isinstance(self.discriminator, dict):
            self.discriminator = VocoderDiscriminatorConfig(**self.discriminator)
