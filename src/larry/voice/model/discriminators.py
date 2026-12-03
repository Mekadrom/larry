import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from larry.common.model.adversarial import Discriminator, DiscriminatorOutput, DiscriminatorSet
from larry.voice.config.model.voice_model_configs import (
    ComplexMultiResolutionDiscriminatorConfig,
    MultiPeriodDiscriminatorConfig,
    VocoderDiscriminatorConfig,
)

LEAKY_SLOPE = 0.1


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, config: MultiPeriodDiscriminatorConfig) -> None:
        super().__init__()
        self.period = period
        padding = ((config.kernel_size - 1) // 2, 0)
        channels = [1, *config.channels]
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(
                c_in,
                c_out,
                (config.kernel_size, 1),
                (config.stride if i < len(config.channels) - 1 else 1, 1),
                padding,
            ))
            for i, (c_in, c_out) in enumerate(zip(channels[:-1], channels[1:], strict=True))
        ])
        self.post = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), 1, (1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        remainder = x.shape[-1] % self.period
        if remainder:
            x = F.pad(x, (0, self.period - remainder), mode="reflect")

        h = x.view(x.shape[0], 1, -1, self.period)
        features = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), LEAKY_SLOPE)
            features.append(h)

        return self.post(h), features


class MultiPeriodDiscriminator(Discriminator):
    def __init__(self, config: MultiPeriodDiscriminatorConfig) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(period, config) for period in config.periods])

    def forward(self, x: torch.Tensor) -> DiscriminatorOutput:
        outputs = [discriminator(x) for discriminator in self.discriminators]
        return DiscriminatorOutput(logits=[o[0] for o in outputs], features=[o[1] for o in outputs])


class ResolutionDiscriminator(nn.Module):
    def __init__(self, window_length: int, config: ComplexMultiResolutionDiscriminatorConfig) -> None:
        super().__init__()
        self.window_length = window_length
        self.hop_length = max(1, int(window_length * config.hop_fraction))
        self.register_buffer("window", torch.hann_window(window_length), persistent=False)
        n_bins = window_length // 2 + 1
        self.band_edges = [
            (int(low * n_bins), max(int(high * n_bins), int(low * n_bins) + 1)) for low, high in config.bands
        ]
        channels = config.channels
        self.bands = nn.ModuleList([
            nn.ModuleList([
                weight_norm(nn.Conv2d(2, channels, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
            ])
            for _ in config.bands
        ])
        self.post = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def spectrogram(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            spec = torch.stft(
                x.float(),
                self.window_length,
                self.hop_length,
                window=self.window,  # pyright: ignore[reportArgumentType]
                center=True,
                return_complex=True,
            )
        return torch.view_as_real(spec).permute(0, 3, 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        spec = self.spectrogram(x)
        features, outputs = [], []
        for (low, high), convs in zip(self.band_edges, self.bands, strict=True):
            h = spec[..., low:high]
            for conv in convs:
                h = F.leaky_relu(conv(h), LEAKY_SLOPE)
                features.append(h)

            outputs.append(h)

        return self.post(torch.cat(outputs, dim=-1)), features


class ComplexMultiResolutionDiscriminator(Discriminator):
    def __init__(self, config: ComplexMultiResolutionDiscriminatorConfig) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([
            ResolutionDiscriminator(window_length, config) for window_length in config.window_lengths
        ])

    def forward(self, x: torch.Tensor) -> DiscriminatorOutput:
        outputs = [discriminator(x) for discriminator in self.discriminators]
        return DiscriminatorOutput(logits=[o[0] for o in outputs], features=[o[1] for o in outputs])


def vocoder_discriminator(config: VocoderDiscriminatorConfig) -> Discriminator:
    discriminators: list[Discriminator] = []
    if config.multi_period is not None:
        discriminators.append(MultiPeriodDiscriminator(config.multi_period))

    if config.complex_resolution is not None:
        discriminators.append(ComplexMultiResolutionDiscriminator(config.complex_resolution))

    return discriminators[0] if len(discriminators) == 1 else DiscriminatorSet(discriminators)
