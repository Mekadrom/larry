import math

import numpy as np
import torch
from pystoi import stoi

from larry.voice.config.preprocessing.voice_configs import ReferenceMetricsConfig

ESTOI_TOO_SHORT = 1e-5


class ReferenceMetrics:
    METRICS = ("m_stft", "lsd", "estoi")

    def __init__(self, config: ReferenceMetricsConfig) -> None:
        self.config = config

    def magnitudes(self, x: torch.Tensor, n_fft: int, hop_length: int, win_length: int) -> torch.Tensor:
        spec = torch.stft(
            x, n_fft, hop_length, win_length, window=torch.hann_window(win_length), return_complex=True
        )
        return (spec.real.square() + spec.imag.square()).clamp(min=self.config.stft_eps).sqrt()

    def m_stft(self, real: torch.Tensor, fake: torch.Tensor) -> float:
        resolutions = zip(
            self.config.stft_fft_sizes, self.config.stft_hop_sizes, self.config.stft_win_lengths, strict=True
        )
        losses = []
        for n_fft, hop_length, win_length in resolutions:
            target = self.magnitudes(real, n_fft, hop_length, win_length)
            estimate = self.magnitudes(fake, n_fft, hop_length, win_length)
            convergence = (target - estimate).norm() / target.norm()
            losses.append(float(convergence + (target.log() - estimate.log()).abs().mean()))

        return sum(losses) / len(losses)

    def lsd(self, real: torch.Tensor, fake: torch.Tensor) -> float:
        n_fft, hop_length = self.config.lsd_n_fft, self.config.lsd_hop_length
        target = self.magnitudes(real, n_fft, hop_length, n_fft).square().clamp(min=self.config.lsd_eps)
        estimate = self.magnitudes(fake, n_fft, hop_length, n_fft).square().clamp(min=self.config.lsd_eps)
        return float((target.log10() - estimate.log10()).square().mean(dim=0).sqrt().mean())

    def estoi(self, real: torch.Tensor, fake: torch.Tensor) -> float | None:
        score = float(stoi(
            real.double().numpy().astype(np.float64),
            fake.double().numpy().astype(np.float64),
            self.config.sample_rate,
            extended=True,
        ))
        return None if math.isnan(score) or score == ESTOI_TOO_SHORT else score

    def compare(self, real: torch.Tensor, fake: torch.Tensor) -> dict[str, float]:
        metrics = {"m_stft": self.m_stft(real, fake), "lsd": self.lsd(real, fake)}
        estoi = self.estoi(real, fake)
        if estoi is not None:
            metrics["estoi"] = estoi

        return metrics
