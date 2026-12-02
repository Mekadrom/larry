import math

import torch
from torch import nn

from larry.common.model.masks import make_non_pad_mask


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes: list[int], eps: float = 1e-5, chunk_rows: int | None = None) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.eps = eps
        self.chunk_rows = chunk_rows
        for n_fft in fft_sizes:
            self.register_buffer(f"window_{n_fft}", torch.hann_window(n_fft))

    def magnitudes(self, waveforms: torch.Tensor, n_fft: int) -> torch.Tensor:
        window = self.get_buffer(f"window_{n_fft}")
        rows = max(1, waveforms.shape[0] if self.chunk_rows is None else self.chunk_rows)
        return torch.cat([
            torch.stft(chunk.float(), n_fft, n_fft // 4, window=window, center=True, return_complex=True).abs()
            for chunk in waveforms.split(rows)
        ])

    def resolution_loss(
            self,
            estimates: torch.Tensor,
            waveforms: torch.Tensor,
            waveform_lengths: torch.Tensor,
            n_fft: int,
    ) -> torch.Tensor:
        estimate, real = self.magnitudes(estimates, n_fft), self.magnitudes(waveforms, n_fft)
        mask = make_non_pad_mask(waveform_lengths // (n_fft // 4) + 1, real.shape[-1]).unsqueeze(1).to(real.dtype)
        convergence = ((real - estimate) * mask).square().sum(dim=(1, 2)).sqrt() / (
            (real * mask).square().sum(dim=(1, 2)).sqrt().clamp(min=self.eps)
        )
        log_distance = ((real + self.eps).log() - (estimate + self.eps).log()).abs() * mask
        log_magnitude = log_distance.sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) * real.shape[1]).clamp(min=1)
        return convergence + log_magnitude

    def forward(self, estimates: torch.Tensor, waveforms: torch.Tensor, waveform_lengths: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=waveforms.device.type, enabled=False):
            losses = [
                self.resolution_loss(estimates, waveforms, waveform_lengths, n_fft) for n_fft in self.fft_sizes
            ]
            
        return torch.stack(losses).mean(dim=0)


class PhaseLoss:
    def __init__(self, alpha: float, scale: float, magnitude_power: float, eps: float = 1e-8) -> None:
        self.alpha = alpha
        self.scale = scale
        self.magnitude_power = magnitude_power
        self.eps = eps

    @staticmethod
    def complex_spectra(spec: torch.Tensor) -> torch.Tensor:
        real, imag = spec.float().chunk(2, dim=1)
        return torch.complex(real, imag)

    @staticmethod
    def anti_wrap(x: torch.Tensor) -> torch.Tensor:
        return (x - 2 * math.pi * torch.round(x / (2 * math.pi))).abs()

    def magnitude_weights(self, reference: torch.Tensor) -> torch.Tensor:
        magnitude = (reference.abs() / self.scale).clamp(min=self.eps).pow(1 / self.alpha)
        return magnitude.pow(self.magnitude_power)

    def weighted_mean(self, distance: torch.Tensor, weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = weights * mask.unsqueeze(1)
        return (distance * weights).sum(dim=(1, 2)) / weights.sum(dim=(1, 2)).clamp(min=self.eps)

    def instantaneous_phase(self, estimates: torch.Tensor, spectra: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        estimate, reference = self.complex_spectra(estimates), self.complex_spectra(spectra)
        distance = self.anti_wrap(estimate.angle() - reference.angle())
        return self.weighted_mean(distance, self.magnitude_weights(reference), mask)

    def group_delay(self, estimates: torch.Tensor, spectra: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        estimate, reference = self.complex_spectra(estimates), self.complex_spectra(spectra)
        distance = self.anti_wrap(estimate.angle().diff(dim=1) - reference.angle().diff(dim=1))
        weights = self.magnitude_weights(reference)
        return self.weighted_mean(distance, (weights[:, 1:] * weights[:, :-1]).sqrt(), mask)

    def instantaneous_frequency(
            self,
            estimates: torch.Tensor,
            spectra: torch.Tensor,
            mask: torch.Tensor,
    ) -> torch.Tensor:
        estimate, reference = self.complex_spectra(estimates), self.complex_spectra(spectra)
        distance = self.anti_wrap(estimate.angle().diff(dim=2) - reference.angle().diff(dim=2))
        weights = self.magnitude_weights(reference)
        return self.weighted_mean(
            distance, (weights[..., 1:] * weights[..., :-1]).sqrt(), mask[:, 1:] * mask[:, :-1]
        )
