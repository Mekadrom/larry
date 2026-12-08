import contextlib
import dataclasses
import functools
from typing import Any

import numpy as np
import torch

from larry.common.criteria.adversarial import AdversarialTerms
from larry.common.criteria.criterion import LossTerm
from larry.common.criteria.flow_matching import ConditionalFlowMatchingCriterion
from larry.common.model.masks import make_non_pad_mask
from larry.voice.config.criterion.voice_criterion_configs import SpeechDecoderCriterionConfig, VocoderCriterionConfig
from larry.voice.config.model.voice_model_configs import LarryVocoderConfig
from larry.voice.criteria.spectral import MultiResolutionSTFTLoss, PhaseLoss
from larry.voice.model.voice_models import LarryVocoderOutput, SpeechDecoderModelOutput
from larry.voice.model.voice_modules import TTSLogMelFrontend


class SpeechDecoderCriterion(ConditionalFlowMatchingCriterion[SpeechDecoderModelOutput, SpeechDecoderCriterionConfig]):
    def kl_scale(self, step: int | None) -> float:
        if step is None or self.config.kl_warmup_steps <= 0:
            return self.config.kl_weight

        return self.config.kl_weight * min(1.0, step / self.config.kl_warmup_steps)

    def prior_term(self, model_output: SpeechDecoderModelOutput) -> LossTerm:
        mask = model_output.frame_mask.unsqueeze(1)
        squared = (model_output.prior - model_output.prior_targets).square() * mask
        # averaged over every valid frame and mel bin in the batch
        counts = mask.sum(dim=(1, 2)) * model_output.prior.shape[1]
        return LossTerm(weight=self.config.prior_weight, sums=squared.sum(dim=(1, 2)), counts=counts)

    def prior_loss(self, model_output: SpeechDecoderModelOutput) -> torch.Tensor:
        return self.prior_term(model_output).value

    def loss_terms(
            self,
            model_output: SpeechDecoderModelOutput,
            step: int | None = None,
            **batch_kwargs: Any,
    ) -> dict[str, LossTerm]:
        kl = model_output.kl
        terms = {
            "flow": self.flow_term(model_output),
            "prior": self.prior_term(model_output),
            "kl": LossTerm(weight=self.kl_scale(step), sums=kl, counts=torch.ones_like(kl)),
        }
        if model_output.f0_range is not None:
            terms["f0_range"] = self.f0_range_term(model_output)

        return terms

    def f0_range_term(self, model_output: SpeechDecoderModelOutput) -> LossTerm:
        assert model_output.f0_range is not None and model_output.f0_range_targets is not None
        assert model_output.f0_range_mask is not None
        mask = model_output.f0_range_mask.to(model_output.f0_range.dtype)
        squared = (model_output.f0_range - model_output.f0_range_targets.to(model_output.f0_range.dtype)).pow(2)
        return LossTerm(weight=self.config.f0_range_weight, sums=squared.sum(dim=1) * mask, counts=2 * mask)


class VocoderCriterion(AdversarialTerms, ConditionalFlowMatchingCriterion[LarryVocoderOutput, VocoderCriterionConfig]):
    def __init__(self, config: VocoderCriterionConfig, model_config: LarryVocoderConfig) -> None:
        super().__init__(config)
        self.model_config = model_config
        self.frontend = TTSLogMelFrontend(
            model_config.sample_rate, model_config.n_mels, model_config.n_fft, model_config.hop_length
        )
        self.stft = MultiResolutionSTFTLoss(config.stft_fft_sizes, chunk_rows=config.stft_chunk_rows)
        self.phase = PhaseLoss(model_config.stft_alpha, model_config.stft_scale, config.phase_magnitude_power)

    @staticmethod
    def gradients_for(weight: float) -> contextlib.AbstractContextManager[Any]:
        return contextlib.nullcontext() if weight != 0 else torch.no_grad()

    def t_moment(self, power: float) -> float:
        if self.model_config.t_sampling == "uniform":
            return 1 / (power + 1)

        nodes, weights = np.polynomial.hermite_e.hermegauss(self.config.t_moment_quadrature_points)
        t = 1 / (1 + np.exp(-(self.model_config.t_mean + self.model_config.t_std * nodes)))
        return float((weights * t ** power).sum() / weights.sum())

    @functools.cached_property
    def estimate_t_scale(self) -> float:
        return self.t_moment(1.0) / self.t_moment(self.config.estimate_t_power)

    def estimate_term(self, weight: float, values: torch.Tensor, t: torch.Tensor) -> LossTerm:
        weighted = values * t.to(values.dtype).pow(self.config.estimate_t_power) * self.estimate_t_scale
        return LossTerm(weight=weight, sums=weighted, counts=torch.ones_like(weighted))

    def stft_term(
            self,
            model_output: LarryVocoderOutput,
            waveforms: torch.Tensor,
            waveform_lengths: torch.Tensor,
    ) -> LossTerm:
        estimates = model_output.waveform_estimates
        n = estimates.shape[-1]
        with self.gradients_for(self.config.stft_weight):
            values = self.stft(estimates, waveforms[..., :n], waveform_lengths.clamp(max=n))

        return self.estimate_term(self.config.stft_weight, values, model_output.t)

    def adversarial_ramp(self, step: int | None) -> float:
        full = self.config.adversarial_weight
        return self.adversarial_weight(step) / full if full != 0 else 0.0

    def sampled_mel_term(self, model_output: LarryVocoderOutput, step: int | None) -> LossTerm:
        assert model_output.adversarial_real is not None and model_output.adversarial_fake is not None
        weight = self.config.sampled_mel_weight * self.adversarial_ramp(step)
        real, fake = model_output.adversarial_real, model_output.adversarial_fake
        lengths = torch.full((real.shape[0],), real.shape[-1], device=real.device)
        with self.gradients_for(weight):
            real_mels, _ = self.frontend(real.float(), lengths)
            fake_mels, _ = self.frontend(fake.float(), lengths)
            values = (fake_mels - real_mels.detach()).abs().flatten(1).mean(dim=1)

        return LossTerm(weight=weight, sums=values, counts=torch.ones_like(values))

    def mel_term(self, model_output: LarryVocoderOutput, mels: torch.Tensor, mel_lengths: torch.Tensor) -> LossTerm:
        estimates = model_output.waveform_estimates
        with self.gradients_for(self.config.mel_weight):
            estimate_mels, _ = self.frontend(estimates, mel_lengths.new_full(mel_lengths.shape, estimates.shape[-1]))
            frames = min(estimate_mels.shape[-1], mels.shape[-1])
            mask = make_non_pad_mask(mel_lengths.clamp(max=frames), frames).unsqueeze(1).to(estimate_mels.dtype)
            distance = (estimate_mels[..., :frames] - mels[..., :frames].float()).abs() * mask
            values = distance.sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) * mels.shape[1]).clamp(min=1)

        return self.estimate_term(self.config.mel_weight, values, model_output.t)

    def phase_terms(self, model_output: LarryVocoderOutput) -> dict[str, LossTerm]:
        measures = (
            ("phase_ip", self.config.phase_ip_weight, self.phase.instantaneous_phase),
            ("phase_gd", self.config.phase_gd_weight, self.phase.group_delay),
            ("phase_iaf", self.config.phase_iaf_weight, self.phase.instantaneous_frequency),
        )
        terms = {}
        for name, weight, measure in measures:
            with self.gradients_for(weight), torch.autocast(model_output.spectra.device.type, enabled=False):
                values = measure(model_output.spectral_estimates, model_output.spectra, model_output.mask)

            terms[name] = self.estimate_term(weight, values, model_output.t)

        return terms

    def loss_terms(
            self,
            model_output: LarryVocoderOutput,
            waveforms: torch.Tensor | None = None,
            waveform_lengths: torch.Tensor | None = None,
            mels: torch.Tensor | None = None,
            mel_lengths: torch.Tensor | None = None,
            step: int | None = None,
            **batch_kwargs: Any,
    ) -> dict[str, LossTerm]:
        terms = {"flow": dataclasses.replace(self.flow_term(model_output), weight=self.config.flow_weight)}
        if waveforms is not None and waveform_lengths is not None:
            terms["stft"] = self.stft_term(model_output, waveforms, waveform_lengths)

        if mels is not None and mel_lengths is not None:
            terms["mel"] = self.mel_term(model_output, mels, mel_lengths)

        terms |= self.phase_terms(model_output)
        if model_output.adversarial is not None and model_output.adversarial_rows is not None:
            terms |= {
                name: self.batch_rows(term, model_output.adversarial_rows, model_output.t.shape[0])
                for name, term in self.adversarial_terms(model_output.adversarial, step).items()
            }
            terms["sampled_mel_loss"] = self.batch_rows(
                self.sampled_mel_term(model_output, step), model_output.adversarial_rows, model_output.t.shape[0],
            )

        return terms

    @staticmethod
    def batch_rows(term: LossTerm, rows: torch.Tensor, batch_size: int) -> LossTerm:
        def spread(values: torch.Tensor) -> torch.Tensor:
            return values.new_zeros(batch_size).index_add(0, rows, values)

        return dataclasses.replace(term, sums=spread(term.sums), counts=spread(term.counts))
