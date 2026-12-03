import dataclasses
from types import SimpleNamespace

import pytest
import torch

from larry.voice.config.criterion.voice_criterion_configs import VocoderCriterionConfig
from larry.voice.config.model.voice_model_configs import LarryVocoderConfig
from larry.voice.config.training.voice_trainer_configs import MelAugmentConfig
from larry.voice.criteria.flow_matching import VocoderCriterion
from larry.voice.criteria.spectral import MultiResolutionSTFTLoss
from larry.voice.model.vocoder import LarryVocoder
from larry.voice.model.voice_models import LarryVocoderOutput
from larry.voice.model.voice_modules import MelAugmenter
from larry.voice.training.voice_trainers import VocoderTrainer
from tests.helpers.common import uninitialized

TINY = LarryVocoderConfig(d_model=32, d_inner=64, n_layers=2)


def _waveforms() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    t = torch.arange(16_000) / 16_000
    waveforms = torch.stack([0.3 * torch.sin(2 * torch.pi * 180 * t), 0.2 * torch.sin(2 * torch.pi * 260 * t)])
    waveforms[1, 12_000:] = 0
    return waveforms, torch.tensor([16_000, 12_000])


def _output(model: LarryVocoder, waveforms: torch.Tensor, lengths: torch.Tensor) -> LarryVocoderOutput:
    mels, mel_lengths = model.frontend(waveforms, lengths)
    return model(model.codec.encode(waveforms), mels, mel_lengths)


def _terms(config: VocoderCriterionConfig, model: LarryVocoder) -> tuple[dict, LarryVocoderOutput]:
    waveforms, lengths = _waveforms()
    mels, mel_lengths = model.frontend(waveforms, lengths)
    output = _output(model, waveforms, lengths)
    criterion = VocoderCriterion(config, model.config)
    terms = criterion.loss_terms(
        output, waveforms=waveforms, waveform_lengths=lengths, mels=mels, mel_lengths=mel_lengths
    )
    return terms, output


def test_one_step_estimate_with_the_true_velocity_recovers_the_waveform() -> None:
    model = LarryVocoder(TINY)
    waveforms, _ = _waveforms()
    spec = model.codec.encode(waveforms)
    xt, t, target = model.path(spec)

    estimates = model.one_step_waveforms(xt, t, target)

    n = estimates.shape[-1]
    assert n == (spec.shape[-1] - 1) * TINY.stft_hop_length
    assert torch.allclose(estimates, waveforms[:, :n], atol=2e-3)


def test_spectral_terms_are_logged_without_gradients_at_zero_weight() -> None:
    torch.manual_seed(0)
    terms, _ = _terms(VocoderCriterionConfig(), LarryVocoder(TINY))

    assert list(terms) == ["flow", "stft", "mel", "phase_ip", "phase_gd", "phase_iaf"]
    assert all(terms[name].weight == 0.0 for name in list(terms)[1:])
    assert not any(terms[name].sums.requires_grad for name in list(terms)[1:])
    assert all(torch.isfinite(term.value) and term.value > 0 for term in terms.values())


def test_weighted_spectral_terms_reach_the_velocity_network() -> None:
    torch.manual_seed(0)
    model = LarryVocoder(TINY)
    torch.nn.init.normal_(model.backbone.out.weight, std=0.02)
    terms, _ = _terms(VocoderCriterionConfig(flow_weight=0.0, stft_weight=1.0, mel_weight=1.0), model)

    (terms["stft"].weight * terms["stft"].value + terms["mel"].weight * terms["mel"].value).backward()

    assert model.backbone.out.weight.grad is not None and model.backbone.out.weight.grad.abs().sum() > 0


def test_spectral_terms_are_weighted_by_t_to_the_configured_power() -> None:
    model = LarryVocoder(TINY)
    torch.manual_seed(0)
    flat, output = _terms(VocoderCriterionConfig(estimate_t_power=0.0), model)
    torch.manual_seed(0)
    squared, _ = _terms(VocoderCriterionConfig(estimate_t_power=2.0), model)

    t = output.t
    ratio = (
        VocoderCriterion(VocoderCriterionConfig(estimate_t_power=2.0), TINY).estimate_t_scale
        / VocoderCriterion(VocoderCriterionConfig(estimate_t_power=0.0), TINY).estimate_t_scale
    )
    assert torch.allclose(squared["stft"].sums, flat["stft"].sums * t.square() * ratio, rtol=1e-4)
    assert torch.allclose(squared["mel"].sums, flat["mel"].sums * t.square() * ratio, rtol=1e-4)


def _criterion(power: float, **sampling: object) -> VocoderCriterion:
    return VocoderCriterion(VocoderCriterionConfig(estimate_t_power=power), dataclasses.replace(TINY, **sampling))


@pytest.mark.parametrize("sampling", [
    {"t_sampling": "logit_normal"},
    {"t_sampling": "logit_normal", "t_mean": 0.5},
    {"t_sampling": "uniform"},
])
def test_the_first_power_keeps_the_configured_aux_weights(sampling: dict[str, object]) -> None:
    assert _criterion(1.0, **sampling).estimate_t_scale == pytest.approx(1.0)


@pytest.mark.parametrize("power", [0.0, 2.0, 4.0, 8.0])
def test_uniform_t_rescales_by_the_ratio_of_its_moments(power: float) -> None:
    assert _criterion(power, t_sampling="uniform").estimate_t_scale == pytest.approx((power + 1) / 2)


@pytest.mark.parametrize("sampling", [{}, {"t_mean": 0.5}, {"t_mean": -0.3, "t_std": 1.5}])
@pytest.mark.parametrize("power", [2.0, 4.0, 8.0])
def test_logit_normal_rescaling_matches_the_sampled_mean_weight(power: float, sampling: dict[str, float]) -> None:
    model = LarryVocoder(dataclasses.replace(TINY, t_sampling="logit_normal", **sampling))
    t = model.sample_t(2_000_000, torch.device("cpu"), torch.Generator().manual_seed(0)).double()

    expected = float(t.mean() / t.pow(power).mean())

    assert _criterion(power, t_sampling="logit_normal", **sampling).estimate_t_scale == pytest.approx(
        expected, rel=5e-3
    )


def test_rescaling_keeps_the_mean_aux_weight_when_the_power_rises() -> None:
    model = LarryVocoder(dataclasses.replace(TINY, t_sampling="logit_normal"))
    t = model.sample_t(2_000_000, torch.device("cpu"), torch.Generator().manual_seed(1))
    values = torch.ones_like(t)

    base, raised = _criterion(1.0), _criterion(4.0)

    assert raised.estimate_t_scale == pytest.approx(0.5006 / 0.1322, rel=1e-2)
    assert float(raised.estimate_term(1.0, values, t).sums.mean()) == pytest.approx(
        float(base.estimate_term(1.0, values, t).sums.mean()), rel=5e-3
    )


def test_multi_resolution_stft_loss_ignores_padding() -> None:
    loss = MultiResolutionSTFTLoss([256, 512])
    waveforms, lengths = _waveforms()

    assert torch.allclose(loss(waveforms, waveforms, lengths), torch.zeros(2), atol=1e-6)

    noisy = waveforms + 0.05 * torch.randn_like(waveforms)
    padded = waveforms.clone()
    padded[1, 14_000:] = torch.randn(2_000)
    assert (loss(noisy, waveforms, lengths) > 0).all()
    assert loss(padded, waveforms, lengths)[0] == 0


def test_mel_augmenter_is_the_identity_when_disabled() -> None:
    mels = torch.randn(3, 8, 20)

    assert torch.equal(MelAugmenter(MelAugmentConfig())(mels), mels)


def test_mel_blurs_act_along_their_own_axis() -> None:
    time_constant = torch.randn(2, 8, 1).expand(2, 8, 20).contiguous()
    freq_constant = torch.randn(2, 1, 20).expand(2, 8, 20).contiguous()

    time_blur = MelAugmenter(MelAugmentConfig(time_blur_p=1.0, time_blur_sigma=2.0))
    freq_blur = MelAugmenter(MelAugmentConfig(freq_blur_p=1.0, freq_blur_sigma=2.0))

    assert torch.allclose(time_blur(time_constant), time_constant, atol=1e-6)
    assert not torch.allclose(time_blur(freq_constant), freq_constant)
    assert torch.allclose(freq_blur(freq_constant), freq_constant, atol=1e-6)
    assert not torch.allclose(freq_blur(time_constant), time_constant)


def test_mel_noise_is_drawn_per_row_up_to_the_configured_std() -> None:
    torch.manual_seed(0)
    mels = torch.zeros(64, 8, 200)

    noised = MelAugmenter(MelAugmentConfig(noise_p=0.5, noise_std=0.2))(mels)

    stds = noised.std(dim=(1, 2))
    assert 10 < int((stds == 0).sum()) < 54
    assert float(stds.max()) <= 0.2 * 1.1


def _trainer(model: LarryVocoder, augment: MelAugmentConfig) -> VocoderTrainer:
    return uninitialized(
        VocoderTrainer,
        _model=model,
        unwrapped_model=model,
        _config=SimpleNamespace(mel_augment=augment),
        criterion=VocoderCriterion(VocoderCriterionConfig(), model.config),
        accelerator=SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m),
        train_state=SimpleNamespace(global_step=0),
    )


@pytest.mark.parametrize("training", [True, False])
def test_trainer_augments_conditioning_only_in_training(training: bool) -> None:
    torch.manual_seed(0)
    model = LarryVocoder(TINY)
    model.train(training)
    trainer = _trainer(model, MelAugmentConfig(noise_p=1.0, noise_std=1.0))
    waveforms, lengths = _waveforms()
    seen: list[torch.Tensor] = []
    backbone = model.backbone.forward
    model.backbone.forward = lambda xt, t, mels, mask: seen.append(mels) or backbone(xt, t, mels, mask)

    output = trainer._forward_pass({"waveforms": waveforms, "waveform_lengths": lengths})

    clean, _ = model.frontend(waveforms, lengths)
    assert set(output.terms or {}) == {"flow", "stft", "mel", "phase_ip", "phase_gd", "phase_iaf"}
    assert torch.equal(seen[0], model.upsample_mels(clean, seen[0].shape[-1])) != training


def test_the_one_step_spectral_estimate_is_what_gets_decoded() -> None:
    torch.manual_seed(0)
    model = LarryVocoder(TINY)
    waveforms, lengths = _waveforms()

    output = _output(model, waveforms, lengths)

    assert torch.equal(output.spectra, model.codec.encode(waveforms))
    assert torch.allclose(output.waveform_estimates, model.decode_spectra(output.spectral_estimates))


@pytest.mark.parametrize("name", ["phase_ip", "phase_gd", "phase_iaf"])
def test_each_weighted_phase_term_reaches_the_velocity_network_with_finite_gradients(name: str) -> None:
    torch.manual_seed(0)
    model = LarryVocoder(TINY)
    torch.nn.init.normal_(model.backbone.out.weight, std=0.02)
    weights = {"phase_ip_weight": 0.0, "phase_gd_weight": 0.0, "phase_iaf_weight": 0.0, f"{name}_weight": 1.0}
    terms, _ = _terms(VocoderCriterionConfig(flow_weight=0.0, **weights), model)

    terms[name].value.backward()

    grad = model.backbone.out.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert all(not terms[other].sums.requires_grad for other in ("phase_ip", "phase_gd", "phase_iaf") if other != name)
