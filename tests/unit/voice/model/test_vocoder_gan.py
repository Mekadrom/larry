import dataclasses
from pathlib import Path

import pytest
import torch
import yaml

from larry.common.model.adversarial import AdversarialHead, DiscriminatorSet
from larry.voice.config.criterion.voice_criterion_configs import VocoderCriterionConfig
from larry.voice.config.evaluation.evaluation_configs import PretrainedVocoderConfig
from larry.voice.config.model.voice_model_configs import (
    ComplexMultiResolutionDiscriminatorConfig,
    MultiPeriodDiscriminatorConfig,
    VocoderDiscriminatorConfig,
)
from larry.voice.criteria.flow_matching import VocoderCriterion
from larry.voice.evaluation.vocoding import MelVocoder
from larry.voice.model.discriminators import (
    ComplexMultiResolutionDiscriminator,
    MultiPeriodDiscriminator,
    vocoder_discriminator,
)
from larry.voice.model.vocoder import LarryVocoder
from larry.voice.model.voice_models import LarryVocoderOutput
from tests.helpers.common import spawn_launcher
from tests.helpers.config_recipes import CONFIG_ROOT, load_training
from tests.helpers.voice import TINY_VOCODER, tiny_vocoder, tone_batch, vocoder_forward, with_active_output
from tests.helpers.voice_training import vocoder_trainer

SMALL = VocoderDiscriminatorConfig(
    multi_period=MultiPeriodDiscriminatorConfig(periods=[2, 3], channels=[4, 8, 8]),
    complex_resolution=ComplexMultiResolutionDiscriminatorConfig(window_lengths=[256, 128], channels=4),
    rows=2,
    segment_samples=4096,
)
TINY = dataclasses.replace(TINY_VOCODER, discriminator=SMALL)
GAN_TERMS = {
    "gan_generator_loss", "gan_feature_matching_loss", "gan_discriminator_loss", "gan_real_score", "gan_fake_score",
}


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    return tone_batch([(0.3, frequency) for frequency in (150, 210, 270, 330)], last_length=9_000)


def _model(**overrides: object) -> LarryVocoder:
    return tiny_vocoder(**{"discriminator": SMALL, **overrides})


def _forward(
        model: LarryVocoder, adversarial_gradients: bool = True,
) -> tuple[LarryVocoderOutput, dict[str, torch.Tensor]]:
    waveforms, lengths = _batch()
    return vocoder_forward(
        model, waveforms, lengths,
        waveforms=waveforms, waveform_lengths=lengths, adversarial_gradients=adversarial_gradients,
    )


def test_vocoders_have_no_discriminator_unless_configured() -> None:
    model = _model(discriminator=None)

    output, _ = _forward(model)

    assert model.adversarial is None and output.adversarial is None


def test_the_default_discriminator_is_period_plus_complex_resolution() -> None:
    discriminator = vocoder_discriminator(VocoderDiscriminatorConfig())

    assert isinstance(discriminator, DiscriminatorSet)
    kinds = [type(d) for d in discriminator.discriminators]
    assert kinds == [MultiPeriodDiscriminator, ComplexMultiResolutionDiscriminator]


def test_each_period_and_resolution_is_its_own_head_with_features() -> None:
    discriminator = vocoder_discriminator(SMALL)

    output = discriminator(torch.randn(2, 4096))

    assert len(output.logits) == 2 + 2 and len(output.features) == 4
    assert all(logits.shape[0] == 2 for logits in output.logits)
    assert all(len(features) == 3 for features in output.features[:2])
    assert all(len(features) == 5 * 5 for features in output.features[2:])


def test_the_complex_discriminator_sees_phase_that_magnitudes_hide() -> None:
    torch.manual_seed(0)
    discriminator = ComplexMultiResolutionDiscriminator(SMALL.complex_resolution)
    x = torch.randn(1, 4096)

    first, flipped = discriminator(x), discriminator(-x)

    assert not torch.allclose(first.logits[0], flipped.logits[0])


def test_segments_come_from_the_latest_t_rows_and_stay_within_each_clip() -> None:
    model = _model()
    waveforms, lengths = _batch()
    t = torch.tensor([0.2, 0.9, 0.5, 0.95])

    rows = model.adversarial_rows(t)
    real, fake = model.adversarial_segments(rows, waveforms, lengths, waveforms.clone()[rows])

    assert rows.tolist() == [3, 1]
    assert real.shape == fake.shape == (2, 4096)
    assert torch.equal(real, fake)
    starts = [int((waveforms[row] == segment[0]).nonzero()[0]) for row, segment in zip((3, 1), real, strict=True)]
    assert starts[0] + 4096 <= 9_000


def test_the_criterion_adds_adversarial_terms_only_when_a_discriminator_runs() -> None:
    model = _model()
    output, batch = _forward(model)
    criterion = VocoderCriterion(VocoderCriterionConfig(), TINY)

    terms = criterion.loss_terms(output, **batch, step=0)

    assert set(terms) >= GAN_TERMS
    assert all(torch.isfinite(terms[name].value) for name in GAN_TERMS)


def test_weighted_adversarial_terms_train_the_velocity_network_and_never_the_discriminator() -> None:
    model = with_active_output(_model(), std=0.02)
    output, batch = _forward(model)
    criterion = VocoderCriterion(
        VocoderCriterionConfig(adversarial_weight=1.0, feature_matching_weight=1.0, gan_loss="least_squares"), TINY,
    )
    terms = criterion.loss_terms(output, **batch, step=0)

    (terms["gan_generator_loss"].value + terms["gan_feature_matching_loss"].value).backward()

    assert model.backbone.out.weight.grad is not None and model.backbone.out.weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.adversarial.parameters())


def test_the_discriminator_term_trains_only_the_discriminator() -> None:
    model = _model()
    output, batch = _forward(model, adversarial_gradients=False)
    terms = VocoderCriterion(VocoderCriterionConfig(), TINY).loss_terms(output, **batch, step=0)

    terms["gan_discriminator_loss"].value.backward()

    assert all(p.grad is None for p in model.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.adversarial.parameters())


def test_the_inference_model_drops_the_discriminator_and_generates_the_same_audio() -> None:
    model = _model().eval()
    waveforms, lengths = _batch()
    mels, mel_lengths = model.frontend(waveforms, lengths)

    inference = model.inference_model()
    expected = model.generate(mels, mel_lengths, steps=2, generator=torch.Generator().manual_seed(0))
    actual = inference.generate(mels, mel_lengths, steps=2, generator=torch.Generator().manual_seed(0))

    assert inference.adversarial is None and inference.config.discriminator is None
    assert not any(name.startswith("adversarial.") for name in inference.state_dict())
    assert torch.equal(expected.waveforms, actual.waveforms)


def test_pretrained_vocoders_load_for_rendering_without_their_discriminator(tmp_path: Path) -> None:
    _model().save_pretrained(tmp_path / "vocoder")

    config = PretrainedVocoderConfig(model_path=str(tmp_path / "vocoder"), steps=2)

    vocoder = MelVocoder.from_config(config, torch.device("cpu"))

    assert vocoder.vocoder.adversarial is None


@pytest.mark.parametrize(("step", "gradients"), [(0, False), (30, True)])
def test_the_trainer_passes_the_step_and_only_asks_for_generator_gradients_once_weighted(
        step: int, gradients: bool,
) -> None:
    model = _model()
    criterion = VocoderCriterion(VocoderCriterionConfig(adversarial_weight=0.1, adversarial_start_step=20), TINY)
    trainer = vocoder_trainer(model, criterion, step=step)
    waveforms, lengths = _batch()

    output = trainer._forward_pass({"waveforms": waveforms, "waveform_lengths": lengths})

    assert output.terms is not None and set(output.terms) >= GAN_TERMS
    assert output.terms["gan_generator_loss"].weight == (0.1 if gradients else 0.0)
    assert output.terms["gan_generator_loss"].sums.requires_grad == gradients


def test_the_gan_overlays_configure_a_late_least_squares_gan() -> None:
    definition = load_training("larry-vocoder+gan")

    assert isinstance(definition.model.discriminator, VocoderDiscriminatorConfig)
    assert definition.trainer.criterion.gan_loss == "least_squares"
    assert definition.trainer.criterion.adversarial_start_step == 15_000
    assert definition.trainer.discriminator_betas == (0.8, 0.99)
    assert definition.model.discriminator.rows == 23
    discriminator = definition.model.discriminator
    assert (discriminator.fake_source, discriminator.sampling_steps, discriminator.gradient_steps) == (
        "sampled", [32], 2,
    )
    criterion = definition.trainer.criterion
    assert (criterion.adversarial_weight, criterion.feature_matching_weight) == (0.1, 0.015)
    assert criterion.feature_matching_normalization == "real_magnitude"
    assert (definition.trainer.clips_per_batch, definition.trainer.gradient_accumulation) == (47, 11)
    assert load_training("larry-vocoder").model.discriminator is None
    assert load_training("larry-vocoder+ema").trainer.ema_decay == 0.9998

    overlays = CONFIG_ROOT / "training/voice/vocoder/overlays"
    assert yaml.safe_load((overlays / "gan_hinge.yaml").read_text()) == {"trainer": {"criterion": {"gan_loss": "hinge"}}}
    assert yaml.safe_load((overlays / "gan_from_start.yaml").read_text()) == {
        "trainer": {"criterion": {"adversarial_start_step": 0}}
    }


def test_discriminators_need_at_least_one_kind() -> None:
    with pytest.raises(ValueError, match="at least one"):
        VocoderDiscriminatorConfig(multi_period=None, complex_resolution=None)


def test_vocoder_heads_are_wrapped_for_the_trainer_to_find() -> None:
    model = _model()

    assert AdversarialHead.prefixes(model) == ["adversarial"]


def _gan_steps_on_each_process(fake_source: str) -> None:
    from accelerate import Accelerator

    from larry.common.criteria.criterion import weighted_total

    accelerator = Accelerator(cpu=True)
    model = _model(discriminator=dataclasses.replace(SMALL, fake_source=fake_source, sampling_steps=[2]))
    criterion = VocoderCriterion(
        VocoderCriterionConfig(adversarial_weight=0.1, feature_matching_weight=0.2, gan_loss="least_squares"), TINY,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    wrapped, optimizer = accelerator.prepare(model, optimizer)
    waveforms, lengths = _batch()
    waveforms = waveforms + 0.01 * accelerator.process_index
    for _ in range(2):
        mels, mel_lengths = model.frontend(waveforms, lengths)
        batch = {"waveforms": waveforms, "waveform_lengths": lengths}
        output = wrapped(model.codec.encode(waveforms), mels, mel_lengths, **batch)
        loss = weighted_total(criterion.loss_terms(output, **batch, mels=mels, mel_lengths=mel_lengths, step=0))
        accelerator.backward(loss)
        gradient = next(model.adversarial.parameters()).grad.detach().clone()
        gathered = accelerator.gather(gradient.unsqueeze(0))
        assert torch.allclose(gathered[0], gathered[1]), "discriminator gradients differ across ranks"
        optimizer.step()
        optimizer.zero_grad()


@pytest.mark.parametrize("fake_source", ["one_step", "sampled"])
def test_gan_training_steps_run_and_sync_the_discriminator_under_ddp(fake_source: str) -> None:
    spawn_launcher(_gan_steps_on_each_process, args=(fake_source,), num_processes=2)


def test_adversarial_terms_have_one_value_per_batch_row_so_every_rank_groups_them_alike() -> None:
    model = _model()
    output, batch = _forward(model)
    criterion = VocoderCriterion(VocoderCriterionConfig(), TINY)

    terms = criterion.loss_terms(output, **batch, step=0)
    per_discriminator_row = criterion.adversarial_terms(output.adversarial, 0)

    selected = set(output.adversarial_rows.tolist())
    for name in GAN_TERMS:
        assert terms[name].sums.shape == terms[name].counts.shape == (4,)
        assert terms[name].counts.tolist() == [float(row in selected) for row in range(4)]
        assert torch.allclose(terms[name].value, per_discriminator_row[name].value)


SAMPLED = dataclasses.replace(SMALL, fake_source="sampled", sampling_steps=[3], gradient_steps=1)


def test_sampled_rows_are_random_but_repeat_under_a_seeded_noise_generator() -> None:
    model = _model(discriminator=SAMPLED)
    t = torch.tensor([0.1, 0.2, 0.3, 0.4])

    model.noise_generator = torch.Generator().manual_seed(0)
    first = model.adversarial_rows(t)
    model.noise_generator = torch.Generator().manual_seed(0)
    second = model.adversarial_rows(t)

    assert torch.equal(first, second) and first.shape == (2,) and len(set(first.tolist())) == 2


def test_sampled_fakes_are_rendered_from_noise_by_the_few_step_sampler() -> None:
    torch.manual_seed(0)
    model = _model(discriminator=SAMPLED)
    torch.nn.init.normal_(model.backbone.out.weight, std=0.02)
    waveforms, lengths = _batch()
    mels, mel_lengths = model.frontend(waveforms, lengths)
    frames = mels.shape[-1] * model.mel_upsample
    rows = torch.tensor([2, 0])

    model.noise_generator = torch.Generator().manual_seed(5)
    fakes = model.adversarial_fakes(rows, mels, mel_lengths, frames, torch.zeros(4, 1))
    model.noise_generator = torch.Generator().manual_seed(5)
    noise = torch.randn((2, 2 * model.n_bins, frames), generator=model.noise_generator)
    generated = model.generate(mels[rows], mel_lengths[rows], steps=3, sway_coefficient=-1.0, noise=noise)

    assert fakes.shape == generated.waveforms.shape
    assert torch.allclose(fakes, generated.waveforms, atol=1e-5)


@pytest.mark.parametrize("weighted", [True, False])
def test_sampled_fakes_train_the_velocity_network_only_once_the_generator_term_is_weighted(weighted: bool) -> None:
    torch.manual_seed(0)
    model = _model(discriminator=SAMPLED)
    torch.nn.init.normal_(model.backbone.out.weight, std=0.02)
    output, batch = _forward(model, adversarial_gradients=weighted)
    criterion = VocoderCriterion(VocoderCriterionConfig(adversarial_weight=1.0, gan_loss="least_squares"), TINY)
    terms = criterion.loss_terms(output, **batch, step=0)

    assert terms["gan_generator_loss"].sums.requires_grad == weighted
    if weighted:
        terms["gan_generator_loss"].value.backward()
        assert model.backbone.out.weight.grad is not None and model.backbone.out.weight.grad.abs().sum() > 0
        assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.adversarial.parameters())


def test_the_discriminator_trains_on_sampled_fakes_without_touching_the_generator() -> None:
    torch.manual_seed(0)
    model = _model(discriminator=SAMPLED)
    output, batch = _forward(model, adversarial_gradients=False)
    terms = VocoderCriterion(VocoderCriterionConfig(), TINY).loss_terms(output, **batch, step=0)

    terms["gan_discriminator_loss"].value.backward()

    assert all(p.grad is None for p in model.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.adversarial.parameters())


def test_each_micro_batch_draws_its_sampler_step_count_from_the_configured_list(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(discriminator=dataclasses.replace(SAMPLED, sampling_steps=[2, 5, 7]))
    waveforms, lengths = _batch()
    mels, mel_lengths = model.frontend(waveforms, lengths)
    frames = mels.shape[-1] * model.mel_upsample
    drawn: list[int] = []
    integrate = model.integrate
    monkeypatch.setattr(
        model, "integrate", lambda fn, x, steps, *args: drawn.append(steps) or integrate(fn, x, steps, *args),
    )

    model.noise_generator = torch.Generator().manual_seed(0)
    for _ in range(12):
        model.adversarial_fakes(torch.tensor([0, 1]), mels, mel_lengths, frames, torch.zeros(4, 1))

    assert set(drawn) == {2, 5, 7}
    model.noise_generator = torch.Generator().manual_seed(0)
    repeat: list[int] = []
    monkeypatch.setattr(
        model, "integrate", lambda fn, x, steps, *args: repeat.append(steps) or integrate(fn, x, steps, *args),
    )
    for _ in range(12):
        model.adversarial_fakes(torch.tensor([0, 1]), mels, mel_lengths, frames, torch.zeros(4, 1))
    assert repeat == drawn


def test_the_gan_overlay_gives_the_discriminator_a_constant_rate_and_looser_clipping() -> None:
    trainer = load_training("larry-vocoder+gan").trainer

    assert (trainer.discriminator_lr, trainer.discriminator_lr_scheduler_name) == (5e-4, "constant")
    assert (trainer.discriminator_warmup_steps, trainer.discriminator_max_grad_norm) == (2000, 10.0)


@pytest.mark.parametrize(("step", "weight"), [(0, 0.0), (20, 2.0)])
def test_the_sampled_mel_loss_anchors_fakes_only_once_the_generator_term_is_on(step: int, weight: float) -> None:
    torch.manual_seed(0)
    model = _model(discriminator=SAMPLED)
    torch.nn.init.normal_(model.backbone.out.weight, std=0.02)
    criterion = VocoderCriterion(
        VocoderCriterionConfig(adversarial_weight=0.1, adversarial_start_step=10, sampled_mel_weight=2.0), TINY,
    )
    output, batch = _forward(model, adversarial_gradients=criterion.adversarial_weight(step) != 0)

    term = criterion.loss_terms(output, **batch, step=step)["sampled_mel_loss"]

    assert term.weight == weight and term.sums.shape == term.counts.shape == (4,)
    assert term.counts.tolist() == [float(row in set(output.adversarial_rows.tolist())) for row in range(4)]
    assert float(term.value) > 0 and term.sums.requires_grad == (weight != 0)
    if weight:
        term.value.backward()
        assert model.backbone.out.weight.grad is not None and model.backbone.out.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.adversarial.parameters())


def test_the_sampled_mel_loss_is_the_mel_distance_between_each_fake_and_its_real_window() -> None:
    torch.manual_seed(0)
    model = _model(discriminator=SAMPLED)
    output, batch = _forward(model, adversarial_gradients=False)
    criterion = VocoderCriterion(VocoderCriterionConfig(), TINY)
    lengths = torch.full((output.adversarial_real.shape[0],), output.adversarial_real.shape[-1])

    term = criterion.sampled_mel_term(output, 0)
    copy = dataclasses.replace(output, adversarial_fake=output.adversarial_real.clone())

    real_mels, _ = model.frontend(output.adversarial_real, lengths)
    fake_mels, _ = model.frontend(output.adversarial_fake, lengths)
    assert torch.allclose(term.sums, (fake_mels - real_mels).abs().flatten(1).mean(dim=1))
    assert float(criterion.sampled_mel_term(copy, 0).value) == pytest.approx(0.0, abs=1e-6)


def test_the_sampled_mel_overlay_sets_only_its_weight() -> None:
    overlay = CONFIG_ROOT / "training/voice/vocoder/overlays/gan_sampled_mel.yaml"

    assert yaml.safe_load(overlay.read_text()) == {"trainer": {"criterion": {"sampled_mel_weight": 2.0}}}


@pytest.mark.parametrize(("step", "fraction"), [(9, 0.0), (10, 0.25), (12, 0.75), (13, 1.0), (40, 1.0), (None, 1.0)])
def test_the_sampled_mel_weight_ramps_in_with_the_adversarial_term(step: int | None, fraction: float) -> None:
    criterion = VocoderCriterion(VocoderCriterionConfig(
        adversarial_weight=0.1, adversarial_start_step=10, adversarial_warmup_steps=4, sampled_mel_weight=2.0,
    ), TINY)
    output, _ = _forward(_model(discriminator=SAMPLED), adversarial_gradients=False)

    assert criterion.sampled_mel_term(output, step).weight == pytest.approx(2.0 * fraction)
    assert criterion.adversarial_weight(step) == pytest.approx(0.1 * fraction)


def test_without_an_adversarial_term_the_mel_anchor_stays_off() -> None:
    criterion = VocoderCriterion(VocoderCriterionConfig(adversarial_weight=0.0, sampled_mel_weight=2.0), TINY)
    output, _ = _forward(_model(discriminator=SAMPLED), adversarial_gradients=False)

    assert criterion.sampled_mel_term(output, 100).weight == 0.0
