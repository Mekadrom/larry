import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from larry.common.model.adversarial import AdversarialHead, DiscriminatorSet
from larry.voice.config.criterion.voice_criterion_configs import VocoderCriterionConfig
from larry.voice.config.evaluation.evaluation_configs import PretrainedVocoderConfig
from larry.voice.config.model.voice_model_configs import (
    ComplexMultiResolutionDiscriminatorConfig,
    LarryVocoderConfig,
    MultiPeriodDiscriminatorConfig,
    VocoderDiscriminatorConfig,
)
from larry.voice.config.training.voice_trainer_configs import MelAugmentConfig
from larry.voice.criteria.flow_matching import VocoderCriterion
from larry.voice.evaluation.vocoding import MelVocoder
from larry.voice.model.discriminators import (
    ComplexMultiResolutionDiscriminator,
    MultiPeriodDiscriminator,
    vocoder_discriminator,
)
from larry.voice.model.vocoder import LarryVocoder
from larry.voice.model.voice_models import LarryVocoderOutput
from larry.voice.training.voice_trainers import VocoderTrainer
from tests.helpers.common import uninitialized
from tests.helpers.config_recipes import CONFIG_ROOT, load_training

SMALL = VocoderDiscriminatorConfig(
    multi_period=MultiPeriodDiscriminatorConfig(periods=[2, 3], channels=[4, 8, 8]),
    complex_resolution=ComplexMultiResolutionDiscriminatorConfig(window_lengths=[256, 128], channels=4),
    rows=2,
    segment_samples=4096,
)
TINY = LarryVocoderConfig(d_model=32, d_inner=64, n_layers=2, discriminator=SMALL)
GAN_TERMS = {"adversarial", "feature_matching", "discriminator", "d_real", "d_fake"}


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    t = torch.arange(16_000) / 16_000
    waveforms = torch.stack([0.3 * torch.sin(2 * torch.pi * f * t) for f in (150, 210, 270, 330)])
    waveforms[3, 9_000:] = 0
    return waveforms, torch.tensor([16_000, 16_000, 16_000, 9_000])


def _forward(
        model: LarryVocoder, adversarial_gradients: bool = True,
) -> tuple[LarryVocoderOutput, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    waveforms, lengths = _batch()
    mels, mel_lengths = model.frontend(waveforms, lengths)
    return model(
        model.codec.encode(waveforms), mels, mel_lengths,
        waveforms=waveforms, waveform_lengths=lengths, adversarial_gradients=adversarial_gradients,
    ), waveforms, lengths, mels, mel_lengths


def test_vocoders_have_no_discriminator_unless_configured() -> None:
    model = LarryVocoder(dataclasses.replace(TINY, discriminator=None))

    output, *_ = _forward(model)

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
    model = LarryVocoder(TINY)
    waveforms, lengths = _batch()
    t = torch.tensor([0.2, 0.9, 0.5, 0.95])

    real, fake = model.adversarial_segments(waveforms, lengths, waveforms.clone(), t)

    assert real.shape == fake.shape == (2, 4096)
    assert torch.equal(real, fake)
    starts = [int((waveforms[row] == segment[0]).nonzero()[0]) for row, segment in zip((3, 1), real, strict=True)]
    assert starts[0] + 4096 <= 9_000


def test_the_criterion_adds_adversarial_terms_only_when_a_discriminator_runs() -> None:
    torch.manual_seed(0)
    model = LarryVocoder(TINY)
    output, waveforms, lengths, mels, mel_lengths = _forward(model)
    criterion = VocoderCriterion(VocoderCriterionConfig(), TINY)

    terms = criterion.loss_terms(
        output, waveforms=waveforms, waveform_lengths=lengths, mels=mels, mel_lengths=mel_lengths, step=0,
    )

    assert set(terms) >= GAN_TERMS
    assert all(torch.isfinite(terms[name].value) for name in GAN_TERMS)


def test_weighted_adversarial_terms_train_the_velocity_network_and_never_the_discriminator() -> None:
    torch.manual_seed(0)
    model = LarryVocoder(TINY)
    torch.nn.init.normal_(model.backbone.out.weight, std=0.02)
    output, waveforms, lengths, mels, mel_lengths = _forward(model)
    criterion = VocoderCriterion(
        VocoderCriterionConfig(adversarial_weight=1.0, feature_matching_weight=1.0, gan_loss="least_squares"), TINY,
    )
    terms = criterion.loss_terms(
        output, waveforms=waveforms, waveform_lengths=lengths, mels=mels, mel_lengths=mel_lengths, step=0,
    )

    (terms["adversarial"].value + terms["feature_matching"].value).backward()

    assert model.backbone.out.weight.grad is not None and model.backbone.out.weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.adversarial.parameters())


def test_the_discriminator_term_trains_only_the_discriminator() -> None:
    torch.manual_seed(0)
    model = LarryVocoder(TINY)
    output, waveforms, lengths, mels, mel_lengths = _forward(model, adversarial_gradients=False)
    terms = VocoderCriterion(VocoderCriterionConfig(), TINY).loss_terms(
        output, waveforms=waveforms, waveform_lengths=lengths, mels=mels, mel_lengths=mel_lengths, step=0,
    )

    terms["discriminator"].value.backward()

    assert all(p.grad is None for p in model.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.adversarial.parameters())


def test_the_inference_model_drops_the_discriminator_and_generates_the_same_audio() -> None:
    torch.manual_seed(0)
    model = LarryVocoder(TINY).eval()
    waveforms, lengths = _batch()
    mels, mel_lengths = model.frontend(waveforms, lengths)

    inference = model.inference_model()
    expected = model.generate(mels, mel_lengths, steps=2, generator=torch.Generator().manual_seed(0))
    actual = inference.generate(mels, mel_lengths, steps=2, generator=torch.Generator().manual_seed(0))

    assert inference.adversarial is None and inference.config.discriminator is None
    assert not any(name.startswith("adversarial.") for name in inference.state_dict())
    assert torch.equal(expected.waveforms, actual.waveforms)


def test_pretrained_vocoders_load_for_rendering_without_their_discriminator(tmp_path: Path) -> None:
    LarryVocoder(TINY).save_pretrained(tmp_path / "vocoder")

    config = PretrainedVocoderConfig(model_path=str(tmp_path / "vocoder"), steps=2)

    vocoder = MelVocoder.from_config(config, torch.device("cpu"))

    assert vocoder.vocoder.adversarial is None


@pytest.mark.parametrize(("step", "gradients"), [(0, False), (30, True)])
def test_the_trainer_passes_the_step_and_only_asks_for_generator_gradients_once_weighted(
        step: int, gradients: bool,
) -> None:
    model = LarryVocoder(TINY)
    criterion = VocoderCriterion(VocoderCriterionConfig(adversarial_weight=0.1, adversarial_start_step=20), TINY)
    trainer = uninitialized(
        VocoderTrainer,
        _model=model,
        unwrapped_model=model,
        _config=SimpleNamespace(mel_augment=MelAugmentConfig()),
        criterion=criterion,
        accelerator=SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m),
        train_state=SimpleNamespace(global_step=step),
    )
    waveforms, lengths = _batch()

    output = trainer._forward_pass({"waveforms": waveforms, "waveform_lengths": lengths})

    assert output.terms is not None and set(output.terms) >= GAN_TERMS
    assert output.terms["adversarial"].weight == (0.1 if gradients else 0.0)
    assert output.terms["adversarial"].sums.requires_grad == gradients


def test_the_gan_overlays_configure_a_late_least_squares_gan() -> None:
    definition = load_training("larry-vocoder+gan")

    assert isinstance(definition.model.discriminator, VocoderDiscriminatorConfig)
    assert definition.trainer.criterion.gan_loss == "least_squares"
    assert definition.trainer.criterion.adversarial_start_step == 25_000
    assert definition.trainer.discriminator_betas == (0.8, 0.99)
    assert load_training("larry-vocoder").model.discriminator is None

    overlays = CONFIG_ROOT / "training/voice/vocoder/overlays"
    assert yaml.safe_load((overlays / "gan_hinge.yaml").read_text()) == {"trainer": {"criterion": {"gan_loss": "hinge"}}}
    assert yaml.safe_load((overlays / "gan_from_start.yaml").read_text()) == {
        "trainer": {"criterion": {"adversarial_start_step": 0}}
    }


def test_discriminators_need_at_least_one_kind() -> None:
    with pytest.raises(ValueError, match="at least one"):
        VocoderDiscriminatorConfig(multi_period=None, complex_resolution=None)


def test_vocoder_heads_are_wrapped_for_the_trainer_to_find() -> None:
    model = LarryVocoder(TINY)

    assert AdversarialHead.prefixes(model) == ["adversarial"]


def _gan_steps_on_each_process() -> None:
    from accelerate import Accelerator

    from larry.common.criteria.criterion import weighted_total

    accelerator = Accelerator(cpu=True)
    torch.manual_seed(0)
    model = LarryVocoder(TINY)
    criterion = VocoderCriterion(
        VocoderCriterionConfig(adversarial_weight=0.1, feature_matching_weight=0.2, gan_loss="least_squares"), TINY,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    wrapped, optimizer = accelerator.prepare(model, optimizer)
    waveforms, lengths = _batch()
    waveforms = waveforms + 0.01 * accelerator.process_index
    for _ in range(2):
        mels, mel_lengths = model.frontend(waveforms, lengths)
        output = wrapped(
            model.codec.encode(waveforms), mels, mel_lengths, waveforms=waveforms, waveform_lengths=lengths,
        )
        loss = weighted_total(criterion.loss_terms(
            output, waveforms=waveforms, waveform_lengths=lengths, mels=mels, mel_lengths=mel_lengths, step=0,
        ))
        accelerator.backward(loss)
        gradient = next(model.adversarial.parameters()).grad.detach().clone()
        gathered = accelerator.gather(gradient.unsqueeze(0))
        assert torch.allclose(gathered[0], gathered[1]), "discriminator gradients differ across ranks"
        optimizer.step()
        optimizer.zero_grad()


def test_gan_training_steps_run_and_sync_the_discriminator_under_ddp() -> None:
    from tests.helpers.common import spawn_launcher

    spawn_launcher(_gan_steps_on_each_process, num_processes=2)
