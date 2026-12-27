from typing import Any

import pytest
import torch

from larry.common.config.model.model_configs import LarryConditionalEncoderBlockModuleConfig
from larry.common.model.llm import LarryConditionalEncoderBlock
from larry.common.model.norms import AdaLayerNormZero
from larry.common.model.padding import concat_padded
from larry.voice.config.criterion.voice_criterion_configs import SpeechDecoderCriterionConfig
from larry.voice.criteria.flow_matching import SpeechDecoderCriterion
from larry.voice.model.speaker_encoder import SpeakerReferenceEncoder
from larry.voice.model.speech_decoder import SpeechDecoderModel
from tests.helpers.voice import (
    backbone_arguments,
    speech_decoder_batch,
    speech_decoder_speakers,
    tiny_speech_decoder,
    tiny_speech_decoder_config,
)


def _generate(model: SpeechDecoderModel, speakers: bool = True, **kwargs: Any) -> Any:
    batch = speech_decoder_batch()
    return model.generate(
        batch["unit_ids"], batch["unit_id_lengths"], speech_decoder_speakers(model, batch) if speakers else None,
        **kwargs,
    )


def test_gated_norm_starts_closed() -> None:
    norm = AdaLayerNormZero(16, 8)

    _, gate = norm(torch.randn(2, 5, 16), torch.randn(2, 8))

    assert not gate.any()


def test_conditional_block_starts_as_the_identity() -> None:
    torch.manual_seed(0)
    block = LarryConditionalEncoderBlock(LarryConditionalEncoderBlockModuleConfig(
        d_model=32, n_heads=4, n_query_groups=4, rotary_embedding_dim=8
    ))
    x = torch.randn(2, 7, 32)

    assert torch.equal(block(x, torch.randn(2, 32), torch.ones(2, 7)).logits, x)


def test_conditional_block_is_not_causal_by_default() -> None:
    assert not LarryConditionalEncoderBlockModuleConfig().is_causal
    assert not tiny_speech_decoder_config().is_causal


def test_forward_crops_targets_and_conditioning_to_a_common_width() -> None:
    model = tiny_speech_decoder()
    batch = speech_decoder_batch()

    output = model(**batch)

    mels, mel_lengths = model.frontend(batch["waveforms"], batch["waveform_lengths"])
    frames = min(mels.shape[-1], 4 * batch["unit_ids"].shape[1])
    assert output.logits.shape == output.targets.shape == (2, 80, frames)
    expected = torch.minimum(mel_lengths, 4 * batch["unit_id_lengths"]).clamp(max=frames)
    assert output.mask.sum(dim=1).tolist() == expected.tolist()
    assert not output.logits[1, :, int(expected[1]):].any()


def test_mels_normalize_and_denormalize_exactly() -> None:
    model = tiny_speech_decoder()
    mels = torch.randn(2, 80, 9) * 2 - 2

    assert torch.allclose(model.denormalize(model.normalize(mels)), mels, atol=1e-6)


def test_a_training_step_gives_a_finite_loss_and_gradients() -> None:
    model = tiny_speech_decoder().train()
    criterion = SpeechDecoderCriterion(SpeechDecoderCriterionConfig())

    loss = criterion(model(**speech_decoder_batch()), step=500)
    loss.backward()

    assert torch.isfinite(loss)
    assert model.backbone.out.weight.grad is not None and model.backbone.out.weight.grad.abs().sum() > 0
    assert model.speaker_encoder.mu.weight.grad is not None and model.speaker_encoder.mu.weight.grad.abs().sum() > 0
    assert model.speaker_encoder.stem.weight.grad is not None


@pytest.mark.parametrize(("training", "rate", "dropped"), [(True, 1.0, True), (False, 1.0, False), (True, 0.0, False)])
def test_cfg_dropout_only_applies_while_training(training: bool, rate: float, dropped: bool) -> None:
    model = tiny_speech_decoder(cfg_dropout_rate=rate)
    model.train(training)

    output = model(**speech_decoder_batch())

    null = model.cfg_null_speaker_embedding.expand_as(output.speaker_embeddings)
    assert torch.equal(output.speaker_embeddings, null) is dropped


def test_cfg_dropout_rate_matches_the_config() -> None:
    model = tiny_speech_decoder(cfg_dropout_rate=0.1).train()
    model.cfg_null_speaker_embedding.data.fill_(123.0)
    batch = {k: v.repeat(500, *([1] * (v.dim() - 1))) for k, v in speech_decoder_batch().items()}

    with torch.no_grad():
        speaker_embs = model(**batch).speaker_embeddings

    assert (speaker_embs == 123.0).all(dim=1).float().mean() == pytest.approx(0.1, abs=0.03)


@pytest.mark.parametrize("cfg_scale", [1.0, 2.0])
def test_generation_covers_every_unit_and_masks_padding(cfg_scale: float) -> None:
    model = tiny_speech_decoder().eval()

    out = _generate(model, steps=2, cfg_scale=cfg_scale, generator=torch.Generator().manual_seed(0))

    assert out.mels.shape == (2, 80, 100)
    assert out.mel_lengths.tolist() == [100, 72]
    assert not out.mels[1, :, 72:].any()
    assert torch.isfinite(out.mels).all()


def test_generation_is_seeded() -> None:
    model = tiny_speech_decoder().eval()

    def run() -> torch.Tensor:
        return _generate(model, steps=2, cfg_scale=2.0, generator=torch.Generator().manual_seed(4)).mels

    assert torch.equal(run(), run())


@pytest.mark.parametrize(("step", "scale"), [(None, 1.0), (0, 0.0), (5_000, 0.5), (10_000, 1.0), (50_000, 1.0)])
def test_kl_weight_warms_up(step: int | None, scale: float) -> None:
    criterion = SpeechDecoderCriterion(SpeechDecoderCriterionConfig(kl_weight=0.2, kl_warmup_steps=10_000))

    assert criterion.kl_scale(step) == pytest.approx(0.2 * scale)


def test_criterion_adds_the_scaled_kl_to_the_flow_loss() -> None:
    model = tiny_speech_decoder().train()
    criterion = SpeechDecoderCriterion(SpeechDecoderCriterionConfig(kl_weight=0.5, kl_warmup_steps=0))
    output = model(**speech_decoder_batch())

    total = criterion(output, step=3)

    expected = criterion.flow_loss(output) + criterion.prior_loss(output) + 0.5 * output.kl.mean()
    assert float(total) == pytest.approx(float(expected), rel=1e-5)


def test_prior_loss_only_counts_valid_frames() -> None:
    model = tiny_speech_decoder().train()
    criterion = SpeechDecoderCriterion(SpeechDecoderCriterionConfig())
    output = model(**speech_decoder_batch())
    before = criterion.prior_loss(output)

    output.prior[1, :, int(output.frame_mask[1].sum()):] += 100.0

    assert torch.equal(criterion.prior_loss(output), before)


def test_infill_is_off_by_default_and_keeps_the_two_input_architecture() -> None:
    model = tiny_speech_decoder()

    assert not model.config.infill_enabled
    assert model.harmonics is not None
    assert model.backbone.embed.in_channels == 2 * 80 + model.harmonics.channels


def test_infill_hides_one_span_and_only_trains_on_it() -> None:
    model = tiny_speech_decoder(infill_enabled=True, cfg_dropout_rate=0.0, prosody_conditioning=False).train()
    assert model.backbone.embed.in_channels == 3 * 80

    output = model(**speech_decoder_batch())

    hidden = output.mask.bool()
    valid = output.frame_mask.bool()
    assert (hidden <= valid).all()
    for row in range(2):
        fraction = float(hidden[row].sum() / valid[row].sum())
        assert 0.69 <= fraction <= 1.0
        span = hidden[row].nonzero().flatten()
        assert (span.diff() == 1).all()


def test_infill_context_never_reveals_the_hidden_span() -> None:
    model = tiny_speech_decoder(infill_enabled=True, cfg_dropout_rate=0.0).train()
    contexts = backbone_arguments(model, 5)
    output = model(**speech_decoder_batch())

    assert not (contexts[0] * output.mask.unsqueeze(1)).any()
    assert (contexts[0] * (output.frame_mask - output.mask).unsqueeze(1)).abs().sum() > 0


def test_cfg_dropout_also_drops_the_infill_context() -> None:
    model = tiny_speech_decoder(infill_enabled=True, cfg_dropout_rate=1.0).train()
    contexts = backbone_arguments(model, 5)
    model(**speech_decoder_batch())

    assert not contexts[0].any()


def test_generation_keeps_the_prompt_frames_and_fills_the_rest() -> None:
    model = tiny_speech_decoder(infill_enabled=True).eval()
    prompt = torch.randn(2, 80, 30) - 2
    prompt_lengths = torch.tensor([30, 20])

    out = _generate(
        model, speakers=False, steps=2, cfg_scale=2.0,
        generator=torch.Generator().manual_seed(0), prompt_mels=prompt, prompt_mel_lengths=prompt_lengths,
    )

    assert torch.allclose(out.mels[0, :, :30], prompt[0], atol=1e-5)
    assert torch.allclose(out.mels[1, :, :20], prompt[1, :, :20], atol=1e-5)
    assert torch.isfinite(out.mels).all()


def test_a_prompt_requires_an_infill_model() -> None:
    with pytest.raises(ValueError, match="infill_enabled"):
        _generate(
            tiny_speech_decoder(), steps=1, prompt_mels=torch.zeros(2, 80, 4), prompt_mel_lengths=torch.tensor([4, 4]),
        )


def test_generation_without_speaker_ids_uses_the_null_speaker() -> None:
    model = tiny_speech_decoder().eval()

    out = _generate(model, speakers=False, steps=2, sway_coefficient=-1.0)

    assert torch.isfinite(out.mels).all()


def test_an_eval_forward_repeats_exactly_under_a_fixed_noise_generator() -> None:
    model = tiny_speech_decoder(infill_enabled=True).eval()

    def run() -> Any:
        model.noise_generator = torch.Generator().manual_seed(0)
        return model(**speech_decoder_batch())

    first, second = run(), run()

    assert torch.equal(first.targets, second.targets)
    assert torch.equal(first.mask, second.mask)
    assert torch.equal(first.logits, second.logits)
    assert torch.equal(first.speaker_embeddings, first.speaker_mus)


def _encoder(**overrides: float) -> SpeakerReferenceEncoder:
    torch.manual_seed(0)
    arguments: dict[str, float] = {"logvar_init": -6.0, "prior_momentum": 0.5, **overrides}
    return SpeakerReferenceEncoder(
        n_mels=4, channels=8, n_layers=2, kernel_size=3, speaker_dim=3,
        logvar_init=arguments["logvar_init"], prior_momentum=arguments["prior_momentum"],
    ).eval()


def test_the_reference_encoder_ignores_padding() -> None:
    encoder = _encoder()
    mels = torch.randn(1, 4, 20)
    padded = torch.cat([mels, torch.randn(1, 4, 7) * 50], dim=-1)

    mu, logvar = encoder(mels, torch.tensor([20]))
    padded_mu, padded_logvar = encoder(padded, torch.tensor([20]))

    assert torch.allclose(mu, padded_mu, atol=1e-5)
    assert torch.allclose(logvar, padded_logvar, atol=1e-5)


def test_speaker_posteriors_start_narrow() -> None:
    _, logvar = _encoder(logvar_init=-6.0)(torch.randn(3, 4, 12), torch.tensor([12, 9, 5]))

    assert torch.allclose(logvar, torch.full_like(logvar, -6.0))


def test_the_prior_follows_training_batches_and_eval_leaves_it_alone() -> None:
    encoder = _encoder(prior_momentum=1.0)
    mels, lengths = torch.randn(4, 4, 12), torch.tensor([12, 12, 9, 6])

    encoder(mels, lengths)
    assert not encoder.prior_mean.any()

    mu, logvar = encoder.train()(mels, lengths)
    assert torch.allclose(encoder.prior_mean, mu.mean(dim=0).detach())
    assert torch.allclose(encoder.prior_variance, (mu.var(dim=0) + logvar.exp().mean(dim=0)).detach())


def test_sampled_speakers_follow_the_fitted_prior_and_repeat_by_seed() -> None:
    encoder = _encoder()
    encoder.prior_mean.copy_(torch.tensor([11.0, 0.0, -2.0]))
    encoder.prior_variance.copy_(torch.tensor([4.0, 0.25, 1.0]))

    samples = encoder.sample(4000, seeds=torch.arange(4000))

    assert torch.equal(samples, encoder.sample(4000, seeds=torch.arange(4000)))
    assert torch.allclose(samples.mean(dim=0), encoder.prior_mean, atol=0.1)
    assert torch.allclose(samples.std(dim=0), encoder.prior_variance.sqrt(), rtol=0.05)


def test_generation_for_sampled_speakers_repeats_across_calls() -> None:
    model = tiny_speech_decoder().eval()
    batch = speech_decoder_batch()
    speakers = model.sample_speakers(2, seeds=torch.tensor([3, 4]))

    def generate() -> torch.Tensor:
        return model.generate(
            batch["unit_ids"], batch["unit_id_lengths"], speakers, steps=2, generator=torch.Generator().manual_seed(0),
        ).mels

    first = generate()
    assert torch.isfinite(first).all()
    assert torch.equal(first, generate())


def test_a_continuation_is_the_generated_tail_of_the_prompt_and_target_run_as_one_sequence() -> None:
    model = tiny_speech_decoder(infill_enabled=True).eval()
    batch = speech_decoder_batch()
    speakers = speech_decoder_speakers(model, batch)
    mels, mel_lengths = model.frontend(batch["waveforms"], batch["waveform_lengths"])
    prompt_units = torch.tensor([5, 3])
    units, unit_lengths = batch["unit_ids"][:, :10], torch.tensor([10, 7])

    def sample() -> dict[str, Any]:
        return {"steps": 2, "generator": torch.Generator().manual_seed(0)}

    continuation = model.continue_prompt(
        batch["unit_ids"], prompt_units, mels, mel_lengths, units, unit_lengths, speakers, **sample(),
    )
    joined, joined_lengths = concat_padded(batch["unit_ids"], prompt_units, units, unit_lengths)
    whole = model.generate(
        joined, joined_lengths, speakers, prompt_mels=mels, prompt_mel_lengths=4 * prompt_units, **sample(),
    )

    assert continuation.mel_lengths.tolist() == [40, 28]
    assert torch.allclose(continuation.mels[0], whole.mels[0, :, 20:60], atol=1e-5)
    assert torch.allclose(continuation.mels[1, :, :28], whole.mels[1, :, 12:40], atol=1e-5)
    assert not continuation.mels[1, :, 28:].any()


def test_a_continuation_needs_f0_for_both_parts_or_neither() -> None:
    model = tiny_speech_decoder(infill_enabled=True).eval()
    batch = speech_decoder_batch()
    mels, mel_lengths = model.frontend(batch["waveforms"], batch["waveform_lengths"])

    with pytest.raises(ValueError, match="f0"):
        model.continue_prompt(
            batch["unit_ids"], torch.tensor([5, 3]), mels, mel_lengths, batch["unit_ids"], torch.tensor([5, 5]),
            None, steps=1, f0=torch.full((2, 20), 150.0),
        )
