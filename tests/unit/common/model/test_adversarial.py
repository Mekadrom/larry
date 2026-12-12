import pytest
import torch
from torch import nn

from larry.common.config.criteria.criterion_configs import AdversarialCriterionConfig
from larry.common.config.training.trainer_configs import CompileConfig
from larry.common.criteria.adversarial import AdversarialLoss, AdversarialTerms
from larry.common.model.adversarial import (
    AdversarialHead,
    AdversarialOutput,
    Discriminator,
    DiscriminatorOutput,
    DiscriminatorSet,
)
from larry.common.model.compile import ModelCompiler
from larry.common.training.trainers import LarryTrainer
from tests.helpers.common import uninitialized, with_config


class LinearDiscriminator(Discriminator):
    def __init__(self, heads: int = 1) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(8, 4) for _ in range(heads)])
        self.out = nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> DiscriminatorOutput:
        features = [torch.relu(block(x)) for block in self.blocks]
        return DiscriminatorOutput(logits=[self.out(f) for f in features], features=[[f] for f in features])


def _output(real: list[float], fake: list[float], generator: list[float]) -> AdversarialOutput:
    def side(values: list[float]) -> DiscriminatorOutput:
        logits = torch.tensor(values).view(-1, 1)
        return DiscriminatorOutput(logits=[logits], features=[[logits * 2]])

    return AdversarialOutput(real=side(real), fake=side(fake), generator=side(generator))


def test_the_generator_pass_trains_the_generator_but_never_the_discriminator() -> None:
    torch.manual_seed(0)
    head = AdversarialHead(LinearDiscriminator())
    fake = torch.randn(3, 8, requires_grad=True)

    output = head(torch.randn(3, 8), fake)
    output.generator.logits[0].sum().backward()

    assert all(p.grad is None for p in head.parameters())
    assert fake.grad is not None and fake.grad.abs().sum() > 0


def test_the_discriminator_pass_never_reaches_the_generator() -> None:
    torch.manual_seed(0)
    head = AdversarialHead(LinearDiscriminator())
    fake = torch.randn(3, 8, requires_grad=True)

    output = head(torch.randn(3, 8), fake)
    (output.real.logits[0].sum() - output.fake.logits[0].sum()).backward()

    assert fake.grad is None
    assert all(p.grad is not None for p in head.parameters())


def test_generator_gradients_can_be_switched_off() -> None:
    head = AdversarialHead(LinearDiscriminator())

    output = head(torch.randn(3, 8), torch.randn(3, 8, requires_grad=True), generator_gradients=False)

    assert not output.generator.logits[0].requires_grad


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_without_generator_gradients_the_fake_scores_are_reused_instead_of_recomputed(grad_enabled: bool) -> None:
    torch.manual_seed(0)
    head = AdversarialHead(LinearDiscriminator(2))
    calls: list[int] = []
    head.discriminator.register_forward_hook(lambda module, inputs, output: calls.append(1))
    fake = torch.randn(3, 8, requires_grad=True)

    with torch.set_grad_enabled(grad_enabled):
        output = head(torch.randn(3, 8), fake, generator_gradients=False)

    assert len(calls) == 2
    for reused, scored in zip(output.generator.logits, output.fake.logits, strict=True):
        assert torch.equal(reused, scored.detach()) and not reused.requires_grad
    assert all(not f.requires_grad for features in output.generator.features for f in features)


def test_with_generator_gradients_the_frozen_pass_matches_the_discriminators_own_scores() -> None:
    torch.manual_seed(0)
    head = AdversarialHead(LinearDiscriminator(2))
    fake = torch.randn(3, 8, requires_grad=True)

    output = head(torch.randn(3, 8), fake)

    for generator, scored in zip(output.generator.logits, output.fake.logits, strict=True):
        assert torch.allclose(generator, scored) and generator.requires_grad


def test_a_discriminator_set_concatenates_every_head() -> None:
    combined = DiscriminatorSet([LinearDiscriminator(2), LinearDiscriminator(1)])

    output = combined(torch.randn(3, 8))

    assert len(output.logits) == 3 and len(output.features) == 3


@pytest.mark.parametrize(("gan_loss", "discriminator", "generator"), [
    ("hinge", (0.5 * (0.0 + 2.0) + 0.5 * (2.0 + 0.0)) / 2, -(-1.0 + 0.5) / 2),
    ("least_squares", 0.5 * ((0.0 + 4.0) / 2 + (1.0 + 1.0) / 2), ((-2.0) ** 2 + (-0.5) ** 2) / 2),
])
def test_gan_losses_match_their_definitions(gan_loss: str, discriminator: float, generator: float) -> None:
    loss = AdversarialLoss(AdversarialCriterionConfig(gan_loss=gan_loss))
    output = _output(real=[1.0, -1.0], fake=[1.0, -1.0], generator=[-1.0, 0.5])

    assert float(loss.discriminator_values(output).mean()) == pytest.approx(discriminator)
    assert float(loss.generator_values(output).mean()) == pytest.approx(generator)


def test_feature_matching_compares_generator_features_with_detached_real_ones() -> None:
    real = torch.tensor([[1.0], [2.0]], requires_grad=True)
    generator = torch.tensor([[1.5], [1.0]], requires_grad=True)
    side = lambda x: DiscriminatorOutput(logits=[x], features=[[x]])  # noqa: E731
    output = AdversarialOutput(real=side(real), fake=side(real.detach()), generator=side(generator))

    values = AdversarialLoss(AdversarialCriterionConfig()).feature_matching_values(output)
    values.sum().backward()

    assert values.tolist() == pytest.approx([0.5, 1.0])
    assert real.grad is None and generator.grad is not None


def _scaled_features(scale: float) -> AdversarialOutput:
    real = torch.tensor([[1.0, 3.0], [2.0, 2.0]])
    generator = torch.tensor([[2.0, 3.0], [2.0, 4.0]])
    side = lambda x: DiscriminatorOutput(logits=[x], features=[[x * scale, x * scale * 10]])  # noqa: E731
    return AdversarialOutput(real=side(real), fake=side(real), generator=side(generator))


def test_normalised_feature_matching_divides_each_layer_by_the_real_features_magnitude_per_row() -> None:
    loss = AdversarialLoss(AdversarialCriterionConfig(feature_matching_normalization="real_magnitude"))

    values = loss.feature_matching_values(_scaled_features(1.0))

    assert values.tolist() == pytest.approx([0.5 / 2.0, 1.0 / 2.0])


def test_normalised_feature_matching_ignores_the_discriminators_feature_scale_and_raw_does_not() -> None:
    normalised = AdversarialLoss(AdversarialCriterionConfig(feature_matching_normalization="real_magnitude"))
    raw = AdversarialLoss(AdversarialCriterionConfig())

    small, large = _scaled_features(1.0), _scaled_features(5.0)

    assert normalised.feature_matching_values(large).tolist() == pytest.approx(
        normalised.feature_matching_values(small).tolist()
    )
    assert raw.feature_matching_values(large).tolist() == pytest.approx(
        (5 * raw.feature_matching_values(small)).tolist()
    )


@pytest.mark.parametrize(("step", "weight"), [(None, 0.4), (9, 0.0), (10, 0.1), (13, 0.4), (100, 0.4)])
def test_the_generator_weight_starts_late_and_ramps_up(step: int | None, weight: float) -> None:
    config = AdversarialCriterionConfig(adversarial_weight=0.4, adversarial_start_step=10, adversarial_warmup_steps=4)

    assert AdversarialLoss(config).weight(step) == pytest.approx(weight)


def test_feature_matching_waits_for_the_generator_term_and_logit_means_are_logged_only() -> None:
    terms_owner = uninitialized(AdversarialTerms, config=AdversarialCriterionConfig(
        adversarial_weight=1.0, adversarial_start_step=5, feature_matching_weight=2.0,
    ))
    output = _output(real=[1.0, -1.0], fake=[0.0, 0.0], generator=[0.5, 0.5])

    before, after = terms_owner.adversarial_terms(output, 4), terms_owner.adversarial_terms(output, 5)

    assert set(before) == {
        "gan_generator_loss", "gan_feature_matching_loss", "gan_discriminator_loss", "gan_real_score", "gan_fake_score",
    }
    assert before["gan_generator_loss"].weight == before["gan_feature_matching_loss"].weight == 0.0
    assert after["gan_generator_loss"].weight == 1.0 and after["gan_feature_matching_loss"].weight == 2.0
    assert after["gan_real_score"].weight == after["gan_fake_score"].weight == 0.0
    assert float(after["gan_real_score"].value) == pytest.approx(0.0)


class Generator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.adversarial = AdversarialHead(LinearDiscriminator(2))


class Trainer(LarryTrainer):
    pass


Trainer.__abstractmethods__ = frozenset()


def _trainer(**config: object) -> LarryTrainer:
    defaults = {
        "optimizer_name": "muon", "lr": 1e-3, "weight_decay": 0.1, "adamw_betas": (0.9, 0.999),
        "optimizer_config": {}, "muon_first_layer_names": [], "muon_last_layer_names": [],
        "discriminator_lr": None, "discriminator_betas": None, "discriminator_weight_decay": None,
        "max_grad_norm": 1.0, "discriminator_max_grad_norm": None,
        "lr_scheduler_name": "cosine", "warmup_steps": 10, "decay_start_step": 50, "min_lr": 1e-4,
        "discriminator_lr_scheduler_name": None, "discriminator_warmup_steps": None,
        "discriminator_decay_start_step": None, "discriminator_min_lr": None,
    }
    trainer = with_config(Trainer, **(defaults | config))
    trainer.total_steps = 100
    return trainer


def test_discriminators_get_their_own_adamw_and_leave_the_generator_split_alone() -> None:
    model = Generator()
    trainer = _trainer(discriminator_lr=2e-4, discriminator_betas=(0.8, 0.99), discriminator_weight_decay=0.01)

    optimizers = trainer.make_optimizers(model)

    discriminator = {id(p) for p in model.adversarial.parameters()}
    *generator_optimizers, adversarial = optimizers
    assert {id(p) for group in adversarial.param_groups for p in group["params"]} == discriminator
    assert adversarial.defaults["lr"] == 2e-4 and adversarial.defaults["betas"] == (0.8, 0.99)
    assert adversarial.defaults["weight_decay"] == 0.01
    generator = {id(p) for o in generator_optimizers for g in o.param_groups for p in g["params"]}
    assert generator == {id(p) for p in model.blocks.parameters()}
    assert isinstance(generator_optimizers[0], torch.optim.Muon)


def test_unset_discriminator_settings_follow_the_trainers_adamw() -> None:
    adversarial = _trainer(optimizer_name="adamw").make_optimizers(Generator())[-1]

    assert adversarial.defaults["lr"] == 1e-3 and adversarial.defaults["betas"] == (0.9, 0.999)
    assert adversarial.defaults["weight_decay"] == 0.1


def test_models_without_discriminators_keep_one_clipping_group() -> None:
    plain = _trainer()
    plain._model = nn.Linear(2, 2)
    split = _trainer(discriminator_max_grad_norm=10.0)
    split._model = Generator()

    assert [(tags, limit) for tags, _, limit in plain.clipping_groups()] == [
        (("grad_norm/total_unclipped", "grad_norm/clip_coef"), 1.0)
    ]
    (_, generator, generator_limit), (discriminator_tags, discriminator, discriminator_limit) = split.clipping_groups()
    assert discriminator_tags == ("grad_norm/discriminator_unclipped", "grad_norm/discriminator_clip_coef")
    assert {id(p) for p in discriminator} == {id(p) for p in split.model.adversarial.parameters()}
    assert {id(p) for p in generator} == {id(p) for p in split.model.blocks.parameters()}
    assert (generator_limit, discriminator_limit) == (1.0, 10.0)


def test_the_discriminator_clip_limit_follows_the_trainers_when_unset() -> None:
    trainer = _trainer()
    trainer._model = Generator()

    assert [limit for *_, limit in trainer.clipping_groups()] == [1.0, 1.0]


def test_the_discriminator_can_hold_a_constant_rate_after_its_own_warmup() -> None:
    trainer = _trainer(
        discriminator_lr=5e-4, discriminator_lr_scheduler_name="constant", discriminator_warmup_steps=4,
    )
    model = Generator()
    optimizers = trainer.make_optimizers(model)
    schedulers = [trainer.make_lr_scheduler(o) for o in optimizers]

    factors = [[s.lr_lambdas[0](step) for step in (0, 2, 4, 10, 60, 100)] for s in schedulers]

    *generator, discriminator = factors
    assert discriminator == pytest.approx([1e-8, 0.5, 1.0, 1.0, 1.0, 1.0])
    assert all(f == generator[0] for f in generator)
    assert generator[0][:4] == pytest.approx([1e-8, 0.2, 0.4, 1.0])
    assert generator[0][5] == pytest.approx(0.1) and generator[0][4] < 1.0


def test_an_unset_discriminator_schedule_matches_the_generators_and_keeps_its_min_lr_ratio() -> None:
    trainer = _trainer(discriminator_lr=5e-4)

    generator, discriminator = trainer.lr_schedule(), trainer.discriminator_lr_schedule()

    assert discriminator == generator
    steps = (0, 5, 75, 100)
    assert [discriminator.factor(step) for step in steps] == [generator.factor(step) for step in steps]


def test_a_discriminator_min_lr_sets_its_own_floor() -> None:
    schedule = _trainer(discriminator_lr=5e-4, discriminator_min_lr=5e-5).discriminator_lr_schedule()

    assert schedule.factor(100) == pytest.approx(0.1) and schedule.name == "cosine"


def test_block_compilation_leaves_discriminators_alone() -> None:
    model = Generator()

    blocks = ModelCompiler(CompileConfig(mode="blocks")).repeated_blocks(model)

    assert {id(b) for b in blocks} == {id(b) for b in model.blocks}
