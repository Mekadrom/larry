import contextlib
from typing import Any

import torch
import torch.nn.functional as F

from larry.common.config.criteria.criterion_configs import AdversarialCriterionConfig
from larry.common.criteria.criterion import LossTerm
from larry.common.model.adversarial import AdversarialOutput, DiscriminatorOutput

FEATURE_MAGNITUDE_EPS = 1e-6


class AdversarialLoss:
    def __init__(self, config: AdversarialCriterionConfig) -> None:
        self.config = config

    @staticmethod
    def per_row(values: torch.Tensor) -> torch.Tensor:
        return values.float().flatten(1).mean(dim=1)

    def heads_mean(self, values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack([self.per_row(v) for v in values]).mean(dim=0)

    def weight(self, step: int | None) -> float:
        config = self.config
        if step is None:
            return config.adversarial_weight

        if step < config.adversarial_start_step:
            return 0.0

        if config.adversarial_warmup_steps <= 0:
            return config.adversarial_weight

        ramp = (step - config.adversarial_start_step + 1) / config.adversarial_warmup_steps
        return config.adversarial_weight * min(1.0, ramp)

    def discriminator_values(self, output: AdversarialOutput) -> torch.Tensor:
        pairs = zip(output.real.logits, output.fake.logits, strict=True)
        if self.config.gan_loss == "hinge":
            losses = [0.5 * (F.relu(1 - real.float()) + F.relu(1 + fake.float())) for real, fake in pairs]
        else:
            losses = [0.5 * ((real.float() - 1).square() + fake.float().square()) for real, fake in pairs]

        return self.heads_mean(losses)

    def generator_values(self, output: AdversarialOutput) -> torch.Tensor:
        if self.config.gan_loss == "hinge":
            return self.heads_mean([-logits.float() for logits in output.generator.logits])

        return self.heads_mean([(logits.float() - 1).square() for logits in output.generator.logits])

    def feature_matching_values(self, output: AdversarialOutput) -> torch.Tensor:
        distances = [
            self.feature_distance(fake.float(), real.detach().float())
            for fakes, reals in zip(output.generator.features, output.real.features, strict=True)
            for fake, real in zip(fakes, reals, strict=True)
        ]
        return torch.stack(distances).mean(dim=0)

    def feature_distance(self, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        distance = self.per_row((fake - real).abs())
        if self.config.feature_matching_normalization == "real_magnitude":
            distance = distance / self.per_row(real.abs()).clamp(min=FEATURE_MAGNITUDE_EPS)

        return distance

    def logit_means(self, side: DiscriminatorOutput) -> torch.Tensor:
        return self.heads_mean([logits.detach() for logits in side.logits])


class AdversarialTerms:
    config: Any

    @staticmethod
    def adversarial_term(weight: float, values: torch.Tensor) -> LossTerm:
        return LossTerm(weight=weight, sums=values, counts=torch.ones_like(values))

    @staticmethod
    def adversarial_gradients_for(weight: float) -> contextlib.AbstractContextManager[Any]:
        return contextlib.nullcontext() if weight != 0 else torch.no_grad()

    @property
    def adversarial_loss(self) -> AdversarialLoss:
        return AdversarialLoss(self.config)

    def adversarial_weight(self, step: int | None) -> float:
        return self.adversarial_loss.weight(step)

    def adversarial_terms(self, output: AdversarialOutput, step: int | None) -> dict[str, LossTerm]:
        loss, config = self.adversarial_loss, self.config
        generator_weight = loss.weight(step)
        feature_weight = config.feature_matching_weight if generator_weight != 0 else 0.0
        with self.adversarial_gradients_for(feature_weight):
            features = loss.feature_matching_values(output)

        return {
            "gan_generator_loss": self.adversarial_term(generator_weight, loss.generator_values(output)),
            "gan_feature_matching_loss": self.adversarial_term(feature_weight, features),
            "gan_discriminator_loss": self.adversarial_term(config.discriminator_weight, loss.discriminator_values(output)),
            "gan_real_score": self.adversarial_term(0.0, loss.logit_means(output.real)),
            "gan_fake_score": self.adversarial_term(0.0, loss.logit_means(output.fake)),
        }
