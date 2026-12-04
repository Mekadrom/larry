import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import nn
from torch.func import functional_call


@dataclasses.dataclass(kw_only=True)
class DiscriminatorOutput:
    logits: list[torch.Tensor]
    features: list[list[torch.Tensor]]

    def __add__(self, other: DiscriminatorOutput) -> DiscriminatorOutput:
        return DiscriminatorOutput(logits=self.logits + other.logits, features=self.features + other.features)

    def detached(self) -> DiscriminatorOutput:
        return DiscriminatorOutput(
            logits=[logits.detach() for logits in self.logits],
            features=[[feature.detach() for feature in features] for features in self.features],
        )


class Discriminator(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: torch.Tensor) -> DiscriminatorOutput:
        ...


class DiscriminatorSet(Discriminator):
    def __init__(self, discriminators: Sequence[Discriminator]) -> None:
        super().__init__()
        if not discriminators:
            raise ValueError("a discriminator set needs at least one discriminator")

        self.discriminators = nn.ModuleList(discriminators)

    def forward(self, x: torch.Tensor) -> DiscriminatorOutput:
        outputs = [discriminator(x) for discriminator in self.discriminators]
        combined = outputs[0]
        for output in outputs[1:]:
            combined = combined + output

        return combined


@dataclasses.dataclass(kw_only=True)
class AdversarialOutput:
    real: DiscriminatorOutput
    fake: DiscriminatorOutput
    generator: DiscriminatorOutput


class AdversarialHead(nn.Module):
    def __init__(self, discriminator: Discriminator) -> None:
        super().__init__()
        self.discriminator = discriminator

    def frozen(self, x: torch.Tensor) -> DiscriminatorOutput:
        parameters = {name: p.detach() for name, p in self.discriminator.named_parameters()}
        return functional_call(self.discriminator, parameters, (x,))

    def forward(self, real: torch.Tensor, fake: torch.Tensor, generator_gradients: bool = True) -> AdversarialOutput:
        fake_output = self.discriminator(fake.detach())
        trains_generator = generator_gradients and torch.is_grad_enabled()
        generator = self.frozen(fake) if trains_generator else fake_output.detached()

        return AdversarialOutput(real=self.discriminator(real), fake=fake_output, generator=generator)

    @staticmethod
    def prefixes(model: nn.Module) -> list[str]:
        return [name for name, module in model.named_modules() if isinstance(module, AdversarialHead)]
