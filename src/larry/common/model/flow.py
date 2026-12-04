import dataclasses
import itertools
import math
from collections.abc import Callable

import torch
from torch import nn

from larry.common.config.model.model_configs import FlowMatchingConfig
from larry.common.model.model import LarryModelOutput


@dataclasses.dataclass(kw_only=True)
class LarryFlowMatchingOutput(LarryModelOutput):
    targets: torch.Tensor
    mask: torch.Tensor


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
        angles = 1000 * t[:, None] * freqs[None]
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=-1))


class ConditionalFlowMatching:
    def __init__(self, config: FlowMatchingConfig) -> None:
        self.sigma_min = config.sigma_min
        self.t_sampling = config.t_sampling
        self.t_mean = config.t_mean
        self.t_std = config.t_std
        self.noise_generator: torch.Generator | None = None

    def sample_t(self, n: int, device: torch.device, generator: torch.Generator | None = None) -> torch.Tensor:
        if self.t_sampling == "logit_normal":
            return torch.sigmoid(torch.randn(n, device=device, generator=generator) * self.t_std + self.t_mean)

        return torch.rand(n, device=device, generator=generator)

    def path(self, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.sample_t(x1.shape[0], x1.device, self.noise_generator)
        x0 = torch.randn(x1.shape, device=x1.device, dtype=x1.dtype, generator=self.noise_generator)
        tb = t.view(-1, *([1] * (x1.dim() - 1)))
        xt = (1 - (1 - self.sigma_min) * tb) * x0 + tb * x1
        return xt, t, x1 - (1 - self.sigma_min) * x0

    @staticmethod
    def sway(ts: torch.Tensor, coefficient: float) -> torch.Tensor:
        return ts + coefficient * (torch.cos(math.pi / 2 * ts) - 1 + ts)

    def timesteps(self, steps: int, device: torch.device, sway_coefficient: float | None = None) -> torch.Tensor:
        ts = torch.linspace(0, 1, steps + 1, device=device)
        return ts if sway_coefficient is None else self.sway(ts, sway_coefficient)

    def integrate(
            self,
            velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
            x: torch.Tensor,
            steps: int,
            sway_coefficient: float | None = None,
            gradient_steps: int | None = None,
    ) -> torch.Tensor:
        ts = self.timesteps(steps, x.device, sway_coefficient)
        frozen = 0 if gradient_steps is None else max(0, steps - gradient_steps)
        for index, (t0, t1) in enumerate(itertools.pairwise(ts)):
            with torch.set_grad_enabled(torch.is_grad_enabled() and index >= frozen):
                x = x + (t1 - t0) * velocity_fn(x, t0.expand(x.shape[0]))

        return x

    @torch.inference_mode()
    def sample(
            self,
            velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
            shape: tuple[int, ...],
            steps: int,
            device: torch.device,
            generator: torch.Generator | None = None,
            sway_coefficient: float | None = None,
            noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = torch.randn(shape, device=device, generator=generator) if noise is None else noise.to(device)
        return self.integrate(velocity_fn, x, steps, sway_coefficient)
