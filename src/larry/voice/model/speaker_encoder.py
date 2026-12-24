import torch
import torch.nn.functional as F
from torch import nn

from larry.common.model.masks import make_non_pad_mask


class ReferenceConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, expansion: int = 4) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.up = nn.Linear(channels, expansion * channels)
        self.down = nn.Linear(expansion * channels, channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.depthwise(x * mask).transpose(1, 2)
        h = self.down(F.gelu(self.up(self.norm(h)))).transpose(1, 2)
        return (x + h) * mask


class SpeakerReferenceEncoder(nn.Module):
    prior_mean: torch.Tensor
    prior_variance: torch.Tensor

    def __init__(
            self,
            n_mels: int,
            channels: int,
            n_layers: int,
            kernel_size: int,
            speaker_dim: int,
            logvar_init: float,
            prior_momentum: float,
    ) -> None:
        super().__init__()
        self.logvar_init = logvar_init
        self.prior_momentum = prior_momentum

        self.stem = nn.Conv1d(n_mels, channels, kernel_size, padding=kernel_size // 2)
        self.blocks = nn.ModuleList(ReferenceConvBlock(channels, kernel_size) for _ in range(n_layers))
        self.attention = nn.Linear(channels, 1)
        self.mu = nn.Linear(2 * channels, speaker_dim)
        self.logvar = nn.Linear(2 * channels, speaker_dim)

        self.register_buffer("prior_mean", torch.zeros(speaker_dim))
        self.register_buffer("prior_variance", torch.ones(speaker_dim))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.zeros_(self.logvar.weight)
        nn.init.constant_(self.logvar.bias, self.logvar_init)
        self.prior_mean.zero_()
        self.prior_variance.fill_(1.0)

    def forward(self, mels: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frames = mels.shape[-1]
        valid = make_non_pad_mask(lengths.clamp(min=1, max=frames), frames)
        mask = valid.unsqueeze(1).to(mels.dtype)

        x = self.stem(mels * mask) * mask
        for block in self.blocks:
            x = block(x, mask)

        h = x.transpose(1, 2).float()
        scores = self.attention(h).squeeze(-1).float().masked_fill(~valid, float("-inf"))
        weights = scores.softmax(dim=1).unsqueeze(-1)
        mean = (weights * h).sum(dim=1)
        std = ((weights * (h - mean.unsqueeze(1)).pow(2)).sum(dim=1) + 1e-5).sqrt()
        pooled = torch.cat([mean, std], dim=1)

        mu, logvar = self.mu(pooled).float(), self.logvar(pooled).float()
        if self.training:
            self.update_prior(mu, logvar)

        return mu, logvar

    @torch.no_grad()
    def update_prior(self, mu: torch.Tensor, logvar: torch.Tensor) -> None:
        if mu.shape[0] < 2:
            return

        mu = mu.detach().float()
        variance = mu.var(dim=0) + logvar.detach().float().exp().mean(dim=0)
        self.prior_mean.lerp_(mu.mean(dim=0), self.prior_momentum)
        self.prior_variance.lerp_(variance, self.prior_momentum)

    def fitted_prior(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.prior_mean, self.prior_variance.sqrt()

    def sample(self, n: int, seeds: torch.Tensor | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        mean, std = self.fitted_prior()
        if seeds is None:
            eps = torch.randn(n, mean.shape[0], device=mean.device, generator=generator)
        else:
            eps = torch.stack([
                torch.randn(mean.shape[0], generator=torch.Generator(device=mean.device).manual_seed(seed),
                            device=mean.device)
                for seed in seeds.tolist()
            ])

        return mean + std * eps
