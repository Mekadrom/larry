import contextlib
from collections.abc import Collection, Iterator
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from larry.common.model.pretrained import EMA_WEIGHTS_FILE


class ModelEMA:
    def __init__(
            self,
            model: nn.Module,
            decay: float,
            start_step: int = 0,
            update_every: int = 1,
            excluded: Collection[nn.Parameter] = (),
    ) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"ema decay must be in [0, 1), got {decay}")
        if update_every < 1:
            raise ValueError(f"ema update_every must be at least 1, got {update_every}")

        self.decay = decay
        self.start_step = start_step
        self.update_every = update_every
        skipped = {id(p) for p in excluded}
        self.parameters = {
            name: p for name, p in model.named_parameters() if p.requires_grad and id(p) not in skipped
        }
        self.shadow = {name: p.detach().float().clone() for name, p in self.parameters.items()}

    def step_decay(self, step: int) -> float | None:
        if step % self.update_every != 0:
            return None

        return 0.0 if step <= self.start_step else self.decay ** self.update_every

    @torch.no_grad()
    def update(self, step: int) -> None:
        decay = self.step_decay(step)
        if decay is None:
            return

        names = list(self.shadow)
        torch._foreach_lerp_(
            [self.shadow[name] for name in names],
            [self.parameters[name].detach().float() for name in names],
            1.0 - decay,
        )

    @contextlib.contextmanager
    def applied(self) -> Iterator[None]:
        with torch.no_grad():
            backup = {name: p.detach().clone() for name, p in self.parameters.items()}
            for name, p in self.parameters.items():
                p.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in self.parameters.items():
                    p.copy_(backup[name])

    def state_dict(self) -> dict[str, torch.Tensor]:
        return dict(self.shadow)

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if set(state) != set(self.shadow):
            missing, unexpected = sorted(set(self.shadow) - set(state)), sorted(set(state) - set(self.shadow))
            raise ValueError(f"ema weights don't match the model: missing={missing} unexpected={unexpected}")

        for name, value in state.items():
            self.shadow[name].copy_(value)

    def save(self, directory: Path) -> None:
        save_file({name: value.contiguous() for name, value in self.shadow.items()}, str(directory / EMA_WEIGHTS_FILE))

    def load(self, directory: Path) -> bool:
        path = directory / EMA_WEIGHTS_FILE
        if not path.is_file():
            return False

        device = next(iter(self.shadow.values())).device if self.shadow else torch.device("cpu")
        self.load_state_dict(load_file(str(path), device=str(device)))
        return True
