import math

import pytest
import torch

from larry.common.config.model.model_configs import FlowMatchingConfig
from larry.common.model.flow import ConditionalFlowMatching


def _flow(**overrides: object) -> ConditionalFlowMatching:
    return ConditionalFlowMatching(FlowMatchingConfig(**overrides))


def test_logit_normal_is_the_default_and_concentrates_mid_trajectory() -> None:
    torch.manual_seed(0)

    t = _flow().sample_t(200_000, torch.device("cpu"))

    assert FlowMatchingConfig().t_sampling == "logit_normal"
    assert float(t.min()) > 0.0 and float(t.max()) < 1.0
    assert float(t.mean()) == pytest.approx(0.5, abs=0.01)
    middle = float(((t > 0.25) & (t < 0.75)).float().mean())
    assert middle == pytest.approx(math.erf(math.log(3) / math.sqrt(2)), abs=0.01)


def test_logit_normal_mean_shifts_the_distribution() -> None:
    torch.manual_seed(0)

    t = _flow(t_mean=1.0).sample_t(100_000, torch.device("cpu"))

    assert float(t.median()) == pytest.approx(1 / (1 + math.exp(-1.0)), abs=0.01)


def test_uniform_sampling_remains_available() -> None:
    torch.manual_seed(0)

    t = _flow(t_sampling="uniform").sample_t(200_000, torch.device("cpu"))

    assert float(((t > 0.25) & (t < 0.75)).float().mean()) == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("coefficient", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_sway_keeps_the_endpoints_and_stays_increasing(coefficient: float) -> None:
    ts = ConditionalFlowMatching.sway(torch.linspace(0, 1, 101), coefficient)

    assert float(ts[0]) == pytest.approx(0.0, abs=1e-7)
    assert float(ts[-1]) == pytest.approx(1.0, abs=1e-6)
    assert (ts.diff() >= 0).all()


def test_negative_sway_spends_more_steps_near_noise() -> None:
    swayed = ConditionalFlowMatching.sway(torch.linspace(0, 1, 11), -1.0)

    assert float(swayed[1]) < 0.1
    assert float(swayed.diff()[0]) < float(swayed.diff()[-1])


def test_sampling_follows_the_velocity_along_the_swayed_schedule() -> None:
    flow = _flow()
    shape = (3, 4)

    constant = flow.sample(lambda x, t: torch.ones_like(x), shape, steps=7, device=torch.device("cpu"),
                           generator=torch.Generator().manual_seed(0), sway_coefficient=-1.0)
    start = torch.randn(shape, generator=torch.Generator().manual_seed(0))

    assert torch.allclose(constant, start + 1.0, atol=1e-6)


def test_integration_with_gradients_matches_inference_sampling() -> None:
    flow = _flow()
    noise = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
    velocity = lambda x, t: -x * t.view(-1, 1)  # noqa: E731

    sampled = flow.sample(velocity, (3, 4), steps=5, device=torch.device("cpu"), noise=noise, sway_coefficient=-1.0)
    integrated = flow.integrate(velocity, noise, steps=5, sway_coefficient=-1.0)

    assert torch.allclose(sampled, integrated)


@pytest.mark.parametrize(("gradient_steps", "tracked"), [(None, 4), (2, 2), (0, 0), (9, 4)])
def test_only_the_final_gradient_steps_carry_gradients(gradient_steps: int | None, tracked: int) -> None:
    flow = _flow()
    weight = torch.tensor(0.5, requires_grad=True)
    calls: list[bool] = []

    def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        calls.append(torch.is_grad_enabled())
        return weight * x

    out = flow.integrate(velocity, torch.ones(2, 3), steps=4, gradient_steps=gradient_steps)

    assert calls == [False] * (4 - tracked) + [True] * tracked
    assert out.requires_grad == (tracked > 0)
