import math

import pytest
import torch
import yaml

from larry.voice.criteria.spectral import PhaseLoss
from tests.helpers.config_recipes import CONFIG_ROOT

BINS, FRAMES = 9, 12


def _spec(magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    return torch.cat([magnitude * torch.cos(phase), magnitude * torch.sin(phase)], dim=1)


def _reference() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    magnitude = torch.rand(1, BINS, FRAMES, generator=generator) + 0.5
    phase = (torch.rand(1, BINS, FRAMES, generator=generator) * 2 - 1) * math.pi
    return magnitude, phase


def _distances(
        loss: PhaseLoss, estimates: torch.Tensor, spectra: torch.Tensor, mask: torch.Tensor | None = None,
) -> tuple[float, float, float]:
    mask = torch.ones(1, FRAMES) if mask is None else mask
    return (
        float(loss.instantaneous_phase(estimates, spectra, mask)),
        float(loss.group_delay(estimates, spectra, mask)),
        float(loss.instantaneous_frequency(estimates, spectra, mask)),
    )


@pytest.fixture
def loss() -> PhaseLoss:
    return PhaseLoss(alpha=0.5, scale=2.72, magnitude_power=1.0)


def test_anti_wrapping_ignores_whole_turns_and_stays_within_half_a_turn() -> None:
    x = torch.tensor([0.0, 2 * math.pi, -4 * math.pi, 0.5, 2 * math.pi + 0.5, 3.5, -3.5])

    wrapped = PhaseLoss.anti_wrap(x)

    assert torch.allclose(wrapped[:3], torch.zeros(3), atol=1e-6)
    assert wrapped[3] == pytest.approx(0.5) and wrapped[4] == pytest.approx(0.5, abs=1e-6)
    assert (wrapped <= math.pi + 1e-6).all()


def test_identical_spectra_have_no_phase_error(loss: PhaseLoss) -> None:
    magnitude, phase = _reference()
    spec = _spec(magnitude, phase)

    assert _distances(loss, spec, spec) == pytest.approx((0.0, 0.0, 0.0), abs=1e-5)


def test_a_constant_phase_offset_is_only_an_instantaneous_phase_error(loss: PhaseLoss) -> None:
    magnitude, phase = _reference()

    ip, gd, iaf = _distances(loss, _spec(magnitude, phase + 0.7), _spec(magnitude, phase))

    assert ip == pytest.approx(0.7, abs=1e-4) and gd == pytest.approx(0, abs=1e-4) and iaf == pytest.approx(0, abs=1e-4)


def test_a_pulse_moved_within_the_frame_is_a_group_delay_error(loss: PhaseLoss) -> None:
    magnitude, phase = _reference()
    linear = 0.4 * torch.arange(BINS).view(1, BINS, 1)

    _, gd, iaf = _distances(loss, _spec(magnitude, phase + linear), _spec(magnitude, phase))

    assert gd == pytest.approx(0.4, abs=1e-4) and iaf == pytest.approx(0, abs=1e-4)


def test_a_frequency_drift_over_time_is_an_instantaneous_frequency_error(loss: PhaseLoss) -> None:
    magnitude, phase = _reference()
    drift = 0.3 * torch.arange(FRAMES).view(1, 1, FRAMES)

    _, gd, iaf = _distances(loss, _spec(magnitude, phase + drift), _spec(magnitude, phase))

    assert iaf == pytest.approx(0.3, abs=1e-4) and gd == pytest.approx(0, abs=1e-4)


def test_phase_errors_in_quiet_bins_count_less_when_weighted_by_magnitude() -> None:
    magnitude, phase = _reference()
    magnitude[:, 0] = 1e-3
    shifted = phase.clone()
    shifted[:, 0] += 1.0
    estimates, spectra = _spec(magnitude, shifted), _spec(magnitude, phase)

    weighted = _distances(PhaseLoss(alpha=0.5, scale=2.72, magnitude_power=1.0), estimates, spectra)[0]
    unweighted = _distances(PhaseLoss(alpha=0.5, scale=2.72, magnitude_power=0.0), estimates, spectra)[0]

    assert unweighted == pytest.approx(1 / BINS, abs=1e-4)
    assert weighted < unweighted / 100


def test_padded_frames_are_ignored(loss: PhaseLoss) -> None:
    magnitude, phase = _reference()
    corrupted = phase.clone()
    corrupted[..., 8:] += 1.5
    mask = torch.ones(1, FRAMES)
    mask[:, 8:] = 0

    assert _distances(loss, _spec(magnitude, corrupted), _spec(magnitude, phase), mask) == pytest.approx(
        (0.0, 0.0, 0.0), abs=1e-5
    )


@pytest.mark.parametrize(("name", "weights"), [
    ("phase_ip", {"phase_ip_weight": 0.1}),
    ("phase_gd", {"phase_gd_weight": 0.1}),
    ("phase_iaf", {"phase_iaf_weight": 0.1}),
    ("phase_all", {"phase_ip_weight": 0.1, "phase_gd_weight": 0.1, "phase_iaf_weight": 0.1}),
])
def test_phase_overlays_enable_their_terms_at_late_t(name: str, weights: dict[str, float]) -> None:
    overlay = yaml.safe_load((CONFIG_ROOT / f"training/voice/vocoder/overlays/{name}.yaml").read_text())

    assert overlay["trainer"]["criterion"] == {"estimate_t_power": 4, **weights}


def test_the_unweighted_overlay_only_changes_the_magnitude_weighting() -> None:
    overlay = yaml.safe_load((CONFIG_ROOT / "training/voice/vocoder/overlays/phase_unweighted.yaml").read_text())

    assert overlay == {"trainer": {"criterion": {"phase_magnitude_power": 0.0}}}
