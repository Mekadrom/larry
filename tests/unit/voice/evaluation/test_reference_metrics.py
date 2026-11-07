import pytest
import torch

from larry.voice.config.preprocessing.voice_configs import ReferenceMetricsConfig
from larry.voice.evaluation.reference_metrics import ReferenceMetrics

SAMPLE_RATE = 16_000


def _speechlike(seconds: float = 3.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    t = torch.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    envelope = (torch.sin(2 * torch.pi * 3 * t) > 0).float()
    harmonics = sum(torch.sin(2 * torch.pi * 140 * k * t) / k for k in range(1, 25))
    return 0.1 * envelope * harmonics + 1e-3 * torch.randn(len(t), generator=generator)


def _degraded(x: torch.Tensor, level: float) -> torch.Tensor:
    return x + level * torch.randn(len(x), generator=torch.Generator().manual_seed(1))


@pytest.fixture
def metrics() -> ReferenceMetrics:
    return ReferenceMetrics(ReferenceMetricsConfig())


def test_identical_audio_scores_perfectly(metrics: ReferenceMetrics) -> None:
    x = _speechlike()

    scores = metrics.compare(x, x)

    assert scores["m_stft"] == pytest.approx(0, abs=1e-6)
    assert scores["lsd"] == pytest.approx(0, abs=1e-6)
    assert scores["estoi"] == pytest.approx(1, abs=1e-6)


def test_scores_worsen_with_degradation(metrics: ReferenceMetrics) -> None:
    x = _speechlike()

    mild, severe = metrics.compare(x, _degraded(x, 0.005)), metrics.compare(x, _degraded(x, 0.1))

    assert mild["m_stft"] < severe["m_stft"]
    assert mild["lsd"] < severe["lsd"]
    assert mild["estoi"] > severe["estoi"]


def test_estoi_is_omitted_when_there_is_too_little_speech(metrics: ReferenceMetrics) -> None:
    x = _speechlike(0.1)

    with pytest.warns(RuntimeWarning):
        scores = metrics.compare(x, x)

    assert "estoi" not in scores and set(scores) == {"m_stft", "lsd"}
