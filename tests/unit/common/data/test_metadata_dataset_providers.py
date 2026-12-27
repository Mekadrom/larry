import dataclasses
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pytest
import requests

from larry.common.config.data.downloader_configs import DownloaderConfig
from larry.common.config.data.extractor_configs import ExtractorConfig
from larry.common.config.data.preprocessing.dataset_configs import (
    FilteredMetadataCachedDatasetConfig,
    PagedApiCachedDatasetConfig,
)
from larry.common.data import metadata_dataset_providers
from larry.common.data.metadata_dataset_providers import (
    FilteredMetadataCachedDatasetProvider,
    PagedApiCachedDatasetProvider,
)
from tests.helpers.common import metadata_rows


@dataclasses.dataclass(kw_only=True)
class UnitsConfig(FilteredMetadataCachedDatasetConfig):
    metadata_file: str = "filtered.parquet"
    write_batch_rows: int = 2

    def downloader_configs(self) -> Sequence[tuple[str, DownloaderConfig]]:
        return []

    def extractor_configs(self) -> Sequence[tuple[str, ExtractorConfig]]:
        return []


class UnitsProvider(FilteredMetadataCachedDatasetProvider[UnitsConfig], register=False):
    UNITS = {
        "a/0": ["x1", "x2", "x3"],
        "a/1": ["x3", "x4", "x4"],
        "b/0": [],
    }

    def __init__(self, config: UnitsConfig) -> None:
        super().__init__(config)
        self.requested: list[str] = []
        self.finished: list[str] = []

    def units(self) -> Iterable[str]:
        return list(self.UNITS)

    def rows(self, unit: str) -> Iterable[dict[str, Any]]:
        self.requested.append(unit)
        for row_id in self.UNITS[unit]:
            yield {"id": row_id, "license": "CC0", "title": f"{unit}:{row_id}"}

    def after_shard(self, unit: str) -> None:
        self.finished.append(unit)


def _units(tmp_path: Path, **overrides: Any) -> UnitsProvider:
    return UnitsProvider(UnitsConfig(**{
        "download_extract_cache_dir": str(tmp_path), "cache_dir": str(tmp_path / "hf"), **overrides,
    }))


def test_units_are_merged_in_order_with_repeated_ids_dropped(tmp_path: Path) -> None:
    rows = metadata_rows(_units(tmp_path))

    assert [r["id"] for r in rows] == ["x1", "x2", "x3", "x4"]
    assert rows[2]["title"] == "a/0:x3"


def test_every_row_has_the_attribution_columns(tmp_path: Path) -> None:
    provider = _units(tmp_path)

    assert {"id", "license", "license_raw", "creator", "source_url", "title", "description"} <= set(
        provider.schema.names
    )
    assert metadata_rows(provider)[0]["creator"] is None


def test_deduplication_can_be_turned_off(tmp_path: Path) -> None:
    rows = metadata_rows(_units(tmp_path, deduplicate_ids=False))

    assert [r["id"] for r in rows] == ["x1", "x2", "x3", "x3", "x4", "x4"]


def test_finished_units_are_not_redone(tmp_path: Path) -> None:
    first = _units(tmp_path)
    rows = metadata_rows(first)
    first.metadata_path.unlink()
    second = _units(tmp_path)

    assert metadata_rows(second) == rows
    assert first.finished == list(UnitsProvider.UNITS)
    assert second.requested == [] and second.finished == []


def test_a_filtered_file_is_reused(tmp_path: Path) -> None:
    metadata_rows(_units(tmp_path))
    again = _units(tmp_path)
    again.load_secondary_data()

    assert again.requested == []


def test_sampling_is_a_deterministic_subset_of_the_same_size(tmp_path: Path) -> None:
    provider = _units(tmp_path, sample_fraction=0.25)
    ids = [f"M{i}" for i in range(20000)]

    first = [i for i in ids if provider.sampled(i)]

    assert first == [i for i in ids if provider.sampled(i)]
    assert 4600 < len(first) < 5400


def test_growing_the_sample_keeps_everything_already_sampled(tmp_path: Path) -> None:
    small, large = _units(tmp_path, sample_fraction=0.1), _units(tmp_path, sample_fraction=0.3)
    ids = [f"M{i}" for i in range(5000)]

    assert {i for i in ids if small.sampled(i)} <= {i for i in ids if large.sampled(i)}


@dataclasses.dataclass(kw_only=True)
class PagesConfig(PagedApiCachedDatasetConfig):
    metadata_file: str = "filtered.parquet"
    api_url: str = "https://example.org/api"
    min_request_interval: float = 0.0
    retry_backoff: float = 0.0


class PagesProvider(PagedApiCachedDatasetProvider[PagesConfig], register=False):
    PAGES = {
        "east": {None: (["a", "b"], "c2"), "c2": (["c"], "c3"), "c3": (["d", "a"], None)},
        "west": {None: (["e"], None)},
    }

    def __init__(
            self, config: PagesConfig, failures: int = 0, fail_on: str | None = "c2", units: tuple[str, ...] = ("east",),
    ) -> None:
        super().__init__(config)
        self.failures = failures
        self.fail_on = fail_on
        self.unit_names = units
        self.requests: list[tuple[str, str | None]] = []

    def units(self) -> Iterable[str]:
        return list(self.unit_names)

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        self.requests.append((unit, cursor))
        if cursor == self.fail_on and self.failures:
            self.failures -= 1
            raise requests.ConnectionError("https://example.org/api?key=secret")

        records, next_cursor = self.PAGES[unit][cursor]
        return [{"key": r} for r in records], next_cursor

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        yield {"id": record["key"], "license": "CC0"}


def _pages(tmp_path: Path, **kwargs: Any) -> PagesProvider:
    own = ("failures", "fail_on", "units")
    overrides = {k: kwargs.pop(k) for k in list(kwargs) if k not in own}
    config = PagesConfig(**{"download_extract_cache_dir": str(tmp_path), "cache_dir": str(tmp_path / "hf"), **overrides})
    return PagesProvider(config, **kwargs)


def test_pages_are_followed_until_the_cursor_runs_out(tmp_path: Path) -> None:
    provider = _pages(tmp_path)

    assert [r["id"] for r in metadata_rows(provider)] == ["a", "b", "c", "d"]
    assert provider.requests == [("east", None), ("east", "c2"), ("east", "c3")]


def test_each_unit_is_paged_on_its_own_and_finished_units_are_not_refetched(tmp_path: Path) -> None:
    first = _pages(tmp_path, units=("east", "west"))
    rows = metadata_rows(first)
    first.metadata_path.unlink()
    second = _pages(tmp_path, units=("east", "west"))

    assert [r["id"] for r in rows] == ["a", "b", "c", "d", "e"]
    assert [r["id"] for r in metadata_rows(second)] == ["a", "b", "c", "d", "e"]
    assert second.requests == []


def test_max_pages_limits_each_unit(tmp_path: Path) -> None:
    provider = _pages(tmp_path, max_pages=2)

    assert [r["id"] for r in metadata_rows(provider)] == ["a", "b", "c"]


def test_failed_requests_are_retried(tmp_path: Path) -> None:
    provider = _pages(tmp_path, failures=2)

    assert [r["id"] for r in metadata_rows(provider)] == ["a", "b", "c", "d"]
    assert [c for _, c in provider.requests] == [None, "c2", "c2", "c2", "c3"]


def test_giving_up_does_not_leak_the_request_url(tmp_path: Path) -> None:
    provider = _pages(tmp_path, failures=10, max_retries=1)

    with pytest.raises(RuntimeError) as raised:
        provider.load_secondary_data()

    assert "secret" not in str(raised.value) and raised.value.__cause__ is None
    assert "ConnectionError" in str(raised.value)


def test_api_keys_come_from_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _pages(tmp_path, api_key_env_var="LARRY_TEST_API_KEY")
    monkeypatch.delenv("LARRY_TEST_API_KEY", raising=False)

    with pytest.raises(ValueError, match="no API key in environment variable LARRY_TEST_API_KEY"):
        _ = provider.api_key

    monkeypatch.setenv("LARRY_TEST_API_KEY", "abc")
    assert provider.api_key == "abc"


def test_api_keys_can_come_from_a_file_when_the_environment_has_none(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_file = tmp_path / "key"
    key_file.write_text("from-file\n")
    monkeypatch.delenv("LARRY_TEST_API_KEY", raising=False)

    assert _pages(tmp_path, api_key_env_var="LARRY_TEST_API_KEY", api_key_file=str(key_file)).api_key == "from-file"
    monkeypatch.setenv("LARRY_TEST_API_KEY", "from-env")
    assert _pages(tmp_path, api_key_env_var="LARRY_TEST_API_KEY", api_key_file=str(key_file)).api_key == "from-env"


def _http_error(status: int, retry_after: str | None = None) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return requests.HTTPError(f"{status}", response=response)


@pytest.mark.parametrize("status", [403, 429])
def test_blocks_and_rate_limits_back_off_longer_and_honour_retry_after(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    provider = _pages(tmp_path, retry_backoff=1.0, rate_limit_backoff=300.0)
    slept: list[float] = []
    monkeypatch.setattr(metadata_dataset_providers.time, "sleep", slept.append)
    errors = [_http_error(status), _http_error(status, "45"), _http_error(500)]

    def request() -> str:
        if errors:
            raise errors.pop(0)
        return "ok"

    assert provider.call(request) == "ok"
    assert slept == [300.0, 45.0, 3.0]
