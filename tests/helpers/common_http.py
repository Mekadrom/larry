import itertools
from pathlib import Path
from typing import Any

import pytest
import requests

from larry.common.config.data.preprocessing.mapper_configs import UrlBytesMapperConfig
from larry.common.data.preprocessing.url_mappers import UrlBytesMapper, UrlMapper
from tests.helpers.common import provenance


def http_response(status: int = 200, headers: dict[str, str] | None = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = b"payload"
    response.headers.update(headers or {})
    return response


def url_bytes_mapper(tmp_path: Path, **overrides: Any) -> UrlBytesMapper:
    config = UrlBytesMapperConfig(**{"download_cache_dir": str(tmp_path / "cache"), **overrides})
    return UrlBytesMapper(provenance(), config)


def serve(
        mapper: UrlMapper, monkeypatch: pytest.MonkeyPatch, *outcomes: requests.Response | Exception,
) -> list[dict[str, str]]:
    sent: list[dict[str, str]] = []
    session = requests.Session()
    replies = itertools.cycle(outcomes) if len(outcomes) == 1 else iter(outcomes)

    def get(url: str, timeout: float, headers: dict[str, str], **kwargs: Any) -> requests.Response:
        sent.append(headers)
        outcome = next(replies)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(session, "get", get)
    monkeypatch.setattr(mapper, "_lazy_get_session", lambda: session)
    return sent
