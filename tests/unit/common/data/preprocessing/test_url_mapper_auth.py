from pathlib import Path
from typing import Any

import pytest
import requests

import larry.common.data.preprocessing.url_mappers as url_mappers
from larry.common.data.preprocessing.url_mappers import UrlBytesMapper
from tests.helpers.common_http import http_response, serve, url_bytes_mapper

TOKEN = "s3cret-token"


@pytest.fixture(autouse=True)
def fresh_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(url_mappers, "_BEARER_TOKENS", {})
    monkeypatch.delenv("WIKIMEDIA_ACCESS_TOKEN", raising=False)


def _mapper(tmp_path: Path, token: str | None = TOKEN, **overrides: Any) -> UrlBytesMapper:
    path = tmp_path / "token"
    if token is not None:
        path.write_text(f"{token}\n")

    return url_bytes_mapper(tmp_path, **{
        "busy_wait": 0.0, "max_retries": 0,
        "bearer_token_env_var": "WIKIMEDIA_ACCESS_TOKEN", "bearer_token_file": str(path),
        "bearer_token_hosts": ["wikimedia.org"], **overrides,
    })


def _unauthenticated(tmp_path: Path) -> UrlBytesMapper:
    return _mapper(tmp_path, max_retries=1, bearer_token_env_var=None, bearer_token_file=None, bearer_token_hosts=[])


def test_the_token_goes_only_to_configured_hosts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mapper = _mapper(tmp_path)
    sent = serve(mapper, monkeypatch, http_response())

    for url in ("https://upload.wikimedia.org/a.jpg", "https://wikimedia.org/b.jpg",
                "https://example.org/c.jpg", "https://notwikimedia.org/d.jpg"):
        mapper.preprocess_example(url)

    assert sent == [{"Authorization": f"Bearer {TOKEN}"}] * 2 + [{}, {}]


def test_the_environment_variable_takes_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WIKIMEDIA_ACCESS_TOKEN", "from-env")

    assert _mapper(tmp_path).request_headers("https://upload.wikimedia.org/a.jpg") == {
        "Authorization": "Bearer from-env",
    }


def test_no_token_configuration_sends_nothing(tmp_path: Path) -> None:
    mapper = _mapper(tmp_path, bearer_token_env_var=None, bearer_token_file=None, bearer_token_hosts=[])

    assert mapper.request_headers("https://upload.wikimedia.org/a.jpg") == {}


def test_a_configured_but_missing_token_fails_loudly(tmp_path: Path) -> None:
    mapper = _mapper(tmp_path, token=None)

    with pytest.raises(ValueError, match="no bearer token"):
        mapper.request_headers("https://upload.wikimedia.org/a.jpg")

    assert mapper.request_headers("https://example.org/a.jpg") == {}


def test_a_token_without_hosts_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="bearer_token_hosts"):
        _mapper(tmp_path, bearer_token_hosts=[])


@pytest.mark.parametrize("status", [401, 403])
def test_a_rejected_token_stops_preprocessing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    mapper = _mapper(tmp_path)
    serve(mapper, monkeypatch, http_response(status))

    with pytest.raises(ValueError, match="bearer token") as error:
        mapper.preprocess_example("https://upload.wikimedia.org/a.jpg")

    assert TOKEN not in str(error.value)


def test_requests_drops_the_header_on_a_redirect_to_another_host() -> None:
    session = requests.Session()

    assert session.should_strip_auth("https://upload.wikimedia.org/a.jpg", "https://example.org/a.jpg")
    assert not session.should_strip_auth("https://upload.wikimedia.org/a.jpg", "https://upload.wikimedia.org/b.jpg")


def test_the_token_stays_out_of_the_mappers_state(tmp_path: Path) -> None:
    mapper = _mapper(tmp_path)
    mapper.request_headers("https://upload.wikimedia.org/a.jpg")

    assert TOKEN not in repr(vars(mapper))
    assert TOKEN not in repr(mapper.config)


def test_a_connection_reset_mid_body_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mapper = _unauthenticated(tmp_path)
    serve(mapper, monkeypatch, requests.exceptions.ChunkedEncodingError("Connection broken"), http_response())

    assert mapper.preprocess_example("https://example.org/a.jpg") == b"payload"


def test_a_connection_that_keeps_resetting_drops_the_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mapper = _unauthenticated(tmp_path)
    serve(mapper, monkeypatch, requests.exceptions.ChunkedEncodingError("Connection broken"))

    assert mapper.preprocess_example("https://example.org/a.jpg") is None


def test_configured_request_headers_go_to_every_host_beside_the_token(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapper = _mapper(tmp_path, request_headers={"AIC-User-Agent": "larry (https://example.org)"})
    sent = serve(mapper, monkeypatch, http_response())

    mapper.preprocess_example("https://upload.wikimedia.org/a.jpg")
    mapper.preprocess_example("https://www.artic.edu/iiif/2/x/full/843,/0/default.jpg")

    assert sent == [
        {"AIC-User-Agent": "larry (https://example.org)", "Authorization": f"Bearer {TOKEN}"},
        {"AIC-User-Agent": "larry (https://example.org)"},
    ]


def test_a_403_with_only_request_headers_is_not_blamed_on_a_token(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapper = _mapper(
        tmp_path, bearer_token_env_var=None, bearer_token_file=None, bearer_token_hosts=[],
        request_headers={"AIC-User-Agent": "larry (https://example.org)"},
    )
    serve(mapper, monkeypatch, http_response(403))

    with pytest.raises(ValueError, match="IP banned"):
        mapper.preprocess_example("https://www.artic.edu/iiif/2/x/full/843,/0/default.jpg")


@pytest.mark.parametrize(("status", "reason"), [(404, "status 404"), (503, "status 503")])
def test_a_dropped_row_logs_why_its_download_failed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, status: int, reason: str,
) -> None:
    mapper = _unauthenticated(tmp_path)
    serve(mapper, monkeypatch, http_response(status))

    assert mapper.preprocess_example("https://example.org/a.jpg") is None
    assert f"({reason} after 2 attempts)" in caplog.text


def test_a_rate_limited_request_logs_its_wait(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    mapper = _unauthenticated(tmp_path)
    monkeypatch.setattr(url_mappers.time, "sleep", lambda _: None)
    serve(mapper, monkeypatch, http_response(429), http_response())

    assert mapper.preprocess_example("https://example.org/a.jpg") == b"payload"
    assert "429 (attempt 1)" in caplog.text
