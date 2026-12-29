import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

NO_THROTTLE = {"min_request_interval": 0.0, "retry_backoff": 0.0}


class FakeResponse:
    def __init__(
            self, body: Any = None, status_code: int = 200, headers: dict[str, str] | None = None, url: str = "",
    ) -> None:
        self.body = body
        self.status_code = status_code
        self.headers = headers or {}
        self.url = url

    @property
    def content(self) -> bytes:
        assert isinstance(self.body, bytes)
        return self.body

    @property
    def text(self) -> str:
        assert isinstance(self.body, str)
        return self.body

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for url {self.url}", response=self)  # type: ignore[arg-type]


class FakeSession:
    def __init__(self, pages: list[Any] | Callable[[str], Any]) -> None:
        self.respond = pages if callable(pages) else lambda url: pages.pop(0)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.params: list[Any] = []
        self.headers: dict[str, str] = {}

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((method, url, kwargs))
        self.params.append(copy.copy(kwargs.get("params") or {}))
        page = self.respond(url)
        return page if isinstance(page, FakeResponse) else FakeResponse(page)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        return self.request("POST", url, **kwargs)

    @property
    def urls(self) -> list[str]:
        return [url for _, url, _ in self.calls]


def cached_provider[P](
        provider_type: type[P], config_type: Any, root: Path, download_dir: str = "", **overrides: Any,
) -> P:
    download = root / download_dir
    download.mkdir(parents=True, exist_ok=True)
    return provider_type(config_type(**{
        "download_extract_cache_dir": str(download), "cache_dir": str(root / "hf"), **overrides,
    }))


def api_provider[P](
        provider_type: type[P], config_type: Any, root: Path, pages: list[Any] | Callable[[str], Any],
        download_dir: str = "dl", api_key: bool = False, **overrides: Any,
) -> tuple[P, FakeSession]:
    if api_key:
        root.mkdir(parents=True, exist_ok=True)
        (root / "key").write_text("secret")
        overrides = {"api_key_env_var": None, "api_key_file": str(root / "key"), **overrides}
    provider = cached_provider(provider_type, config_type, root, download_dir, **NO_THROTTLE, **overrides)
    session = FakeSession(pages)
    provider.__dict__["session"] = session  # type: ignore[attr-defined]
    return provider, session
