import csv
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from larry.common.data.licenses import License
from larry.image.config.preprocessing.image_dataset_configs import MetMuseumCachedDatasetConfig
from larry.image.data.preprocessing.image_dataset_providers import MetMuseumCachedDatasetProvider

API = "https://collectionapi.metmuseum.org/public/collection/v1/objects"
IMAGES = "https://images.metmuseum.org/CRDImages/as"


class Response:
    def __init__(self, body: dict[str, Any] | None) -> None:
        self.body = body
        self.status_code = 404 if body is None else 200

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        ...


class Session:
    def __init__(self, records: dict[int, dict[str, Any] | None]) -> None:
        self.records = records
        self.urls: list[str] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, **kwargs: Any) -> Response:
        self.urls.append(url)
        return Response(self.records[int(url.rsplit("/", 1)[1])])


def _record(object_id: int, public_domain: bool = True, **extra: Any) -> dict[str, Any]:
    return {
        "objectID": object_id, "isPublicDomain": public_domain,
        "primaryImage": f"{IMAGES}/original/DP{object_id}.jpg",
        "primaryImageSmall": f"{IMAGES}/web-large/DP{object_id}.jpg",
        "additionalImages": [f"{IMAGES}/original/DP{object_id}a.jpg", f"{IMAGES}/original/DP{object_id}b.jpg"],
        "objectURL": f"https://www.metmuseum.org/art/collection/search/{object_id}",
        "title": "Quail and <i>Millet</i>", "artistDisplayName": "Kiyohara Yukinobu", "accessionNumber": "36.100.45",
        "department": "Asian Art", "objectName": "Hanging scroll", "classification": "Paintings", "culture": "Japan",
        "period": "Edo period", "objectDate": "late 17th century", "medium": "Ink and color on silk",
        "creditLine": "The Howard Mansfield Collection", "tags": [{"term": "Birds"}, {"term": "Quail"}],
        **extra,
    }


def _provider(
        tmp_path: Path, records: dict[int, dict[str, Any] | None], **overrides: Any,
) -> tuple[MetMuseumCachedDatasetProvider, Session]:
    download = tmp_path / "dl"
    download.mkdir(parents=True, exist_ok=True)
    with (download / "MetObjects.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Object Number", "Is Highlight", "Is Public Domain", "Object ID", "Title"])
        for object_id, public in ((3, "True"), (1, "True"), (2, "False"), (5, "True"), (3, "True")):
            writer.writerow([f"N{object_id}", "False", public, object_id, "a title, with a comma"])

    config = MetMuseumCachedDatasetConfig(**{
        "download_extract_cache_dir": str(download), "cache_dir": str(tmp_path / "hf"),
        "min_request_interval": 0.0, "retry_backoff": 0.0, "objects_per_unit": 2, **overrides,
    })
    provider = MetMuseumCachedDatasetProvider(config)
    session = Session(records)
    provider.__dict__["session"] = session
    return provider, session


def _rows(provider: MetMuseumCachedDatasetProvider) -> list[dict[str, Any]]:
    provider.load_secondary_data()
    return pq.read_table(provider.metadata_path).to_pylist()


def test_only_public_domain_rows_of_the_csv_are_looked_up_in_stable_units(tmp_path: Path) -> None:
    provider, session = _provider(tmp_path, {1: _record(1), 3: _record(3), 5: _record(5)})

    rows = _rows(provider)

    assert list(provider.units()) == ["objects_00000001_00000003", "objects_00000005_00000005"]
    assert session.urls == [f"{API}/1", f"{API}/3", f"{API}/5"]
    assert [r["id"] for r in rows] == ["1", "3", "5"]


def test_records_become_cc0_rows_with_the_original_image_and_museum_fields(tmp_path: Path) -> None:
    provider, _ = _provider(tmp_path, {1: _record(1), 3: _record(3), 5: _record(5)})

    row = _rows(provider)[0]

    assert row["license"] == License.CC0 and row["license_raw"] == "isPublicDomain"
    assert row["image_url"] == f"{IMAGES}/original/DP1.jpg"
    assert (row["title"], row["creator"], row["text_language"]) == ("Quail and Millet", "Kiyohara Yukinobu", "en")
    assert row["source_url"] == "https://www.metmuseum.org/art/collection/search/1"
    assert (row["object_id"], row["is_additional_image"], row["department"]) == (1, False, "Asian Art")
    assert row["tags"] == ["Birds", "Quail"]
    assert row["generation_excluded"] is False


def test_missing_objects_and_records_the_api_no_longer_marks_public_domain_are_dropped(tmp_path: Path) -> None:
    provider, session = _provider(tmp_path, {1: _record(1), 3: None, 5: _record(5, public_domain=False)})

    rows = _rows(provider)

    assert len(session.urls) == 3
    assert [r["id"] for r in rows] == ["1"]


def test_records_without_an_image_are_dropped(tmp_path: Path) -> None:
    provider, _ = _provider(tmp_path, {1: _record(1, primaryImage=""), 3: _record(3), 5: _record(5)})

    assert [r["id"] for r in _rows(provider)] == ["3", "5"]


def test_additional_images_become_their_own_rows_when_enabled(tmp_path: Path) -> None:
    provider, _ = _provider(
        tmp_path, {1: _record(1), 3: None, 5: None}, include_additional_images=True,
    )

    rows = _rows(provider)

    assert [(r["id"], r["is_additional_image"]) for r in rows] == [("1", False), ("1-1", True), ("1-2", True)]
    assert rows[2]["image_url"] == f"{IMAGES}/original/DP1b.jpg"
    assert {r["object_id"] for r in rows} == {1}


@pytest.mark.parametrize(("size", "path"), [("original", "original"), ("web_large", "web-large")])
def test_the_image_size_picks_the_matching_url(tmp_path: Path, size: str, path: str) -> None:
    provider, _ = _provider(tmp_path, {1: _record(1), 3: None, 5: None}, image_size=size)

    assert _rows(provider)[0]["image_url"] == f"{IMAGES}/{path}/DP1.jpg"


def test_the_csv_is_downloaded_from_a_pinned_revision() -> None:
    (_, downloader), = MetMuseumCachedDatasetConfig(download_extract_cache_dir="dl", cache_dir="hf").downloader_configs()

    assert downloader.download_base_url == "https://media.githubusercontent.com/media/metmuseum/openaccess"
    assert downloader.download_path == "edaffe3e7c98210368be25e6e6be89c1e0776e37/MetObjects.csv"
    assert downloader.output_file_name == "MetObjects.csv"
