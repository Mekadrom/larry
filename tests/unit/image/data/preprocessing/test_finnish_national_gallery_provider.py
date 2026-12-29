import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from larry.image.config.preprocessing.image_dataset_configs import FinnishNationalGalleryCachedDatasetConfig
from larry.image.data.preprocessing.image_dataset_providers import FinnishNationalGalleryCachedDatasetProvider
from tests.helpers.common import metadata_rows
from tests.helpers.image_providers import cached_provider

MEDIA = "https://kokoelma.kansallisgalleria.fi"


def _media(media_id: int, license: str | None = "CC0", widths: tuple[int, ...] = (500, 1000, 2000)) -> dict[str, Any]:
    return {
        "id": media_id, "license": license, "width": 1575, "height": 2398, "photographer_name": "Tero Suvilammi",
        "jpg": {str(w): f"/media-assets/1/jpg/{w}/{media_id}.jpg" for w in widths},
    }


def _artwork(object_id: int, *media: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "objectId": object_id,
        "inventoryNumber": f"A {object_id}",
        "responsibleOrganisation": "Kansallisgalleria / Ateneumin taidemuseo",
        "title": {"fi": "Kevät", "en": "Spring"},
        "category": {"categoryId": "artwork", "en": "artwork", "fi": "teos"},
        "people": [{"firstName": "Albert", "familyName": "Edelfelt"}, {"familyName": "Unknown"}],
        "keywords": [{"fi": "kevät", "en": "spring"}, {"fi": "puu"}],
        "materials": [], "classifications": [{"en": "painting"}],
        "yearFrom": 1880, "yearTo": 1881,
        "multimedia": list(media),
        **extra,
    }


def _provider(tmp_path: Path, artworks: list[dict[str, Any]], compressed: bool = True,
              **overrides: Any) -> FinnishNationalGalleryCachedDatasetProvider:
    provider = cached_provider(
        FinnishNationalGalleryCachedDatasetProvider, FinnishNationalGalleryCachedDatasetConfig, tmp_path, **overrides,
    )
    data = json.dumps(artworks).encode()
    provider.dump_path.write_bytes(gzip.compress(data) if compressed else data)
    return provider


def test_each_cc0_image_becomes_a_row_at_the_configured_width(tmp_path: Path) -> None:
    rows = metadata_rows(_provider(tmp_path, [
        _artwork(1, _media(10), _media(11, license="All rights reserved"), _media(12, widths=(250, 500))),
        _artwork(2, {"id": 20, "license": "CC0"}),
    ]))

    assert [r["id"] for r in rows] == ["10", "12"]
    row, narrow = rows
    assert row["image_url"] == f"{MEDIA}/media-assets/1/jpg/1000/10.jpg"
    assert narrow["image_url"] == f"{MEDIA}/media-assets/1/jpg/500/12.jpg"
    assert (row["license"], row["license_raw"]) == ("CC0", "CC0")
    assert (row["title"], row["text_language"], row["creator"]) == ("Spring", "en", "Albert Edelfelt; Unknown")
    assert (row["keywords"], row["classifications"], row["category"]) == (["spring", "puu"], ["painting"], "artwork")
    assert row["source_url"] == "https://www.kansallisgalleria.fi/fi/object/1"


def test_titles_fall_back_to_finnish_and_an_uncompressed_dump_also_loads(tmp_path: Path) -> None:
    rows = metadata_rows(_provider(tmp_path, [_artwork(1, _media(10), title={"fi": "Kevät"})], compressed=False))

    assert (rows[0]["title"], rows[0]["text_language"]) == ("Kevät", "fi")


def test_unknown_licenses_cannot_be_configured(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _provider(tmp_path, [], licenses=["CC BY 4.0"])
