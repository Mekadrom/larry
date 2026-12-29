import csv
from pathlib import Path
from typing import Any

from larry.image.config.preprocessing.image_dataset_configs import NationalGalleryOfArtCachedDatasetConfig
from larry.image.data.preprocessing.image_dataset_providers import NationalGalleryOfArtCachedDatasetProvider
from tests.helpers.common import metadata_rows
from tests.helpers.image_providers import cached_provider

IIIF = "https://api.nga.gov/iiif"


def _image(uuid: str, object_id: int, **extra: Any) -> dict[str, Any]:
    return {
        "uuid": uuid, "iiifurl": f"{IIIF}/{uuid}", "viewtype": "primary", "sequence": "0", "width": "3000",
        "height": "2000", "openaccess": "1", "depictstmsobjectid": str(object_id), "assistivetext": "ignored",
        **extra,
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _provider(
        tmp_path: Path, images: list[dict[str, Any]], **overrides: Any,
) -> NationalGalleryOfArtCachedDatasetProvider:
    provider = cached_provider(
        NationalGalleryOfArtCachedDatasetProvider, NationalGalleryOfArtCachedDatasetConfig, tmp_path, **overrides,
    )
    objects = [
        {"objectid": "7", "title": "Saint James Major", "attribution": "Ugolino", "displaydate": "c. 1310",
         "medium": "tempera on panel", "classification": "Painting", "creditline": "Kress Collection",
         "provenancetext": "x" * 200_000},
        {"objectid": "8", "title": "Jug", "attribution": "", "displaydate": "", "medium": "", "classification": "",
         "creditline": "", "provenancetext": ""},
    ]
    _write(provider.download_extract_cache_dir / "objects.csv", objects)
    _write(provider.download_extract_cache_dir / "published_images.csv", images)
    return provider


def test_open_access_primary_images_join_their_object_and_are_requested_bounded(tmp_path: Path) -> None:
    rows = metadata_rows(_provider(tmp_path, [
        _image("a", 7),
        _image("b", 7, openaccess="0"),
        _image("c", 7, viewtype="alternate"),
        _image("d", 99),
        _image("e", 8, width="600", height="400"),
    ]))

    assert [r["id"] for r in rows] == ["a", "e"]
    first, small = rows
    assert (first["license"], first["license_raw"]) == ("CC0", "openaccess")
    assert (first["title"], first["creator"], first["medium"]) == ("Saint James Major", "Ugolino", "tempera on panel")
    assert first["source_url"] == "https://www.nga.gov/collection/art-object-page.7.html"
    assert first["image_url"] == f"{IIIF}/a/full/!1024,1024/0/default.jpg"
    assert small["image_url"] == f"{IIIF}/e/full/!600,600/0/default.jpg"
    assert small["creator"] is None and "assistivetext" not in first


def test_alternate_views_are_opt_in(tmp_path: Path) -> None:
    rows = metadata_rows(_provider(tmp_path, [_image("a", 7), _image("c", 7, viewtype="alternate")],
                                   view_types=["primary", "alternate"]))

    assert [r["id"] for r in rows] == ["a", "c"]
