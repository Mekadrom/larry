from pathlib import Path
from typing import Any

from larry.common.data.licenses import License
from larry.image.config.preprocessing.image_dataset_configs import GettyMuseumCachedDatasetConfig
from larry.image.data.preprocessing.image_dataset_providers import GettyMuseumCachedDatasetProvider
from tests.helpers.common import metadata_rows
from tests.helpers.image_providers import FakeResponse, FakeSession, api_provider

SPARQL = "https://data.getty.edu/museum/collection/sparql"
MANIFESTS = "https://media.getty.edu/iiif/manifest/3"
IIIF = "https://media.getty.edu/iiif/image"
CC0 = "http://creativecommons.org/publicdomain/zero/1.0/"
NO_COPYRIGHT_US = "https://rightsstatements.org/vocab/NoC-US/1.0/"


def _canvas(image: str, rights: str, label: str, width: int = 3246, height: int = 4257) -> dict[str, Any]:
    body = {"id": f"{IIIF}/{image}/full/max/0/default.jpg", "service": [{"id": f"{IIIF}/{image}"}]}
    return {
        "width": width, "height": height, "rights": rights, "label": {"en": [label]},
        "items": [{"items": [{"body": body}]}],
    }


def _manifest(name: str, canvases: list[dict[str, Any]]) -> dict[str, Any]:
    metadata = [
        ("Artist/Maker", "Jacques-Jean-Baptiste Tilliard (French, 1723 - 1798)"),
        ("Title", "Four Armchairs &amp; One Settee"),
        ("Material", "Carved and gilded walnut"),
        ("Accession Number", "78.DA.99"),
        ("Date", "about 1735"),
        ("Collection", '<a href="http://www.getty.edu/art/collection/">The J. Paul Getty Museum</a>'),
    ]
    return {
        "label": {"en": ["Four Armchairs and One Settee"]},
        "metadata": [{"label": {"en": [label]}, "value": {"en": [value]}} for label, value in metadata],
        "homepage": [{"id": f"https://www.getty.edu/art/collection/object/{name}"}],
        "seeAlso": [{"id": f"https://data.getty.edu/museum/collection/object/obj-{name}"}],
        "summary": {"en": ["Descriptive text licensed separately."]},
        "items": canvases,
    }


def _listing(names: list[str]) -> str:
    rows = [f"https://data.getty.edu/museum/collection/object/obj-{n},{MANIFESTS}/{n}" for n in names]
    return "\r\n".join(["obj,man", *rows]) + "\r\n"


def _provider(
        tmp_path: Path, manifests: dict[str, dict[str, Any] | None], **overrides: Any,
) -> tuple[GettyMuseumCachedDatasetProvider, FakeSession]:
    def respond(url: str) -> FakeResponse:
        if url == SPARQL:
            return FakeResponse(_listing([*manifests, next(iter(manifests))]))

        name = url.rsplit("/", 1)[1]
        body = manifests[name]
        return FakeResponse(body, (410 if name == "gone" else 404) if body is None else 200)

    return api_provider(
        GettyMuseumCachedDatasetProvider, GettyMuseumCachedDatasetConfig, tmp_path, respond,
        objects_per_unit=2, **overrides,
    )


def _object(name: str, *rights: str) -> dict[str, Any]:
    labels = ["Full Front", "Verso", "Detail"]
    return _manifest(name, [_canvas(f"img-{name}-{i}", r, labels[i]) for i, r in enumerate(rights)])


def test_the_object_listing_is_queried_once_cached_and_split_into_stable_units(tmp_path: Path) -> None:
    manifests = {"c": _object("c", CC0), "a": _object("a", CC0), "b": _object("b", CC0)}
    provider, session = _provider(tmp_path, manifests)

    rows = metadata_rows(provider)

    assert list(provider.units()) == ["objects_000000", "objects_000002"]
    assert session.urls == [SPARQL, f"{MANIFESTS}/a", f"{MANIFESTS}/b", f"{MANIFESTS}/c"]
    assert "P129i_is_subject_of" in session.params[0]["query"] and MANIFESTS in session.params[0]["query"]
    assert (tmp_path / "dl" / "getty-objects.csv").is_file()
    assert [r["id"] for r in rows] == ["img-a-0", "img-b-0", "img-c-0"]


def test_a_cached_listing_is_not_queried_again(tmp_path: Path) -> None:
    (tmp_path / "dl").mkdir(parents=True)
    (tmp_path / "dl" / "getty-objects.csv").write_text(_listing(["a"]), encoding="utf-8")
    provider, session = _provider(tmp_path, {"a": _object("a", CC0)})

    metadata_rows(provider)

    assert session.urls == [f"{MANIFESTS}/a"]


def test_cc0_canvases_become_rows_with_the_manifest_fields(tmp_path: Path) -> None:
    provider, _ = _provider(tmp_path, {"a": _object("a", CC0)})

    row, = metadata_rows(provider)

    assert row["license"] == License.CC0 and row["license_raw"] == CC0
    assert row["image_url"] == f"{IIIF}/img-a-0/full/!1024,1024/0/default.jpg"
    assert (row["width"], row["height"]) == (3246, 4257)
    assert row["title"] == "Four Armchairs & One Settee"
    assert row["creator"] == "Jacques-Jean-Baptiste Tilliard (French, 1723 - 1798)"
    assert row["description"] is None
    assert row["source_url"] == "https://www.getty.edu/art/collection/object/a"
    assert (row["object_id"], row["view"], row["is_additional_image"]) == ("obj-a", "Full Front", False)
    assert (row["accession_number"], row["object_date"]) == ("78.DA.99", "about 1735")
    assert row["medium"] == "Carved and gilded walnut"
    assert row["dimensions"] is None


def test_images_that_fit_are_requested_at_full_size(tmp_path: Path) -> None:
    manifest = _manifest("a", [_canvas("img-a-0", CC0, "Front", width=858, height=534)])
    provider, _ = _provider(tmp_path, {"a": manifest})

    assert metadata_rows(provider)[0]["image_url"] == f"{IIIF}/img-a-0/full/max/0/default.jpg"


def test_canvases_not_marked_open_content_are_dropped(tmp_path: Path) -> None:
    manifests = {"a": _object("a", NO_COPYRIGHT_US, CC0), "b": None}
    provider, _ = _provider(tmp_path, manifests, include_additional_images=True)

    rows = metadata_rows(provider)

    assert [(r["id"], r["is_additional_image"], r["view"]) for r in rows] == [("img-a-1", True, "Verso")]


def test_only_the_first_canvas_is_kept_unless_additional_images_are_enabled(tmp_path: Path) -> None:
    manifests = {"a": _object("a", CC0, CC0, NO_COPYRIGHT_US), "b": _object("b", NO_COPYRIGHT_US, CC0)}
    provider, _ = _provider(tmp_path, manifests)

    assert [r["id"] for r in metadata_rows(provider)] == ["img-a-0"]


def test_missing_and_withdrawn_manifests_are_skipped(tmp_path: Path) -> None:
    provider, session = _provider(tmp_path, {"a": None, "b": _object("b", CC0), "gone": None})

    rows = metadata_rows(provider)

    assert len(session.urls) == 4
    assert [r["id"] for r in rows] == ["img-b-0"]
