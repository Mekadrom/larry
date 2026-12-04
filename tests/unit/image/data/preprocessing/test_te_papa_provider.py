from pathlib import Path
from typing import Any

import pytest

from larry.image.config.preprocessing.image_dataset_configs import TePapaCachedDatasetConfig
from larry.image.data.preprocessing.image_dataset_providers import TePapaCachedDatasetProvider
from tests.helpers.common import metadata_rows
from tests.helpers.image_providers import FakeResponse, FakeSession, api_provider

API = "https://data.tepapa.govt.nz/collection"


def _media(media_id: int, title: str = "No Known Copyright Restrictions", allows: bool = True) -> dict[str, Any]:
    return {
        "id": media_id, "type": "ImageObject", "width": 4000, "height": 3000,
        "previewUrl": f"https://media.tepapa.govt.nz/collection/{media_id}/preview",
        "rights": {"title": title, "allowsDownload": allows},
    }


def _object(object_id: int, *media: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "id": str(object_id), "type": "Object", "collection": "Photography", "title": f"Street scene {object_id}",
        "caption": f"Street scene {object_id}, by A. Photographer. Te Papa (A.{object_id})",
        "production": [{"title": "A. Photographer; photographer", "contributor": {"title": "A. Photographer"}}],
        "depicts": [{"title": "Streets"}], "refersTo": [{"title": "Towns"}],
        "isTypeOf": [{"title": "gelatin silver negatives"}],
        "hasRepresentation": list(media), **extra,
    }


def _response(status: int, results: list[dict[str, Any]] | None = None, location: str | None = None) -> FakeResponse:
    headers = {"Location": location} if location else {}
    return FakeResponse({"results": results or []}, status, headers, url=f"{API}?key=secret")


def _provider(
        tmp_path: Path, pages: list[FakeResponse], **overrides: Any,
) -> tuple[TePapaCachedDatasetProvider, FakeSession]:
    return api_provider(
        TePapaCachedDatasetProvider, TePapaCachedDatasetConfig, tmp_path, pages, download_dir="", api_key=True,
        **overrides,
    )


def _scrolled(tmp_path: Path, *records: dict[str, Any], **overrides: Any) -> list[dict[str, Any]]:
    provider, _ = _provider(tmp_path, [_response(303, list(records)), _response(204)], **overrides)
    return metadata_rows(provider)


def test_the_scroll_is_followed_until_it_runs_out(tmp_path: Path) -> None:
    provider, session = _provider(tmp_path, [
        _response(303, [_object(1, _media(10))], "/scroll/abc?duration=5"),
        _response(303, [_object(2, _media(20))], "/scroll/def?duration=5"),
        _response(204),
    ])

    assert [r["id"] for r in metadata_rows(provider)] == ["10", "20"]
    (method, url, first), *rest = session.calls
    assert (method, url) == ("POST", f"{API}/search/_scroll")
    assert first["allow_redirects"] is False and first["headers"]["x-api-key"] == "secret"
    assert 'hasRepresentation.rights.title:"CC BY 4.0"' in first["params"]["q"]
    assert [u for _, u, _ in rest] == [f"{API}/scroll/abc?duration=5", f"{API}/scroll/def?duration=5"]


def test_only_downloadable_images_with_an_allowed_license_are_kept(tmp_path: Path) -> None:
    record = _object(
        1, _media(10), _media(11, "CC BY-NC-ND 4.0"), _media(12, "CC BY 4.0"), _media(13, allows=False),
    )
    rows = _scrolled(tmp_path, record)

    assert [(r["id"], r["license"], r["license_raw"]) for r in rows] == [
        ("10", "PD", "No Known Copyright Restrictions"), ("12", "CC-BY", "CC BY 4.0"),
    ]
    first = rows[0]
    assert first["source_url"] == "https://collections.tepapa.govt.nz/object/1"
    assert first["creator"] == "A. Photographer"
    assert first["credit_caption"].startswith("Street scene 1")
    assert first["categories"] == ["Streets", "Towns"]
    assert first["image_url"].endswith("/10/preview")


@pytest.mark.parametrize(("record", "reasons"), [
    (_object(1, _media(10), collection="TaongaMāori"), ["collection:TaongaMāori", "maori_subject"]),
    (_object(2, _media(20), collection="PacificCultures"), ["collection:PacificCultures"]),
    (_object(3, _media(30), title="Maori terraces"), ["maori_subject"]),
    (_object(4, _media(40), caption="Group at the marae, Ōtaki"), ["maori_subject"]),
    (_object(5, _media(50), refersTo=[{"title": "Māori people"}]), ["maori_subject"]),
    (_object(6, _media(60), description="A carved waka prow."), ["maori_subject"]),
    (_object(7, _media(70), title="Photos of Type Tert. fossils"), ["specimen"]),
    (_object(8, _media(80), refersTo=[{"title": "Herbarium specimens"}]), ["specimen"]),
])
def test_taonga_maori_subjects_and_specimens_are_kept_but_excluded_from_generation(
        tmp_path: Path, record: dict[str, Any], reasons: list[str],
) -> None:
    if record["collection"] == "TaongaMāori":
        record["title"] = "Hei tiki"
    rows = {r["id"]: r for r in _scrolled(tmp_path, record, _object(9, _media(90)))}

    flagged, plain = rows[str(record["hasRepresentation"][0]["id"])], rows["90"]
    assert (flagged["generation_excluded"], flagged["generation_exclusion_reasons"]) == (True, reasons)
    assert (plain["generation_excluded"], plain["generation_exclusion_reasons"]) == (False, [])


def test_hard_excluded_collections_are_still_dropped(tmp_path: Path) -> None:
    record = _object(1, _media(10), collection="History")
    rows = _scrolled(tmp_path, record, _object(9, _media(90)), excluded_collections=["History"])

    assert [r["id"] for r in rows] == ["90"]


def test_subject_terms_match_whole_words_only(tmp_path: Path) -> None:
    record = _object(1, _media(10), title="Papakura railway station, Waikanae")
    rows = _scrolled(tmp_path, record)
    assert [(r["id"], r["generation_excluded"]) for r in rows] == [("10", False)]


def test_a_failed_scroll_never_reports_the_key(tmp_path: Path) -> None:
    provider, _ = _provider(tmp_path, [_response(403)] * 3, max_retries=1)

    with pytest.raises(RuntimeError) as raised:
        provider.load_secondary_data()

    assert "secret" not in str(raised.value)
    assert "status 403" in str(raised.value)


def test_multi_page_objects_contribute_only_their_first_images(tmp_path: Path) -> None:
    diary = _object(1, *[_media(100 + i) for i in range(10)], _media(99, "CC BY-NC-ND 4.0"))
    assert [r["id"] for r in _scrolled(tmp_path, diary, max_images_per_object=3)] == ["100", "101", "102"]


def test_the_image_cap_can_be_lifted(tmp_path: Path) -> None:
    diary = _object(1, *[_media(100 + i) for i in range(6)])
    assert len(_scrolled(tmp_path, diary, max_images_per_object=None)) == 6
