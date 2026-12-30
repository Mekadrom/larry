from pathlib import Path
from typing import Any

import pytest

from larry.common.data.licenses import License
from larry.image.config.preprocessing.image_dataset_configs import ParisMuseesCachedDatasetConfig
from larry.image.data.preprocessing.image_dataset_providers import ParisMuseesCachedDatasetProvider
from tests.helpers.common import metadata_rows
from tests.helpers.image_providers import FakeResponse, FakeSession, api_provider

FILES = "https://www.parismuseescollections.paris.fr/sites/default/files/atoms/images/BAL"


def _image(mid: int, free: bool = True) -> dict[str, Any]:
    return {"entity": {
        "mid": mid, "fieldImageLibre": free, "publicUrl": f"{FILES}/{mid}.jpg" if free else None,
        "fieldImageDroits": "CC0 Paris Musées / Maison de Balzac" if free else "Paris Musées / Maison de Balzac",
    }}


def _artwork(nid: int, *images: dict[str, Any]) -> dict[str, Any]:
    return {
        "nid": nid, "title": "Balzac de profil &amp; droit",
        "absolutePath": f"https://www.parismuseescollections.paris.fr/node/{nid}",
        "fieldOeuvreNumInventaire": "BAL 75", "fieldMusee": {"entity": {"entityLabel": "Maison de Balzac"}},
        "fieldOeuvreTypesObjet": [{"entity": {"entityLabel": "Sculpture"}}, {"entity": None}],
        "fieldVisuels": list(images),
    }


def _provider(
        tmp_path: Path, pages: list[Any], **overrides: Any,
) -> tuple[ParisMuseesCachedDatasetProvider, FakeSession]:
    responses = [p if isinstance(p, FakeResponse) else FakeResponse({"data": {"nodeQuery": p}}) for p in pages]
    return api_provider(
        ParisMuseesCachedDatasetProvider, ParisMuseesCachedDatasetConfig, tmp_path, responses,
        api_key=True, nids_per_unit=100, page_size=2, **overrides,
    )


def _queries(session: FakeSession) -> list[str]:
    return [kwargs["json"]["query"] for _, _, kwargs in session.calls]


def test_units_are_nid_ranges_up_to_the_highest_artwork(tmp_path: Path) -> None:
    provider, session = _provider(tmp_path, [{"entities": [{"nid": 250}]}])

    assert list(provider.units()) == ["nids_00000000", "nids_00000100", "nids_00000200"]
    query = _queries(session)[0]
    assert "direction: DESC" in query and 'value: "oeuvre"' in query and "field_image_libre" not in query
    assert session.calls[0][2]["headers"] == {"auth-token": "secret"}


def test_a_unit_pages_through_free_artworks_in_its_nid_range(tmp_path: Path) -> None:
    pages = [
        {"entities": [_artwork(101, _image(1)), _artwork(102, _image(2))]},
        {"entities": [_artwork(150, _image(3))]},
    ]
    provider, session = _provider(tmp_path, pages)

    rows = list(provider.rows("nids_00000100"))

    queries = _queries(session)
    assert [r["id"] for r in rows] == ["1", "2", "3"]
    assert "offset: 0" in queries[0] and "offset: 2" in queries[1] and len(queries) == 2
    assert 'value: "100", operator: GREATER_THAN_OR_EQUAL' in queries[0]
    assert 'value: "200", operator: SMALLER_THAN' in queries[0]
    assert 'field_visuels.entity.field_image_libre", value: "1"' in queries[0] and "direction: ASC" in queries[0]


def test_the_first_free_image_becomes_a_cc0_row_with_the_artwork_fields(tmp_path: Path) -> None:
    pages = [{"entities": [_artwork(101, _image(1, free=False), _image(2), _image(3))]}]
    provider, _ = _provider(tmp_path, pages)

    row, = provider.rows("nids_00000100")

    assert row["license"] == License.CC0 and row["license_raw"] == "CC0 Paris Musées / Maison de Balzac"
    assert row["image_url"] == f"{FILES}/2.jpg" and row["id"] == "2"
    assert (row["title"], row["text_language"], row["description"]) == ("Balzac de profil & droit", "fr", None)
    assert row["source_url"] == "https://www.parismuseescollections.paris.fr/node/101"
    assert (row["object_id"], row["inventory_number"], row["museum"]) == (101, "BAL 75", "Maison de Balzac")
    assert row["object_types"] == ["Sculpture"] and row["is_additional_image"] is False


def test_additional_free_images_become_rows_when_enabled(tmp_path: Path) -> None:
    pages = [
        {"entities": [_artwork(101, _image(1), _image(2, free=False), _image(3)), _artwork(102, _image(4, False))]},
        {"entities": []},
    ]
    provider, _ = _provider(tmp_path, pages, include_additional_images=True)

    rows = list(provider.rows("nids_00000100"))

    assert [(r["id"], r["is_additional_image"]) for r in rows] == [("1", False), ("3", True)]


def test_a_403_stops_the_download_without_retrying(tmp_path: Path) -> None:
    provider, session = _provider(tmp_path, [FakeResponse("forbidden.", 403)])

    with pytest.raises(RuntimeError, match="403"):
        list(provider.rows("nids_00000100"))

    assert len(session.calls) == 1


def test_a_failing_page_is_refetched_one_record_at_a_time_and_bad_records_are_skipped(tmp_path: Path) -> None:
    error = FakeResponse({"errors": [{"message": "boom"}], "data": {"nodeQuery": None}})
    pages = [error, {"entities": [_artwork(101, _image(1))]}, error, {"entities": []}]
    provider, session = _provider(tmp_path, pages)

    rows = list(provider.rows("nids_00000100"))

    queries = _queries(session)
    assert [r["id"] for r in rows] == ["1"]
    assert "limit: 2, offset: 0" in queries[0]
    assert "limit: 1, offset: 0" in queries[1] and "limit: 1, offset: 1" in queries[2]
    assert "limit: 2, offset: 2" in queries[3] and len(queries) == 4


def test_errors_returned_alongside_data_keep_the_data(tmp_path: Path) -> None:
    partial = FakeResponse({"errors": [{"message": "one field"}], "data": {"nodeQuery": {
        "entities": [None, _artwork(101, _image(1))],
    }}})
    provider, session = _provider(tmp_path, [partial, {"entities": []}])

    assert [r["id"] for r in provider.rows("nids_00000100")] == ["1"]
    assert len(session.calls) == 2


def test_a_record_page_that_runs_out_stops_the_unit(tmp_path: Path) -> None:
    error = FakeResponse({"errors": [{"message": "boom"}]})
    provider, session = _provider(tmp_path, [error, {"entities": [_artwork(101, _image(1))]}, {"entities": []}])

    assert [r["id"] for r in provider.rows("nids_00000100")] == ["1"]
    assert len(session.calls) == 3


def test_metadata_is_written_from_every_unit(tmp_path: Path) -> None:
    pages = [{"entities": [{"nid": 150}]}, {"entities": [_artwork(101, _image(1))]}, {"entities": []}]
    provider, _ = _provider(tmp_path, pages)

    assert [r["id"] for r in metadata_rows(provider)] == ["1"]


def test_null_artworks_are_skipped_but_still_count_toward_a_full_page(tmp_path: Path) -> None:
    pages = [{"entities": [None, _artwork(101, _image(1))]}, {"entities": [_artwork(102, _image(2))]}]
    provider, session = _provider(tmp_path, pages)

    assert [r["id"] for r in provider.rows("nids_00000100")] == ["1", "2"]
    assert len(session.calls) == 2
