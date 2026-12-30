import csv
import dataclasses
import functools
import gzip
import hashlib
import html
import json
import re
import shutil
import subprocess
import tarfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Any, ClassVar
from urllib.parse import parse_qs, quote, urlparse

import duckdb
import pyarrow as pa

from larry.common.data.cached_dataset_providers import MediaCachedDatasetProvider
from larry.common.data.downloaders import SingleFileDownloader
from larry.common.data.licenses import License
from larry.common.data.metadata_dataset_providers import (
    FilteredMetadataCachedDatasetProvider,
    PagedApiCachedDatasetProvider,
)
from larry.common.data.term_matching import TermMatcher
from larry.image.config.preprocessing.image_dataset_configs import (
    ArtInstituteOfChicagoCachedDatasetConfig,
    EuropeanaCachedDatasetConfig,
    FinnishNationalGalleryCachedDatasetConfig,
    GettyMuseumCachedDatasetConfig,
    GoogleDOCCIMediaCachedDatasetConfig,
    MetMuseumCachedDatasetConfig,
    NASAImageLibraryCachedDatasetConfig,
    NationalGalleryOfArtCachedDatasetConfig,
    ParisMuseesCachedDatasetConfig,
    RijksmuseumCachedDatasetConfig,
    SmithsonianOpenAccessCachedDatasetConfig,
    SMKCachedDatasetConfig,
    TePapaCachedDatasetConfig,
    WikimediaCommonsCachedDatasetConfig,
)
from larry.image.data.preprocessing.image_urls import IIIFImageUrls, SmithsonianIdsUrls, WikimediaThumbnailUrls

TAG = re.compile(r"<[^>]+>")


def clean_text(text: str | None) -> str | None:
    if text is None:
        return None

    cleaned = " ".join(TAG.sub("", html.unescape(text)).split())
    return cleaned or None


@dataclasses.dataclass(frozen=True)
class LanguageText:
    text: str | None = None
    language: str | None = None


@dataclasses.dataclass(frozen=True)
class DateWindow:
    NAME_FORMAT: ClassVar[str] = "%Y%m%dT%H%M%SZ"
    OAI_FORMAT: ClassVar[str] = "%Y-%m-%dT%H:%M:%SZ"

    start: datetime
    end: datetime

    @classmethod
    def month(cls, year: int, month: int) -> DateWindow:
        start = datetime(year, month, 1, tzinfo=UTC)
        following = datetime(year + month // 12, month % 12 + 1, 1, tzinfo=UTC)
        return cls(start=start, end=following - timedelta(seconds=1))

    @classmethod
    def parse(cls, name: str) -> DateWindow:
        start, end = (datetime.strptime(part, cls.NAME_FORMAT).replace(tzinfo=UTC) for part in name.split("_"))
        return cls(start=start, end=end)

    @property
    def name(self) -> str:
        return f"{self.start.strftime(self.NAME_FORMAT)}_{self.end.strftime(self.NAME_FORMAT)}"

    def oai_params(self) -> dict[str, str]:
        return {"from": self.start.strftime(self.OAI_FORMAT), "until": self.end.strftime(self.OAI_FORMAT)}

    def halves(self) -> list[DateWindow]:
        seconds = int((self.end - self.start).total_seconds())
        if seconds < 1:
            return []

        middle = self.start + timedelta(seconds=seconds // 2)
        return [DateWindow(start=self.start, end=middle), DateWindow(start=middle + timedelta(seconds=1), end=self.end)]


IMAGE_FIELDS = [
    pa.field("image_url", pa.string()),
    pa.field("width", pa.int32()),
    pa.field("height", pa.int32()),
]


class GoogleDOCCIMediaCachedDatasetProvider(MediaCachedDatasetProvider[GoogleDOCCIMediaCachedDatasetConfig]):
    """Override for ``MediaCachedDatasetProvider`` to provide the google docci dataset as if it was an HF dataset.

    This in conjunction with the ``GoogleDOCCIMediaCachedDatasetConfig`` completely replaces the arbitrary python code
    execution required to load the original google/docci dataset straight from huggingface.
    """

    @property
    def load_input_data_files(self) -> Mapping[str, str]:
        """Returns the descriptions file, which is jsonlines, to start as the raw dataset."""
        return {"train": str(self.download_extract_cache_dir / self.config.descriptions_file)}


class WikimediaCommonsCachedDatasetProvider(FilteredMetadataCachedDatasetProvider[WikimediaCommonsCachedDatasetConfig]):
    LICENSES: ClassVar[dict[str, License]] = {"Q6938433": License.CC0}
    COPYRIGHT_STATUSES: ClassVar[dict[str, License]] = {"Q19652": License.PUBLIC_DOMAIN}
    US_GOVERNMENT_DETERMINATION = "Q60671452"
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("page_id", pa.int64()),
        pa.field("mime_type", pa.string()),
        pa.field("source_ids", pa.list_(pa.string())),
        pa.field("depicts_ids", pa.list_(pa.string())),
        pa.field("captions", pa.string()),
    ]

    def __init__(self, config: WikimediaCommonsCachedDatasetConfig) -> None:
        super().__init__(config)
        self.require_canonical_licenses(config.licenses, self.LICENSES)
        self.require_canonical_licenses(config.copyright_statuses, self.COPYRIGHT_STATUSES)

        self.urls = WikimediaThumbnailUrls(config.upload_url, config.thumbnail_width)
        self.markers = [f'"{q}"'.encode() for q in (*config.licenses, *config.copyright_statuses)]

    @property
    def mediainfo_path(self) -> Path:
        return self.download_extract_cache_dir / self.config.mediainfo_file

    def open_mediainfo(self) -> IO[bytes] | gzip.GzipFile:
        if shutil.which("pigz"):
            process = subprocess.Popen(["pigz", "-dc", str(self.mediainfo_path)], stdout=subprocess.PIPE)
            assert process.stdout is not None
            return process.stdout

        return gzip.open(self.mediainfo_path, "rb")

    def candidate_entities(self, stream: Iterable[bytes]) -> Iterator[dict[str, Any]]:
        for line in stream:
            if not any(marker in line for marker in self.markers):
                continue

            line = line.strip().rstrip(b",")
            if line.startswith(b"{"):
                yield json.loads(line)

    @staticmethod
    def values(entity: dict[str, Any], prop: str) -> list[Any]:
        found = []
        for statement in entity.get("statements", {}).get(prop, []):
            datavalue = statement.get("mainsnak", {}).get("datavalue")
            if datavalue is None:
                continue

            value = datavalue["value"]
            if isinstance(value, dict) and "id" in value:
                found.append(value["id"])
            elif isinstance(value, dict) and "amount" in value:
                found.append(float(value["amount"]))
            else:
                found.append(value)

        return found

    @staticmethod
    def qualifier_values(entity: dict[str, Any], prop: str, qualifier: str) -> list[str]:
        found = []
        for statement in entity.get("statements", {}).get(prop, []):
            for snak in statement.get("qualifiers", {}).get(qualifier, []):
                value = snak.get("datavalue", {}).get("value")
                if isinstance(value, dict) and "id" in value:
                    found.append(value["id"])
                elif isinstance(value, str):
                    found.append(value)

        return found

    def creators(self, entity: dict[str, Any]) -> list[str]:
        return [
            *(str(v) for v in self.values(entity, "P170")),
            *self.qualifier_values(entity, "P170", "P2093"),
            *self.qualifier_values(entity, "P170", "P4174"),
        ]

    def license(self, licenses: list[str], statuses: list[str], determinations: list[str]) -> License | None:
        for q in licenses:
            if q in self.config.licenses:
                return self.LICENSES[q]

        for q in statuses:
            if q in self.config.copyright_statuses:
                if self.US_GOVERNMENT_DETERMINATION in determinations:
                    return License.US_GOVERNMENT

                return self.COPYRIGHT_STATUSES[q]

        return None

    def record(self, entity: dict[str, Any]) -> dict[str, Any] | None:
        licenses = self.values(entity, "P275")
        statuses = self.values(entity, "P6216")
        determinations = self.qualifier_values(entity, "P6216", "P459")
        lcns = self.license(licenses, statuses, determinations)
        if lcns is None:
            return None

        mime_types = self.values(entity, "P1163")
        mime_type = mime_types[0] if mime_types else None
        if mime_type not in self.config.mime_types:
            return None

        widths, heights = self.values(entity, "P2049"), self.values(entity, "P2048")
        width = int(widths[0]) if widths else None
        height = int(heights[0]) if heights else None
        if self.config.require_dimensions and (width is None or height is None):
            return None

        name = entity.get("title", "").removeprefix("File:").replace(" ", "_")
        labels = {language: label["value"] for language, label in entity.get("labels", {}).items()}
        creators = self.creators(entity)
        return {
            "id": entity["id"],
            "license": lcns,
            "license_raw": json.dumps({
                "licenses": licenses, "copyright_statuses": statuses, "copyright_determinations": determinations,
            }),
            "creator": "; ".join(creators) if creators else None,
            "source_url": f"{self.config.site_url}/File:{quote(name, safe=WikimediaThumbnailUrls.URL_SAFE)}",
            "title": name,
            "description": labels.get("en"),
            "image_url": self.urls.url(name, width, height),
            "width": width,
            "height": height,
            "page_id": entity.get("pageid"),
            "mime_type": mime_type,
            "source_ids": self.values(entity, "P7482"),
            "depicts_ids": self.values(entity, "P180"),
            "captions": json.dumps(labels, ensure_ascii=False) if labels else None,
        }

    def units(self) -> Iterable[str]:
        return ["mediainfo"]

    def rows(self, unit: str) -> Iterator[dict[str, Any]]:
        with self.open_mediainfo() as stream:
            for entity in self.candidate_entities(stream):
                row = self.record(entity)
                if row is not None:
                    yield row


class SmithsonianOpenAccessCachedDatasetProvider(
    FilteredMetadataCachedDatasetProvider[SmithsonianOpenAccessCachedDatasetConfig]
):
    USAGES: ClassVar[dict[str, License]] = {"CC0": License.CC0}
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("record_id", pa.string()),
        pa.field("media_guid", pa.string()),
        pa.field("unit_code", pa.string()),
        pa.field("data_source", pa.string()),
        pa.field("media_type", pa.string()),
        pa.field("media_caption", pa.string()),
        pa.field("object_types", pa.list_(pa.string())),
        pa.field("texts", pa.list_(pa.struct([
            ("field", pa.string()), ("label", pa.string()), ("content", pa.string()),
        ]))),
        pa.field("freetext", pa.string()),
        pa.field("indexed_structured", pa.string()),
    ]

    def __init__(self, config: SmithsonianOpenAccessCachedDatasetConfig) -> None:
        super().__init__(config)
        self.require_canonical_licenses(config.usages, self.USAGES)

        self.urls = SmithsonianIdsUrls(config.ids_url, config.max_size)

    def relative_path(self, url: str) -> str:
        return url.strip().removeprefix(f"{self.config.bucket_url}/")

    def download_metadata(self, path: str) -> None:
        config = self.config.file_downloader_config(path)
        SingleFileDownloader(config, self.download_extract_cache_dir).ensure_downloaded()

    def read_index(self, path: str) -> list[str]:
        self.download_metadata(path)
        lines = (self.download_extract_cache_dir / path).read_text().splitlines()
        return [self.relative_path(line) for line in lines if line.strip()]

    def unit_of(self, path: str) -> str:
        return path.removeprefix(f"{self.config.metadata_prefix}/").split("/")[0]

    def selected(self, unit: str) -> bool:
        if unit in self.config.excluded_units:
            return False

        return self.config.units is None or unit in self.config.units

    def metadata_path_of(self, unit: str) -> str:
        return f"{self.config.metadata_prefix}/{unit}.txt"

    def units(self) -> Iterator[str]:
        for unit_index in self.read_index(self.config.index_file):
            if not self.selected(self.unit_of(unit_index)):
                continue

            for path in self.read_index(unit_index):
                yield path.removeprefix(f"{self.config.metadata_prefix}/").removesuffix(".txt")

    @staticmethod
    def dimensions(media: dict[str, Any]) -> tuple[int | None, int | None]:
        if media.get("width") and media.get("height"):
            return int(media["width"]), int(media["height"])

        for resource in media.get("resources", []):
            width, _, height = (resource.get("dimensions") or "").partition("x")
            if width.isdigit() and height.isdigit():
                return int(width), int(height)

        return None, None

    def description(self, freetext: dict[str, Any]) -> str | None:
        notes = [
            clean_text(n.get("content"))
            for n in freetext.get("notes", [])
            if n.get("label") in self.config.description_labels
        ]
        notes = [n for n in notes if n]
        return "\n\n".join(notes) if notes else None

    def texts(self, freetext: dict[str, Any]) -> list[dict[str, str | None]]:
        found = []
        for field, entries in freetext.items():
            for entry in entries if isinstance(entries, list) else []:
                content = clean_text(entry.get("content")) if isinstance(entry, dict) else None
                if content:
                    found.append({"field": field, "label": clean_text(entry.get("label")), "content": content})

        return found

    @staticmethod
    def creator(freetext: dict[str, Any]) -> str | None:
        names = [f"{n['label']}: {n['content']}" for n in freetext.get("name", []) if n.get("content")]
        return "; ".join(names) if names else None

    def records(self, entry: dict[str, Any]) -> Iterator[dict[str, Any]]:
        content = entry.get("content", {})
        descriptive = content.get("descriptiveNonRepeating", {})
        indexed = content.get("indexedStructured", {})
        freetext = content.get("freetext", {})
        for media in descriptive.get("online_media", {}).get("media", []):
            ids_id = media.get("idsId")
            usage = media.get("usage", {}).get("access")
            if ids_id is None or media.get("type") not in self.config.media_types or usage not in self.config.usages:
                continue

            width, height = self.dimensions(media)
            yield {
                "id": ids_id,
                "license": self.USAGES[usage],
                "license_raw": usage,
                "creator": self.creator(freetext),
                "source_url": descriptive.get("guid"),
                "title": clean_text(descriptive.get("title", {}).get("content")),
                "description": self.description(freetext),
                "image_url": self.urls.url(ids_id, width, height),
                "width": width,
                "height": height,
                "record_id": descriptive.get("record_ID"),
                "media_guid": media.get("guid"),
                "unit_code": descriptive.get("unit_code") or entry.get("unitCode"),
                "data_source": descriptive.get("data_source"),
                "media_type": media["type"],
                "media_caption": media.get("caption"),
                "object_types": indexed.get("object_type", []),
                "texts": self.texts(freetext),
                "freetext": json.dumps(freetext, ensure_ascii=False) if freetext else None,
                "indexed_structured": json.dumps(indexed, ensure_ascii=False) if indexed else None,
            }

    def rows(self, unit: str) -> Iterator[dict[str, Any]]:
        path = self.metadata_path_of(unit)
        self.download_metadata(path)
        with (self.download_extract_cache_dir / path).open("rb") as f:
            for line in f:
                if line.strip():
                    yield from self.records(json.loads(line))

    def shard_query(self, unit: str) -> str | None:
        where = self.config.unit_filters.get(unit.split("/")[0])
        if where is None:
            return None

        path = str(self.shard_path(unit)).replace("'", "''")
        return f"""
            SELECT * EXCLUDE (record_media_count) FROM (
                SELECT *, count(*) OVER (PARTITION BY record_id) AS record_media_count
                FROM read_parquet('{path}')
            ) WHERE {where}
        """

    def filtered_shard_tables(self, unit: str) -> Iterator[pa.Table]:
        query = self.shard_query(unit)
        if query is None:
            yield from super().shard_tables(unit)
            return

        yield self.conform(duckdb.sql(query).to_arrow_table())

    def with_text(self, table: pa.Table) -> pa.Table:
        freetexts = [json.loads(f) if f else {} for f in table.column("freetext").to_pylist()]
        columns = {
            "title": [clean_text(t) for t in table.column("title").to_pylist()],
            "description": [self.description(f) for f in freetexts],
            "texts": [self.texts(f) for f in freetexts],
        }
        for name, values in columns.items():
            field = self.schema.field(name)
            table = table.set_column(self.schema.get_field_index(name), field, pa.array(values, field.type))

        return table

    def shard_tables(self, unit: str) -> Iterator[pa.Table]:
        reason = self.config.generation_excluded_units.get(unit.split("/")[0])
        for table in self.filtered_shard_tables(unit):
            yield self.add_generation_exclusions(self.with_text(table), [reason] if reason else [])

    def after_shard(self, unit: str) -> None:
        if not self.config.keep_raw_metadata:
            (self.download_extract_cache_dir / self.metadata_path_of(unit)).unlink()


class ArtInstituteOfChicagoCachedDatasetProvider(
    FilteredMetadataCachedDatasetProvider[ArtInstituteOfChicagoCachedDatasetConfig]
):
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("artwork_id", pa.int64()),
        pa.field("is_alt_image", pa.bool_()),
        pa.field("artwork_type", pa.string()),
        pa.field("medium", pa.string()),
        pa.field("alt_text", pa.string()),
        pa.field("short_description", pa.string()),
        pa.field("date_display", pa.string()),
        pa.field("place_of_origin", pa.string()),
        pa.field("department", pa.string()),
        pa.field("classification_titles", pa.list_(pa.string())),
        pa.field("subject_titles", pa.list_(pa.string())),
        pa.field("term_titles", pa.list_(pa.string())),
    ]

    def __init__(self, config: ArtInstituteOfChicagoCachedDatasetConfig) -> None:
        super().__init__(config)
        self.urls = IIIFImageUrls(
            config.image_width, base_url=config.iiif_url, full_size=None, size_template="{size},"
        )

    @property
    def dump_path(self) -> Path:
        return self.download_extract_cache_dir / self.config.dump_file

    def units(self) -> Iterable[str]:
        return ["artworks"]

    def artworks(self) -> Iterator[dict[str, Any]]:
        with tarfile.open(self.dump_path, "r:bz2") as archive:
            for member in archive:
                if not member.isfile() or not member.name.startswith(self.config.artworks_prefix):
                    continue

                if not member.name.endswith(".json"):
                    continue

                handle = archive.extractfile(member)
                if handle is not None:
                    yield json.load(handle)

    def records(self, artwork: dict[str, Any]) -> Iterator[dict[str, Any]]:
        if not artwork.get("is_public_domain") or not artwork.get("image_id"):
            return

        thumbnail = artwork.get("thumbnail") or {}
        image_ids = [(artwork["image_id"], False)]
        if self.config.include_alt_images:
            image_ids += [(i, True) for i in artwork.get("alt_image_ids") or []]

        for image_id, is_alt in image_ids:
            width = None if is_alt else thumbnail.get("width")
            height = None if is_alt else thumbnail.get("height")
            if width is not None and width < self.config.image_width:
                continue

            yield {
                "id": image_id,
                "license": License.PUBLIC_DOMAIN,
                "license_raw": "is_public_domain",
                "creator": artwork.get("artist_display"),
                "source_url": f"{self.config.site_url}/{artwork['id']}",
                "title": artwork.get("title"),
                "description": clean_text(artwork.get("description")),
                "image_url": self.urls.url(image_id, width, height),
                "width": width,
                "height": height,
                "artwork_id": artwork["id"],
                "is_alt_image": is_alt,
                "artwork_type": artwork.get("artwork_type_title"),
                "medium": artwork.get("medium_display"),
                "alt_text": None if is_alt else thumbnail.get("alt_text"),
                "short_description": clean_text(artwork.get("short_description")),
                "date_display": artwork.get("date_display"),
                "place_of_origin": artwork.get("place_of_origin"),
                "department": artwork.get("department_title"),
                "classification_titles": artwork.get("classification_titles") or [],
                "subject_titles": artwork.get("subject_titles") or [],
                "term_titles": artwork.get("term_titles") or [],
            }

    def rows(self, unit: str) -> Iterator[dict[str, Any]]:
        for artwork in self.artworks():
            yield from self.records(artwork)


class TePapaCachedDatasetProvider(PagedApiCachedDatasetProvider[TePapaCachedDatasetConfig]):
    LICENSES: ClassVar[dict[str, License]] = {
        "No Known Copyright Restrictions": License.PUBLIC_DOMAIN,
        "CC BY 4.0": License.CC_BY,
        "CC 0": License.CC0,
    }
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("object_id", pa.int64()),
        pa.field("collection", pa.string()),
        pa.field("credit_caption", pa.string()),
        pa.field("credit_line", pa.string()),
        pa.field("made_of", pa.string()),
        pa.field("categories", pa.list_(pa.string())),
        pa.field("object_types", pa.list_(pa.string())),
        pa.field("production", pa.list_(pa.string())),
    ]

    def __init__(self, config: TePapaCachedDatasetConfig) -> None:
        super().__init__(config)
        self.require_canonical_licenses(config.licenses, self.LICENSES)
        self.generation_terms = {reason: TermMatcher(terms) for reason, terms in config.generation_excluded_terms.items()}

    @property
    def query(self) -> str:
        licenses = " OR ".join(f'hasRepresentation.rights.title:"{title}"' for title in self.config.licenses)
        return f"type:Object AND ({licenses})"

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        headers = {"x-api-key": self.api_key or "", "Accept": "application/json"}
        if cursor is None:
            response = self.session.post(
                f"{self.config.api_url}/search/_scroll",
                params={
                    "q": self.query,
                    "size": self.config.page_size,
                    "duration": self.config.scroll_minutes,
                    "fields": ",".join(self.config.fields),
                },
                headers=headers,
                allow_redirects=False,
                timeout=self.config.request_timeout,
            )
        else:
            response = self.session.get(
                cursor, headers=headers, allow_redirects=False, timeout=self.config.request_timeout
            )

        if response.status_code == 204:
            return [], None

        response.raise_for_status()
        location = response.headers.get("Location")
        records = response.json().get("results", [])
        return records, self.scroll_url(location) if location and records else None

    def scroll_url(self, location: str) -> str:
        if location.startswith(("http://", "https://")):
            return location

        return f"{self.config.api_url.rstrip('/')}/{location.lstrip('/')}"

    @staticmethod
    def titles(entries: Any) -> list[str]:
        return [e["title"] for e in entries or [] if isinstance(e, dict) and e.get("title")]

    def generation_exclusion_reasons(self, record: dict[str, Any]) -> list[str]:
        reasons = []
        collection = record.get("collection")
        if collection in self.config.generation_excluded_collections:
            reasons.append(f"collection:{collection}")

        texts = [record.get("title"), record.get("description"), record.get("caption")]
        texts += self.titles(record.get("depicts")) + self.titles(record.get("refersTo"))
        reasons += [reason for reason, matcher in self.generation_terms.items() if matcher.matches(texts)]
        return reasons

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        if record.get("type") != "Object" or record.get("collection") in self.config.excluded_collections:
            return

        reasons = self.generation_exclusion_reasons(record)
        production = record.get("production") or []
        creators = [p["contributor"]["title"] for p in production if (p.get("contributor") or {}).get("title")]
        usable = [
            media for media in record.get("hasRepresentation") or []
            if media.get("type") == "ImageObject"
            and (media.get("rights") or {}).get("title") in self.config.licenses
            and (media.get("rights") or {}).get("allowsDownload")
            and media.get("previewUrl")
        ]
        for media in usable[:self.config.max_images_per_object]:
            rights = media["rights"]

            yield {
                "id": str(media["id"]),
                "generation_exclusion_reasons": list(reasons),
                "license": self.LICENSES[rights["title"]],
                "license_raw": rights["title"],
                "creator": "; ".join(dict.fromkeys(creators)) or None,
                "source_url": f"{self.config.site_url}/{record['id']}",
                "title": clean_text(record.get("title")),
                "description": clean_text(record.get("description")),
                "image_url": media["previewUrl"],
                "width": media.get("width"),
                "height": media.get("height"),
                "object_id": int(record["id"]),
                "collection": record.get("collection"),
                "credit_caption": clean_text(record.get("caption")),
                "credit_line": clean_text(record.get("creditLine")),
                "made_of": clean_text(record.get("isMadeOfSummary")),
                "categories": list(dict.fromkeys(
                    self.titles(record.get("depicts")) + self.titles(record.get("refersTo"))
                )),
                "object_types": self.titles(record.get("isTypeOf")),
                "production": self.titles(production),
            }


class NASAImageLibraryCachedDatasetProvider(PagedApiCachedDatasetProvider[NASAImageLibraryCachedDatasetConfig]):
    LICENSE_RAW = "NASA media usage guidelines"
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("center", pa.string()),
        pa.field("date_created", pa.string()),
        pa.field("keywords", pa.list_(pa.string())),
        pa.field("photographer", pa.string()),
        pa.field("secondary_creator", pa.string()),
        pa.field("location", pa.string()),
    ]

    def __init__(self, config: NASAImageLibraryCachedDatasetConfig) -> None:
        super().__init__(config)
        self.excluded_terms = TermMatcher(config.excluded_terms)

    @staticmethod
    def unit_name(start: int, end: int, center: str | None = None) -> str:
        years = f"{start}_{end}"
        return years if center is None else f"{years}/{center}"

    @staticmethod
    def parse_unit(unit: str) -> dict[str, Any]:
        years, _, center = unit.partition("/")
        start, end = years.split("_")
        return {"year_start": int(start), "year_end": int(end), **({"center": center} if center else {})}

    def search_params(self, unit: str, page: int, page_size: int) -> dict[str, Any]:
        return {"media_type": "image", "page": page, "page_size": page_size, **self.parse_unit(unit)}

    def unit_size(self, unit: str) -> int:
        response = self.get_json(f"{self.config.api_url}/search", self.search_params(unit, 1, 1))
        return int(response["collection"]["metadata"]["total_hits"])

    def split_unit(self, unit: str) -> list[str]:
        if "/" in unit:
            return []

        bounds = self.parse_unit(unit)
        split = [self.unit_name(bounds["year_start"], bounds["year_end"], c) for c in self.config.split_centers]
        total, covered = self.sized(unit), sum(self.sized(u) for u in split)
        if covered < total:
            self.log.warning(f"{unit}: {total - covered} of {total} images are under centers not in split_centers")

        return split

    def period_units(self, start: int, end: int) -> list[str]:
        if self.config.centers is not None:
            return [self.unit_name(start, end, c) for c in self.config.centers]

        return list(self.bounded_units(self.unit_name(start, end), self.config.max_results_per_query))

    def units(self) -> Iterator[str]:
        yield from self.period_units(1, self.config.first_year - 1)
        for year in range(self.config.first_year, self.config.last_year + 1):
            yield from self.period_units(year, year)

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        page = int(cursor or 1)
        params = self.search_params(unit, page, self.config.page_size)
        collection = self.get_json(f"{self.config.api_url}/search", params)["collection"]
        has_next = any(link.get("rel") == "next" for link in collection.get("links", []))
        last_page = self.config.max_results_per_query // self.config.page_size
        return collection.get("items", []), str(page + 1) if has_next and page < last_page else None

    @staticmethod
    def as_list(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]

        return [str(v) for v in value or []]

    @staticmethod
    def variants(urls: Iterable[str]) -> dict[str, str]:
        found = {}
        for url in urls:
            stem, _, extension = url.rpartition(".")
            if extension.lower() in ("jpg", "jpeg") and "~" in stem:
                found.setdefault(stem.rpartition("~")[2], url.replace("http://", "https://", 1))

        return found

    def listed_assets(self, nasa_id: str) -> list[str]:
        url = f"{self.config.asset_url}/{quote(nasa_id, safe='')}/collection.json"
        return self.call(lambda: self.get_json(url))

    def image_url(self, nasa_id: str, links: list[dict[str, Any]]) -> str | None:
        variants = self.variants(link.get("href", "") for link in links if link.get("render") == "image")
        preferred = self.config.size_preference[:2]
        if self.config.resolve_asset_sizes and not any(name in variants for name in preferred):
            variants = self.variants(self.listed_assets(nasa_id)) or variants

        return next((variants[name] for name in self.config.size_preference if name in variants), None)

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        data = (record.get("data") or [{}])[0]
        if data.get("media_type") != "image" or not data.get("nasa_id"):
            return

        keywords = self.as_list(data.get("keywords"))
        texts = [data.get("title"), data.get("description"), data.get("photographer"), data.get("secondary_creator")]
        if self.excluded_terms.matches(texts + keywords):
            return

        links = record.get("links") or []
        nasa_id = data["nasa_id"]
        image_url = self.image_url(nasa_id, links)
        if image_url is None:
            return

        canonical = next((li for li in links if li.get("rel") == "canonical"), {})
        yield {
            "id": nasa_id,
            "license": License.US_GOVERNMENT,
            "license_raw": self.LICENSE_RAW,
            "creator": data.get("secondary_creator") or data.get("photographer") or data.get("center"),
            "source_url": f"{self.config.site_url}/{quote(nasa_id, safe='')}",
            "title": clean_text(data.get("title")),
            "description": clean_text(data.get("description") or data.get("description_508")),
            "image_url": image_url,
            "width": canonical.get("width"),
            "height": canonical.get("height"),
            "center": data.get("center"),
            "date_created": data.get("date_created"),
            "keywords": keywords,
            "photographer": data.get("photographer"),
            "secondary_creator": data.get("secondary_creator"),
            "location": data.get("location"),
        }


class EuropeanaCachedDatasetProvider(PagedApiCachedDatasetProvider[EuropeanaCachedDatasetConfig]):
    LICENSES: ClassVar[dict[str, License]] = {
        "http://creativecommons.org/publicdomain/zero/1.0/": License.CC0,
        "http://creativecommons.org/publicdomain/mark/1.0/": License.PUBLIC_DOMAIN,
    }
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("text_language", pa.string()),
        pa.field("data_provider", pa.string()),
        pa.field("aggregator", pa.string()),
        pa.field("country", pa.string()),
        pa.field("dataset_name", pa.string()),
        pa.field("subjects", pa.list_(pa.string())),
        pa.field("types", pa.list_(pa.string())),
    ]

    def __init__(self, config: EuropeanaCachedDatasetConfig) -> None:
        super().__init__(config)
        self.require_canonical_licenses(config.rights, self.LICENSES)
        self.unit_providers: dict[str, str] = {}
        self.provider_reasons = {
            provider: [reason for reason, names in config.generation_excluded_providers.items() if provider in names]
            for names in config.generation_excluded_providers.values()
            for provider in names
        }

    @staticmethod
    def unit_name(provider: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", provider.lower()).strip("_")[:60]
        return f"{slug}-{hashlib.md5(provider.encode('utf-8')).hexdigest()[:8]}"

    @staticmethod
    def quoted(value: str) -> str:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    def filters(self) -> list[tuple[str, str]]:
        filters = [("qf", "TYPE:IMAGE")]
        filters += [("qf", f"RIGHTS:{self.quoted(right)}") for right in self.config.rights]
        filters += [("qf", f"IMAGE_SIZE:{size}") for size in self.config.image_sizes]
        return filters

    def search(self, params: list[tuple[str, str]]) -> Any:
        base = [("wskey", self.api_key or ""), ("query", "*"), ("media", "true"), *self.filters()]
        return self.get_json(f"{self.config.api_url}/search.json", base + params)

    def selected(self, provider: str) -> bool:
        if provider in self.config.excluded_providers:
            return False

        return self.config.providers is None or provider in self.config.providers

    def units(self) -> Iterator[str]:
        response = self.call(lambda: self.search([
            ("rows", "0"), ("profile", "facets"), ("facet", "DATA_PROVIDER"),
            ("f.DATA_PROVIDER.facet.limit", str(self.config.max_provider_facets)),
        ]))
        fields = next((f["fields"] for f in response.get("facets", []) if f["name"] == "DATA_PROVIDER"), [])
        if len(fields) >= self.config.max_provider_facets:
            raise ValueError(f"{len(fields)} data providers reached max_provider_facets; raise it to list them all")

        for field in fields:
            provider = field["label"]
            if self.selected(provider):
                unit = self.unit_name(provider)
                self.unit_providers[unit] = provider
                yield unit

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        response = self.search([
            ("qf", f"DATA_PROVIDER:{self.quoted(self.unit_providers[unit])}"),
            ("rows", str(self.config.page_size)),
            ("profile", "rich"),
            ("cursor", cursor or "*"),
        ])
        items = response.get("items") or []
        return items, response.get("nextCursor") if items else None

    @staticmethod
    def original(values: Mapping[str, list[str]] | None, language: str | None) -> list[str]:
        if not values:
            return []

        for key in (language, "def"):
            if key is not None and values.get(key):
                return [v for v in dict.fromkeys(values[key]) if v and not v.startswith(("http://", "https://"))]

        return []

    @staticmethod
    def first(values: list[str] | None) -> str | None:
        return values[0] if values else None

    def image_url(self, record: dict[str, Any]) -> str | None:
        shown_by = self.first(record.get("edmIsShownBy"))
        if shown_by is not None:
            return shown_by

        preview = self.first(record.get("edmPreview"))
        if preview is None:
            return None

        return self.first(parse_qs(urlparse(preview).query).get("uri"))

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        rights = self.first(record.get("rights"))
        image_url = self.image_url(record)
        provider = self.first(record.get("dataProvider"))
        if rights not in self.config.rights or image_url is None or provider is None:
            return

        language = self.first(record.get("language"))
        titles = self.original(record.get("dcTitleLangAware"), language)
        descriptions = self.original(record.get("dcDescriptionLangAware"), language)
        creators = self.original(record.get("dcCreatorLangAware"), language)
        record_id = record["id"].lstrip("/")
        yield {
            "id": record_id,
            "generation_exclusion_reasons": list(self.provider_reasons.get(provider, [])),
            "license": self.LICENSES[rights],
            "license_raw": rights,
            "creator": "; ".join(creators) or None,
            "source_url": self.first(record.get("edmIsShownAt")) or f"{self.config.site_url}/{record_id}",
            "title": clean_text(self.first(titles)),
            "description": clean_text(" ".join(descriptions)),
            "image_url": image_url,
            "width": None,
            "height": None,
            "text_language": language,
            "data_provider": provider,
            "aggregator": self.first(record.get("provider")),
            "country": self.first(record.get("country")),
            "dataset_name": self.first(record.get("edmDatasetName")),
            "subjects": self.original(record.get("dcSubjectLangAware"), language),
            "types": self.original(record.get("dcTypeLangAware"), language),
        }


class RijksmuseumCachedDatasetProvider(PagedApiCachedDatasetProvider[RijksmuseumCachedDatasetConfig]):
    LICENSES: ClassVar[dict[str, License]] = {
        "http://creativecommons.org/publicdomain/zero/1.0/": License.CC0,
        "http://creativecommons.org/publicdomain/mark/1.0/": License.PUBLIC_DOMAIN,
    }
    NS: ClassVar[dict[str, str]] = {
        "oai": "http://www.openarchives.org/OAI/2.0/",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "dc": "http://purl.org/dc/elements/1.1/",
        "dcterms": "http://purl.org/dc/terms/",
        "edm": "http://www.europeana.eu/schemas/edm/",
        "edmfp": "http://www.europeanafashion.eu/edmfp/",
        "ore": "http://www.openarchives.org/ore/terms/",
        "skos": "http://www.w3.org/2004/02/skos/core#",
        "svcs": "http://rdfs.org/sioc/services#",
    }
    RESOURCE = f"{{{NS['rdf']}}}resource"
    ABOUT = f"{{{NS['rdf']}}}about"
    LANG = "{http://www.w3.org/XML/1998/namespace}lang"
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("text_language", pa.string()),
        pa.field("object_number", pa.string()),
        pa.field("title_en", pa.string()),
        pa.field("title_nl", pa.string()),
        pa.field("description_en", pa.string()),
        pa.field("description_nl", pa.string()),
        pa.field("date", pa.string()),
        pa.field("types", pa.list_(pa.string())),
        pa.field("subjects", pa.list_(pa.string())),
        pa.field("materials", pa.list_(pa.string())),
        pa.field("techniques", pa.list_(pa.string())),
    ]

    def __init__(self, config: RijksmuseumCachedDatasetConfig) -> None:
        super().__init__(config)
        self.require_canonical_licenses(config.rights, self.LICENSES)
        self.urls = IIIFImageUrls(config.max_size)

    def get_xml(self, params: Mapping[str, str]) -> ET.Element:
        response = self.session.get(self.config.api_url, params=params, timeout=self.config.request_timeout)
        response.raise_for_status()
        return ET.fromstring(response.content)

    def units(self) -> Iterator[str]:
        identify = self.call(lambda: self.get_xml({"verb": "Identify"}))
        earliest = identify.findtext("oai:Identify/oai:earliestDatestamp", namespaces=self.NS)
        if earliest is None:
            raise ValueError("the OAI-PMH endpoint reported no earliestDatestamp")

        year, month = int(earliest[:4]), int(earliest[5:7])
        now = datetime.now(UTC)
        while (year, month) <= (now.year, now.month):
            yield from self.bounded_units(DateWindow.month(year, month).name, self.config.max_records_per_unit)
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)

    def unit_size(self, unit: str) -> int:
        params = {"verb": "ListIdentifiers", "metadataPrefix": self.config.metadata_prefix}
        root = self.checked(self.get_xml({**params, **DateWindow.parse(unit).oai_params()}))
        if root is None:
            return 0

        token = root.find("oai:ListIdentifiers/oai:resumptionToken", self.NS)
        if token is None or not token.text:
            return len(root.findall("oai:ListIdentifiers/oai:header", self.NS))

        size = token.get("completeListSize")
        if size is None:
            raise ValueError("the OAI-PMH endpoint reported no completeListSize; units can't be bounded")

        return int(size)

    def split_unit(self, unit: str) -> list[str]:
        return [window.name for window in DateWindow.parse(unit).halves()]

    def checked(self, root: ET.Element) -> ET.Element | None:
        error = root.find("oai:error", self.NS)
        if error is None:
            return root

        if error.get("code") == "noRecordsMatch":
            return None

        raise ValueError(f"OAI-PMH error {error.get('code')}: {error.text}")

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        if cursor is None:
            params = {
                "verb": "ListRecords", "metadataPrefix": self.config.metadata_prefix,
                **DateWindow.parse(unit).oai_params(),
            }
        else:
            params = {"verb": "ListRecords", "resumptionToken": cursor}

        root = self.checked(self.get_xml(params))
        if root is None:
            return [], None

        records = root.findall("oai:ListRecords/oai:record", self.NS)
        token = root.findtext("oai:ListRecords/oai:resumptionToken", namespaces=self.NS)
        return records, token or None

    def by_language(self, elements: Iterable[ET.Element]) -> dict[str, str]:
        found: dict[str, list[str]] = {}
        for element in elements:
            text = clean_text(element.text)
            if text:
                found.setdefault(element.get(self.LANG) or "def", []).append(text)

        return {language: " ".join(dict.fromkeys(texts)) for language, texts in found.items()}

    def preferred(self, texts: Mapping[str, str]) -> LanguageText:
        for language in [*self.config.languages, "def"]:
            if texts.get(language):
                return LanguageText(text=texts[language], language=language)

        return LanguageText()

    def labels(self, rdf: ET.Element) -> dict[str, dict[str, str]]:
        labels = {}
        for element in rdf:
            about = element.get(self.ABOUT)
            if about is not None:
                labels[about] = self.by_language(element.findall("skos:prefLabel", self.NS))

        return labels

    def resolved(self, cho: ET.Element, path: str, labels: Mapping[str, dict[str, str]]) -> list[str]:
        names = []
        for element in cho.findall(path, self.NS):
            label = self.preferred(labels.get(element.get(self.RESOURCE) or "", {}))
            if label.text:
                names.append(label.text)

        return list(dict.fromkeys(names))

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        header = record.find("oai:header", self.NS)
        rdf = record.find("oai:metadata/rdf:RDF", self.NS)
        if header is None or header.get("status") == "deleted" or rdf is None:
            return

        aggregation = rdf.find("ore:Aggregation", self.NS)
        cho = rdf.find("edm:ProvidedCHO", self.NS)
        if aggregation is None or cho is None:
            return

        def resource(element: ET.Element, path: str) -> str | None:
            found = element.find(path, self.NS)
            return found.get(self.RESOURCE) if found is not None else None

        rights = resource(aggregation, "edm:rights")
        shown_by = resource(aggregation, "edm:isShownBy")
        if rights not in self.config.rights or shown_by is None:
            return

        web = next((w for w in rdf.findall("edm:WebResource", self.NS) if w.get(self.ABOUT) == shown_by), None)
        service = resource(web, "svcs:has_service") if web is not None else None
        labels = self.labels(rdf)
        titles = self.by_language(cho.findall("dc:title", self.NS))
        descriptions = self.by_language(cho.findall("dc:description", self.NS))
        title = self.preferred(titles)
        description = self.preferred(descriptions)
        created = self.preferred(self.by_language(cho.findall("dcterms:created", self.NS)))
        yield {
            "id": cho.get(self.ABOUT) or header.findtext("oai:identifier", namespaces=self.NS),
            "license": self.LICENSES[rights],
            "license_raw": rights,
            "creator": "; ".join(self.resolved(cho, "dc:creator", labels)) or None,
            "source_url": resource(aggregation, "edm:isShownAt"),
            "title": title.text,
            "description": description.text,
            "image_url": self.urls.url(service, None, None) if service else shown_by,
            "width": None,
            "height": None,
            "text_language": description.language or title.language,
            "object_number": cho.findtext("dc:identifier", namespaces=self.NS),
            "title_en": titles.get("en"),
            "title_nl": titles.get("nl"),
            "description_en": descriptions.get("en"),
            "description_nl": descriptions.get("nl"),
            "date": created.text,
            "types": self.resolved(cho, "dc:type", labels),
            "subjects": self.resolved(cho, "dc:subject", labels),
            "materials": self.resolved(cho, "dcterms:medium", labels),
            "techniques": self.resolved(cho, "edmfp:technique", labels),
        }


class SMKCachedDatasetProvider(PagedApiCachedDatasetProvider[SMKCachedDatasetConfig]):
    LICENSES: ClassVar[dict[str, License]] = {
        "https://creativecommons.org/publicdomain/mark/1.0/": License.PUBLIC_DOMAIN,
        "https://creativecommons.org/publicdomain/zero/1.0/": License.CC0,
    }
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("text_language", pa.string()),
        pa.field("object_number", pa.string()),
        pa.field("object_names", pa.list_(pa.string())),
        pa.field("techniques", pa.list_(pa.string())),
        pa.field("materials", pa.list_(pa.string())),
        pa.field("collection", pa.list_(pa.string())),
        pa.field("date", pa.string()),
    ]

    def __init__(self, config: SMKCachedDatasetConfig) -> None:
        super().__init__(config)
        self.require_canonical_licenses(config.rights, self.LICENSES)

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        offset = int(cursor or 0)
        response = self.get_json(self.config.api_url, {
            "keys": "*", "filters": self.config.filters, "offset": offset, "rows": self.config.page_size,
        })
        items = response.get("items") or []
        found = int(response.get("found") or 0)
        following = offset + len(items)
        return items, str(following) if items and following < found else None

    def language_code(self, language: str | None) -> str | None:
        return self.config.language_codes.get((language or "").strip().lower())

    def title(self, titles: list[dict[str, Any]]) -> LanguageText:
        by_language: dict[str | None, str] = {}
        for entry in titles:
            if entry.get("title"):
                by_language.setdefault(self.language_code(entry.get("language")), entry["title"])

        for language in [*self.config.title_languages, *by_language]:
            if by_language.get(language):
                return LanguageText(text=clean_text(by_language[language]), language=language)

        return LanguageText()

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        rights = record.get("rights")
        thumbnail = record.get("image_thumbnail")
        if rights not in self.config.rights or not record.get("public_domain") or not thumbnail:
            return

        title = self.title(record.get("titles") or [])
        creators = [p["creator"] for p in record.get("production") or [] if p.get("creator")]
        dates = [d.get("period") for d in record.get("production_date") or [] if d.get("period")]
        width, height = record.get("image_width"), record.get("image_height")
        yield {
            "id": record["object_number"],
            "license": self.LICENSES[rights],
            "license_raw": rights,
            "creator": "; ".join(dict.fromkeys(creators)) or None,
            "source_url": record.get("frontend_url"),
            "title": title.text,
            "description": clean_text(" ".join(record.get("content_description") or [])),
            "image_url": thumbnail,
            "width": width,
            "height": height,
            "text_language": title.language,
            "object_number": record["object_number"],
            "object_names": [n["name"] for n in record.get("object_names") or [] if n.get("name")],
            "techniques": list(record.get("techniques") or []),
            "materials": list(record.get("materials") or []),
            "collection": list(record.get("collection") or []),
            "date": dates[0] if dates else None,
        }


class MetMuseumCachedDatasetProvider(PagedApiCachedDatasetProvider[MetMuseumCachedDatasetConfig]):
    PUBLIC_DOMAIN_COLUMN: ClassVar[str] = "Is Public Domain"
    ID_COLUMN: ClassVar[str] = "Object ID"
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("text_language", pa.string()),
        pa.field("object_id", pa.int64()),
        pa.field("is_additional_image", pa.bool_()),
        pa.field("accession_number", pa.string()),
        pa.field("department", pa.string()),
        pa.field("object_name", pa.string()),
        pa.field("classification", pa.string()),
        pa.field("culture", pa.string()),
        pa.field("period", pa.string()),
        pa.field("object_date", pa.string()),
        pa.field("medium", pa.string()),
        pa.field("credit_line", pa.string()),
        pa.field("tags", pa.list_(pa.string())),
    ]

    @property
    def csv_path(self) -> Path:
        return self.download_extract_cache_dir / self.config.csv_file

    @functools.cached_property
    def public_domain_ids(self) -> list[int]:
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            ids = {
                int(row[self.ID_COLUMN])
                for row in csv.DictReader(handle)
                if row[self.PUBLIC_DOMAIN_COLUMN].strip().lower() == "true"
            }

        return sorted(ids)

    @functools.cached_property
    def unit_ids(self) -> dict[str, list[int]]:
        ids, size = self.public_domain_ids, self.config.objects_per_unit
        chunks = [ids[start:start + size] for start in range(0, len(ids), size)]
        return {f"objects_{chunk[0]:08d}_{chunk[-1]:08d}": chunk for chunk in chunks}

    def units(self) -> Iterable[str]:
        return list(self.unit_ids)

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        ids = self.unit_ids[unit]
        index = int(cursor or 0)
        following = index + 1
        next_cursor = str(following) if following < len(ids) else None
        response = self.session.get(f"{self.config.api_url}/{ids[index]}", timeout=self.config.request_timeout)
        if response.status_code == 404:
            return [], next_cursor

        response.raise_for_status()
        return [response.json()], next_cursor

    def image_urls(self, record: dict[str, Any]) -> list[tuple[str, bool]]:
        primary = record.get("primaryImage" if self.config.image_size == "original" else "primaryImageSmall")
        urls = [(primary, False)] if primary else []
        if self.config.include_additional_images:
            urls += [(url, True) for url in record.get("additionalImages") or [] if url]

        return urls

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        if not record.get("isPublicDomain"):
            return

        object_id = record["objectID"]
        tags = [tag["term"] for tag in record.get("tags") or [] if tag.get("term")]
        for index, (url, additional) in enumerate(self.image_urls(record)):
            yield {
                "id": str(object_id) if index == 0 else f"{object_id}-{index}",
                "license": License.CC0,
                "license_raw": "isPublicDomain",
                "creator": record.get("artistDisplayName") or None,
                "source_url": record.get("objectURL") or f"{self.config.site_url}/{object_id}",
                "title": clean_text(record.get("title")),
                "description": None,
                "image_url": url,
                "width": None,
                "height": None,
                "text_language": "en",
                "object_id": object_id,
                "is_additional_image": additional,
                "accession_number": record.get("accessionNumber") or None,
                "department": record.get("department") or None,
                "object_name": record.get("objectName") or None,
                "classification": record.get("classification") or None,
                "culture": record.get("culture") or None,
                "period": record.get("period") or None,
                "object_date": record.get("objectDate") or None,
                "medium": record.get("medium") or None,
                "credit_line": record.get("creditLine") or None,
                "tags": tags,
            }


def localized(
        value: Mapping[str, Any] | None, languages: tuple[str, ...] = ("en", "fi", "sv"),
) -> tuple[str | None, str | None]:
    for language in languages:
        text = (value or {}).get(language)
        if text:
            return text, language

    return None, None


class NationalGalleryOfArtCachedDatasetProvider(
    FilteredMetadataCachedDatasetProvider[NationalGalleryOfArtCachedDatasetConfig]
):
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("object_id", pa.int64()),
        pa.field("view_type", pa.string()),
        pa.field("sequence", pa.int32()),
        pa.field("display_date", pa.string()),
        pa.field("medium", pa.string()),
        pa.field("classification", pa.string()),
        pa.field("credit_line", pa.string()),
    ]

    def __init__(self, config: NationalGalleryOfArtCachedDatasetConfig) -> None:
        super().__init__(config)
        self.urls = IIIFImageUrls(config.max_size, full_size=None)

    def units(self) -> Iterable[str]:
        return ["images"]

    def read_csv(self, file: str) -> Iterator[dict[str, str]]:
        csv.field_size_limit(2 ** 31 - 1)
        with open(self.download_extract_cache_dir / file, newline="", encoding="utf-8") as handle:
            yield from csv.DictReader(handle)

    def objects(self) -> dict[str, dict[str, str]]:
        return {row["objectid"]: row for row in self.read_csv(self.config.objects_file)}

    @staticmethod
    def dimension(value: str | None) -> int | None:
        return int(float(value)) if value else None

    def records(self, image: dict[str, str], objects: Mapping[str, dict[str, str]]) -> Iterator[dict[str, Any]]:
        if image.get("openaccess") != "1" or image.get("viewtype") not in self.config.view_types:
            return

        artwork = objects.get(image.get("depictstmsobjectid") or "")
        if artwork is None or not image.get("iiifurl"):
            return

        width, height = self.dimension(image.get("width")), self.dimension(image.get("height"))
        yield {
            "id": image["uuid"],
            "license": License.CC0,
            "license_raw": "openaccess",
            "creator": artwork.get("attribution") or None,
            "source_url": f"{self.config.site_url}.{artwork['objectid']}.html",
            "title": artwork.get("title") or None,
            "description": None,
            "image_url": self.urls.url(image["iiifurl"], width, height),
            "width": width,
            "height": height,
            "object_id": int(artwork["objectid"]),
            "view_type": image.get("viewtype"),
            "sequence": self.dimension(image.get("sequence")),
            "display_date": artwork.get("displaydate") or None,
            "medium": artwork.get("medium") or None,
            "classification": artwork.get("classification") or None,
            "credit_line": artwork.get("creditline") or None,
        }

    def rows(self, unit: str) -> Iterator[dict[str, Any]]:
        objects = self.objects()
        for image in self.read_csv(self.config.images_file):
            yield from self.records(image, objects)


class FinnishNationalGalleryCachedDatasetProvider(
    FilteredMetadataCachedDatasetProvider[FinnishNationalGalleryCachedDatasetConfig]
):
    LICENSES: ClassVar[dict[str, License]] = {"CC0": License.CC0}
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("object_id", pa.int64()),
        pa.field("inventory_number", pa.string()),
        pa.field("category", pa.string()),
        pa.field("organisation", pa.string()),
        pa.field("year_from", pa.int32()),
        pa.field("year_to", pa.int32()),
        pa.field("text_language", pa.string()),
        pa.field("photographer", pa.string()),
        pa.field("keywords", pa.list_(pa.string())),
        pa.field("materials", pa.list_(pa.string())),
        pa.field("classifications", pa.list_(pa.string())),
    ]

    def __init__(self, config: FinnishNationalGalleryCachedDatasetConfig) -> None:
        super().__init__(config)
        self.require_canonical_licenses(config.licenses, self.LICENSES)

    @property
    def dump_path(self) -> Path:
        return self.download_extract_cache_dir / self.config.dump_file

    def units(self) -> Iterable[str]:
        return ["objects"]

    def artworks(self) -> list[dict[str, Any]]:
        data = self.dump_path.read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)

        return json.loads(data)

    def image_path(self, widths: Mapping[str, str]) -> str:
        sizes = sorted(int(width) for width in widths)
        width = next((size for size in sizes if size >= self.config.image_width), sizes[-1])
        return widths[str(width)]

    @staticmethod
    def names(people: list[dict[str, Any]] | None) -> str | None:
        names = [
            " ".join(part for part in (person.get("firstName"), person.get("familyName")) if part)
            for person in people or []
        ]
        return "; ".join(name for name in names if name) or None

    @staticmethod
    def texts(values: list[Mapping[str, Any]] | None) -> list[str]:
        return [text for text, _ in (localized(value) for value in values or []) if text]

    def records(self, artwork: dict[str, Any]) -> Iterator[dict[str, Any]]:
        title, language = localized(artwork.get("title"))
        description, _ = localized(artwork.get("description"))
        category, _ = localized(artwork.get("category"))
        for media in artwork.get("multimedia") or []:
            license_raw = media.get("license")
            if license_raw not in self.config.licenses or not media.get("jpg"):
                continue

            yield {
                "id": str(media["id"]),
                "license": self.LICENSES[license_raw],
                "license_raw": license_raw,
                "creator": self.names(artwork.get("people")),
                "source_url": f"{self.config.site_url}/{artwork['objectId']}",
                "title": title,
                "description": description,
                "image_url": f"{self.config.media_url}{self.image_path(media['jpg'])}",
                "width": media.get("width"),
                "height": media.get("height"),
                "object_id": int(artwork["objectId"]),
                "inventory_number": artwork.get("inventoryNumber"),
                "category": category,
                "organisation": artwork.get("responsibleOrganisation"),
                "year_from": artwork.get("yearFrom"),
                "year_to": artwork.get("yearTo"),
                "text_language": language,
                "photographer": media.get("photographer_name"),
                "keywords": self.texts(artwork.get("keywords")),
                "materials": self.texts(artwork.get("materials")),
                "classifications": self.texts(artwork.get("classifications")),
            }

    def rows(self, unit: str) -> Iterator[dict[str, Any]]:
        for artwork in self.artworks():
            yield from self.records(artwork)



class GettyMuseumCachedDatasetProvider(PagedApiCachedDatasetProvider[GettyMuseumCachedDatasetConfig]):
    CC0: ClassVar[str] = "http://creativecommons.org/publicdomain/zero/1.0/"
    OBJECTS_QUERY: ClassVar[str] = (
        "SELECT DISTINCT ?obj ?man WHERE { "
        "?obj <http://www.cidoc-crm.org/cidoc-crm/P129i_is_subject_of> ?man . "
        "FILTER(STRSTARTS(STR(?man), \"{prefix}\")) }"
    )
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("text_language", pa.string()),
        pa.field("object_id", pa.string()),
        pa.field("view", pa.string()),
        pa.field("is_additional_image", pa.bool_()),
        pa.field("accession_number", pa.string()),
        pa.field("object_date", pa.string()),
        pa.field("medium", pa.string()),
        pa.field("dimensions", pa.string()),
    ]

    def __init__(self, config: GettyMuseumCachedDatasetConfig) -> None:
        super().__init__(config)
        self.urls = IIIFImageUrls(config.max_size)

    @property
    def objects_path(self) -> Path:
        return self.download_extract_cache_dir / self.config.objects_file

    def query_objects(self) -> str:
        query = self.OBJECTS_QUERY.replace("{prefix}", self.config.manifest_prefix)
        response = self.session.get(
            self.config.api_url, params={"query": query}, headers={"Accept": "text/csv"},
            timeout=self.config.sparql_timeout,
        )
        response.raise_for_status()
        return response.text

    @functools.cached_property
    def manifests(self) -> list[str]:
        if not self.objects_path.is_file():
            text = self.call(self.query_objects)
            self.objects_path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.objects_path.with_suffix(".partial")
            partial.write_text(text, encoding="utf-8")
            partial.replace(self.objects_path)

        with self.objects_path.open(encoding="utf-8", newline="") as handle:
            return sorted({row["man"] for row in csv.DictReader(handle) if row.get("man")})

    @functools.cached_property
    def unit_manifests(self) -> dict[str, list[str]]:
        manifests, size = self.manifests, self.config.objects_per_unit
        return {f"objects_{start:06d}": manifests[start:start + size] for start in range(0, len(manifests), size)}

    def units(self) -> Iterable[str]:
        return list(self.unit_manifests)

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        manifests = self.unit_manifests[unit]
        index = int(cursor or 0)
        following = index + 1
        next_cursor = str(following) if following < len(manifests) else None
        response = self.session.get(manifests[index], timeout=self.config.request_timeout)
        if response.status_code in (404, 410):
            return [], next_cursor

        response.raise_for_status()
        return [response.json()], next_cursor

    @staticmethod
    def english(value: Mapping[str, Any] | None) -> str | None:
        texts = (value or {}).get("en") or (value or {}).get("none") or []
        return clean_text(texts[0]) if texts else None

    def fields(self, manifest: Mapping[str, Any]) -> dict[str, str | None]:
        return {
            self.english(entry.get("label")) or "": self.english(entry.get("value"))
            for entry in manifest.get("metadata") or []
        }

    @staticmethod
    def service_id(canvas: Mapping[str, Any]) -> str | None:
        for page in canvas.get("items") or []:
            for annotation in page.get("items") or []:
                for service in (annotation.get("body") or {}).get("service") or []:
                    if service.get("id"):
                        return service["id"]

        return None

    @staticmethod
    def first_id(entries: list[Mapping[str, Any]] | None) -> str | None:
        return next((entry["id"] for entry in entries or [] if entry.get("id")), None)

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        fields = self.fields(record)
        canvases = record.get("items") or []
        if not self.config.include_additional_images:
            canvases = canvases[:1]

        object_url = self.first_id(record.get("seeAlso"))
        for index, canvas in enumerate(canvases):
            service = self.service_id(canvas)
            if canvas.get("rights") != self.CC0 or service is None:
                continue

            width, height = canvas.get("width"), canvas.get("height")
            yield {
                "id": service.rstrip("/").rsplit("/", 1)[1],
                "license": License.CC0,
                "license_raw": canvas["rights"],
                "creator": fields.get("Artist/Maker"),
                "source_url": self.first_id(record.get("homepage")) or object_url,
                "title": fields.get("Title") or self.english(record.get("label")),
                "description": None,
                "image_url": self.urls.url(service, width, height),
                "width": width,
                "height": height,
                "text_language": "en",
                "object_id": object_url.rstrip("/").rsplit("/", 1)[1] if object_url else None,
                "view": self.english(canvas.get("label")),
                "is_additional_image": index > 0,
                "accession_number": fields.get("Accession Number"),
                "object_date": fields.get("Date"),
                "medium": fields.get("Material"),
                "dimensions": fields.get("Dimensions"),
            }


class ParisMuseesQueryError(ValueError):
    ...


class ParisMuseesCachedDatasetProvider(PagedApiCachedDatasetProvider[ParisMuseesCachedDatasetConfig]):
    FREE_IMAGE: ClassVar[str] = '{field: "field_visuels.entity.field_image_libre", value: "1"}'
    ARTWORK: ClassVar[str] = '{field: "type", value: "oeuvre"}'
    FIELDS: ClassVar[str] = (
        "nid title absolutePath fieldOeuvreNumInventaire fieldMusee { entity { entityLabel } } "
        "fieldOeuvreTypesObjet { entity { entityLabel } } "
        "fieldVisuels { entity { ... on MediaImage { mid publicUrl fieldImageLibre fieldImageDroits } } }"
    )
    EXTRA_FIELDS: ClassVar[list[pa.Field]] = [
        *IMAGE_FIELDS,
        pa.field("text_language", pa.string()),
        pa.field("object_id", pa.int64()),
        pa.field("is_additional_image", pa.bool_()),
        pa.field("inventory_number", pa.string()),
        pa.field("museum", pa.string()),
        pa.field("object_types", pa.list_(pa.string())),
    ]

    def graphql(self, query: str) -> Any:
        response = self.session.post(
            self.config.api_url, json={"query": query}, headers={"auth-token": self.api_key or ""},
            timeout=self.config.request_timeout,
        )
        if response.status_code == 403:
            raise RuntimeError("Paris Musées answered 403; stopping instead of retrying into an IP ban")

        response.raise_for_status()
        body = response.json()
        result = (body.get("data") or {}).get("nodeQuery")
        if body.get("errors"):
            message = json.dumps(body["errors"], ensure_ascii=False)[:500]
            if result is None:
                raise ParisMuseesQueryError(message)

            self.log.warning(f"GraphQL errors alongside data; using the data: {message}")

        if result is None:
            raise ParisMuseesQueryError("no nodeQuery in the response")

        return result

    def node_query(self, conditions: list[str], limit: int, offset: int, sort: str, fields: str) -> str:
        return (
            f"{{ nodeQuery(limit: {limit}, offset: {offset}, sort: [{{field: \"nid\", direction: {sort}}}], "
            f"filter: {{conditions: [{', '.join(conditions)}]}}) {{ entities {{ ... on NodeOeuvre {{ {fields} }} }} }} }}"
        )

    @staticmethod
    def unit_name(start: int) -> str:
        return f"nids_{start:08d}"

    @staticmethod
    def unit_start(unit: str) -> int:
        return int(unit.rsplit("_", 1)[1])

    def max_nid(self) -> int:
        query = self.node_query([self.ARTWORK], 1, 0, "DESC", "nid")
        entities = self.call(lambda: self.graphql(query))["entities"]
        return int(entities[0]["nid"]) if entities else -1

    def units(self) -> Iterable[str]:
        size = self.config.nids_per_unit
        return [self.unit_name(start) for start in range(0, self.max_nid() + 1, size)]

    def request(self, unit: str, cursor: str | None) -> tuple[list[Any], str | None]:
        start = self.unit_start(unit)
        conditions = [
            self.ARTWORK,
            self.FREE_IMAGE,
            f'{{field: "nid", value: "{start}", operator: GREATER_THAN_OR_EQUAL}}',
            f'{{field: "nid", value: "{start + self.config.nids_per_unit}", operator: SMALLER_THAN}}',
        ]
        offset, limit = int(cursor or 0), self.config.page_size
        try:
            entities = self.graphql(self.node_query(conditions, limit, offset, "ASC", self.FIELDS))["entities"]
        except ParisMuseesQueryError as e:
            self.log.warning(f"{unit} offset {offset}: {e}; fetching the page one record at a time")
            entities = self.single_records(unit, conditions, offset, limit)

        return entities, str(offset + limit) if len(entities) == limit else None

    def single_records(self, unit: str, conditions: list[str], offset: int, limit: int) -> list[Any]:
        entities: list[Any] = []
        for index in range(offset, offset + limit):
            time.sleep(self.config.min_request_interval)
            try:
                found = self.graphql(self.node_query(conditions, 1, index, "ASC", self.FIELDS))["entities"]
            except ParisMuseesQueryError as e:
                self.log.warning(f"{unit} offset {index}: skipping the record ({e})")
                entities.append(None)
                continue

            if not found:
                break

            entities.extend(found)

        return entities

    @staticmethod
    def labels(values: list[Mapping[str, Any]] | Mapping[str, Any] | None) -> list[str]:
        entries = [values] if isinstance(values, Mapping) else values or []
        return [label for entry in entries if (label := ((entry or {}).get("entity") or {}).get("entityLabel"))]

    def rows_from_record(self, record: Any) -> Iterable[dict[str, Any]]:
        if not record:
            return

        entities = [(visual or {}).get("entity") or {} for visual in record.get("fieldVisuels") or []]
        images = [image for image in entities if image.get("fieldImageLibre") and image.get("publicUrl")]
        if not self.config.include_additional_images:
            images = images[:1]

        museums = self.labels(record.get("fieldMusee"))
        for index, image in enumerate(images):
            yield {
                "id": str(image["mid"]),
                "license": License.CC0,
                "license_raw": image.get("fieldImageDroits") or "fieldImageLibre",
                "creator": None,
                "source_url": record.get("absolutePath"),
                "title": clean_text(record.get("title")),
                "description": None,
                "image_url": image["publicUrl"],
                "width": None,
                "height": None,
                "text_language": "fr",
                "object_id": int(record["nid"]),
                "is_additional_image": index > 0,
                "inventory_number": record.get("fieldOeuvreNumInventaire") or None,
                "museum": museums[0] if museums else None,
                "object_types": self.labels(record.get("fieldOeuvreTypesObjet")),
            }
