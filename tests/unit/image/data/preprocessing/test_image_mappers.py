import io
from pathlib import Path

import pytest
from PIL import Image

from larry.image.config.preprocessing.image_mapper_configs import ImageResizingMapperConfig, UrlImageMapperConfig
from larry.image.data.preprocessing.image_mappers import ImageResizingMapper, UrlImageMapper
from tests.helpers.common import provenance
from tests.helpers.image_fixtures import image_bytes


def _jpeg() -> bytes:
    pixels = Image.effect_noise((96, 64), 64).convert("RGB")
    return image_bytes(pixels, format="JPEG")


def test_a_truncated_jpeg_fails_download_validation(tmp_path: Path) -> None:
    mapper = UrlImageMapper(provenance(), UrlImageMapperConfig(download_cache_dir=str(tmp_path)))
    content = _jpeg()

    mapper.validate_content("https://example.org/a.jpg", content)
    with pytest.raises(OSError):
        mapper.validate_content("https://example.org/a.jpg", content[:len(content) // 2])


def test_resizing_drops_an_undecodable_image_and_keeps_the_rest() -> None:
    mapper = ImageResizingMapper(provenance(), ImageResizingMapperConfig(width=32, height=32, cache_results=False))
    content = _jpeg()

    out = mapper.preprocess_batch({"image": [
        {"bytes": content, "path": "whole.jpg"},
        {"bytes": content[:len(content) // 2], "path": "truncated.jpg"},
    ]})

    whole, truncated = out["image"]
    assert truncated is None
    assert whole is not None and Image.open(io.BytesIO(whole["bytes"])).size == (32, 32)


def _corrupt_png() -> bytes:
    content = bytearray(image_bytes(Image.effect_noise((64, 64), 64).convert("RGB"), format="PNG"))
    data = content.index(b"IDAT") + 40
    content[data:data + 32] = bytes(range(32))
    return bytes(content)


def test_a_png_with_a_corrupt_data_stream_fails_validation_instead_of_crashing(tmp_path: Path) -> None:
    mapper = UrlImageMapper(provenance(), UrlImageMapperConfig(download_cache_dir=str(tmp_path)))

    with pytest.raises(Exception):  # noqa: B017
        mapper.validate_content("https://example.org/a.png", _corrupt_png())


def test_resizing_drops_a_png_with_a_corrupt_data_stream() -> None:
    mapper = ImageResizingMapper(provenance(), ImageResizingMapperConfig(width=32, height=32, cache_results=False))

    assert mapper.preprocess_batch({"image": [{"bytes": _corrupt_png(), "path": "corrupt.png"}]})["image"] == [None]
