import io
from typing import Any

import torch
from PIL import Image

from larry.image.config.model.image_model_configs import ImageVAEConfig, PatchDiscriminatorConfig

TINY_VAE = ImageVAEConfig(
    base_channels=16, channel_mults=[1, 2, 2], n_res_blocks=1, latent_channels=4, norm_groups=4,
    discriminator=PatchDiscriminatorConfig(base_channels=8, n_layers=2, norm_groups=4),
)


def image_bytes(image: Image.Image, format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


def gradient_png(width: int, height: int) -> bytes:
    gradient = torch.arange(width).repeat(height, 1) * 255 // max(width - 1, 1)
    pixels = torch.stack([gradient, gradient.flip(1), torch.full_like(gradient, 128)], dim=-1).to(torch.uint8)
    return image_bytes(Image.fromarray(pixels.numpy()))


def gradient_images(sizes: list[tuple[int, int]]) -> list[dict[str, Any]]:
    return [{"bytes": gradient_png(w, h), "path": f"{i}.png"} for i, (w, h) in enumerate(sizes)]
