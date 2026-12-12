import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from safetensors.torch import load_file, load_model

from larry.common.config.model.model_configs import ModelConfig

if TYPE_CHECKING:
    from larry.common.training.training_model import LarryModel

MODEL_CONFIG_FILE = "config.json"
MODEL_WEIGHTS_FILE = "model.safetensors"
EMA_WEIGHTS_FILE = "ema.safetensors"


def training_checkpoint_config(path: Path) -> Path | None:
    if not (path / MODEL_WEIGHTS_FILE).is_file() or (path / MODEL_CONFIG_FILE).is_file():
        return None

    config_file = path.parent / MODEL_CONFIG_FILE
    return config_file if config_file.is_file() else None


def load_pretrained[M: LarryModel[Any]](
        model_type: type[M], path: str, revision: str | None = None, ema: bool = False
) -> M:
    local = Path(path).expanduser()
    config_file = training_checkpoint_config(local)
    if config_file is None:
        model = cast("Any", model_type).from_pretrained(path, revision=revision)
    else:
        config = ModelConfig.from_dict(json.loads(config_file.read_text()))
        model = model_type(config)
        load_model(model, local / MODEL_WEIGHTS_FILE)

    if ema:
        load_ema_weights(model, local)

    return model


def load_ema_weights(model: torch.nn.Module, directory: Path) -> None:
    path = directory / EMA_WEIGHTS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {EMA_WEIGHTS_FILE} in {directory}; it must be a local checkpoint saved with ema")

    result = model.load_state_dict(load_file(str(path)), strict=False)
    if result.unexpected_keys:
        raise ValueError(f"ema weights don't match the model: unexpected={result.unexpected_keys}")
