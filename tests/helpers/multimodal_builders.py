import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import torch

from larry.common.config.model.model_configs import LarryRecurrentTrunkConfig
from larry.multimodal.config.criterion.criterion_configs import LarryMultimodalCriterionConfig
from larry.multimodal.config.data.data_configs import MultimodalMixtureConfig, MultimodalSourceConfig
from larry.multimodal.config.data.dataloading.dataloading_configs import (
    InferenceMultimodalCollatorConfig,
    PretrainingMultimodalCollatorConfig,
)
from larry.multimodal.config.model.model_configs import (
    ImageCodaConfig,
    ImagePreludeConfig,
    LarryMultimodalModelConfig,
    TextModuleConfig,
    VoiceCodaConfig,
    VoicePreludeConfig,
)
from larry.multimodal.config.training.trainer_configs import LarryMultimodalTrainerConfig
from larry.multimodal.criteria.multimodal_criterion import LarryMultimodalCriterion
from larry.multimodal.data.dataloading.dataloading import InferenceMultimodalCollator, PretrainingMultimodalCollator
from larry.multimodal.model.multimodal_model import (
    LarryMultimodalGenerationConfig,
    LarryMultimodalGenerator,
    LarryMultimodalModel,
)
from larry.multimodal.processor import processor as P
from larry.multimodal.processor.processor import LarryMultimodalPretrainProcessor
from larry.multimodal.training.trainers import MODEL_KEYS, PROSODY_KEYS, LarryMultimodalTrainer
from tests.helpers.common import provenance, reset_accelerate_state, write_parquet_split
from tests.helpers.metrics import RecordingMetrics

VOICE = "<|voice_placeholder|>"
IMAGE = "<|image_placeholder|>"
D_MODEL = 32
N_UNITS = 9
BLOCK = {
    "d_model": D_MODEL,
    "n_heads": 2,
    "n_query_groups": 2,
    "rotary_embedding_dim": 16,
    "max_seq_len": 128,
    "attention_dropout_p": 0.0,
    "proj_dropout_p": 0.0,
    "mlp_dropout_p": 0.0,
}
SPLIT = {"use_split_rope": True, "split_rope_local_axes": 2}
ALL_TASKS = ["voice_text", "text_voice", "text_image", "image_text", "text_only"]
TEXTS = {
    "voice_text": ["say this", "hello there friend"],
    "text_voice": ["a cat on a mat", "say"],
    "text_image": ["a cat", "hello"],
    "image_text": ["a mat", "say this out loud"],
    "text_only": ["hello there friend", "say this out loud"],
}
UNITS = [[4, 5, 6], [1, 2, 3, 4, 5]]
SHAPES = [[3, 2, 4], [3, 4, 6]]


def special(owner: Any, offset: int) -> int:
    return getattr(owner, "processor", owner).text_tokenizer.vocab_size() + offset


def specials(owner: Any, *offsets: int) -> list[int]:
    return [special(owner, offset) for offset in offsets]


def vocab(collator: PretrainingMultimodalCollator) -> int:
    return special(collator, P.EOV + 1)


def voice_configs(k: int, combine: str = "concat") -> dict[str, Any]:
    return {
        "voice_prelude_config": VoicePreludeConfig(
            vocab_size=N_UNITS, fsq_levels=[3, 3], n_layers=1, units_per_position=k, group_combine=combine, **BLOCK
        ),
        "voice_coda_config": VoiceCodaConfig(
            vocab_size=N_UNITS + 1, n_layers=1, units_per_position=k, depth_n_layers=1, **BLOCK, **SPLIT
        ),
    }


def image_configs(with_prelude: bool = True, **coda: Any) -> dict[str, Any]:
    image = {"n_layers": 1, "latent_channels": 3, **BLOCK, **SPLIT}
    return {
        "image_prelude_config": ImagePreludeConfig(**image) if with_prelude else None,
        "image_coda_config": ImageCodaConfig(max_query_grid=8, **{**image, **coda}),
    }


def model_config(text_vocab_size: int, **overrides: Any) -> LarryMultimodalModelConfig:
    return LarryMultimodalModelConfig(**{
        "d_model": D_MODEL,
        **{
            name: TextModuleConfig(vocab_size=text_vocab_size, n_layers=1, embedding_dim=16, **BLOCK, **SPLIT)
            for name in ("text_prelude_config", "text_coda_config")
        },
        "voice_prelude_config": VoicePreludeConfig(vocab_size=N_UNITS, fsq_levels=[3, 3], n_layers=1, **BLOCK),
        "voice_coda_config": VoiceCodaConfig(vocab_size=N_UNITS + 1, n_layers=1, **BLOCK, **SPLIT),
        "recurrent_trunk_config": LarryRecurrentTrunkConfig(
            n_layers=1, thought_state_init="zero", mean_thinking_steps=2, backprop_depth=1, exit_criteria="none",
            **BLOCK, **SPLIT,
        ),
        "include_modes": ["text", "voice"],
        "include_tasks": ["text_only", "text_voice", "voice_text"],
        **overrides,
    })


def trunk_mrope(rate: float, side: str = "text") -> dict[str, Any]:
    return {
        "trunk_position_rate": rate,
        "trunk_position_scale_side": side,
        "recurrent_trunk_config": LarryRecurrentTrunkConfig(
            n_layers=1, thought_state_init="zero", mean_thinking_steps=2, backprop_depth=1, exit_criteria="none",
            **BLOCK, use_split_rope=True, split_rope_local_axes=1,
        ),
    }


def tiny_model(collator: PretrainingMultimodalCollator, **overrides: Any) -> LarryMultimodalModel:
    torch.manual_seed(0)
    return LarryMultimodalModel(model_config(vocab(collator), **overrides)).eval()


def template(collator: PretrainingMultimodalCollator, tasks: list[str], modes: list[str] | None = None) -> Any:
    if modes is None:
        modes = sorted({"text"} | {mode for task in tasks for mode in ("voice", "image") if mode in task})
    return model_config(vocab(collator), include_tasks=tasks, include_modes=modes, **voice_configs(1), **image_configs())


def forward(model: LarryMultimodalModel, batch: dict[str, Any]) -> Any:
    return model(
        **{key: batch[key] for key in MODEL_KEYS},
        **{key: batch[key] for key in PROSODY_KEYS if key in batch},
        is_synthesis=batch["is_synthesis_mask"],
    )


def criterion(**overrides: Any) -> LarryMultimodalCriterion:
    return LarryMultimodalCriterion(LarryMultimodalCriterionConfig(**overrides))


def pretraining_collator(processor_model_path: str) -> PretrainingMultimodalCollator:
    return PretrainingMultimodalCollator(PretrainingMultimodalCollatorConfig(processor_model_path=processor_model_path))


def grouped_collator(collator: PretrainingMultimodalCollator, root: Path, k: int) -> PretrainingMultimodalCollator:
    config = dataclasses.replace(collator.processor.config, voice_units_per_position=k)
    LarryMultimodalPretrainProcessor(config).save_pretrained(root)
    return pretraining_collator(str(root))


def inference_collator(collator: PretrainingMultimodalCollator) -> InferenceMultimodalCollator:
    return InferenceMultimodalCollator(
        InferenceMultimodalCollatorConfig(processor_model_path=collator.config.processor_model_path)
    )


class ScriptedGenerator(LarryMultimodalGenerator):
    def __init__(self, model: LarryMultimodalModel, text: list[int], voice: list[int], **config: Any) -> None:
        super().__init__(model, LarryMultimodalGenerationConfig(record=True, **config))
        self.script = {"text": list(text), "voice": list(voice)}

    def sample(self, logits: torch.Tensor, head: str) -> int:
        return self.script[head].pop(0)


def prompt_ids(collator: PretrainingMultimodalCollator, text: str, *offsets: int) -> torch.Tensor:
    return torch.tensor([collator.processor.text_tokenizer.encode(text) + specials(collator, *offsets)])


def teacher_forced(model: LarryMultimodalModel, generation: Any, n_units: int | None = None, **media: Any) -> Any:
    if n_units is not None:
        media["voice_unit_ids"] = generation.voice_unit_ids[0][None]
        media["voice_unit_id_lengths"] = torch.tensor([n_units])
    with torch.no_grad():
        return model(
            generation.input_ids,
            generation.modality_ids,
            is_synthesis=torch.tensor([True]),
            **media,
        )


def task_columns(task: str, tokenizer: Any | None = None) -> dict[str, list[Any]]:
    texts = TEXTS[task]
    columns: dict[str, list[Any]] = {"id": [f"{task}-{i}" for i in range(len(texts))], "text": texts}
    if "voice" in task:
        columns["unit_ids"] = UNITS
    if "image" in task:
        columns["latents"] = [np.arange(np.prod(shape), dtype=np.float32).tolist() for shape in SHAPES]
        columns["latent_shape"] = SHAPES
    if tokenizer is not None:
        columns["text_tokens"] = [len(tokenizer.encode(text)) for text in texts]
    return columns


def source_configs(root: Path, tasks: list[str], with_tokens: bool = False) -> list[MultimodalSourceConfig]:
    return [
        MultimodalSourceConfig(
            name=task,
            index_path=str(root / task),
            task=task,
            text_tokens_column="text_tokens" if with_tokens else None,
        )
        for task in tasks
    ]


def write_sources(root: Path, tasks: list[str], tokenizer: Any | None = None) -> list[MultimodalSourceConfig]:
    for task in tasks:
        write_parquet_split(root / task, "train", task_columns(task, tokenizer))
    return source_configs(root, tasks, with_tokens=tokenizer is not None)


def trainer_config(
        collator: PretrainingMultimodalCollator,
        root: Path,
        tasks: list[str],
        max_batch_tokens: int = 48,
        written: bool = False,
        **overrides: Any,
) -> Any:
    # spawned ranks share data the parent already wrote; rewriting it would race the other rank's reads
    sources = source_configs(root / "data", tasks) if written else write_sources(root / "data", tasks)
    return LarryMultimodalTrainerConfig(**{
        "mixture_config": MultimodalMixtureConfig(
            train_sources=sources, eval_sources=sources, pool_size=16, max_batch_tokens=max_batch_tokens
        ),
        "processor_model_path": collator.config.processor_model_path,
        "text_vocab_size": collator.processor.text_tokenizer.vocab_size(),
        "image_latent_channels": 3,
        "max_steps": 3,
        "train_batch_size": 2,
        "eval_batch_size": 2,
        "num_dataloader_workers": 0,
        "mixed_precision": "no",
        "logging_steps": 1,
        "save_steps": 3,
        "seed": 3,
        **overrides,
    })


def tiny_trainer(
        collator: PretrainingMultimodalCollator, tmp_path: Path, tasks: list[str], **overrides: Any,
) -> LarryMultimodalTrainer:
    reset_accelerate_state()
    config = trainer_config(collator, tmp_path, tasks, **overrides)
    built = LarryMultimodalTrainer.prepare_model_config(template(collator, tasks), config)
    torch.manual_seed(0)
    model = LarryMultimodalModel(built)
    return LarryMultimodalTrainer(provenance(), model, config, RecordingMetrics(str(tmp_path / "run")))
