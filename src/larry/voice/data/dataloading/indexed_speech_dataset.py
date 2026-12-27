import dataclasses
import random
from typing import Any, Self, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset as HFDataset
from torchaudio import functional as AF

from larry.common.data.dataloading.indexed_dataset import IndexedDataset
from larry.common.data.dataloading.worker_random import WorkerRandom
from larry.voice.config.data.voice_data_configs import ASRSourceConfig, SpeechSourceConfig, TTSSourceConfig
from larry.voice.data.preprocessing.speaker_mapping import SpeakerMapping
from larry.voice.utils import bytes_to_waveforms


class IndexedSpeechDataset[C: SpeechSourceConfig = SpeechSourceConfig](IndexedDataset[C]):
    """Specific dataset type for datasets that are represented by a large materialized form (source) and an index."""

    def __init__(
            self,
            configs: list[C],
            indexes: list[HFDataset],
            sources: list[HFDataset | None],
            sample_rate: int,
    ) -> None:
        """Initializes index offsets."""
        if not sources:
            raise ValueError("sources are required")

        super().__init__(configs, indexes, sources)
        self.sample_rate = sample_rate

    def get_data(self, source_idx: int, entry: dict[Any, Any]) -> Any:
        config = self.configs[source_idx]
        return entry[config.audio_column]

    def source_ids_and_durations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Provides new columns for the source dataset ID and duration for each example."""
        source_ids = []
        durations = []
        for s, config in enumerate(self.configs):
            column = self.column(s, config.duration_column).to_numpy()
            durations.append(torch.tensor(column, dtype=torch.float64))
            source_ids.append(torch.full((len(column),), s, dtype=torch.long))

        return torch.cat(source_ids), torch.cat(durations)

    def speaker_keys(self) -> list[str]:
        """Provides the ``SpeakerMapping`` key of every example, read from the indexes without decoding audio."""
        keys: list[str] = []
        for s, (config, index) in enumerate(zip(self.configs, self.indexes, strict=True)):
            if config.speaker_id_column is None:
                keys.extend([SpeakerMapping.key(config, None)] * len(index))
                continue

            keys.extend(SpeakerMapping.key(config, i) for i in self.column(s, config.speaker_id_column).to_pylist())

        return keys

    def format_example_dict(self, source_idx: int, entry: dict[Any, Any], data: Any) -> dict[str, Any]:
        return {
            "waveform": bytes_to_waveforms(data["bytes"], self.sample_rate)[0],
            "source": source_idx,
        }


class IndexedASRDataset(IndexedSpeechDataset[ASRSourceConfig]):
    def __init__(
            self,
            configs: list[ASRSourceConfig],
            indexes: list[HFDataset],
            sources: list[HFDataset | None],
            sample_rate: int,
            speed_factors: tuple[float, ...] = (1.0,),
            seed: int = 0,
            process_index: int = 0,
    ) -> None:
        super().__init__(configs, indexes, sources, sample_rate)
        self.speed_factors = speed_factors
        self.random = WorkerRandom(seed, process_index)

    def format_example_dict(self, source_idx: int, entry: dict[Any, Any], data: Any) -> dict[str, Any]:
        config = self.configs[source_idx]

        waveform = bytes_to_waveforms(data["bytes"], self.sample_rate)[0]
        factor = self.random.get().choice(self.speed_factors)
        if factor != 1.0:
            waveform = AF.resample(waveform, int(self.sample_rate * factor), self.sample_rate)

        return {
            "waveform": waveform,
            "text": entry[config.text_column],
            "source": source_idx,
        }


@dataclasses.dataclass(kw_only=True)
class SpeakerGroups:
    codes: np.ndarray
    order: np.ndarray
    positions: np.ndarray
    starts: np.ndarray
    counts: np.ndarray

    @classmethod
    def from_speakers(cls, speakers: pa.ChunkedArray | None, n: int) -> Self:
        if speakers is None:
            codes = np.zeros(n, dtype=np.int64)
        else:
            strings = speakers.combine_chunks().cast(pa.string()).fill_null("")
            encoded = cast(pa.DictionaryArray, pc.dictionary_encode(strings))
            codes = encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64)

        order = np.argsort(codes, kind="stable")
        counts = np.bincount(codes, minlength=1)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        positions = np.empty(n, dtype=np.int64)
        positions[order] = np.arange(n) - starts[codes[order]]
        return cls(
            codes=codes.astype(np.int32),
            order=order.astype(np.int32),
            positions=positions.astype(np.int32),
            starts=starts,
            counts=counts,
        )

    def partner(self, row: int, rng: random.Random | None) -> int:
        code = int(self.codes[row])
        count = int(self.counts[code])
        if count < 2:
            return row

        position = int(self.positions[row])
        if rng is None:
            offset = (position + 1) % count
        else:
            offset = rng.randrange(count - 1)
            offset += offset >= position

        return int(self.order[int(self.starts[code]) + offset])


class IndexedTTSDataset(IndexedSpeechDataset[TTSSourceConfig]):
    def __init__(
            self,
            configs: list[TTSSourceConfig],
            indexes: list[HFDataset],
            sources: list[HFDataset | None],
            sample_rate: int,
            reference_max_seconds: float = 6.0,
            random_references: bool = True,
            seed: int = 0,
            process_index: int = 0,
            samples_per_unit: int = 1280,
            frames_per_unit: int = 4,
    ) -> None:
        super().__init__(configs, indexes, sources, sample_rate)
        self.reference_max_samples = max(1, int(reference_max_seconds * sample_rate))
        self.samples_per_unit = samples_per_unit
        self.frames_per_unit = frames_per_unit
        self.random_references = random_references
        self.random = WorkerRandom(seed, process_index)
        self.speaker_groups = [
            SpeakerGroups.from_speakers(
                None if config.speaker_id_column is None else self.column(s, config.speaker_id_column),
                len(self.indexes[s]),
            )
            for s, config in enumerate(configs)
        ]

    def __getitem__(self, k: int) -> dict[str, Any]:
        item = super().__getitem__(k)
        source_idx = item["source"]
        row = k - self.offsets[source_idx]
        rng = self.random.get() if self.random_references else None
        partner = self.speaker_groups[source_idx].partner(row, rng)
        if partner == row:
            reference = item
        else:
            _, entry = self.entry(self.offsets[source_idx] + partner)
            reference = self.format_example_dict(source_idx, entry, self.get_data(source_idx, entry))

        item |= {f"reference_{key}": value for key, value in self.crop_reference(reference, rng).items()}
        return item

    def crop_reference(self, example: dict[str, Any], rng: random.Random | None) -> dict[str, Any]:
        waveform, units = example["waveform"], list(example["unit_ids"])
        cropped: dict[str, Any] = {"waveform": waveform, "unit_ids": units}
        cropped |= {key: example[key] for key in ("f0", "aperiodicity") if key in example}
        if waveform.shape[-1] <= self.reference_max_samples:
            return cropped

        n_units = max(1, self.reference_max_samples // self.samples_per_unit)
        latest = max(0, min(len(units), waveform.shape[-1] // self.samples_per_unit) - n_units)
        first = 0 if rng is None else rng.randint(0, latest)
        cropped["waveform"] = waveform[first * self.samples_per_unit:(first + n_units) * self.samples_per_unit]
        cropped["unit_ids"] = units[first:first + n_units]
        for key in ("f0", "aperiodicity"):
            if key in cropped:
                cropped[key] = cropped[key][first * self.frames_per_unit:(first + n_units) * self.frames_per_unit]

        return cropped

    def format_example_dict(self, source_idx: int, entry: dict[Any, Any], data: Any) -> dict[str, Any]:
        config = self.configs[source_idx]
        item = {
            "waveform": bytes_to_waveforms(data["bytes"], self.sample_rate)[0],
            "unit_ids": entry[config.unit_ids_column],
            "source": source_idx,
        }

        if config.f0_column is not None and entry.get(config.f0_column) is not None:
            item["f0"] = torch.as_tensor(entry[config.f0_column], dtype=torch.float32)

        if config.aperiodicity_column is not None and entry.get(config.aperiodicity_column) is not None:
            item["aperiodicity"] = torch.as_tensor(entry[config.aperiodicity_column], dtype=torch.float32)

        return item
