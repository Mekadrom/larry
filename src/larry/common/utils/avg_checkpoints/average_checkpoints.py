"""
General utility script for taking a range or list of checkpoint directories for any larry model, averaging each of the
parameter tensors between them, and then saving the averaged checkpoint to the specified directory.
"""
import os
from pathlib import Path

import torch
from safetensors.torch import save_file


class CheckpointAverageCalculator:
    run_dir: Path
    model_files: list[Path]

    def __init__(self, run_dir: Path, checkpoint_dirs: list[Path]) -> None:
        model_files = []
        for checkpoint_dir in checkpoint_dirs:
            if not checkpoint_dir.exists() or not checkpoint_dir.is_dir():
                raise ValueError(f"Checkpoint missing or not a directory: {checkpoint_dir}")

            model_file: Path = checkpoint_dir / 'model.safetensors'

            if not model_file.exists() or not model_file.is_file():
                raise ValueError(f"Checkpoint model file missing or not a file: {model_file}")

            model_files.append(model_file)

        self.model_files = model_files
        self.run_dir = run_dir

    def calculate_and_save(self) -> None:
        parameter_dict: dict[str, torch.Tensor] = {}

        for model_file in self.model_files:
            self._sum_merge(model_file, parameter_dict)

        for k, v in parameter_dict.items():
            parameter_dict[k] = v / len(self.model_files)

        self._save_output(parameter_dict)

    @staticmethod
    def _sum_merge(model_file: Path, mutable_mapping: dict[str, torch.Tensor]) -> None:
        checkpoint = torch.load(model_file)

        if len(mutable_mapping.keys()) == 0:
            mutable_mapping.update(checkpoint)
            return

        for k in checkpoint:
            if k not in mutable_mapping:
                raise ValueError(
                    f"Model file '{model_file}' contains an additional key not found in other checkpoints from the "
                    f"same run: {k}"
                )

        for k, v in mutable_mapping.items():
            if k not in checkpoint:
                raise ValueError(
                    f"Model file '{model_file}' is missing a key found in other checkpoints from the same run: {k}"
                )

            mutable_mapping[k] = v + checkpoint[k]

    def _save_output(self, parameter_dict: dict[str, torch.Tensor]) -> None:
        output_dir = self.run_dir / "checkpoint-averaged"
        os.makedirs(output_dir, exist_ok=True)
        save_file(parameter_dict, output_dir / "model.safetensors")
