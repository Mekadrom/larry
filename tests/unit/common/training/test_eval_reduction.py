from types import SimpleNamespace

import torch
from accelerate import Accelerator

from larry.common.training.trainers import TrainerBase
from tests.helpers.common import spawn_launcher


def _reduce_uneven_totals_on_each_process() -> None:
    accelerator = Accelerator(cpu=True)
    trainer = SimpleNamespace(accelerator=accelerator)
    rank = accelerator.process_index
    groupings = [("", ["a", "b"])]
    overall = {"flow": torch.tensor([1.0, 2.0])}
    grouped = [{"flow": torch.tensor([[1.0, 1.0], [0.0, 1.0]])}]
    if rank == 0:
        overall["adversarial"] = torch.tensor([3.0, 1.0])
        grouped[0]["adversarial"] = torch.tensor([[3.0, 1.0], [0.0, 0.0]])

    terms = ["adversarial", "flow"]

    reduced, reduced_groups = TrainerBase.reduced_eval_totals(trainer, terms, overall, groupings, grouped)

    assert reduced["flow"].tolist() == [2.0, 4.0], (rank, reduced)
    assert reduced["adversarial"].tolist() == [3.0, 1.0], (rank, reduced)
    assert reduced_groups[0]["adversarial"].tolist() == [[3.0, 1.0], [0.0, 0.0]], (rank, reduced_groups)
    assert reduced_groups[0]["flow"].tolist() == [[2.0, 2.0], [0.0, 2.0]], (rank, reduced_groups)


def test_eval_totals_reduce_with_the_same_collectives_when_ranks_saw_different_terms() -> None:
    spawn_launcher(_reduce_uneven_totals_on_each_process, num_processes=2)
