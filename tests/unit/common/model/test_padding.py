import pytest
import torch

from larry.common.model.padding import concat_padded, crop_padded


def test_concatenation_packs_each_rows_valid_prefixes_back_to_back() -> None:
    first = torch.tensor([[1, 2, 0], [3, 0, 0]])
    second = torch.tensor([[7, 8], [9, 9]])

    joined, lengths = concat_padded(first, torch.tensor([2, 1]), second, torch.tensor([1, 2]))

    assert lengths.tolist() == [3, 3]
    assert joined.tolist() == [[1, 2, 7], [3, 9, 9]]


def test_concatenation_and_cropping_work_on_a_trailing_time_dimension() -> None:
    first, second = torch.randn(2, 4, 5), torch.randn(2, 4, 6)

    joined, lengths = concat_padded(first, torch.tensor([5, 3]), second, torch.tensor([2, 6]), dim=-1)
    tail = crop_padded(joined, torch.tensor([5, 3]), torch.tensor([2, 6]), dim=-1)

    assert lengths.tolist() == [7, 9]
    assert torch.equal(joined[1, :, :3], first[1, :, :3]) and not joined[0, :, 7:].any()
    assert torch.equal(tail[0, :, :2], second[0, :, :2]) and torch.equal(tail[1], second[1])


def test_the_batch_dimension_cannot_be_the_sequence() -> None:
    with pytest.raises(ValueError, match="batch"):
        crop_padded(torch.zeros(2, 3), torch.tensor([0, 0]), torch.tensor([1, 1]), dim=0)
