import torch


def _time_dim(x: torch.Tensor, dim: int) -> int:
    dim = dim % x.dim()
    if dim == 0:
        raise ValueError("dim 0 is the batch; pick the padded sequence dimension")

    return dim


def concat_padded(
        first: torch.Tensor,
        first_lengths: torch.Tensor,
        second: torch.Tensor,
        second_lengths: torch.Tensor,
        dim: int = 1,
        pad_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    dim = _time_dim(first, dim)
    lengths = first_lengths + second_lengths
    shape = list(first.shape)
    shape[dim] = int(lengths.max()) if lengths.numel() else 0
    out = first.new_full(shape, pad_value)
    for i, (a, b) in enumerate(zip(first_lengths.tolist(), second_lengths.tolist(), strict=True)):
        out[i].narrow(dim - 1, 0, a).copy_(first[i].narrow(dim - 1, 0, a))
        out[i].narrow(dim - 1, a, b).copy_(second[i].narrow(dim - 1, 0, b))

    return out, lengths


def crop_padded(
        x: torch.Tensor,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        dim: int = 1,
        pad_value: float = 0.0,
) -> torch.Tensor:
    dim = _time_dim(x, dim)
    shape = list(x.shape)
    shape[dim] = int(lengths.max()) if lengths.numel() else 0
    out = x.new_full(shape, pad_value)
    for i, (start, n) in enumerate(zip(starts.tolist(), lengths.tolist(), strict=True)):
        out[i].narrow(dim - 1, 0, n).copy_(x[i].narrow(dim - 1, start, n))

    return out
