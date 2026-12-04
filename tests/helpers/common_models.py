from typing import Any

import torch

from larry.common.config.model.model_configs import LarryRecurrentTrunkConfig
from larry.common.model.recurrent import LarryRecurrentTrunk


def tiny_recurrent_trunk(**overrides: Any) -> LarryRecurrentTrunk:
    torch.manual_seed(0)
    return LarryRecurrentTrunk(LarryRecurrentTrunkConfig(**{
        "d_model": 32,
        "n_heads": 4,
        "n_query_groups": 4,
        "rotary_embedding_dim": 8,
        "n_layers": 2,
        "max_seq_len": 64,
        "is_causal": True,
        "attention_dropout_p": 0.0,
        "proj_dropout_p": 0.0,
        "mlp_dropout_p": 0.0,
        "thought_state_init": "zero",
        "mean_thinking_steps": 6,
        **overrides,
    }))
