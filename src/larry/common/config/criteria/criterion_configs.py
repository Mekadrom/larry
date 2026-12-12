import dataclasses
from typing import Literal

from larry.common.config.config import Config


@dataclasses.dataclass(kw_only=True)
class CriterionConfig(Config):
    """Superclass for all criterion configs."""



@dataclasses.dataclass(kw_only=True)
class AdversarialCriterionConfig(CriterionConfig):
    adversarial_weight: float = 0.0
    adversarial_start_step: int = 0
    adversarial_warmup_steps: int = 0
    discriminator_weight: float = 1.0
    feature_matching_weight: float = 0.0
    feature_matching_normalization: Literal["none", "real_magnitude"] = "none"
    gan_loss: Literal["hinge", "least_squares"] = "hinge"


@dataclasses.dataclass(kw_only=True)
class TeacherForcedVocabularyCrossEntropyCriterionConfig(CriterionConfig):
    """Config for simple causal teacher forced criterion (Cross Entropy on next position targets)."""

    label_smoothing: float = 0.0
