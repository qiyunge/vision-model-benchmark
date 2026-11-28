from dataclasses import dataclass
from enum import StrEnum


class ModelName(StrEnum):
    RESNET18 = "resnet18"
    RESNET50 = "resnet50"
    VIT_B_16 = "vit_b_16"


class TrainingMode(StrEnum):
    FROM_SCRATCH = "from_scratch"
    FEATURE_EXTRACTION = "feature_extraction"
    FINE_TUNING = "fine_tuning"


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelSpec:
    name: ModelName
    training_mode: TrainingMode = TrainingMode.FROM_SCRATCH

    @property
    def pretrained(self) -> bool:
        return self.training_mode != TrainingMode.FROM_SCRATCH

    @property
    def freeze_backbone(self) -> bool:
        return self.training_mode == TrainingMode.FEATURE_EXTRACTION
