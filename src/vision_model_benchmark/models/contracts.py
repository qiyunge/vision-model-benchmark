from enum import StrEnum
from dataclasses import dataclass

class ModelName(StrEnum):
    RESNET18 = "resnet18"
    RESNET50 = "resnet50"
    VIT_B_16 = "vit_b_16"
    
class TrainingMode(StrEnum):
    FROM_SCRATCH = "from_scratch"
    FEATURE_EXTRACTION = "feature_extraction"
    FINE_TUNING = "fine_tuning"
    
@dataclass(frozen=True, slots=True,  kw_only=True)
class ModelSpec:
    name: ModelName
    num_classes: int
    training_mode: TrainingMode = TrainingMode.FROM_SCRATCH
    
    
    def __post_init__(self):
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        
    @property
    def pretrained(self) -> bool:
        return self.training_mode != TrainingMode.FROM_SCRATCH
    
    @property
    def freeze_backbone(self) -> bool:
        return self.training_mode == TrainingMode.FEATURE_EXTRACTION