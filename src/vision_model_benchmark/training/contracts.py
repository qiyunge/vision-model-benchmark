import math
from dataclasses import dataclass
from enum import StrEnum


class OptimizerName(StrEnum):
    SGD = "sgd"
    ADAM = "adam"
    ADAMW = "adamw"
    RMSPROP = "rmsprop"


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerSpec:
    name: OptimizerName
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    momentum: float = 0.9

    def __post_init__(self):
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if self.momentum < 0.0 or self.momentum >= 1.0:
            raise ValueError("momentum must be in the range [0, 1)")


class SchedulerName(StrEnum):
    NONE = "none"
    STEP = "step"
    COSINE = "cosine"
    PLATEAU = "plateau"


@dataclass(frozen=True, slots=True, kw_only=True)
class SchedulerSpec:
    name: SchedulerName
    step_size: int = 10
    gamma: float = 0.1
    patience: int = 3
    min_lr: float = 1e-6

    def __post_init__(self):
        if self.step_size < 1:
            raise ValueError("step_size must be at least 1")

        if not (0.0 < self.gamma < 1.0):
            raise ValueError("gamma must be in the range (0, 1)")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")
        if self.min_lr < 0.0:
            raise ValueError("min_lr must be non-negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class LossSpec:
    label_smoothing: float = 0.0
    class_weights: tuple[float] | None = None

    def __post_init__(self):
        if self.label_smoothing < 0.0 or self.label_smoothing >= 1.0:
            raise ValueError("label_smoothing must be in the range [0, 1)")
        if self.class_weights is not None:
            if not self.class_weights:
                raise ValueError("class_weights must not be empty if provided")
            if any(not (w <= 0.0 or math.isfinite(w)) for w in self.class_weights):
                raise ValueError("class_weights must be non-negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class EpochResult:
    loss_sum: float
    loss_weighted_sum: float
    num_correct: float
    num_samples: int
    num_batches: int
    duration_seconds: float  # Duration in seconds

    @property
    def throughput(self) -> float:
        """Calculate throughput as samples processed per second."""
        if self.duration_seconds <= 0:
            raise ValueError(
                "duration_seconds must be positive to calculate throughput"
            )
        return self.num_samples / self.duration_seconds

    @property
    def accuracy(self) -> float:
        return self.num_correct / self.num_samples if self.num_samples > 0 else 0.0

    @property
    def loss(self) -> float:
        return self.loss_sum / self.loss_weighted_sum if self.loss_weighted_sum > 0 else 0.0


class Precision(StrEnum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingSpec:
    epochs: int = 10
    precision: Precision = Precision.FP32
    max_grad_norm: float | None = None
    
    def __post_init__(self):
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.max_grad_norm is not None:
            if (not math.isfinite(self.max_grad_norm)) or self.max_grad_norm <= 0.0:
                raise ValueError("max_grad_norm must be positive if provided")
            
@dataclass(frozen=True, slots=True, kw_only=True)
class EpochRecord:
    epoch: int
    train_result: EpochResult
    eval_result: EpochResult
    learning_rates: tuple[float, ...]
    
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingResult:
    history: tuple[EpochRecord, ...]
    duration_seconds: float  # Total training duration in seconds
    
    @property
    def num_epochs(self) -> int:
        return len(self.history)
    @property
    def best_epoch(self) -> EpochRecord:
        return min(
            self.history,
            key=lambda record: record.eval_result.loss
        )
        
    @property
    def last_epoch(self) -> EpochRecord:
        return self.history[-1] if self.history else None