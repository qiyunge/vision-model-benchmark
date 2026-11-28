from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from vision_model_benchmark.data.contracts import DataSpec
from vision_model_benchmark.models.contracts import ModelSpec
from vision_model_benchmark.training.contracts import (
    LossSpec,
    OptimizerSpec,
    SchedulerSpec,
    TrainingSpec,
)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )
    name: str
    seed: int = Field(default=42, ge=0)
    device: Literal["cpu", "cuda", "auto"] = "auto"
    output_dir: Path = Path("output")

    data: DataSpec
    model: ModelSpec
    training: TrainingSpec = Field(default_factory=TrainingSpec)

    optimizer: OptimizerSpec = Field(default_factory=OptimizerSpec)
    scheduler: SchedulerSpec = Field(default_factory=SchedulerSpec)
    loss: LossSpec = Field(default_factory=LossSpec)


def load_experiment_config(path: Path) -> ExperimentConfig:
    with path.open("r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    return ExperimentConfig.model_validate(raw_config)
