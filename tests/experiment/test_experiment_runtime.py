from pathlib import Path

from vision_model_benchmark.experiment.config import (
    load_experiment_config,
)
from vision_model_benchmark.experiment.runtime import (
    ExperimentRuntime,
    initialize_experiment_runtime,
)


def test_initialize_experiment_runtime() -> None:
    config = load_experiment_config(Path("configs/experiments/resnet18.yaml"))
    runtime = initialize_experiment_runtime(config)

    assert isinstance(runtime, ExperimentRuntime)
    assert runtime.seed == 42
    assert isinstance(runtime.device, Path) or runtime.device.type in ["cpu", "cuda"]
