
import random

import numpy as np
from dataclasses import dataclass
import torch
from opentelemetry import trace
from typing_extensions import Literal

from vision_model_benchmark.experiment.config import ExperimentConfig

tracer = trace.get_tracer(__name__)

def resolve_device(
    device:Literal["cpu", "cuda", "auto"])->torch.device:

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this system.")
    
    return torch.device(device)

def set_seed(seed:int)->None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentRuntime:
    device: torch.device
    seed: int
    
def initialize_experiment_runtime(
    config: ExperimentConfig,
)->ExperimentRuntime:
    with tracer.start_as_current_span("experiment.runtime.initialize") as span:
        span.set_attributes(
            {
                "experiment.seed": config.seed,
                "experiment.device": config.device,
                "experiment.torch_version": str(torch.__version__),
            }
        )
    device = resolve_device(config.device)
    set_seed(config.seed)
    
    if device.type == "cuda":
        span.set_attribute("experiment.cuda_device_name", torch.cuda.get_device_name(device))
    
    return ExperimentRuntime(
        device=device,
        seed=config.seed,
    )
        