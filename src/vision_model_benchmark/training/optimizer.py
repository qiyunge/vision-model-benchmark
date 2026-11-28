from opentelemetry import trace
from torch import nn
from torch.optim import SGD, Adam, AdamW, Optimizer

from vision_model_benchmark.training.contracts import OptimizerName, OptimizerSpec

tracer = trace.get_tracer(__name__)


def build_optimizer(model: nn.Module, spec: OptimizerSpec) -> Optimizer:
    with tracer.start_as_current_span("build_optimizer") as span:
        span.set_attributes(
            {
                "optimizer.name": spec.name.value,
                "optimizer.learning_rate": spec.learning_rate,
                "optimizer.weight_decay": spec.weight_decay,
            }
        )

        params = [p for p in model.parameters() if p.requires_grad]

        if not params:
            raise ValueError("No trainable parameters found in the model.")
        match spec.name:
            case OptimizerName.SGD:
                return SGD(
                    params=params,
                    lr=spec.learning_rate,
                    weight_decay=spec.weight_decay,
                    momentum=spec.momentum,
                )
            case OptimizerName.ADAM:
                return Adam(
                    params=params, lr=spec.learning_rate, weight_decay=spec.weight_decay
                )
            case OptimizerName.ADAMW:
                return AdamW(
                    params=params, lr=spec.learning_rate, weight_decay=spec.weight_decay
                )
            case _:
                raise ValueError(f"Unsupported optimizer name: {spec.name}")
