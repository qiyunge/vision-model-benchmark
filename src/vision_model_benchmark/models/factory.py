from opentelemetry import trace
from torch import nn

from vision_model_benchmark.models.contracts import ModelName, ModelSpec

from .resnet import build_resnet
from .vit import build_vit

tracer = trace.get_tracer(__name__)


def build_model(spec: ModelSpec, *, num_classes: int) -> nn.Module:
    with tracer.start_as_current_span("model.build") as span:
        span.set_attributes(
            {
                "model.name": spec.name.value,
                "model.training_mode": spec.training_mode.value,
            }
        )

        match spec.name:
            case ModelName.RESNET18 | ModelName.RESNET50:
                model = build_resnet(spec, num_classes=num_classes)
            case ModelName.VIT_B_16:
                model = build_vit(spec, num_classes=num_classes)
            case _:
                raise ValueError(f"Unsupported model name: {spec.name}")

        return model
