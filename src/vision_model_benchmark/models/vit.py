from opentelemetry import trace
from torch import nn
from torchvision.models import VisionTransformer
from torchvision.models.vision_transformer import (
    ViT_B_16_Weights,
    vit_b_16,
)

from vision_model_benchmark.models.contracts import ModelName, ModelSpec, TrainingMode

tracer = trace.get_tracer(__name__)


def build_vit(spec: ModelSpec, *, num_classes: int) -> VisionTransformer:
    with tracer.start_as_current_span("build_vit") as span:
        span.set_attributes(
            {
                "model.name": spec.name,
                "model.pretrained": spec.training_mode != TrainingMode.FROM_SCRATCH,
                "model.num_classes": num_classes,
            }
        )

        match spec.name:
            case ModelName.VIT_B_16:
                model = vit_b_16(
                    weights=ViT_B_16_Weights.DEFAULT
                    if spec.training_mode != TrainingMode.FROM_SCRATCH
                    else None
                )
            case _:
                raise ValueError(f"Unsupported model name: {spec.name}")
        if spec.freeze_backbone:
            model.requires_grad_(False)

        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

        span.set_attribute(
            "model.parameters.total", sum(p.numel() for p in model.parameters())
        )

        return model
