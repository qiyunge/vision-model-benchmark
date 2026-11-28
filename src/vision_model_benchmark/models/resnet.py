from torchvision.models.resnet  import ResNet
from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights,
    resnet18,
    resnet50,
)
from torch import nn
from opentelemetry import trace

from vision_model_benchmark.models.contracts import ModelSpec, ModelName, TrainingMode

tracer = trace.get_tracer(__name__)
def build_resnet(spec:ModelSpec) ->ResNet:
    
    with tracer.start_as_current_span("build_resnet"):
        
        
        match spec.name:
            case ModelName.RESNET18:
                model = resnet18(weights=ResNet18_Weights.DEFAULT if spec.pretrained else None)
            case ModelName.RESNET50:
                model = resnet50(weights=ResNet50_Weights.DEFAULT if spec.pretrained else None)
            case _:
                raise ValueError(f"Unsupported model name: {spec.name}")
            
        if spec.freeze_backbone:
            model.requires_grad_(False)
            
        model.fc = nn.Linear(
            model.fc.in_features,
            spec.num_classes
        )
        
        return model