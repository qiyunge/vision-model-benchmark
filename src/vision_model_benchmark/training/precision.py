

import torch

from vision_model_benchmark.training.contracts import Precision


def resolve_dtype(precision:Precision) -> torch.dtype:
    if precision == Precision.FP32:
        return torch.float32
    elif precision == Precision.FP16:
        return torch.float16
    elif precision == Precision.BF16:
        return torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision: {precision}")
    

def build_grad_scaler(
    precision:Precision,
    device:torch.device
) -> torch.amp.GradScaler:
    return torch.amp.GradScaler(
        device=device.type,
        enabled=(
            device.type == "cuda" and precision == Precision.FP16
        )
        
)  