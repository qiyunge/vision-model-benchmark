from time import perf_counter

import torch
from tqdm.auto import tqdm
from opentelemetry import trace
from torch import nn
from torch.utils.data import DataLoader


from ..models.contracts import TrainingMode
from .accumulator import EpochAccumulator
from .contracts import EpochResult
from .precision import Precision, resolve_dtype
from .callbacks import BatchCallback

tracer = trace.get_tracer(__name__)


def set_training_mode(model: nn.Module, mode: TrainingMode) -> None:

    if mode != TrainingMode.FEATURE_EXTRACTION:
        model.train()
        return

    model.eval()

    for module in model.modules():
        if any(p.requires_grad for p in module.parameters(recurse=False)):
            module.train()


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    mode: TrainingMode,
    precision: Precision,
    scaler: torch.amp.GradScaler,
    max_grad_norm: float | None = None,
    callbacks: list[BatchCallback] | None = None,
) -> EpochResult:
    with tracer.start_as_current_span("training.epoch.train") as span:
        set_training_mode(model, mode)

        accumulator = EpochAccumulator(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        
        for callback in callbacks or []:
            callback.on_start(len(dataloader))
        start = perf_counter() 
        try:
            for batch_index, (images, labels) in enumerate(dataloader):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                for callback in callbacks or []:
                    callback.on_batch_start(batch_index)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=device.type,
                    dtype=resolve_dtype(precision),
                    enabled=precision != Precision.FP32,
                ):
                    logits = model(images)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()

                if max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                scaler.step(optimizer)
                scaler.update()

                accumulator.update(loss, logits, labels, criterion)
                #hook
                for callback in callbacks or []:
                    callback.on_batch_end(batch_index)
        finally:
            for callback in callbacks or []:
                callback.on_end()
                
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        results = accumulator.result(perf_counter() - start)
        span.set_attributes(
            {
                "training.num_samples": results.num_samples,
                "training.num_batches": results.num_batches,
                "training.mode": mode.value,
                "training.device": str(device),
                "training.precision": precision.value,
                "training.scaler": str(scaler),
            }
        )

        return results


@torch.inference_mode()
def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    precision: Precision,
    callbacks: list[BatchCallback] | None = None,
) -> EpochResult:
    with tracer.start_as_current_span("training.epoch.evaluate") as span:
        model.eval()

        accumulator = EpochAccumulator(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        for callback in callbacks or []:
            callback.on_start(len(dataloader))
        try:
            for batch_index, (images, labels) in enumerate(dataloader):
                for callback in callbacks or []:
                    callback.on_batch_start(batch_index)
                    
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                with torch.autocast(
                    device_type=device.type,
                dtype=resolve_dtype(precision),
                enabled=precision != Precision.FP32,
            ):
                    logits = model(images)
                    loss = criterion(logits, labels)

                accumulator.update(loss, logits, labels, criterion)
                for callback in callbacks or []:
                    callback.on_batch_end(batch_index)
        finally:
            for callback in callbacks or []:
                callback.on_end()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        results = accumulator.result(perf_counter() - start)
        span.set_attributes(
            {
                "evaluation.num_samples": results.num_samples,
                "evaluation.num_batches": results.num_batches,
                "evaluation.device": str(device),
            }
        )

        return results
