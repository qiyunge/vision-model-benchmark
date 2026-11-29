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
) -> EpochResult:
    with tracer.start_as_current_span("training.epoch.train") as span:
        set_training_mode(model, mode)

        accumulator = EpochAccumulator(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start = perf_counter()
        
        with tqdm( dataloader, unit="batch", desc="Training", leave=False, dynamic_ncols=True) as progress:

            for images, labels in progress:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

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
) -> EpochResult:
    with tracer.start_as_current_span("training.epoch.evaluate") as span:
        model.eval()

        accumulator = EpochAccumulator(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()

        with tqdm( dataloader, unit="batch", desc="Evaluating", leave=False, dynamic_ncols=True) as progress:
            for images, labels in progress:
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
