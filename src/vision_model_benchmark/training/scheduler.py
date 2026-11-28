from opentelemetry import trace
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LRScheduler,
    ReduceLROnPlateau,
    StepLR,
)

from vision_model_benchmark.training.contracts import SchedulerName, SchedulerSpec

type Scheduler = LRScheduler | ReduceLROnPlateau


tracer = trace.get_tracer(__name__)


def build_scheduler(
    optimizer: Optimizer, scheduler_spec: SchedulerSpec, *, epochs: int
) -> Scheduler | None:
    with tracer.start_as_current_span("training.build.scheduler") as span:
        span.set_attributes(
            {
                "scheduler.name": scheduler_spec.name.value,
                "training.epochs": epochs,
            }
        )

        if epochs <= 0:
            return None
        match scheduler_spec.name:
            case SchedulerName.NONE:
                return None

            case SchedulerName.STEP:
                return StepLR(
                    optimizer=optimizer,
                    step_size=scheduler_spec.step_size,
                    gamma=scheduler_spec.gamma,
                )
            case SchedulerName.COSINE:
                return CosineAnnealingLR(
                    optimizer=optimizer,
                    T_max=epochs,
                    eta_min=scheduler_spec.min_lr,
                )
            case SchedulerName.PLATEAU:
                return ReduceLROnPlateau(
                    optimizer=optimizer,
                    mode="min",
                    factor=scheduler_spec.gamma,
                    patience=scheduler_spec.patience,
                    min_lr=scheduler_spec.min_lr,
                )

            case _:
                raise ValueError(f"Unsupported scheduler: {scheduler_spec.name}")


def step_scheduler(
    scheduler: Scheduler | None, *, val_loss: float | None = None
) -> None:
    if scheduler is None:
        return
    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(val_loss)
    else:
        scheduler.step()
