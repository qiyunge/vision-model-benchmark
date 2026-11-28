import torch
from opentelemetry import trace
from torch import nn

from .contracts import LossSpec

tracer = trace.get_tracer(__name__)


def build_loss(loss_spec: LossSpec, *, num_classes: int) -> nn.CrossEntropyLoss:
    with tracer.start_as_current_span("training.build.loss") as span:
        span.set_attributes(
            {
                "loss.name": "cross_entropy",
                "loss.label_smoothing": loss_spec.label_smoothing,
                "loss.weights": loss_spec.class_weights,
            }
        )
        weight = None

        if loss_spec.class_weights is not None:
            if len(loss_spec.class_weights) != num_classes:
                raise ValueError(
                    f"Length of weights ({len(loss_spec.class_weights)}) does not match number of classes ({num_classes})"
                )

            weight = torch.tensor(loss_spec.class_weights, dtype=torch.float32)

        return nn.CrossEntropyLoss(
                weight=weight, label_smoothing=loss_spec.label_smoothing
            )
