import torch
from torch import Tensor, nn

from .contracts import EpochResult


class EpochAccumulator:
    def __init__(self, device: torch.device) -> None:
        self._loss_sum = torch.zeros(
            (), device=device, dtype=torch.float32
        )
        self._loss_weight_sum = torch.zeros(
            (), device=device, dtype=torch.float32
        )
        self._num_correct = torch.zeros(
            (), device=device, dtype=torch.int64
        )

        self._num_samples = 0
        self._num_batches = 0

    @torch.no_grad()
    def update(
        self,
        loss: Tensor,
        logits: Tensor,
        labels: Tensor,
        criterion: nn.CrossEntropyLoss,
    ) -> None:
        batch_size = labels.size(0)

        if criterion.weight is None:
            loss_weight = batch_size
        else:
            loss_weight = criterion.weight[labels].sum()

        self._loss_sum += loss.detach() * loss_weight
        self._loss_weight_sum += loss_weight

        predictions = logits.argmax(dim=1)

        self._num_correct += (
            predictions == labels
        ).sum()

        self._num_samples += batch_size
        self._num_batches += 1

    def result(
        self,
        duration_seconds: float,
    ) -> EpochResult:
        if self._num_samples == 0:
            raise ValueError("No samples processed")

        return EpochResult(
            loss_sum=self._loss_sum.item(),
            loss_weighted_sum=self._loss_weight_sum.item(),
            num_correct=int(self._num_correct.item()),
            num_samples=self._num_samples,
            num_batches=self._num_batches,
            duration_seconds=duration_seconds,
        )