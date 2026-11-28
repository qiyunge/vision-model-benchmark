import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from vision_model_benchmark.models.contracts import TrainingMode
from vision_model_benchmark.training.contracts import (
    LossSpec,
    OptimizerName,
    OptimizerSpec,
    Precision,
    SchedulerName,
    SchedulerSpec,
    TrainingSpec,
)
from vision_model_benchmark.training.trainer import Trainer

@pytest.fixture
def dataloaders() -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(42)

    features = torch.randn(100, 4, generator=generator)

    labels = (features[:, 0] > 0).long()

    train_dataset = TensorDataset(
        features[:80],
        labels[:80],
    )

    val_dataset = TensorDataset(
        features[80:],
        labels[80:],
    )

    return (
        DataLoader(train_dataset, batch_size=16),
        DataLoader(val_dataset, batch_size=16),
    )
    
@pytest.fixture
def trainer() -> Trainer:
    torch.manual_seed(42)

    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )

    return Trainer(
        model=model,
        num_classes=2,
        mode=TrainingMode.FROM_SCRATCH,
        device=torch.device("cpu"),
        training_spec=TrainingSpec(
            epochs=3,
            precision=Precision.FP32,
        ),
        optimizer_spec=OptimizerSpec(
            name=OptimizerName.SGD,
            learning_rate=0.1,
            momentum=0.0,
            weight_decay=0.0,
        ),
        scheduler_spec=SchedulerSpec(
            name=SchedulerName.STEP,
            step_size=1,
            gamma=0.5,
        ),
        loss_spec=LossSpec(),
    )
    
def test_trainer_fit(
    trainer: Trainer,
    dataloaders: tuple[DataLoader, DataLoader],
) -> None:
    train_loader, val_loader = dataloaders

    result = trainer.fit(
        train_loader,
        val_loader,
    )

    assert result.num_epochs == 3
    assert len(result.history) == 3
    assert result.duration_seconds > 0

    for epoch, record in enumerate(
        result.history,
        start=1,
    ):
        assert record.epoch == epoch

        assert record.train_result.num_samples == 80
        assert record.train_result.num_batches == 5

        assert record.eval_result.num_samples == 20
        assert record.eval_result.num_batches == 2

        assert 0 <= record.train_result.accuracy <= 1
        assert 0 <= record.eval_result.accuracy <= 1

    assert result.last_epoch == result.history[-1]

    assert result.best_epoch.eval_result.loss == min(
        record.eval_result.loss
        for record in result.history
    )
    
def test_trainer_scheduler(
    trainer: Trainer,
    dataloaders: tuple[DataLoader, DataLoader],
) -> None:
    train_loader, val_loader = dataloaders

    result = trainer.fit(
        train_loader,
        val_loader,
    )

    learning_rates = [
        record.learning_rates[0]
        for record in result.history
    ]

    assert learning_rates == pytest.approx([
        0.1,
        0.05,
        0.025,
    ])

    assert trainer.optimizer.param_groups[0]["lr"] == (
        pytest.approx(0.0125)
    )