
import torch
import math

from torch import nn
from torch.utils.data import DataLoader
import pytest

from vision_model_benchmark.training.engine import train_epoch, evaluate_epoch
from vision_model_benchmark.training.precision import Precision, build_grad_scaler
from vision_model_benchmark.models.contracts import TrainingMode


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture
def model() -> torch.nn.Module:
    torch.manual_seed(42)
    return torch.nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 3)
    )


@pytest.fixture
def dataloader() -> DataLoader:
    generator = torch.Generator().manual_seed(42)
    images = torch.randn(34, 4, generator=generator)
    labels = torch.randint(0, 3, (34,), generator=generator)
    dataset = torch.utils.data.TensorDataset(images, labels)
    
    return DataLoader(dataset, batch_size=8, shuffle=True)

def test_train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> None:
    model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1,
    )

    scaler = build_grad_scaler(
        Precision.FP32,
        device,
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    result = train_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        mode=TrainingMode.FROM_SCRATCH,
        precision=Precision.FP32,
        scaler=scaler,
    )

    assert result.num_samples == 34
    assert result.num_batches == 5

    assert math.isfinite(result.loss)
    assert result.loss >= 0

    assert 0 <= result.accuracy <= 1
    assert result.duration_seconds > 0
    assert result.throughput > 0

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            model.parameters(),
            strict=True,
        )
    )
    
@pytest.mark.parametrize("weighted", [False, True])
def test_evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    weighted: bool,
) -> None:
    model.to(device)

    weight = (
        torch.tensor([1.0, 2.0, 3.0], device=device)
        if weighted
        else None
    )

    criterion = nn.CrossEntropyLoss(weight=weight)

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    result = evaluate_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        precision=Precision.FP32,
    )

    images, labels = dataloader.dataset.tensors

    model.eval()

    with torch.inference_mode():
        logits = model(images.to(device))
        labels = labels.to(device)

        expected_loss = criterion(
            logits,
            labels,
        ).item()

        expected_accuracy = (
            (logits.argmax(dim=1) == labels)
            .float()
            .mean()
            .item()
        )

    assert result.num_samples == 34
    assert result.num_batches == 5

    assert result.loss == pytest.approx(expected_loss)
    assert result.accuracy == pytest.approx(expected_accuracy)

    assert not model.training

    assert all(
        torch.equal(old, new)
        for old, new in zip(
            before,
            model.parameters(),
            strict=True,
        )
    )
    
    
def test_feature_extraction(
    dataloader: DataLoader,
    device: torch.device,
) -> None:
    backbone = nn.Sequential(
        nn.Linear(4, 8),
        nn.BatchNorm1d(8),
        nn.ReLU(),
        nn.Dropout(0.5),
    )

    head = nn.Linear(8, 3)

    backbone.requires_grad_(False)

    model = nn.Sequential(backbone, head).to(device)

    backbone_before = {
        name: value.detach().clone()
        for name, value in backbone.state_dict().items()
    }

    head_before = head.weight.detach().clone()

    optimizer = torch.optim.SGD(
        head.parameters(),
        lr=0.1,
    )

    result = train_epoch(
        model=model,
        dataloader=dataloader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        device=device,
        mode=TrainingMode.FEATURE_EXTRACTION,
        precision=Precision.FP32,
        scaler=build_grad_scaler(Precision.FP32, device),
    )

    assert result.num_samples == 34

    # Backbone parameters and buffers remain unchanged.
    for name, value in backbone.state_dict().items():
        assert torch.equal(value, backbone_before[name])

    # Frozen parameters have no gradients.
    assert all(
        p.grad is None
        for p in backbone.parameters()
    )

    # Classification head has been updated.
    assert not torch.equal(head.weight, head_before)

    # Correct module training modes.
    assert not backbone.training
    assert head.training