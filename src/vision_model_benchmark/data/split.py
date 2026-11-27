import json
import logging
from dataclasses import asdict
from pathlib import Path

from opentelemetry import trace
from sklearn.model_selection import train_test_split

from .contracts import DatasetManifest, DatasetSplits, SampleRecord, SplitSpec

tracer = trace.get_tracer(__name__)
logger = logging.getLogger(__name__)


def create_splits(
    manifest: DatasetManifest, spec: SplitSpec, *, seed: int = 42
) -> DatasetSplits:
    with tracer.start_as_current_span("data.splits") as span:
        span.set_attributes(
            {
                "data.splits.val_ratio": spec.val_ratio,
                "data.splits.test_ratio": spec.test_ratio,
                "data.splits.seed": seed,
                "data.samples.count": len(manifest.samples),
            }
        )

        labels = [sample.label for sample in manifest.samples]

        train_val, test, train_val_labels, _ = train_test_split(
            manifest.samples,
            labels,
            test_size=spec.test_ratio,
            random_state=seed,
            stratify=labels,
        )

        train, val = train_test_split(
            train_val,
            test_size=spec.val_ratio / (1.0 - spec.test_ratio),
            random_state=seed,
            stratify=train_val_labels,
        )

        return DatasetSplits(train=tuple(train), val=tuple(val), test=tuple(test))


def validate_splits(
    manifest: DatasetManifest,
    splits: DatasetSplits,
) -> None:

    train = set(splits.train)
    val = set(splits.val)
    test = set(splits.test)

    expected = {sample for sample in manifest.samples}

    if (
        len(train) != len(splits.train)
        or len(val) != len(splits.val)
        or len(test) != len(splits.test)
    ):
        raise ValueError("Duplicate samples in splits")

    if not train or not val or not test:
        raise ValueError("Empty dataset split")

    if train & val or train & test or val & test:
        raise ValueError("Overlapping dataset splits")

    actual = train | val | test

    if actual != expected:
        raise ValueError(
            "Dataset split mismatch: "
            f"missing={len(expected - actual)}, "
            f"unexpected={len(actual - expected)}"
        )


def save_splits(splits: DatasetSplits, path: Path) -> None:
    with tracer.start_as_current_span("data.splits.save") as span:
        span.set_attribute("data.splits.path", str(path))

        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(json.dumps(asdict(splits), indent=4), encoding="utf-8")

        logger.info(f"Saved dataset splits to {path}")


def load_splits(path: Path) -> DatasetSplits:
    with tracer.start_as_current_span("data.splits.load") as span:
        span.set_attribute("data.splits.path", str(path))

        if not path.exists():
            raise FileNotFoundError(f"Dataset splits file not found: {path}")

        data = json.loads(path.read_text(encoding="utf-8"))

        splits = DatasetSplits(
            train=tuple(SampleRecord(**sample) for sample in data["train"]),
            val=tuple(SampleRecord(**sample) for sample in data["val"]),
            test=tuple(SampleRecord(**sample) for sample in data["test"]),
        )

        logger.info(f"Loaded dataset splits from {path}")

        return splits
