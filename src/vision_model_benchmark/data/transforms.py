from torchvision import transforms as T

from vision_model_benchmark.data.contracts import TransformSpec



def create_transform(spec: TransformSpec, augment: bool = False) -> T.Compose:

    operations = []
    if augment:
        operations.extend(
            [
                T.RandomResizedCrop(spec.crop_size),
                T.RandomHorizontalFlip(),
            ]
        )
    else:
        operations.extend(
            [
                T.Resize(spec.resize_size),
                T.CenterCrop(spec.crop_size),
            ]
        )

    operations.extend(
        [
            T.ToTensor(),
            T.Normalize(mean=spec.mean, std=spec.std),
        ]
    )
    return T.Compose(operations)
