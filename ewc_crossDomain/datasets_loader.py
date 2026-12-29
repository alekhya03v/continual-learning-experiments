from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split
import numpy as np

batch_size = 128


transform_gray_to_rgb = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

transform_rgb = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])


def filter_classes(dataset, allowed_classes):
    indices = []

    if hasattr(dataset, "targets"):
        targets = dataset.targets
    elif hasattr(dataset, "labels"):
        targets = dataset.labels
    else:
        raise ValueError("Dataset does not have targets or labels attribute.")

    if not isinstance(targets, list):
        targets = list(targets)

    allowed_classes = set(allowed_classes)

    for i, y in enumerate(targets):
        if int(y) in allowed_classes:
            indices.append(i)

    return Subset(dataset, indices)


def get_dataset(name, root="./data"):
    name = name.lower()

    if name == "mnist":
        train = datasets.MNIST(
            root, train=True, download=True, transform=transform_gray_to_rgb
        )
        test = datasets.MNIST(
            root, train=False, download=True, transform=transform_gray_to_rgb
        )

    elif name == "fashion":
        train = datasets.FashionMNIST(
            root, train=True, download=True, transform=transform_gray_to_rgb
        )
        test = datasets.FashionMNIST(
            root, train=False, download=True, transform=transform_gray_to_rgb
        )

    elif name == "cifar10":
        train = datasets.CIFAR10(
            root, train=True, download=True, transform=transform_rgb
        )
        test = datasets.CIFAR10(
            root, train=False, download=True, transform=transform_rgb
        )

    elif name == "svhn":
        train = datasets.SVHN(
            root, split="train", download=True, transform=transform_rgb
        )
        test = datasets.SVHN(
            root, split="test", download=True, transform=transform_rgb
        )

    elif name == "caltech101":
        full = datasets.Caltech101(
            root, download=True, transform=transform_rgb
        )

        # Keep only first 10 classes for compatibility with 10-class classifier
        # Caltech101 labels are stored in `y`
        labels = full.y
        allowed_classes = set(range(10))
        indices = [i for i, y in enumerate(labels) if int(y) in allowed_classes]

        filtered = Subset(full, indices)

        train_size = int(0.8 * len(filtered))
        test_size = len(filtered) - train_size
        train, test = random_split(filtered, [train_size, test_size])

    else:
        raise ValueError(f"Unknown dataset name: {name}")

    train_loader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    return train_loader, test_loader