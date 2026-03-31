from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import ProjectConfig


def load_mnist(config: ProjectConfig):
    transform = transforms.ToTensor()

    train_ds = datasets.MNIST(
        root=config.data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    test_ds = datasets.MNIST(
        root=config.data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    train_subset = Subset(train_ds, range(config.train_subset_size))
    test_subset = Subset(test_ds, range(config.test_subset_size))

    train_loader = DataLoader(train_subset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=config.batch_size, shuffle=False)

    return train_loader, test_loader, train_subset, test_subset


def summarize_dataset(train_subset, test_subset, output_dir: Path) -> dict:
    x_train = torch.stack([x for x, _ in train_subset])
    y_train = torch.tensor([y for _, y in train_subset])

    x_test = torch.stack([x for x, _ in test_subset])
    y_test = torch.tensor([y for _, y in test_subset])

    info = {
        "dataset": "MNIST",
        "train_shape": tuple(x_train.shape),
        "test_shape": tuple(x_test.shape),
        "num_classes": int(y_train.unique().numel()),
    }

    summary_file = output_dir / "task1_dataset_summary.txt"
    with open(summary_file, "w", encoding="utf-8") as f:
        for k, v in info.items():
            f.write(f"{k}: {v}\n")

    return {
        **info,
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
    }
