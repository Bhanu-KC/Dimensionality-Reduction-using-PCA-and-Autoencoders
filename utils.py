import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_image_grid(tensor_batch: torch.Tensor, filename: Path, n: int = 8) -> None:
    tensor_batch = tensor_batch.detach().cpu()
    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.2))
    for i in range(n):
        axes[i].imshow(tensor_batch[i, 0], cmap="gray")
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.start
