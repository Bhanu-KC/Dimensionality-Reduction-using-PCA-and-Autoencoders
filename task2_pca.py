from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def run_pca(x_train, y_train, output_dir: Path, n_components: int = 2) -> dict:
    x_flat = x_train.view(x_train.size(0), -1).numpy()
    y = y_train.numpy()

    pca = PCA(n_components=n_components, random_state=42)
    z = pca.fit_transform(x_flat)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(z[:, 0], z[:, 1], c=y, s=8, cmap="tab10", alpha=0.8)
    ax.set_title("Task 2: PCA Projection (MNIST)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.colorbar(scatter, ax=ax, label="Digit")
    plt.tight_layout()
    plt.savefig(output_dir / "task2_pca_scatter.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    explained = pca.explained_variance_ratio_
    ax.bar(np.arange(1, n_components + 1), explained)
    ax.set_title("Task 2: PCA Explained Variance")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    plt.tight_layout()
    plt.savefig(output_dir / "task2_pca_variance.png", dpi=180)
    plt.close(fig)

    return {
        "method": "PCA",
        "explained_variance_sum": float(explained.sum()),
        "components": n_components,
    }
