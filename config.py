from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProjectConfig:
    dataset_name: str = "MNIST"
    data_dir: str = "data"
    output_dir: str = "output"

    batch_size: int = 128
    train_subset_size: int = 12000
    test_subset_size: int = 2500

    pca_components: int = 2
    latent_dim_ae: int = 32
    latent_dim_vae: int = 16
    latent_dim_vqvae: int = 16

    vq_num_embeddings: int = 64
    vq_commitment_cost: float = 0.25

    epochs_ae: int = 3
    epochs_vae: int = 3
    epochs_vqvae: int = 3
    lr: float = 1e-3

    seed: int = 42
    device: str = "cpu"

    def output_path(self) -> Path:
        path = Path(self.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
