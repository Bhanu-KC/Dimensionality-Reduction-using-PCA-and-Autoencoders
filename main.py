from config import ProjectConfig
from task1_dataset import load_mnist, summarize_dataset
from task2_pca import run_pca
from task3_autoencoder import run_autoencoder
from task4_vae import run_vae
from task5_vqvae import run_vqvae
from task6_comparison import save_comparison
from utils import ensure_dir, get_device, set_seed


def main() -> None:
    config = ProjectConfig()
    set_seed(config.seed)

    output_dir = ensure_dir(config.output_dir)
    device = get_device(config.device)

    # Task 1: Dataset selection and loading.
    train_loader, test_loader, train_subset, test_subset = load_mnist(config)
    ds_info = summarize_dataset(train_subset, test_subset, output_dir)

    results = []
    results.append({
        "method": "Dataset",
        "reconstruction_mse": None,
        "train_time_sec": 0.0,
        "latent_dim": None,
        "params": None,
        "notes": f"{ds_info['dataset']} selected",
    })

    # Task 2: PCA dimensionality reduction and visualization.
    pca_result = run_pca(ds_info["x_train"], ds_info["y_train"], output_dir, config.pca_components)
    results.append({
        "method": pca_result["method"],
        "reconstruction_mse": None,
        "train_time_sec": 0.0,
        "latent_dim": pca_result["components"],
        "params": None,
        "notes": f"Explained variance sum={pca_result['explained_variance_sum']:.4f}",
    })

    # Task 3: Basic Autoencoder.
    ae_result = run_autoencoder(
        train_loader,
        test_loader,
        output_dir,
        device,
        latent_dim=config.latent_dim_ae,
        epochs=config.epochs_ae,
        lr=config.lr,
    )
    results.append(ae_result)

    # Task 4: Variational Autoencoder.
    vae_result = run_vae(
        train_loader,
        test_loader,
        output_dir,
        device,
        latent_dim=config.latent_dim_vae,
        epochs=config.epochs_vae,
        lr=config.lr,
    )
    results.append(vae_result)

    # Task 5: VQ-VAE (simple vector quantization implementation).
    vqvae_result = run_vqvae(
        train_loader,
        test_loader,
        output_dir,
        device,
        latent_dim=config.latent_dim_vqvae,
        num_embeddings=config.vq_num_embeddings,
        commitment_cost=config.vq_commitment_cost,
        epochs=config.epochs_vqvae,
        lr=config.lr,
    )
    results.append(vqvae_result)

    # Task 6: Comparison and analysis.
    save_comparison(results, output_dir)

    print("All tasks completed. Check the output folder for results.")


if __name__ == "__main__":
    main()
