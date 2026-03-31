from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from utils import save_image_grid, Timer


class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float = 0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1 / num_embeddings, 1 / num_embeddings)

    def forward(self, z_e):
        flat = z_e.view(-1, self.embedding_dim)
        distances = (
            torch.sum(flat**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2 * torch.matmul(flat, self.embedding.weight.t())
        )
        encoding_indices = torch.argmin(distances, dim=1)
        z_q = self.embedding(encoding_indices).view_as(z_e)

        codebook_loss = torch.mean((z_q.detach() - z_e) ** 2)
        commitment_loss = torch.mean((z_q - z_e.detach()) ** 2)
        loss = codebook_loss + self.commitment_cost * commitment_loss

        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, loss


class VQVAE(nn.Module):
    def __init__(self, latent_dim=16, num_embeddings=64, commitment_cost=0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
        )
        self.quantizer = VectorQuantizer(num_embeddings, latent_dim, commitment_cost)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 28 * 28),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z_e = self.encoder(x)
        z_q, vq_loss = self.quantizer(z_e)
        recon = self.decoder(z_q).view(-1, 1, 28, 28)
        return recon, vq_loss


def run_vqvae(
    train_loader,
    test_loader,
    output_dir: Path,
    device,
    latent_dim=16,
    num_embeddings=64,
    commitment_cost=0.25,
    epochs=3,
    lr=1e-3,
):
    model = VQVAE(latent_dim, num_embeddings, commitment_cost).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    mse_criterion = nn.MSELoss()

    timer = Timer()
    model.train()
    for _ in range(epochs):
        for x, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            recon, vq_loss = model(x)
            recon_loss = mse_criterion(recon, x)
            loss = recon_loss + vq_loss
            loss.backward()
            optimizer.step()

    model.eval()
    total_mse = 0.0
    num = 0
    sample_in = None
    sample_out = None

    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            recon, _ = model(x)
            total_mse += ((recon - x) ** 2).sum().item()
            num += x.numel()
            if sample_in is None:
                sample_in = x[:8]
                sample_out = recon[:8]

    mse = total_mse / num

    save_image_grid(sample_in, output_dir / "task5_vqvae_input.png")
    save_image_grid(sample_out, output_dir / "task5_vqvae_reconstruction.png")

    return {
        "method": "VQ-VAE",
        "reconstruction_mse": float(mse),
        "train_time_sec": timer.elapsed(),
        "latent_dim": latent_dim,
        "params": sum(p.numel() for p in model.parameters()),
    }
