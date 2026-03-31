from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from utils import save_image_grid, Timer


class BasicAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 28 * 28),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z).view(-1, 1, 28, 28)
        return x_hat


def run_autoencoder(train_loader, test_loader, output_dir: Path, device, latent_dim=32, epochs=3, lr=1e-3):
    model = BasicAutoencoder(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    timer = Timer()
    model.train()
    for _ in range(epochs):
        for x, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            recon = model(x)
            loss = criterion(recon, x)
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
            recon = model(x)
            total_mse += ((recon - x) ** 2).sum().item()
            num += x.numel()
            if sample_in is None:
                sample_in = x[:8]
                sample_out = recon[:8]

    mse = total_mse / num

    save_image_grid(sample_in, output_dir / "task3_ae_input.png")
    save_image_grid(sample_out, output_dir / "task3_ae_reconstruction.png")

    return {
        "method": "Basic Autoencoder",
        "reconstruction_mse": float(mse),
        "train_time_sec": timer.elapsed(),
        "latent_dim": latent_dim,
        "params": sum(p.numel() for p in model.parameters()),
    }
