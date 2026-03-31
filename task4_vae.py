from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from utils import save_image_grid, Timer


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
        )
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 28 * 28),
            nn.Sigmoid(),
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z).view(-1, 1, 28, 28)
        return recon, mu, logvar


def vae_loss(recon_x, x, mu, logvar):
    recon = nn.functional.mse_loss(recon_x, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl, recon


def run_vae(train_loader, test_loader, output_dir: Path, device, latent_dim=16, epochs=3, lr=1e-3):
    model = VAE(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    timer = Timer()
    model.train()
    for _ in range(epochs):
        for x, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            loss, _ = vae_loss(recon, x, mu, logvar)
            loss.backward()
            optimizer.step()

    model.eval()
    total_recon = 0.0
    num = 0
    sample_in = None
    sample_out = None
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            recon, mu, logvar = model(x)
            _, recon_term = vae_loss(recon, x, mu, logvar)
            total_recon += recon_term.item()
            num += x.numel()
            if sample_in is None:
                sample_in = x[:8]
                sample_out = recon[:8]

        z = torch.randn(8, latent_dim, device=device)
        generated = model.decoder(z).view(-1, 1, 28, 28)

    mse = total_recon / num

    save_image_grid(sample_in, output_dir / "task4_vae_input.png")
    save_image_grid(sample_out, output_dir / "task4_vae_reconstruction.png")
    save_image_grid(generated, output_dir / "task4_vae_generated.png")

    return {
        "method": "VAE",
        "reconstruction_mse": float(mse),
        "train_time_sec": timer.elapsed(),
        "latent_dim": latent_dim,
        "params": sum(p.numel() for p in model.parameters()),
    }
