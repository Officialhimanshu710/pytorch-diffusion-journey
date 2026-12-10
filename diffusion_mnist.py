"""
Educational DDPM on MNIST.
Run: python diffusion_mnist.py

This script trains the MiniUNet version and samples images.
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ---------------------------------------------------------
# 1. Setup
# ---------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

os.makedirs("outputs", exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

dataloader = DataLoader(
    dataset,
    batch_size=128,
    shuffle=True,
    drop_last=True
)

# ---------------------------------------------------------
# 2. Diffusion schedule
# ---------------------------------------------------------

T = 1000

betas = torch.linspace(1e-4, 0.02, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)


def add_noise(images, timesteps):
    noise = torch.randn_like(images)

    sqrt_alpha_bar = torch.sqrt(
        alphas_cumprod[timesteps]
    ).view(-1, 1, 1, 1)

    sqrt_one_minus_alpha_bar = torch.sqrt(
        1.0 - alphas_cumprod[timesteps]
    ).view(-1, 1, 1, 1)

    noisy_images = (
        sqrt_alpha_bar * images
        + sqrt_one_minus_alpha_bar * noise
    )

    return noisy_images, noise


# ---------------------------------------------------------
# 3. U-Net building block
# ---------------------------------------------------------

class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim=64):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.act = nn.SiLU()

    def forward(self, x, t_emb):
        h = self.act(self.conv1(x))
        time_features = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = h + time_features
        return self.act(self.conv2(h))


# ---------------------------------------------------------
# 4. Mini U-Net
# ---------------------------------------------------------

class MiniUNet(nn.Module):
    def __init__(self, time_dim=64):
        super().__init__()

        self.time_embed = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        self.down1 = Block(1, 32, time_dim)
        self.down2 = Block(32, 64, time_dim)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = Block(64, 128, time_dim)

        self.up1_trans = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )
        self.up1 = Block(128, 64, time_dim)

        self.up2_trans = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )
        self.up2 = Block(64, 32, time_dim)

        self.out = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x, t):
        t_emb = self.time_embed((t.float() / T).unsqueeze(-1))

        h1 = self.down1(x, t_emb)
        h2 = self.down2(self.pool(h1), t_emb)

        b = self.bottleneck(self.pool(h2), t_emb)

        u1 = self.up1_trans(b)
        u1 = self.up1(torch.cat([u1, h2], dim=1), t_emb)

        u2 = self.up2_trans(u1)
        u2 = self.up2(torch.cat([u2, h1], dim=1), t_emb)

        return self.out(u2)


# ---------------------------------------------------------
# 5. Training
# ---------------------------------------------------------

def train(model, epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, _ in dataloader:
            images = images.to(device)
            batch_size = images.shape[0]

            timesteps = torch.randint(
                0, T, (batch_size,), device=device
            )

            noisy_images, noise = add_noise(images, timesteps)
            predicted_noise = model(noisy_images, timesteps)
            loss = loss_fn(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f}")


# ---------------------------------------------------------
# 6. Reverse diffusion / sampling
# ---------------------------------------------------------

@torch.no_grad()
def sample_images(model, num_images=8):
    model.eval()
    x = torch.randn(num_images, 1, 28, 28, device=device)

    for t in reversed(range(T)):
        t_batch = torch.full(
            (num_images,),
            t,
            device=device,
            dtype=torch.long
        )

        predicted_noise = model(x, t_batch)

        alpha = alphas[t]
        alpha_bar = alphas_cumprod[t]
        beta = betas[t]

        x = (1 / torch.sqrt(alpha)) * (
            x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * predicted_noise
        )

        if t > 0:
            x = x + torch.sqrt(beta) * torch.randn_like(x)

    return x


def save_samples(images, filename="outputs/generated_digits.png"):
    images = images.detach().cpu()

    fig, axes = plt.subplots(1, len(images), figsize=(2 * len(images), 2))
    if len(images) == 1:
        axes = [axes]

    for ax, img in zip(axes, images):
        ax.imshow(img.squeeze(), cmap="gray", vmin=-1, vmax=1)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------
# 7. Run
# ---------------------------------------------------------

if __name__ == "__main__":
    model = MiniUNet().to(device)

    train(model, epochs=10)

    torch.save(model.state_dict(), "mnist_diffusion_unet.pth")
    print("Saved model weights to mnist_diffusion_unet.pth")

    generated = sample_images(model, num_images=8)
    save_samples(generated)
