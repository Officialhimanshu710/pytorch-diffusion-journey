# Building a Diffusion Model from Scratch with PyTorch

A practical, beginner-friendly handbook for understanding and implementing a **Denoising Diffusion Probabilistic Model (DDPM)** on MNIST.

> Goal: learn the complete pipeline — load images, add noise, train a network to predict that noise, and generate new handwritten digits by reversing the diffusion process.

This project is intentionally small so the mechanics are visible. It is an educational DDPM implementation, not a production-quality image-generation system.

---

## Contents

1. [What is a diffusion model?](#1-what-is-a-diffusion-model)
2. [Project setup](#2-project-setup)
3. [Load and inspect MNIST](#3-load-and-inspect-mnist)
4. [Create the noise schedule](#4-create-the-noise-schedule)
5. [Forward diffusion: add noise](#5-forward-diffusion-add-noise)
6. [Build the first denoiser](#6-build-the-first-denoiser)
7. [Train the denoiser](#7-train-the-denoiser)
8. [Reverse diffusion: generate images](#8-reverse-diffusion-generate-images)
9. [Improve the network with a Mini U-Net](#9-improve-the-network-with-a-mini-u-net)
10. [Train the Mini U-Net](#10-train-the-mini-u-net)
11. [Sample from the Mini U-Net](#11-sample-from-the-mini-u-net)
12. [Important implementation notes](#12-important-implementation-notes)
13. [Troubleshooting](#13-troubleshooting)
14. [Revision sheet](#14-revision-sheet)
15. [Exercises](#15-exercises)

---

# 1. What is a diffusion model?

A diffusion model learns to generate data by learning how to reverse a gradual noising process.

For this project, the data is an MNIST image: a grayscale handwritten digit with dimensions **28 × 28**.

There are two processes:

### Forward process

Start with a real image and gradually add Gaussian noise.

```text
Clean digit (x₀)
      |
      | add a little noise
      v
    x₁
      |
      | add more noise
      v
    x₂
      |
     ...
      |
      v
Almost pure noise (x₉₉₉)
```

### Reverse process

Train a neural network to estimate the noise present at a particular timestep. At generation time, start with random noise and repeatedly remove the estimated noise.

```text
Random Gaussian noise (x₉₉₉)
      |
      | predict noise and take one reverse step
      v
    x₉₉₈
      |
     ...
      |
      v
    x₀ (generated digit)
```

**Core idea:** the network predicts the noise, not the clean image directly.

## Important terms

| Symbol / name | Meaning |
|---|---|
| `x0` | Original clean image |
| `xt` | Image at timestep `t`, after adding noise |
| `epsilon` / `noise` | Gaussian noise sampled during training |
| `epsilon_theta` | Noise predicted by the neural network |
| `T` | Total number of diffusion timesteps |
| `beta` | Noise amount scheduled for a timestep |
| `alpha` | `1 - beta`; per-step signal retention |
| `alpha_bar` | Cumulative signal retention up to timestep `t` |

## The learning objective

During training, we know exactly which noise was added. We ask the model to predict it, then compare its prediction with the real noise using mean squared error (MSE).

```text
Clean image + known random noise + timestep
                    |
                    v
              Noisy image
                    |
                    v
             Neural network
                    |
                    v
             Predicted noise
                    |
                    v
       MSE(predicted noise, real noise)
                    |
                    v
              Backpropagation
```

---

# 2. Project setup

## Suggested folder structure

```text
diffusion-mnist/
├── README.md
├── diffusion_mnist.py
├── requirements.txt
└── outputs/
```

## Install dependencies

Create `requirements.txt`:

```text
torch
torchvision
matplotlib
```

Install:

```bash
pip install -r requirements.txt
```

For PyTorch, choose the installation command appropriate for your operating system and CUDA setup from the official PyTorch installation selector: https://pytorch.org/get-started/locally/

## Imports and device

```python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
```

`device` selects a CUDA GPU when available; otherwise it uses the CPU. The model and tensors used together must be on the same device.

---

# 3. Load and inspect MNIST

```python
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
```

### What the transforms do

- `ToTensor()` converts an image to a PyTorch tensor and scales pixel values from `[0, 255]` to `[0, 1]`.
- `Normalize((0.5,), (0.5,))` applies `(pixel - 0.5) / 0.5`, mapping values from `[0, 1]` to `[-1, 1]`.
- `Compose()` runs the transforms in sequence.

MNIST is grayscale, so there is one mean and one standard deviation in `Normalize`.

### Inspect a batch

```python
images, labels = next(iter(dataloader))

print(images.shape)  # [128, 1, 28, 28]
print(labels.shape)  # [128]
print(images.min().item(), images.max().item())

plt.imshow(images[0].squeeze(), cmap="gray", vmin=-1, vmax=1)
plt.title(f"Label: {labels[0].item()}")
plt.axis("off")
plt.show()
```

The image tensor shape is:

```text
[batch size, channels, height, width]
[128,         1,        28,     28]
```

We use `vmin=-1` and `vmax=1` because the images are normalized to that range.

---

# 4. Create the noise schedule

We define how much noise is added at each timestep.

```python
T = 1000

betas = torch.linspace(1e-4, 0.02, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
```

### Understand each line

**`betas`**

A linearly increasing schedule from `0.0001` to `0.02`. It controls the variance of the noise added at each forward step.

**`alphas`**

```python
alphas = 1.0 - betas
```

Alpha represents the fraction of signal retained at an individual step.

**`alphas_cumprod`**

```python
alphas_cumprod = torch.cumprod(alphas, dim=0)
```

This is the cumulative product of alpha values. It tells us how much of the original signal remains after repeatedly applying the forward process up to timestep `t`.

Mathematically:

\[
\alpha_t = 1-\beta_t
\]

\[
\bar{\alpha}_t = \prod_{s=0}^{t}\alpha_s
\]

The bar in `alpha_bar` matters: it means cumulative product, not just the alpha value at one step.

---

# 5. Forward diffusion: add noise

A useful property of DDPM is that we can create a noisy image at any timestep directly. We do not need to add noise one timestep at a time.

The equation is:

\[
x_t =
\sqrt{\bar{\alpha}_t}x_0 +
\sqrt{1-\bar{\alpha}_t}\epsilon
\]

where `epsilon` is standard Gaussian noise.

## Implement `add_noise`

```python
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
```

### Why reshape with `.view(-1, 1, 1, 1)`?

For a batch of 128 images, the selected schedule values initially have shape `[128]`.

The images have shape `[128, 1, 28, 28]`.

Reshaping the schedule values to `[128, 1, 1, 1]` lets PyTorch broadcast one scale value across every pixel in its corresponding image.

### Try different timesteps

```python
images, _ = next(iter(dataloader))
images = images[:5].to(device)

timesteps = torch.tensor([0, 50, 150, 300, 600], device=device)
noisy_images, noise = add_noise(images, timesteps)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i in range(5):
    axes[0, i].imshow(images[i].cpu().squeeze(), cmap="gray", vmin=-1, vmax=1)
    axes[0, i].set_title("Original")
    axes[0, i].axis("off")

    axes[1, i].imshow(noisy_images[i].cpu().squeeze(), cmap="gray", vmin=-1, vmax=1)
    axes[1, i].set_title(f"t = {timesteps[i].item()}")
    axes[1, i].axis("off")

plt.tight_layout()
plt.show()
```

At small timesteps, the image should remain recognizable. At larger timesteps, noise should dominate.

---

# 6. Build the first denoiser

Our first network is a deliberately simple baseline. It receives a noisy image and a timestep, then returns a noise prediction with the same image shape.

```python
class TinyDenoiser(nn.Module):
    def __init__(self, time_dim=64):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim)
        )

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 1, kernel_size=3, padding=1)

        self.act = nn.ReLU()

    def forward(self, x, t):
        # Convert timestep to a normalized scalar feature.
        t = (t.float() / T).unsqueeze(1)
        t_emb = self.time_mlp(t)

        # Add timestep information to the image feature maps.
        h = self.act(self.conv1(x))
        h = h + t_emb[:, :, None, None]
        h = self.act(self.conv2(h))
        h = self.act(self.conv3(h))
        return self.conv4(h)
```

### What is the timestep embedding doing?

An image at timestep 20 is only slightly noisy; an image at timestep 900 is heavily corrupted.

The network needs to know *how noisy the image is expected to be*. We normalize the timestep and pass it through a small MLP (a sequence of linear layers and activation functions).

The resulting time features are added to the convolutional image features.

### Shape test

```python
model = TinyDenoiser().to(device)

fake_images = torch.randn(4, 1, 28, 28, device=device)
fake_t = torch.randint(0, T, (4,), device=device)

output = model(fake_images, fake_t)
print(output.shape)
```

Expected:

```text
torch.Size([4, 1, 28, 28])
```

The predicted noise must have the same shape as the noise target.

---

# 7. Train the denoiser

The training loop follows the same sequence every batch:

1. Load clean images.
2. Pick a random timestep for each image.
3. Generate random Gaussian noise.
4. Create noisy images using the forward equation.
5. Ask the model to predict the noise.
6. Compare predicted noise with the actual noise using MSE.
7. Backpropagate and update the model parameters.

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

epochs = 5

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for images, _ in dataloader:
        images = images.to(device)
        batch_size = images.shape[0]

        # Every image gets a random timestep.
        t = torch.randint(0, T, (batch_size,), device=device)

        # Create noisy images and retain the exact noise target.
        noisy_images, noise = add_noise(images, t)

        # Predict the noise.
        predicted_noise = model(noisy_images, t)

        # Measure prediction error.
        loss = loss_fn(predicted_noise, noise)

        # Update model parameters.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch + 1}/{epochs} | Loss: {average_loss:.4f}")
```

### Understand the optimizer steps

| Code | Purpose |
|---|---|
| `optimizer.zero_grad()` | Clear gradients left from the previous batch |
| `loss.backward()` | Calculate gradients of the loss |
| `optimizer.step()` | Update model parameters using those gradients |

The loss should generally trend downward, though it may fluctuate between epochs. A low training loss alone does not guarantee attractive generated images.

---

# 8. Reverse diffusion: generate images

After training, we can generate images without supplying real MNIST examples to the sampling function.

We begin with random Gaussian noise and move backward through the timesteps.

## Reverse update

The simplified DDPM mean update used here is:

\[
x_{t-1} =
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t -
\frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}
\epsilon_\theta(x_t,t)
\right)
+
\sigma_t z
\]

For this educational implementation, we use `sigma_t = sqrt(beta_t)` for non-final steps and sample `z` from standard Gaussian noise. More advanced implementations often use the DDPM posterior variance.

## Sampling function

```python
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

        # No extra noise after the final reverse step.
        if t > 0:
            x = x + torch.sqrt(beta) * torch.randn_like(x)

    return x
```

### Important pieces

- `@torch.no_grad()` disables gradient tracking because generation is not training.
- `model.eval()` switches layers such as Dropout and BatchNorm to evaluation behavior, if the model contains them.
- `reversed(range(T))` moves from timestep `T-1` down to `0`.
- `model(x, t_batch)` predicts the noise in the current batch.
- The update estimates the previous, slightly cleaner image.
- Random noise is added on non-final steps to make the reverse process stochastic.

## Display generated samples

```python
generated = sample_images(model, 8).cpu()

fig, axes = plt.subplots(1, 8, figsize=(12, 2))

for ax, img in zip(axes, generated):
    ax.imshow(img.squeeze(), cmap="gray", vmin=-1, vmax=1)
    ax.axis("off")

plt.tight_layout()
plt.show()
```

Because the training images were normalized to `[-1, 1]`, use `vmin=-1` and `vmax=1` when plotting.

---

# 9. Improve the network with a Mini U-Net

The tiny convolutional model is useful for learning the pipeline, but it has limited ability to combine fine details with larger image structure.

A U-Net uses:
- a **down path** to build increasingly compact feature maps,
- a **bottleneck** to process compact features,
- an **up path** to recover spatial resolution,
- **skip connections** to bring earlier high-resolution features into the up path.

For a 28 × 28 MNIST image:

```text
                 DOWN PATH
Input                 28 × 28
  |
Block 1               28 × 28, 32 channels  -----------+
  |                                                   |
MaxPool               14 × 14                           |
  |                                                   |
Block 2               14 × 14, 64 channels  ------+    |
  |                                              |    |
MaxPool               7 × 7                       |    |
  |                                              |    |
Bottleneck            7 × 7, 128 channels         |    |
  |                                              |    |
Transpose Conv        14 × 14                     |    |
  |                                              |    |
Concatenate <-------------------------------------+    |
  |                                                   |
Up Block              14 × 14, 64 channels             |
  |                                                   |
Transpose Conv        28 × 28                          |
  |                                                   |
Concatenate <------------------------------------------+
  |
Up Block              28 × 28, 32 channels
  |
1 × 1 Output Conv
  |
Predicted noise       28 × 28, 1 channel
```

The skip connections preserve details that may be lost during downsampling.

## 9.1 Build a reusable Block

```python
class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim=64):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.act = nn.SiLU()

    def forward(self, x, t_emb):
        h = self.act(self.conv1(x))

        # Inject timestep information into every spatial position.
        time_features = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = h + time_features

        return self.act(self.conv2(h))
```

The block performs two convolutions. Between them, it projects the timestep embedding to `out_ch` features and broadcasts those features over image height and width.

`SiLU` is a smooth activation function. It is commonly used in diffusion architectures.

## 9.2 Build MiniUNet

```python
class MiniUNet(nn.Module):
    def __init__(self, time_dim=64):
        super().__init__()

        self.time_embed = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        # Down path: 28 -> 14 -> 7
        self.down1 = Block(1, 32, time_dim)
        self.down2 = Block(32, 64, time_dim)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = Block(64, 128, time_dim)

        # Up path: 7 -> 14 -> 28
        self.up1_trans = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )
        self.up1 = Block(128, 64, time_dim)  # 64 + 64 skip features

        self.up2_trans = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )
        self.up2 = Block(64, 32, time_dim)   # 32 + 32 skip features

        self.out = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x, t):
        # Embed normalized timestep.
        t_emb = self.time_embed((t.float() / T).unsqueeze(-1))

        # Down path and save features for skip connections.
        h1 = self.down1(x, t_emb)                  # [B, 32, 28, 28]
        h2 = self.down2(self.pool(h1), t_emb)      # [B, 64, 14, 14]

        # Bottleneck.
        b = self.bottleneck(self.pool(h2), t_emb)  # [B, 128, 7, 7]

        # Up path with skip connections.
        u1 = self.up1_trans(b)                     # [B, 64, 14, 14]
        u1 = self.up1(torch.cat([u1, h2], dim=1), t_emb)

        u2 = self.up2_trans(u1)                    # [B, 32, 28, 28]
        u2 = self.up2(torch.cat([u2, h1], dim=1), t_emb)

        return self.out(u2)                        # [B, 1, 28, 28]
```

## 9.3 Understand the shape changes

Assume batch size `B`.

| Stage | Tensor shape |
|---|---|
| Input | `[B, 1, 28, 28]` |
| `down1` | `[B, 32, 28, 28]` |
| First max pool + `down2` | `[B, 64, 14, 14]` |
| Second max pool + bottleneck | `[B, 128, 7, 7]` |
| First transpose convolution | `[B, 64, 14, 14]` |
| Concatenate with `h2` | `[B, 128, 14, 14]` |
| `up1` | `[B, 64, 14, 14]` |
| Second transpose convolution | `[B, 32, 28, 28]` |
| Concatenate with `h1` | `[B, 64, 28, 28]` |
| `up2` | `[B, 32, 28, 28]` |
| Output convolution | `[B, 1, 28, 28]` |

### What does `torch.cat(..., dim=1)` do?

For image features, dimension 1 is the channel dimension.

At the first skip connection:

```python
torch.cat([u1, h2], dim=1)
```

Both tensors have spatial size `14 × 14`. Their channels are 64 each, so concatenation produces 128 channels.

At the second skip connection, 32 + 32 produces 64 channels.

**Concatenation joins feature channels; it does not add their values.**

### What does `ConvTranspose2d` do?

It is a learnable upsampling operation. Here, `kernel_size=2` and `stride=2` double the spatial dimensions:

- `7 × 7` becomes `14 × 14`
- `14 × 14` becomes `28 × 28`

---

# 10. Train the Mini U-Net

We now train the improved network using the same noise-prediction objective.

```python
model = MiniUNet().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for images, _ in dataloader:
        images = images.to(device)
        batch_size = images.shape[0]

        # Random timestep for each image.
        t = torch.randint(0, T, (batch_size,), device=device)

        # Sample the exact noise target.
        noise = torch.randn_like(images)

        sqrt_alpha_bar = torch.sqrt(
            alphas_cumprod[t]
        ).view(-1, 1, 1, 1)

        sqrt_one_minus = torch.sqrt(
            1.0 - alphas_cumprod[t]
        ).view(-1, 1, 1, 1)

        noisy_images = (
            sqrt_alpha_bar * images
            + sqrt_one_minus * noise
        )

        predicted_noise = model(noisy_images, t)
        loss = loss_fn(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(dataloader)
    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {average_loss:.4f}"
    )
```

The training logic is unchanged from the TinyDenoiser. We have replaced the network architecture, not the diffusion objective.

**Device note:** this script creates `betas`, `alphas`, and `alphas_cumprod` directly on `device`, so the schedule tensors and image tensors stay together.

---

# 11. Sample from the Mini U-Net

Use the same reverse process, but pass the trained Mini U-Net explicitly.

```python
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
```

Generate and display:

```python
generated = sample_images(model, 8).cpu()

fig, axes = plt.subplots(1, 8, figsize=(12, 2))

for ax, img in zip(axes, generated):
    ax.imshow(img.squeeze(), cmap="gray", vmin=-1, vmax=1)
    ax.axis("off")

plt.tight_layout()
plt.show()
```

Sampling performs 1000 sequential denoising steps in this implementation. It can therefore take noticeably longer than one model forward pass.

---

# 12. Important implementation notes

## A. `model.train()` versus `model.eval()`

- `model.train()` selects training behavior for layers such as Dropout and BatchNorm.
- `model.eval()` selects evaluation behavior for those layers.
- Neither one automatically enables or disables gradient tracking.

## B. `torch.no_grad()`

Use it during inference/sampling when gradients are not needed. It reduces memory use and avoids building an autograd graph.

## C. Why does the model predict noise?

We know the random noise used to corrupt each training image. That gives us a direct supervised target, so the model can learn a clear prediction task.

## D. Why is the output shape the same as the input image?

The target is the noise tensor, which has the same shape as the image. The predicted noise must therefore have the same shape too.

## E. Why use random timesteps during training?

The model must learn to denoise at many noise levels. Random timestep sampling exposes it to different stages of the diffusion process.

## F. Why does the U-Net use skip connections?

Downsampling helps the network learn broader structure but reduces spatial detail. Skip connections carry earlier feature maps to the matching upsampling stages.

## G. Why might generated images look poor?

Possible causes include:
- too few training epochs,
- a simple network with limited capacity,
- incorrect normalization or schedule,
- a model that has not converged,
- sampling implementation or variance choices,
- insufficient training time.

Do not judge the implementation only by whether the code runs. Inspect the loss and generated samples.

## H. A note about this sampling variance

This handbook uses `sqrt(beta_t)` as the standard deviation of the random noise added at each reverse step, matching the educational code from the tutorial. In the original DDPM formulation, the reverse posterior variance is often used instead. These are related but not identical choices.

---

# 13. Troubleshooting

| Problem | Likely cause | Check |
|---|---|---|
| `Expected all tensors to be on the same device` | Some tensors are on CPU and others on GPU | Move model, images, timesteps, and schedule tensors to the same device |
| Shape mismatch at `torch.cat` | Skip and upsampled feature maps have different height/width | Print `u1.shape`, `h2.shape`, `u2.shape`, `h1.shape` |
| Output shape is not `[B, 1, 28, 28]` | Network layer dimensions are incorrect | Check each convolution and transpose convolution |
| Generated output looks like random noise | Model is untrained or poorly trained | Train longer and inspect loss |
| Images look very dark/bright | Plot range does not match normalization | Use `vmin=-1, vmax=1` |
| Sampling is slow | 1000 sequential model evaluations | Expected for this simple full-step sampler |

---

# 14. Revision sheet

## The complete pipeline in 10 steps

1. Load MNIST and normalize images to `[-1, 1]`.
2. Define `T`, `betas`, `alphas`, and `alphas_cumprod`.
3. Select a random timestep for each training image.
4. Sample Gaussian noise with `torch.randn_like(images)`.
5. Create the noisy image using the forward diffusion equation.
6. Pass the noisy image and timestep to the neural network.
7. Predict the added noise and calculate MSE loss.
8. Backpropagate and update the model.
9. Start generation from random Gaussian noise.
10. Repeatedly predict noise and apply the reverse update until timestep zero.

## Quick formula recap

Forward noising:

\[
x_t =
\sqrt{\bar{\alpha}_t}x_0 +
\sqrt{1-\bar{\alpha}_t}\epsilon
\]

Noise-prediction loss:

\[
L = \mathbb{E}\left[
\|\epsilon-\epsilon_\theta(x_t,t)\|^2
\right]
\]

Schedule:

\[
\alpha_t=1-\beta_t
\qquad
\bar{\alpha}_t=\prod_{s=0}^{t}\alpha_s
\]

## PyTorch operations to remember

| Operation | Meaning |
|---|---|
| `torch.randn()` | Create random values from a standard normal distribution |
| `torch.randn_like(x)` | Create Gaussian noise with the same shape as `x` |
| `torch.randint()` | Generate random integer values |
| `torch.full()` | Create a tensor filled with one value |
| `torch.cumprod()` | Cumulative product |
| `.view(-1, 1, 1, 1)` | Reshape for broadcasting across image dimensions |
| `torch.cat(..., dim=1)` | Concatenate feature maps along channels |
| `nn.Conv2d` | 2D convolution |
| `nn.ConvTranspose2d` | Learnable upsampling convolution |
| `nn.MaxPool2d` | Downsample feature maps |
| `loss.backward()` | Compute gradients |
| `optimizer.step()` | Update model parameters |

## TinyDenoiser vs MiniUNet

| TinyDenoiser | MiniUNet |
|---|---|
| Simple convolution stack | Down path, bottleneck, and up path |
| Easier baseline | More expressive architecture |
| No skip connections | Uses skip connections |
| Good for learning the basic pipeline | Better at combining spatial details and broader features |

---

# 15. Exercises

Try these without immediately looking up the answer.

### Concept checks

1. Why does the model need the timestep as an input?
2. What is the difference between `alpha` and `alphas_cumprod`?
3. Why do we use the actual sampled noise as the training target?
4. Why is the output of the denoiser the same shape as the input?
5. Why does sampling start from random noise?
6. What does `model.eval()` do, and how is it different from `torch.no_grad()`?
7. Why do skip connections help a U-Net?
8. Why do we skip adding random noise at the final reverse step?

### Coding exercises

1. Change the number of generated images from 8 to 16.
2. Plot forward-noised images at timesteps 0, 100, 250, 500, and 900.
3. Print every intermediate tensor shape in `MiniUNet.forward()`.
4. Train the model for a different number of epochs and compare the loss.
5. Save the trained weights and load them before sampling.

Example checkpoint code:

```python
# Save weights
torch.save(model.state_dict(), "mnist_diffusion_unet.pth")

# Load weights into the same architecture
loaded_model = MiniUNet().to(device)
loaded_model.load_state_dict(
    torch.load("mnist_diffusion_unet.pth", map_location=device)
)
loaded_model.eval()
```

---

## Final understanding

A diffusion model is not simply a neural network that draws a digit. It learns a denoising task across many noise levels. Training teaches the network to estimate noise; generation repeatedly applies that learned estimate to transform random noise into a sample.

**If you understand the forward equation, the noise-prediction training loop, the timestep conditioning, and the reverse sampling loop, you understand the central mechanics of this DDPM project.**

## References

- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [Torchvision MNIST dataset](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
- [Denoising Diffusion Probabilistic Models — Ho et al. (2020)](https://arxiv.org/abs/2006.11239)
