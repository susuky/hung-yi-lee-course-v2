"""Conditional 64x64 anime GAN used by the HW3 follow-along."""
from __future__ import annotations
import re
import torch
from torch import nn
from torch.nn import functional as F

HAIR = ["aqua", "black", "blonde", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "white"]
EYES = ["aqua", "black", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "yellow"]
NOISE_DIM = 100
COND_DIM = len(HAIR) + len(EYES)

def parse_description(text: str) -> tuple[int, int]:
    text = text.lower().strip()
    hair = re.findall(r"\b([a-z]+)\s+hair\b", text)
    eyes = re.findall(r"\b([a-z]+)\s+eyes\b", text)
    if len(hair) != 1 or len(eyes) != 1:
        raise ValueError("Use one hair color and one eye color: e.g. blue hair red eyes")
    # This companion explicitly treats yellow hair as the source label blonde.
    hair = "blonde" if hair[0] == "yellow" else hair[0]
    eye = eyes[0]
    if hair not in HAIR or eye not in EYES:
        raise ValueError(f"Unsupported color pair: {hair} hair, {eye} eyes")
    return HAIR.index(hair), EYES.index(eye)

def encode_labels(labels: torch.Tensor) -> torch.Tensor:
    return torch.cat([F.one_hot(labels[:, 0], len(HAIR)), F.one_hot(labels[:, 1], len(EYES))], 1).float()

def initialize(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)

class Generator(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        self.base = base
        self.text = nn.Sequential(nn.Linear(COND_DIM, 16), nn.LeakyReLU(0.2))
        self.fc = nn.Linear(NOISE_DIM + 16, base * 8 * 4 * 4)
        self.net = nn.Sequential(
            nn.BatchNorm2d(base * 8), nn.ReLU(),
            nn.ConvTranspose2d(base * 8, base * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 4), nn.ReLU(),
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2), nn.ReLU(),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base), nn.ReLU(),
            nn.ConvTranspose2d(base, 3, 4, 2, 1), nn.Tanh(),
        )
        self.apply(initialize)

    def forward(self, z, conditions):
        x = self.fc(torch.cat([z, self.text(conditions)], 1))
        return self.net(x.reshape(-1, self.base * 8, 4, 4))

class Discriminator(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(3, base, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base * 4, base * 8, 4, 2, 1), nn.LeakyReLU(0.2),
        )
        self.text = nn.Sequential(nn.Linear(COND_DIM, 16), nn.LeakyReLU(0.2))
        self.joint = nn.Sequential(
            nn.Conv2d(base * 8 + 16, base * 8, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base * 8, 1, 4),
        )
        self.apply(initialize)

    def forward(self, images, conditions):
        features = self.image(images)
        text = self.text(conditions)[:, :, None, None].expand(-1, -1, 4, 4)
        return self.joint(torch.cat([features, text], 1)).flatten()

def discriminator_loss(real, fake, wrong_text=None, wrong_image=None):
    positive = 0.5 * (real - 1).square().mean()
    if wrong_text is None:
        return positive + 0.5 * fake.square().mean()
    return positive + 0.25 * fake.square().mean() + 0.125 * wrong_text.square().mean() + 0.125 * wrong_image.square().mean()

def generator_loss(fake):
    return 0.5 * (fake - 1).square().mean()
