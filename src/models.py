import numpy as np
import torch
import torch.nn as nn


class MLPDense(nn.Module):
    def __init__(self, h1=512, h2=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, 10),
        )

    def forward(self, x):
        return self.net(x)


class MLPBig(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.net(x)


class MLPLocal(nn.Module):
    def __init__(self, patch=8, k=128, h2=640):
        super().__init__()
        self.patch = patch
        self.grid = 32 // patch
        self.locals = nn.ModuleList([nn.Linear(patch * patch * 3, k) for _ in range(self.grid ** 2)])
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.grid ** 2 * k, h2), nn.ReLU(),
            nn.Linear(h2, 10),
        )

    def forward(self, x):
        b = x.shape[0]
        p = x.view(b, 3, self.grid, self.patch, self.grid, self.patch)
        p = p.permute(0, 2, 4, 1, 3, 5).contiguous().view(b, self.grid ** 2, -1)
        h = torch.cat([lin(p[:, i]) for i, lin in enumerate(self.locals)], dim=1)
        return self.net(h)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 384), nn.ReLU(),
            nn.Linear(384, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class PixelPermute(nn.Module):
    def __init__(self, perm):
        super().__init__()
        self.register_buffer("perm", torch.as_tensor(np.asarray(perm), dtype=torch.long))

    def forward(self, x):
        b = x.shape[0]
        return x.flatten(1)[:, self.perm].view(b, 3, 32, 32)


class MLPPixelPermute(nn.Module):
    def __init__(self, perm):
        super().__init__()
        self.permute = PixelPermute(perm)
        self.mlp = MLPDense()

    def forward(self, x):
        return self.mlp(self.permute(x))


class CNNPixelPermute(nn.Module):
    def __init__(self, perm):
        super().__init__()
        self.permute = PixelPermute(perm)
        self.cnn = SimpleCNN()

    def forward(self, x):
        return self.cnn(self.permute(x))


class ConvAE(nn.Module):
    def __init__(self, bottleneck=64):
        super().__init__()
        self.bottleneck = bottleneck
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, bottleneck),
        )
        self.dec = nn.Sequential(
            nn.Linear(bottleneck, 128 * 8 * 8), nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1),
        )

    def forward(self, x):
        return self.dec(self.enc(x))

