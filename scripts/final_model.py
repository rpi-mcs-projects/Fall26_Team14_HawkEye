"""Generate a depth image from radar and score how well each image matches its radar input"""

import torch
from torch import nn


def radar_encoder():
    layers = []
    channels = [1, 4, 8, 12, 16, 24, 32]
    for before, after in zip(channels, channels[1:]):
        layers.extend(
            [
                nn.Conv3d(before, after, 3, 2, 1),
                nn.GroupNorm(1, after),
                nn.LeakyReLU(0.2),
            ]
        )
    return nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = radar_encoder()
        self.first = nn.ConvTranspose2d(32, 32, (1, 2))
        self.decoder = nn.ModuleList()
        channels = [32, 32, 24, 24, 16, 12, 8, 1]
        for i, (before, after) in enumerate(zip(channels, channels[1:])):
            conv = nn.ConvTranspose2d(before + (8 if i == 5 else 0), after, 4, 2, 1)
            self.decoder.append(
                nn.Sequential(conv, nn.GroupNorm(1, after), nn.ReLU())
                if after > 1
                else conv
            )

    def forward(self, radar, skips):
        z = self.first(self.encoder(radar).squeeze(2)).relu()
        for i, layer in enumerate(self.decoder):
            if i == 5:
                # at 32 by 64 pixels, each decoder location lines up with eight range estimates
                z = torch.cat([z, skips], dim=1)
            z = layer(z)
        return (torch.tanh(z) + 1) * 0.5


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.radar = radar_encoder()
        layers = []
        channels = [1, 4, 8, 12, 16, 24, 32, 32, 32]
        for before, after in zip(channels, channels[1:]):
            layers.extend([nn.Conv2d(before, after, 3, 2, 1), nn.LeakyReLU(0.2)])
        self.image = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.joint = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)
        )

    def forward(self, radar, image):
        return self.joint(
            torch.cat(
                [self.radar(radar).flatten(1), self.image(image).flatten(1)], dim=1
            )
        )
