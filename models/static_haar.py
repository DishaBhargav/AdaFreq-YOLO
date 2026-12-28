
import torch
import torch.nn as nn
import torch.nn.functional as F


class StaticHaarGate(nn.Module):

    def __init__(self, in_channels=3):
        super().__init__()

        # Fixed 2D Haar Wavelet filters
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])

        filters = torch.stack(
            [ll, lh, hl, hh], dim=0
        ).unsqueeze(1)

        filters = filters.repeat(in_channels, 1, 1, 1)

        self.register_buffer("haar_weights", filters)

        # Same frequency refiner as AdaFreq
        self.freq_refiner = nn.Sequential(
            nn.Conv2d(
                in_channels * 4,
                in_channels * 2,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(in_channels * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                in_channels * 2,
                in_channels,
                kernel_size=1,
                bias=False
            )
        )

        # Same learnable residual scale
        self.gamma = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        B, C, H, W = x.shape

        pad_h, pad_w = H % 2, W % 2

        x_pad = F.pad(
            x, (0, pad_w, 0, pad_h), mode="reflect"
        )

        # Haar Wavelet Transform
        freq = F.conv2d(
            x_pad,
            self.haar_weights,
            stride=2,
            groups=C
        )

        # Frequency refinement
        enhanced_freq = self.freq_refiner(freq)

        enhanced_spatial = F.interpolate(
            enhanced_freq,
            size=(H, W),
            mode="bilinear",
            align_corners=False
        )

        # Static residual fusion (alpha = 1)
        return x + self.gamma * enhanced_spatial
