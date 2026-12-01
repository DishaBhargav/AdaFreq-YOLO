import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualWaveGate(nn.Module):
    """
    Adaptive Frequency-Domain Filtering Module (WaveGate) for AdaFreq-YOLO.
    Uses fixed 2D Haar Wavelet kernels (100% ONNX/TensorRT compatible) + a lightweight
    weather-severity gate to enhance object edges in fog/rain without degrading clear frames.
    """
    def __init__(self, in_channels=3):
        super().__init__()
        # Fixed 2D Haar Wavelet filters (LL, LH, HL, HH)
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])

        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # (4, 1, 2, 2)
        filters = filters.repeat(in_channels, 1, 1, 1)              # (4*C, 1, 2, 2)
        self.register_buffer("haar_weights", filters)

        # Lightweight high-frequency edge refiner
        self.freq_refiner = nn.Sequential(
            nn.Conv2d(in_channels * 4, in_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False)
        )

        # Weather-Severity Gating Network (predicts alpha in)
        self.weather_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels * 4, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        # Learnable residual scale initialized near 0 so training starts safely at YOLOv11 baseline
        self.gamma = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        B, C, H, W = x.shape
        # Pad if odd dimensions
        pad_h, pad_w = H % 2, W % 2
        x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        # 2D Haar Wavelet Transform
        freq = F.conv2d(x_pad, self.haar_weights, stride=2, groups=C)

        # Predict weather-adaptive gate weight alpha: (B, 1, 1, 1)
        alpha = self.weather_gate(freq).view(B, 1, 1, 1)

        # Refine frequency bands and upsample back to original resolution
        enhanced_freq = self.freq_refiner(freq)
        enhanced_spatial = F.interpolate(enhanced_freq, size=(H, W), mode="bilinear", align_corners=False)

        # Residual fusion: in clear weather alpha -> 0; in severe weather alpha -> 1
        return x + (self.gamma * alpha * enhanced_spatial)
