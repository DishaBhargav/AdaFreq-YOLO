#This attaches our ResidualWaveGate right onto the front of yolo11s.pt so we can train both Baseline YOLOv11 and AdaFreq-YOLO with a single command
import torch
import torch.nn as nn
from ultralytics import YOLO
from models.wavelet_gate import ResidualWaveGate

class AdaFreqWrapper(nn.Module):
    """Wraps YOLOv11's detection model with the ResidualWaveGate front-end."""
    def __init__(self, yolo_model):
        super().__init__()
        self.wave_gate = ResidualWaveGate(in_channels=3)
        self.yolo_model = yolo_model

    def forward(self, x, *args, **kwargs):
        x_enhanced = self.wave_gate(x)
        return self.yolo_model(x_enhanced, *args, **kwargs)

def build_adafreq_yolo(weights="yolo11s.pt"):
    yolo = YOLO(weights)
    # Inject WaveGate directly before the first Conv layer of YOLOv11 backbone
    first_conv = yolo.model.model[0]
    yolo.model.model[0] = nn.Sequential(ResidualWaveGate(in_channels=3), first_conv)
    return yolo

if __name__ == "__main__":
    model = build_adafreq_yolo("yolo11s.pt")
    print("AdaFreq-YOLO initialized successfully! Ready for training.")
    # Example training call (uncomment once dataset is mounted in Colab):
    # model.train(data="configs/weather_data.yaml", epochs=50, imgsz=640, batch=16, name="adafreq_yolo11s")
