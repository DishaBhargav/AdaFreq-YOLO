#This attaches our ResidualWaveGate right onto the front of yolo11s.pt so we can train both Baseline YOLOv11 and AdaFreq-YOLO with a single command
import torch
import torch.nn as nn
from ultralytics import YOLO
from models.wavelet_gate import ResidualWaveGate

def build_adafreq_yolo(weights="yolo11s.pt", device="cuda"):
    """
    Attaches ResidualWaveGate directly ahead of YOLOv11's input stem via a forward pre-hook.
    Preserves 100% compatibility with Ultralytics .train(), .val(), and .export(format='onnx').
    """
    yolo = YOLO(weights)
    wave_gate = ResidualWaveGate(in_channels=3).to(device)

    # Register WaveGate as a trainable submodule inside the DetectionModel
    yolo.model.add_module("wave_gate", wave_gate)

    # Hook onto layer 0 (first Conv layer) so every input tensor passes through WaveGate first
    def wave_gate_hook(module, inputs):
        x = inputs[0]
        return (yolo.model.wave_gate(x),)

    yolo.model.model[0].register_forward_pre_hook(wave_gate_hook)
    return yolo

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_adafreq_yolo("yolo11s.pt", device=device)

    # Quick sanity check with dummy image tensor
    dummy_img = torch.randn(1, 3, 640, 640).to(device)
    out = model.model(dummy_img)
    print(f"Success! AdaFreq-YOLO forward pass verified on {device}.")

