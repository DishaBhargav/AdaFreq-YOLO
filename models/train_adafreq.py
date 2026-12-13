import torch
from ultralytics import YOLO
from models.wavelet_gate import ResidualWaveGate


def wave_gate_hook(module, inputs):
    """
    Applies the WaveGate attached to the first YOLO layer.
    """
    x = inputs[0]
    return (module.wave_gate(x),)


def build_adafreq_yolo(weights="yolo11s.pt", device="cuda"):
    """
    Builds YOLOv11s with ResidualWaveGate attached to its first layer.
    """
    yolo = YOLO(weights)
    yolo.model.to(device)

    first_layer = yolo.model.model[0]

    if not hasattr(first_layer, "wave_gate"):
        first_layer.add_module(
            "wave_gate",
            ResidualWaveGate(in_channels=3).to(device)
        )
        first_layer.register_forward_pre_hook(wave_gate_hook)

    return yolo


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_adafreq_yolo("yolo11s.pt", device=device)

    dummy_img = torch.randn(1, 3, 640, 640).to(device)

    with torch.no_grad():
        out = model.model(dummy_img)

    print(f"Success! AdaFreq-YOLO forward pass verified on {device}.")
