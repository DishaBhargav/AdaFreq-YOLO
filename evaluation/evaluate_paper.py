import time
import cv2
import torch
import numpy as np
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from models.train_adafreq import build_adafreq_yolo

def benchmark_fps(model, imgsz=640, runs=100):
    """Measures average inference latency (ms) and FPS for your paper's efficiency table."""
    device = next(model.model.parameters()).device
    dummy = torch.randn(1, 3, imgsz, imgsz).to(device)

    # Warmup
    for _ in range(10):
        _ = model.model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(runs):
        _ = model.model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.time() - start) / runs

    fps = 1.0 / elapsed
    print(f"Average Latency: {elapsed*1000:.2f} ms | Throughput: {fps:.1f} FPS")
    return fps

def generate_eigencam(model, image_path, save_path="eigencam_output.jpg"):
    """Generates Eigen-CAM activation heatmap proving focus on vehicles/pedestrians over fog/rain."""
    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (640, 640))
    rgb_float = np.float32(img_resized) / 255.0

    tensor_in = torch.from_numpy(rgb_float).permute(2, 0, 1).unsqueeze(0)
    device = next(model.model.parameters()).device
    tensor_in = tensor_in.to(device)

    # Target the last backbone C2PSA/SPPF feature layer (index 9 or 10 in YOLOv11)
    target_layers = [model.model.model[9]]
    cam = EigenCAM(model=model.model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=tensor_in)[0, :]

    visualization = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
    cv2.imwrite(save_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
    print(f"Saved Eigen-CAM heatmap to {save_path}")

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_adafreq_yolo("yolo11s.pt", device=device)
    benchmark_fps(model)
