# AdaFreq-YOLO
AdaFreq-YOLO: Adaptive Frequency-Guided Object Detection in Adverse Weather using YOLOv11 and Residual Wavelet Gating.
## Experiment Progress & Ablation Tracker


| Model Variant | Weather Filter | ACDC Fog mAP@0.5 | ACDC Rain mAP@0.5 | DAWN Sandstorm mAP@0.5 | RTTS Zero-Shot mAP@0.5 | T4 GPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline YOLOv11s | None | - | - | - | - | 62.8 FPS (15.93 ms) |
| YOLOv11s + Static Haar | Fixed | - | - | - | - | - |
| **AdaFreq-YOLO (Ours)** | **Adaptive Gate** | **-** | **-** | **-** | **-** | **63.6 FPS (15.72 ms)** |
