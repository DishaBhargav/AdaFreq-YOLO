# AdaFreq-YOLO

AdaFreq-YOLO: Adaptive Frequency-Guided Object Detection in Adverse Weather using YOLOv11 and Residual Wavelet Gating.


AdaFreq-YOLO app is live

Link: https://adafreq-yolo.vercel.app
Username: demo
Password: wavegate-a8b0b318-da5a


## Experiment Progress & Ablation Tracker

| Model Variant | Weather Filter | ACDC Fog mAP@0.5 | ACDC Rain mAP@0.5 | DAWN Sandstorm mAP@0.5 | RTTS Zero-Shot mAP@0.5 | T4 GPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline YOLOv11s | None | - | - | - | - | 62.8 FPS (15.93 ms) |
| YOLOv11s + Static Haar | Fixed | - | - | - | - | - |
| **AdaFreq-YOLO (Ours)** | **Adaptive Gate** | **-** | **-** | **-** | **-** | **63.6 FPS (15.72 ms)** |

## DAWN Validation Results

| Model Variant | Epochs | Best Epoch | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline YOLOv11s | 100 | 97 | 82.16 | 63.03 | 68.71 | 45.07 |
| YOLOv11s + Static Haar | 100 | 84 | 76.72 | 64.02 | 67.49 | 44.46 |
| **AdaFreq-YOLO (Ours)** | In Progress | - | - | - | - | - |

The above results represent preliminary validation performance on the DAWN dataset across weather conditions. RTTS zero-shot evaluation and final comparative benchmarking are pending.

The FPS values in the experiment tracker are preliminary. Final evaluation will use consistent benchmarking settings across all three models. Known training-validation image overlap will be accounted for when interpreting the results.
