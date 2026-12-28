# Exact settings of the main experiment

Written 2026-12-28 15:15 IST from the saved args.yaml, environment and validator files.

## Training (same for all nine runs)
- Models: YOLO11s baseline, and the same YOLO11s with ResidualWaveGate (904 parameters) on the input, and with StaticHaarGate (679 parameters: the same module without the weather gate). Seeds 42, 43, 44 each.
- Start: official yolo11s.pt (COCO), pretrained True, freeze None
- Data: weather_data.yaml, original dataset: 821 training and 206 validation images (DAWN), 5 classes. No RTTS or VOC images.
- epochs 100, patience 20, batch 8, imgsz 640, nbs 64, fraction 1.0
- optimizer AdamW, lr0 0.001, lrf 0.01, momentum 0.937, weight_decay 0.0005, cos_lr False
- warmup_epochs 3, warmup_momentum 0.8, warmup_bias_lr 0.1
- Loss weights: box 7.5, cls 0.5, dfl 1.5
- Augmentation: mosaic 1.0, close_mosaic 10, mixup 0.0, cutmix 0.0, copy_paste 0.0, hsv_h 0.015, hsv_s 0.7, hsv_v 0.4, degrees 0.0, translate 0.1, scale 0.5, shear 0.0, perspective 0.0, flipud 0.0, fliplr 0.5
- amp False, deterministic True, workers 2, rect False, multi_scale 0.0, dropout 0.0, cache False
- args.yaml keys that differ between the nine runs: name, save_dir, seed. Nothing else differs. The model type is not stored in args.yaml; it is in the run name and best.pt.

## Software and hardware (all nine runs)
- ultralytics: 8.4.236
- torch: 2.11.0+cu128
- python: 3.11.9
- cuda: 12.8
- gpu: NVIDIA GeForce RTX 5080 Laptop GPU

## Code
- AdaFreq and baseline runs used `train.py` and `models/` as in commit 6c025a1.
- Static Haar runs used commit d06e187, which adds that model and a `--workers` option; the shared settings are unchanged.
- Commit messages were rewritten after training, so the hashes differ from those at run time. The files are identical.

## RTTS evaluation (all models)
- split test, 4322 images, imgsz 640, batch 8, rect True
- confidence threshold 0.001, NMS IoU 0.7, max detections 300 (not set by us; the Ultralytics validation default), class-agnostic NMS False, test-time augmentation False
- precision (quantize) None; None means full 32-bit
- Ultralytics 8.4.236, torch 2.11.0+cu128, NVIDIA GeForce RTX 5080 Laptop GPU
- Precision and recall are read at the confidence with the best mean F1, as Ultralytics does.
- Original labels: weather_data.yaml (39,966 boxes, no motorcycles, so averages are over 4 classes).
- Corrected labels: weather_data_5cls.yaml (41,198 boxes, 1,232 motorcycles, 5 classes).
- Difficult ignored: official XML boxes, 29,599 counted and 11,604 difficult ones ignored, evaluation/evaluate_rtts_voc.py (commit 0b4ba64).
