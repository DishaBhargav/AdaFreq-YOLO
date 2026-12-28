# RTTS experiments: baseline, Static Haar and AdaFreq

Three models were trained on the original DAWN training set (821 images) with identical settings and three seeds each (42, 43, 44), then tested on RTTS, 4,322 real foggy images that were not used for training.

## Results
Mean ± sample standard deviation over the three seeds, in percent.

| Scoring | Metric | Baseline YOLO11s | Static Haar | AdaFreq (WaveGate) |
|---|---|---|---|---|
| RTTS, original labels (4 classes) | mAP50 | 54.20 ± 1.03 | 53.69 ± 1.28 | 54.54 ± 2.00 |
| RTTS, original labels (4 classes) | mAP50-95 | 31.06 ± 0.57 | 30.61 ± 1.04 | 31.77 ± 1.41 |
| RTTS, corrected labels (5 classes) | mAP50 | 52.09 ± 1.06 | 51.39 ± 1.41 | 52.39 ± 2.25 |
| RTTS, corrected labels (5 classes) | mAP50-95 | 28.71 ± 0.46 | 28.21 ± 1.13 | 29.35 ± 1.78 |
| RTTS, corrected, difficult boxes ignored | mAP50 | 57.94 ± 1.02 | 56.92 ± 1.87 | 58.62 ± 2.69 |
| RTTS, corrected, difficult boxes ignored | mAP50-95 | 33.08 ± 0.58 | 32.39 ± 1.45 | 34.00 ± 2.16 |
| DAWN validation | mAP50 | 66.23 ± 0.22 | 67.18 ± 1.87 | 65.63 ± 1.75 |
| DAWN validation | mAP50-95 | 42.66 ± 0.76 | 43.30 ± 0.72 | 42.63 ± 1.91 |

mAP50 by class, RTTS with corrected labels:

| Class | Baseline YOLO11s | Static Haar | AdaFreq (WaveGate) |
|---|---|---|---|
| person | 62.55 ± 0.21 | 62.59 ± 1.25 | 62.23 ± 2.30 |
| bicycle | 28.73 ± 2.59 | 28.23 ± 2.13 | 30.93 ± 3.40 |
| car | 76.60 ± 0.87 | 76.15 ± 1.14 | 76.83 ± 0.47 |
| motorcycle | 43.63 ± 1.47 | 42.21 ± 2.01 | 43.79 ± 3.25 |
| bus_truck | 48.92 ± 1.10 | 47.78 ± 0.95 | 48.19 ± 2.76 |

Every seed is in `summary_mean_sd.csv`. The differences should be read against the spread between seeds; three seeds are too few to show small effects.

## WaveGate analysis
`wavegate_off/` scores the trained AdaFreq models on corrected RTTS with WaveGate on and off (gamma set to 0 in memory). mAP50 changes by at most 0.05 points. `wavegate_analysis/` lists the gate value (alpha) for every image. Its mean is about 0.14, 0.16 and 0.08 for seeds 42, 43 and 44, and it is nearly the same for fog, rain, sand, snow and RTTS.

## Files
- `CONFIG.md`: exact training and evaluation settings
- `training_runs/`: args.yaml, results.csv and software versions for each run
- `rtts_original_labels/`, `rtts_corrected_labels/`, `rtts_difficult_ignored/`, `dawn_val/`: full scores per class
- `weights_manifest.csv`: SHA-256 of every checkpoint. The checkpoints are attached to the release `rtts-experiments-2026-12-28`
- `runs_index.csv`: one row per run, including small test runs; `label_check.txt`: check of the corrected labels against the official XML

## Reproduce
```
python train.py --model adafreq --data data.yaml --weights yolo11s.pt --epochs 100 --seed 42 --expect 821 206 --out runs --name adafreq_100ep_seed42
python data_scripts/restore_rtts_motorcycles.py --xml RTTS/Annotations --labels labels/rtts_test --out labels/rtts_test_5cls
python -m evaluation.evaluate_rtts --data data_5cls.yaml --out results name=best.pt
python -m evaluation.evaluate_rtts_voc --data data_5cls.yaml --xml RTTS/Annotations --out results_voc name=best.pt
```
`--model` can be `adafreq`, `static_haar` or `baseline`.

## Limitations
- 6 photos are in both the DAWN training and validation sets (7 of the 206 validation files, as one appears twice), and the validation set is small (206 images).
- 5 official RTTS boxes that reach outside the image are missing from the labels, and 4 images differ in size from their XML files (6 boxes slightly off).
- The original RTTS labels had no motorcycles; 1,232 boxes were restored from the official XML files.
- `data_scripts/add_foggy_voc.py` builds a larger foggy training set. It was not used for any of these results.
