# AdaFreq-YOLO

AdaFreq-YOLO: Adaptive Frequency-Guided Object Detection in Adverse Weather using YOLOv11 and Residual Wavelet Gating.

## Start here

**What this is.** YOLO11s finds people and vehicles in photos. AdaFreq adds a small module, WaveGate, in front of it, which was meant to help in fog, rain, sand and snow. We compare three models: the plain baseline, Static Haar (the module without its weather gate) and AdaFreq.

**What we found: a tie.** All models were trained only on 821 DAWN photos, with the same settings and three seeds each, and tested on 4,322 foggy RTTS photos that were never used for training.

| mAP50, mean ± standard deviation of 3 seeds | Baseline | Static Haar | AdaFreq |
|---|---|---|---|
| RTTS, corrected labels (5 classes, main test) | 52.09 ± 1.06 | 51.39 ± 1.41 | 52.39 ± 2.25 |
| RTTS, original labels (4 classes) | 54.20 ± 1.03 | 53.69 ± 1.28 | 54.54 ± 2.00 |
| DAWN validation | 66.23 ± 0.22 | 67.18 ± 1.87 | 65.63 ± 1.75 |

The differences are smaller than the spread between seeds. Switching WaveGate off in the trained models changes the RTTS score by at most 0.05 points. So we cannot say that AdaFreq is better, or that it adapts to the weather. Source: `experiments_rtts/summary_mean_sd.csv` and `experiments_rtts/wavegate_off/`.

**Which branch.** This work is on `fix-wavegate-resume`. It is not merged into `main`. The tables further down this page are older, preliminary numbers.

**For coding agents:** read `AGENTS.md` first.

### Folders
| Path | Content |
|---|---|
| `train.py` | Trains or resumes any of the three models |
| `models/` | WaveGate (`wavelet_gate.py`), Static Haar and their trainers |
| `evaluation/` | Scoring on RTTS (`evaluate_rtts.py`, and `evaluate_rtts_voc.py` for ignoring difficult boxes) |
| `data_scripts/` | Dataset conversion, the motorcycle fix, and `make_subset.py` for a quick check |
| `configs/` | Dataset files: `weather_data.yaml` (original RTTS labels), `weather_data_5cls.yaml` (corrected labels) |
| `experiments_rtts/` | All results, exact settings (`CONFIG.md`) and checksums of the model files |
| `frontend/` | The web app, with its own `README.md` |

### (a) See the results
No installation needed: open `experiments_rtts/README.md`. For charts, run the web app below.

### Set up
Tested with a fresh installation on one Windows 11 laptop with Python 3.11 and an NVIDIA GPU, not yet on a second computer. The Linux lines are **not tested**, and neither is Google Colab.

1. Get the code. The repository is private, so your GitHub account needs access.
   ```
   git clone -b fix-wavegate-resume https://github.com/DishaBhargav/AdaFreq-YOLO.git
   cd AdaFreq-YOLO
   ```
2. Make a Python environment.

   Windows (PowerShell):
   ```
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   Linux (not tested):
   ```
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```
3. Install PyTorch, then the rest.
   ```
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements-tested.txt
   ```
   Without an NVIDIA GPU, use `https://download.pytorch.org/whl/cpu` in the first line (not tested). Everything runs on the CPU too, much slower.
4. Get the trained models: download `AdaFreq_RTTS_Experiments_2026-12-28.zip` (335 MB) from the [release page](https://github.com/DishaBhargav/AdaFreq-YOLO/releases/tag/rtts-experiments-2026-12-28) and unzip it next to the repository folder. With the GitHub command line tool, in PowerShell:
   ```
   gh release download rtts-experiments-2026-12-28 --repo DishaBhargav/AdaFreq-YOLO --dir ..
   Expand-Archive ..\AdaFreq_RTTS_Experiments_2026-12-28.zip -DestinationPath ..
   ```
5. Get the dataset (not needed for looking at results). It may not be shared publicly, so it is not on GitHub. Ask the team for `datasets/unified_weather` from the shared `AdaFreq_Project` folder on Google Drive. It was built from DAWN and RTTS in `AdaFreq_Master_Pipeline_Clean.ipynb`; rebuilding it from scratch is not tested.

   Then add the corrected RTTS labels, which are in the release, and a copy of the photos for them. In PowerShell:
   ```
   Expand-Archive ..\AdaFreq_RTTS_Experiments_2026-12-28\corrected_rtts_labels\rtts_test_5cls_labels.zip -DestinationPath ..\datasets\unified_weather\labels
   Copy-Item -Recurse ..\datasets\unified_weather\images\rtts_test ..\datasets\unified_weather\images\rtts_test_5cls
   ```
   Linux (not tested):
   ```
   unzip ../AdaFreq_RTTS_Experiments_2026-12-28/corrected_rtts_labels/rtts_test_5cls_labels.zip -d ../datasets/unified_weather/labels
   cp -r ../datasets/unified_weather/images/rtts_test ../datasets/unified_weather/images/rtts_test_5cls
   ```

You should now have:
```
your folder/
  AdaFreq-YOLO/                              this repository
  AdaFreq_RTTS_Experiments_2026-12-28/       models/, results/, corrected_rtts_labels/
  datasets/unified_weather/
    images/train            821 photos       labels/train            821 .txt files
    images/val              206              labels/val              206
    images/rtts_test        4322             labels/rtts_test        4322, original labels
    images/rtts_test_5cls   4322             labels/rtts_test_5cls   4322, with motorcycles
```
All commands below run in the `AdaFreq-YOLO` folder with the environment active.

### Check that it works
This takes a few photos, scores one model and trains for one epoch. The scores mean nothing.
```
python data_scripts/make_subset.py --data ../datasets/unified_weather --out ../datasets/small_check
python -m evaluation.evaluate_rtts --data ../datasets/small_check/data.yaml --out ../checks/score_small adafreq42=../AdaFreq_RTTS_Experiments_2026-12-28/models/adafreq_100ep_seed42/best.pt
python train.py --model adafreq --data ../datasets/small_check/data.yaml --epochs 1 --expect 16 8 --out ../checks --name train_small
```
Each ends with a line that starts with `DONE`. Add `--device cpu` to the last two if there is no free GPU.

### (b) Run the web app
```
python -m frontend.build_demo --dataset ../datasets/unified_weather --weights ../AdaFreq_RTTS_Experiments_2026-12-28/models
python -m frontend.app --weights ../AdaFreq_RTTS_Experiments_2026-12-28/models --dataset ../datasets/unified_weather
```
Open http://127.0.0.1:5000 and stop it with Ctrl+C. The first line builds the Demo page and is needed only once. Without the dataset, skip it and leave out `--dataset`. More in `frontend/README.md`.

### (c) Score the models on RTTS
Corrected labels:
```
python -m evaluation.evaluate_rtts --data configs/weather_data_5cls.yaml --out ../scores/corrected adafreq42=../AdaFreq_RTTS_Experiments_2026-12-28/models/adafreq_100ep_seed42/best.pt
```
Use `configs/weather_data.yaml` for the original labels. You can list several `name=path/to/best.pt` pairs. `--out` must be a new folder; it gets the scores, the precision-recall and F1 curves, and the confusion matrices.

### (d) Train or resume
```
python train.py --model adafreq --data configs/weather_data.yaml --epochs 100 --seed 42 --expect 821 206 --out ../runs --name adafreq_seed42_new
```
`--model` can be `baseline`, `static_haar` or `adafreq`. The other settings are fixed in `train.py`, so that all models are trained the same way. One run took 19 to 31 minutes on an RTX 5080 laptop GPU. The first run downloads `yolo11s.pt`.

If a run was interrupted, continue it with its `last.pt`:
```
python train.py --resume ../runs/adafreq_seed42_new/weights/last.pt --data configs/weather_data.yaml --out ../runs --name adafreq_seed42_resumed
```
This copies the interrupted run to the new folder and goes on there, so the first folder stays as it was. Without `--name` it goes on in the folder where it was started, even if you moved `last.pt`. If the run was stopped in the middle of saving, `results.csv` can list one epoch twice. A finished run cannot be resumed.

### Problems we met
| Problem | What to do |
|---|---|
| Windows says that an "Application Control policy has blocked this file" when Python imports torch | Smart App Control blocked the cu130 build of PyTorch. The cu128 build in step 3 works. Do not switch the protection off. |
| PowerShell refuses to run `Activate.ps1` | Skip activation and write `.venv\Scripts\python.exe` instead of `python` and `.venv\Scripts\python.exe -m pip` instead of `pip`. |
| A long run stops when the laptop sleeps | `train.py` keeps Windows awake, but the scoring scripts do not. Set sleep to "Never" while scoring, stay on power, and keep the lid open. |
| WaveGate starts from zero again after a resume | This was a bug in the old code. It is fixed on this branch. Do not resume an AdaFreq run with older code. |
| `STOP: ... already exists` | The scripts never overwrite. Choose a new name or folder. |
| The web app says the port is in use | Add `--port 5001` and open http://127.0.0.1:5001. |
| GPU out of memory | Close other programs that use the GPU. Do not change the batch size if you want to compare with our scores. |
| `ModuleNotFoundError: No module named 'models'` | Run the command from the `AdaFreq-YOLO` folder. |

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