# Guide for coding agents

Read this first, then the "Start here" section of `README.md`, which has the setup and every command. You need no other context.

## Goal
Find out fairly whether AdaFreq (YOLO11s with the WaveGate module on its input) detects people and vehicles better in bad weather than plain YOLO11s, and present the answer honestly in a paper and a web app. There is no target score. AdaFreq does not have to win.

## Current state
- Work is on the branch `fix-wavegate-resume`. It is not merged into `main`.
- Three models (`baseline`, `static_haar`, `adafreq`) × three seeds (42, 43, 44) are trained on DAWN and scored on RTTS and on DAWN validation.
- **Result: a tie.** RTTS mAP50 with corrected labels: baseline 52.09 ± 1.06, Static Haar 51.39 ± 1.41, AdaFreq 52.39 ± 2.25.
- **WaveGate has almost no effect.** Switching it off changes mAP50 by at most 0.05 points, and its gate gives nearly the same value for fog, rain, sand and snow.
- The web app in `frontend/` is finished and has 83 tests.

## Where things are
| What | Where |
|---|---|
| Mean, spread and every seed | `experiments_rtts/summary_mean_sd.csv` |
| Exact training and scoring settings | `experiments_rtts/CONFIG.md`, `experiments_rtts/training_runs/<run>/args.yaml` |
| Scores with original labels, corrected labels, difficult boxes ignored | `experiments_rtts/rtts_original_labels/`, `rtts_corrected_labels/`, `rtts_difficult_ignored/` |
| WaveGate on and off, and its gate values | `experiments_rtts/wavegate_off/`, `experiments_rtts/wavegate_analysis/` |
| Check of the corrected labels | `experiments_rtts/label_check.txt` |
| Checksums of the model files | `experiments_rtts/weights_manifest.csv` |
| Model files | release `rtts-experiments-2026-12-28`, not in git |
| WaveGate and Static Haar code | `models/wavelet_gate.py`, `models/static_haar.py` |
| Training | `train.py` (the older `models/train_adafreq.py` was not used for these results) |
| Numbers shown in the app | read from `experiments_rtts/` by `frontend/results.py`; never type them in by hand |

## Rules of the team
1. Never train on RTTS, and do not choose settings by looking at RTTS scores. It is for testing only.
2. Do not change WaveGate for the main experiment and its ablation. Try other designs as separate, clearly named experiments.
3. Do not add extra foggy images to the main comparison. `data_scripts/add_foggy_voc.py` exists, but none of the results use it.
4. Keep scores with the original RTTS labels separate from scores with the corrected labels. Always say which one a number is.
5. Never delete or overwrite checkpoints, runs, logs or datasets. Write to a new folder. The scripts stop if the folder exists; do not work around that.
6. Do not claim that AdaFreq is better or that it adapts to the weather. Report every seed, also bad ones.
7. Do not commit dataset images or model files. DAWN may not be redistributed. `.gitignore` covers `datasets/`, `runs/`, `weights/`, `*.pt`, `*.zip` and `frontend/demo_data*/`.
8. Ask the person before pushing to `main`, force-pushing, deleting, publishing, or anything else that cannot be undone.
9. If another program is using the GPU, use `--device cpu` or wait. Do not stop that program.

## Set up and check
Follow "Set up" and "Check that it works" in `README.md`. The setup works when:
- `python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"` prints `2.11.0+cu128 True 8.4.236` (`False` without an NVIDIA GPU)
- the scoring and training commands of the check each end with a `DONE` line
- the tests pass

## Run the tests
They need the model files, the dataset with the corrected RTTS labels, a built demo and Microsoft Edge.

PowerShell:
```
$env:ADAFREQ_WEIGHTS = "../AdaFreq_RTTS_Experiments_2026-12-28/models"
$env:ADAFREQ_DATA = "../datasets/unified_weather"
python -m pytest frontend/tests
```
Linux (not tested):
```
export ADAFREQ_WEIGHTS=../AdaFreq_RTTS_Experiments_2026-12-28/models
export ADAFREQ_DATA=../datasets/unified_weather
export ADAFREQ_BROWSER=chrome
python -m pytest frontend/tests
```
83 tests should pass. If they say "skipped", one of the needed parts is missing.

## Good to know
- Run everything from the repository root. The checkpoints need the `models/` package to load.
- A `.pt` file can run code when it is opened. Open only files whose SHA-256 is in the manifest, or that you trained yourself.
- `last.pt` of a finished run cannot be resumed; `train.py` says so and stops.
- Six DAWN photos are in both training and validation (7 of the 206 validation files). We kept the split as it was and report this as a limit.
- Class 4 is `bus_truck`: in DAWN it covers buses and trucks, in RTTS only buses.
- Three seeds are too few to show small differences.

## Done
- WaveGate survives a resume (it was reset in the old code), and one script trains all three models with the same settings
- 1,232 missing RTTS motorcycles restored from the official files and checked
- 9 trainings, all scorings, the WaveGate analysis and the web app

## Open
- [ ] Which conference, and its deadline. Ask the team.
- [ ] Ananya's PyTorch, CUDA and GPU versions, so that the paper can state them. Ask the team.
- [ ] A fair speed benchmark: same computer, same settings, warm-up, several repeats, all three models. The FPS numbers in the README are preliminary, and times in the web app are not a benchmark.
- [ ] Figures for the paper. The release has confusion matrices, precision-recall and F1 curves on DAWN validation for every run (`models/<run>/`). The same figures for RTTS were made but are not in the repository or the release; `evaluation/evaluate_rtts.py` makes them again.
- [ ] Setup on Linux and Google Colab. Only one Windows 11 laptop with an NVIDIA GPU was tried, not yet a second computer.
- [ ] Before anything goes public: check the licence of the 12 small RTTS photos in the release (`results/main_experiment/label_check/motorcycle_contact_sheet.jpg`), or make a release without them.
