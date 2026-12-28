# AdaFreq-YOLO web app

A local app that shows the RTTS experiments and runs the trained models on photos. It answers only on your own computer, stores no photos and needs no internet.

## Start
Run everything from the repository root.

1. Install (Python 3.11 was used):
   ```
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements-tested.txt
   ```
   This is the same setup as in the main `README.md`, which has more detail. The app also works on the CPU, only slower.
2. Get the models: download `AdaFreq_RTTS_Experiments_2026-12-28.zip` from the release `rtts-experiments-2026-12-28` of this repository and unzip it.
3. Start:
   ```
   python -m frontend.app --weights path/to/AdaFreq_RTTS_Experiments_2026-12-28/models --dataset path/to/unified_weather
   ```
4. Open http://127.0.0.1:5000. Stop the app with Ctrl+C.

`--dataset` is optional and only used by the photo browser on the Real data page. Without `--weights` every page still opens, but the models cannot run. `--device cpu` or `--device cuda` forces a device; the default uses the GPU unless another program is using it. `--port 5001` changes the port.

## Build the demo
The Demo page shows DAWN photos. The dataset licence does not allow sharing them, so they are not in this repository. Build the demo once from your own copy:
```
python -m frontend.build_demo --dataset path/to/unified_weather --weights path/to/models
```
`path/to/unified_weather` needs `images/train`, `images/val` and `labels/val`. The rule for choosing photos is fixed: for each weather type, sort the validation photos by name, leave out those also in training, and pick 3 at random with seed 0. Scores are not looked at. The result is in `frontend/demo_data`, which git ignores. After that the demo needs no models, GPU or internet.

## Pages
| Page | What it shows |
|---|---|
| Overview | The question, the finding and how WaveGate works |
| Demo | Saved results of the three models on 12 photos, step by step |
| Real | The three models on your own photos, with a score slider, class filter, comparison, downloads, and a behind-the-scenes view with live GPU readings, step times and how boxes are chosen |
| Real data | What is in DAWN and RTTS, the restored motorcycles, and a photo browser |
| Results | Every score of every run, training curves, a replay of each training run with the logged GPU use, WaveGate on and off |
| Questions | Short answers to likely questions |
| About | Exact settings |

Scores on the pages are read from `experiments_rtts/`, and counts from `frontend/data_summary.json`, which `python -m frontend.build_data_summary` writes from the dataset files. `python -m frontend.build_gpu_log` cuts the GPU log of the training day into `experiments_rtts/gpu_log.csv`.

## Tests
```
$env:ADAFREQ_WEIGHTS = "path/to/models"
$env:ADAFREQ_DATA = "path/to/unified_weather"
python -m pytest frontend/tests
```
These are PowerShell lines. The browser tests use Microsoft Edge; set `ADAFREQ_BROWSER=chrome` for Chrome. They need the built demo, and save screenshots in `frontend/screenshots`, which git ignores.

## If something does not work
- **No model file**: `--weights` must point to the folder that contains `baseline_100ep_seed42` and the other run folders.
- **Not the published one**: the app opens only model files whose checksum is in `experiments_rtts/weights_manifest.csv`, because a model file can contain code. Unzip the release file again.
- **Port in use**: add `--port 5001`.
