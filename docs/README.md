English | [简体中文](README_zh.md)

# Reproducing the experiments

[Setup](#setup) · [Evaluation](#evaluation) · [Training](#training) · [Other models](#other-models) · [Jetson](#jetson-replay)

![From a recorded bird trajectory to an augmented training window](paper/figures/method.svg)

The [experiment runner](../tools/reproduce.py) connects the [data loader](../ebr/data/dataset.py) and [detector](../ebr/models/evrtdetr.py). The [online tracker](../ebr/tracking/online_tracker.py) updates alerts for each window. The [evaluation code](../ebr/evaluation/metrics.py) computes detection AP and track recall from saved predictions.

## Setup

Run the Bash examples from the repository root. Download [EV-Flying](https://huggingface.co/datasets/GabrieleMagrini/Ev-Flying) with its original directory structure. Set `DATA` to the directory containing `Train` and `Test`. For example, `$DATA/Train/0/` contains `0.npy`, `coordinates.txt` and `tracks.txt`. The [split](../splits/ev_flying_v1.json) assigns 17 recordings to training, four to validation and six to testing.

Use Python 3.10 and a CUDA GPU for training and prediction export. The commands below install the [EvRT-DETR](https://github.com/realtime-intelligence/evrt-detr) dependencies, including [psee_adt](https://github.com/realtime-intelligence/psee_adt). Choose a fresh output directory for each experiment series. Keep the same directory across stages.

```bash
export DATA=/path/to/EV-Flying
export EBR_WORKDIR="$PWD/outputs/paper"
export EVRT="$HOME/src/evrt-detr"
mkdir -p "$HOME/src"
git clone --recurse-submodules https://github.com/realtime-intelligence/evrt-detr "$EVRT"
git clone https://github.com/realtime-intelligence/psee_adt "$HOME/src/psee_adt"

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-deps "$HOME/src/psee_adt"
python -m unittest discover -s tests
```

## Evaluation

The pretrained weights are not yet public. You can [train from scratch](#training) and use `--trained` for inference and evaluation.

Extract the companion archive once into the repository root. `check` replays checkpoint selection from validation scores and checks file sizes against the [catalog](../configs/paper_models.json). The archive contains inference parameters and omits the optimizer state needed to resume training.

```bash
tar -xf visapp2027-weights.tar
python tools/reproduce.py check
```

Use `evaluate` to run GPU prediction and CPU scoring for all three seeds. Add `--seed 23` for one run. To split work across machines, use `export` with that seed, copy the predictions directory, then run `score` with the same method and seed, omitting `--upstream`.

```bash
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method baseline
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method augmented
```

Look in `$EBR_WORKDIR/runs/augmented/seed-23/metrics.json`. For the paper weights, expect 0.7483 AP50 at scale 1.00 and 0.6177 at 0.50. At a budget of five false alerts per minute the validation threshold is 0.63, giving track recall of 0.5968 and 0.5323. Each method's `summary.json` reports mean AP and track recall as percentages across seeds, sample standard deviations for AP and false alerts per minute.

Each export writes `predictions/reproduction.json`. It compares validation metrics with those saved during training using an absolute tolerance of 0.0001. In the original exports, 22 of 24 runs met this tolerance on every metric. For `simulated` seed 11 and `augmented` seed 23, the largest differences were in per-recording insect precision at score 0.25 (0.000189 and 0.000410). Overall bird AP50:95 differed by less than 0.000001 in both runs.

At twice the reference distance, `summary.json` reports AP50 with the eight-pixel annotation margin (`AP50`) and with uniformly scaled boxes (`AP50_uniform`). The baseline and augmented models score 54.3% and 62.1% with the margin, and 21.6% and 39.3% with uniform scaling.

After evaluating both methods for all three seeds, compare confirmation times on the tracks both models detected. For each seed, `compare` takes the median time from the first annotation to the first matching alert at the five-false-alerts/min operating point. The means of these medians are 161 ms for the baseline and 144 ms with augmentation.

```bash
python tools/reproduce.py compare
```

To evaluate the four augmentation ablations with the supplied checkpoints, run the following loop in the EvRT-DETR environment. The `simulated` checkpoint uses the same detector as the real-track variants.

```bash
for method in paste scaling density simulated; do
    python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method "$method"
done
```

![Detection and track recall over simulated distance](paper/figures/range_results.svg)

The detector processes five temporal bins per polarity. We evaluate 5,998 test windows. At scale *s*, event locations move toward the sensor center and events are retained with probability *s*². The 35 fixed hot pixels stay in place. Relative distance is *1/s*. Alert thresholds are selected at the original scale on validation data for budgets of 1, 5 and 10 false alerts/min and held fixed across test scales. The three seeds share the same recordings.

## Training

Start a separate series for new weights. Build the bank once from the 97 training tracks. The [augmentation](../configs/evrtdetr_farbird_r2m.json) operates on raw events before binning. Run `evaluate` with `--trained` to evaluate your run.

```bash
export EBR_WORKDIR="$PWD/outputs/retrain"
python tools/reproduce.py bank --data "$DATA"
for seed in 7 11 23; do
    python tools/reproduce.py train --data "$DATA" --upstream "$EVRT" --method augmented --seed "$seed"
done
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method augmented --trained
```

To resume an interrupted run, rename its `results` directory to `previous` under the same seed. Repeat the original `train` command with `--resume "$EBR_WORKDIR/runs/augmented/seed-23/previous/epoch006.pt"`, adjusting the method, seed and epoch to match your last complete training checkpoint. Keep the directory intact. The trainer restores the optimizer, random states and validation history, and hard-links earlier best weights into the new `results` directory on the same filesystem.

| `--method` | Training recipe | Bank |
|---|---|---|
| `baseline` | EvRT-DETR | — |
| `paste` | Original-size copy-paste | real |
| `scaling` | Reduced-size copy-paste | real |
| `density` | Scaling and density matching | real |
| `augmented` | Scaling, density matching and box adjustment | real |
| `simulated` | Simulated bird events | simulated_interp |
| `rvt` | Recurrent Vision Transformer | — |
| `smamba` | SMamba | — |

For each row, use the method name in training, evaluation and summarization. Select the first maximum of validation bird AP50:95. During export, the selection code replays early stopping over saved epochs. Patience is 10 epochs for `augmented` and 20 for `paste`, `density` and `simulated`. SMamba uses the validation history available before the original time limit, through epochs 38, 36 and 40 for seeds 7, 11 and 23 respectively.

## Other models

### RVT and SMamba

Use separate Python 3.10 environments for [RVT](https://github.com/uzh-rpg/RVT) and [SMamba](https://github.com/Zizzzzzzz/SMamba_AAAI2025). Pass each checkout as `--upstream` for both training and prediction. SMamba also needs a CUDA 11.8 compiler for its selective scan kernel.

```bash
export RVT="$HOME/src/RVT"
git clone https://github.com/uzh-rpg/RVT "$RVT"
python3.10 -m venv .venv-rvt
source .venv-rvt/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 -r configs/requirements-rvt.txt
python tools/reproduce.py evaluate --data "$DATA" --upstream "$RVT" --method rvt

export SMAMBA="$HOME/src/SMamba_AAAI2025"
git clone --recurse-submodules https://github.com/Zizzzzzzz/SMamba_AAAI2025 "$SMAMBA"
python3.10 -m venv .venv-smamba
source .venv-smamba/bin/activate
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r configs/requirements-smamba.txt
python -m pip install --no-build-isolation "$SMAMBA/models/kernels/selective_scan"
python tools/reproduce.py evaluate --data "$DATA" --upstream "$SMAMBA" --method smamba
source .venv/bin/activate
```

### Simulated events

Only training the `simulated` model requires [FBD-SV-2024](https://figshare.com/articles/dataset/FBD-SV-2024/27377595/1), libarchive and [v2e](https://github.com/SensorsINI/v2e). Extract `VID/labels.rar` from the ZIP and keep the ZIP for video reads. Selection yields 112 tracks with 4,921 labeled frames. Use a separate Python 3.10 v2e installation with `bin/v2e.py`, `v2ecore` in site-packages and the Super SloMo checkpoint. The conversion used PyTorch 2.5.1 (CUDA 12.1), OpenCV 4.10.0.84 and h5py 3.12.1. Use absolute paths. The conversion script creates a time-aligned copy of v2e in the new conversion directory and writes the track bank under `$EBR_WORKDIR/banks`.

Set `V2E_TEST_PREFIX` to the v2e environment directory to include the source compatibility test in the unit test suite.

```bash
FBD=/path/to/FBD-SV-2024
V2E=/path/to/v2e-environment
SLOMO=/path/to/SuperSloMo39.ckpt
mkdir -p "$EBR_WORKDIR/banks"
python -m ebr.data.simulated_bank select \
    --archive "$FBD/extracted/FBD-SV-2024/VID/labels.rar" --output "$EBR_WORKDIR/selection.json"
"$V2E/bin/python" -m ebr.data.simulated_bank convert \
    --run-dir "$EBR_WORKDIR/conversion" --selection "$EBR_WORKDIR/selection.json" \
    --archive "$FBD/FBD-SV-2024.zip" --weights "$SLOMO" --v2e-prefix "$V2E" \
    --bank-root "$EBR_WORKDIR/banks" --bank-name simulated \
    --pos-thres 0.8 --neg-thres 0.8 --variants interp
python tools/reproduce.py train --data "$DATA" --upstream "$EVRT" --method simulated --seed 23
```

## Jetson replay

![Detection, tracking and alert processing on the Jetson](paper/figures/embedded_pipeline.svg)

The archive includes the deployed ONNX model. To export another EvRT-DETR checkpoint on a CUDA workstation, run the command below. Add `--trained` for a new training run. The exported graph accepts one 10 × 384 × 640 event tensor.

```bash
python tools/reproduce.py onnx --data "$DATA" --upstream "$EVRT" --method augmented --seed 23
```

On the Jetson, set `DATA` to the local EV-Flying root. Use the system Python with NumPy and TensorRT, the CUDA runtime, `trtexec` and `tegrastats`. Build the engine on the target device. The paper used an 8 GB Orin Nano in maximum-performance mode with automatic clocks. The default recordings are 3, 11, 15 and 22 from `Train`.

```bash
mkdir -p outputs/jetson
engine=outputs/jetson/detector.engine
trtexec --onnx=weights/paper/detector.onnx --saveEngine="$engine" --fp16 --noTF32 \
    --memPoolSize=workspace:2048 --builderOptimizationLevel=3 --skipInference
for pace in realtime saturated serial; do
    run="outputs/jetson/$pace"
    python3 -m ebr.deployment.benchmark --engine "$engine" --data "$DATA" \
        --output "$run" --pace "$pace" --tau 0.63
    python3 -m ebr.deployment.metrics --run "$run" --output "$run.json"
done
```

Compare latency and board power in `realtime` at 30 windows/s. Compare throughput in `saturated` against `serial`. The paper measured 66.38 and 23.54 windows/s respectively. These measurements cover replay of recorded events.
