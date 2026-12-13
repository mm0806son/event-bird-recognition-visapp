English | [简体中文](README_zh.md)

<h1 align="center">Embedded Event-Based Bird Monitoring<br>for Wind Turbine Curtailment</h1>

<p align="center">
  <strong>Zijie Ning</strong> &nbsp;·&nbsp; <strong>Patrick Vandewalle</strong><br>
  EAVISE-PSI, ESAT, KU Leuven, Belgium<br>
  <strong>VISAPP 2027</strong>
</p>

<p align="center">
  <a href="#pretrained-models">Models</a> &nbsp;·&nbsp;
  <a href="#inference">Inference</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#reproduction">Reproduction</a> &nbsp;·&nbsp;
  <a href="#deployment">Deployment</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

![An event camera monitors birds near turbines. A detector finds small targets and a tracker confirms alerts across event windows.](docs/paper/figures/teaser.svg)

Official PyTorch implementation of our VISAPP 2027 paper. We turn recorded bird tracks into training examples of distant birds by scaling their shape and motion together and adjusting the event density.

On EV-Flying, our bird-track augmentation raises EvRT-DETR’s AP50 for small birds from **14.6% to 18.9% (+4.3 points)**. When we simulate twice the reference distance, bird AP50 rises from **54.3% to 62.1% (+7.8 points)**.

On Jetson Orin Nano, the full detection, tracking and alert pipeline reaches **66.38 event windows/s** at an average board power of **14.93 W**.

## Pretrained models

The companion archive [`visapp2027-weights.tar`](https://github.com/mm0806son/event-bird-recognition-visapp/releases/download/v1.0.0/visapp2027-weights.tar) (1.79 GB) contains 24 PyTorch checkpoints and one ONNX model. Each training recipe has weights for seeds 7, 11 and 23.

| Model | `--method` | Resources |
|:--|:--|:--|
| **EvRT-DETR + bird-track augmentation** | `augmented` | [Training config](configs/evrtdetr_farbird_r2m.json) |
| EvRT-DETR | `baseline` | [Training config](configs/evrtdetr_full.json) |
| Augmentation ablations | `paste`, `scaling`, `density`, `simulated` | [Recipes](docs/README.md#training) |
| RVT and SMamba | `rvt`, `smamba` | [Setup](docs/README.md#other-models) |

See the [checkpoint catalog](configs/paper_models.json) for file paths and selected epochs.

Unpack the weights from the repository root. The check runs on CPU with Python 3.10.

```bash
curl -fLO https://github.com/mm0806son/event-bird-recognition-visapp/releases/download/v1.0.0/visapp2027-weights.tar
tar -xf visapp2027-weights.tar
python tools/reproduce.py check
```

Follow the [installation guide](docs/README.md#setup) to set up CUDA and EvRT-DETR. The examples below use these paths.

```bash
export EVRT="$HOME/src/evrt-detr"
export DATA=/path/to/EV-Flying
export EBR_WORKDIR="$PWD/outputs/paper"
```

## Inference

Run the augmented EvRT-DETR model on one recording without annotations. The input is a time-ordered NumPy array with columns `x, y, polarity, timestamp_us` (1280 × 720, polarity 0 or 1).

```bash
python tools/reproduce.py infer --upstream "$EVRT" --method augmented --seed 23 \
    --input "$DATA/Train/3/3.npy" --output "$EBR_WORKDIR/3.jsonl"
```

Each JSON line contains `reference_us`, `detections` and `alerts`. Detections use `[x1, y1, x2, y2, score, class]` in 640 × 360 pixels (0 = bird, 1 = insect). A new alert has `trigger: true`. The default `--tau 0.63` is the validation threshold for this checkpoint.

## Training

The training command selects the [EvRT-DETR](tools/train_evrtdetr.py) or [RVT and SMamba](tools/train_recurrent.py) trainer. [Trajectory augmentation](ebr/data/augmentation.py) adjusts shape, motion and event density before binning.

Build the trajectory bank once, then train from scratch. For the baseline, skip `bank` and use `--method baseline`.

```bash
python tools/reproduce.py bank --data "$DATA"
python tools/reproduce.py train --data "$DATA" --upstream "$EVRT" --method augmented --seed 23
```

Add `--trained` to `infer`, `evaluate` or `onnx` to use the best validation checkpoint from your run. See [training recipes](docs/README.md#training) for the ablations.

## Reproduction

Reproduce the main comparison on [EV-Flying](https://huggingface.co/datasets/GabrieleMagrini/Ev-Flying) using the paper weights. `evaluate` exports predictions and writes the three-seed means for detection and alerts to `$EBR_WORKDIR/runs/<method>/summary.json`. After both evaluations, `compare` reports confirmation times for tracks detected by both models.

```bash
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method baseline
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method augmented
python tools/reproduce.py compare
```

For a single run, add `--seed 23` to `evaluate` and skip `compare`. Expect **74.83% AP50** at original scale and **61.77% AP50** at half scale in `$EBR_WORKDIR/runs/augmented/seed-23/metrics.json`. Use a fresh output directory for each [evaluation series](docs/README.md#evaluation).

## Deployment

We benchmarked the pipeline on 16,196 event windows from four EV-Flying validation recordings. Average board power was 14.93 W at maximum throughput and **7.70 W** at a 30 Hz input rate.

The archive includes `weights/paper/detector.onnx`. To regenerate the ONNX model on a CUDA workstation, run

```bash
python tools/reproduce.py onnx --data "$DATA" --upstream "$EVRT" --method augmented --seed 23
```

On the Jetson Orin Nano, [build the TensorRT engine and replay recordings](docs/README.md#jetson-replay).

## Results

[EV-Flying](https://huggingface.co/datasets/GabrieleMagrini/Ev-Flying) test set · [Recording split](splits/ev_flying_v1.json) · Mean over three seeds (%)

| Method | AP50 | AP50:95 | Small-bird AP50 | AP50 at 2× | Track recall at 2× |
|:--|--:|--:|--:|--:|--:|
| EvRT-DETR | 73.8 | **37.0** | 14.6 | 54.3 | 40.9 |
| **+ bird-track augmentation** | **75.2** | 36.2 | **18.9** | **62.1** | **51.1** |

Small birds have a box area below 24² pixels at the original resolution. We simulate **2× distance** by halving spatial scale. Alert thresholds are selected on validation recordings with a budget of five false alerts per minute.

![Two examples at twice the simulated distance. The augmented detector correctly labels the first bird. Both models miss the second.](docs/paper/figures/detection_examples.svg)

**(a)** The baseline classifies the bird as an insect. Training with augmented tracks corrects the prediction. **(b)** Both detectors miss the bird.

## Citation

```bibtex
@inproceedings{ning2027embedded,
  title     = {Embedded Event-Based Bird Monitoring for Wind Turbine Curtailment},
  author    = {Ning, Zijie and Vandewalle, Patrick},
  booktitle = {International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  note      = {Accepted}
}
```

## Acknowledgements

We thank the authors of [EV-Flying](https://huggingface.co/datasets/GabrieleMagrini/Ev-Flying), [EvRT-DETR](https://github.com/realtime-intelligence/evrt-detr), [RVT](https://github.com/uzh-rpg/RVT), [SMamba](https://github.com/Zizzzzzzz/SMamba_AAAI2025) and [v2e](https://github.com/SensorsINI/v2e) for sharing their data and code.
