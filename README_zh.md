[English](README.md) | 简体中文

<h1 align="center">面向风机限发的嵌入式事件相机鸟类监测</h1>

<p align="center">
  <strong>Zijie Ning</strong> &nbsp;·&nbsp; <strong>Patrick Vandewalle</strong><br>
  EAVISE-PSI, ESAT, KU Leuven, Belgium<br>
  <strong>VISAPP 2027</strong>
</p>

<p align="center">
  <a href="#预训练模型">预训练模型</a> &nbsp;·&nbsp;
  <a href="#推理">推理</a> &nbsp;·&nbsp;
  <a href="#训练">训练</a> &nbsp;·&nbsp;
  <a href="#复现">复现</a> &nbsp;·&nbsp;
  <a href="#部署">部署</a> &nbsp;·&nbsp;
  <a href="#实验结果">实验结果</a> &nbsp;·&nbsp;
  <a href="#引用">引用</a>
</p>

![事件相机监测风机附近的鸟类。检测器识别小目标，跟踪器根据多个事件窗口中的观测确认告警。](docs/paper/figures/teaser.svg)

这是 VISAPP 2027 录用论文《面向风机限发的嵌入式事件相机鸟类监测》的官方 PyTorch 实现。我们从事件相机录制中提取鸟类轨迹，同步缩小鸟的轮廓和运动幅度，再调整事件密度，生成远距离飞鸟的训练样本。

在 EV-Flying 原始录制上，我们的鸟类轨迹增广方法将 EvRT-DETR 对小目标鸟类的检测 AP50 从 **14.6% 提升至 18.9%（+4.3 个百分点）**。在模拟两倍参考距离的条件下，鸟类检测 AP50 从 **54.3% 提升至 62.1%（+7.8 个百分点）**。

在 Jetson Orin Nano 上，鸟类检测、跟踪和告警全流程的最大吞吐量为 **66.38 个事件窗口/秒**，此时整板平均功耗为 **14.93 W**。

## 预训练模型

配套权重包 [`visapp2027-weights.tar`](https://github.com/mm0806son/event-bird-recognition-visapp/releases/download/v1.0.0/visapp2027-weights.tar)（1.79 GB）包含 24 份 PyTorch 检查点和 1 个 ONNX 模型。每种训练方案均提供随机种子 7、11 和 23 对应的权重。

| 模型 | `--method` | 相关资源 |
|:--|:--|:--|
| **EvRT-DETR + 鸟类轨迹增广** | `augmented` | [训练配置](configs/evrtdetr_farbird_r2m.json) |
| EvRT-DETR | `baseline` | [训练配置](configs/evrtdetr_full.json) |
| 增广消融实验 | `paste`、`scaling`、`density`、`simulated` | [训练方案](docs/README_zh.md#训练) |
| RVT 和 SMamba | `rvt`、`smamba` | [环境配置](docs/README_zh.md#其他模型) |

各检查点的文件路径和选中的训练轮次见[模型清单](configs/paper_models.json)。

在仓库根目录解包，用 Python 3.10 核对模型文件。这一步只需 CPU。

```bash
curl -fLO https://github.com/mm0806son/event-bird-recognition-visapp/releases/download/v1.0.0/visapp2027-weights.tar
tar -xf visapp2027-weights.tar
python tools/reproduce.py check
```

按[安装指南](docs/README_zh.md#环境和数据)配置 CUDA 和 EvRT-DETR。请将下列路径改为本机路径。

```bash
export EVRT="$HOME/src/evrt-detr"
export DATA=/path/to/EV-Flying
export EBR_WORKDIR="$PWD/outputs/paper"
```

## 推理

用轨迹增广版 EvRT-DETR 对单段录制进行推理，无需标注。输入为按时间排序的 NumPy 数组，前四列依次为 `x, y, polarity, timestamp_us`，传感器分辨率为 1280 × 720，极性取 0 或 1。

```bash
python tools/reproduce.py infer --upstream "$EVRT" --method augmented --seed 23 \
    --input "$DATA/Train/3/3.npy" --output "$EBR_WORKDIR/3.jsonl"
```

每行 JSON 含窗口时间戳 `reference_us`、检测结果 `detections` 和告警 `alerts`。检测结果格式为 `[x1, y1, x2, y2, score, class]`，坐标对应 640 × 360 分辨率，类别 0 为鸟、1 为昆虫。首次触发告警时 `trigger: true`。默认值 `--tau 0.63` 来自该权重的验证结果。

## 训练

训练入口会根据配置选择 [EvRT-DETR](tools/train_evrtdetr.py) 或 [RVT 和 SMamba](tools/train_recurrent.py)。[轨迹增广](ebr/data/augmentation.py)在事件分箱前调整鸟类的形状、运动和事件密度。

先从训练集提取一次轨迹库，再从头训练。训练基线时可跳过 `bank`，将方法改成 `--method baseline`。

```bash
python tools/reproduce.py bank --data "$DATA"
python tools/reproduce.py train --data "$DATA" --upstream "$EVRT" --method augmented --seed 23
```

在 `infer`、`evaluate` 或 `onnx` 命令中加上 `--trained`，即可使用本次训练中验证集表现最好的权重。消融实验见[训练方案](docs/README_zh.md#训练)。

## 复现

使用论文权重复现 [EV-Flying](https://huggingface.co/datasets/GabrieleMagrini/Ev-Flying) 上的主要对比实验。`evaluate` 导出预测，将三个种子的检测和告警指标均值写入 `$EBR_WORKDIR/runs/<method>/summary.json`。两组评估完成后，`compare` 报告两种模型共同检出轨迹的告警确认时间。

```bash
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method baseline
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method augmented
python tools/reproduce.py compare
```

只评估一个种子时，在 `evaluate` 后加上 `--seed 23`，跳过 `compare`。查看 `$EBR_WORKDIR/runs/augmented/seed-23/metrics.json`，原尺度和半尺度的 AP50 应分别约为 **74.83%** 和 **61.77%**。每组[评估实验](docs/README_zh.md#评估)使用新的输出目录。

## 部署

我们用 EV-Flying 验证集的 4 段录制共 16,196 个事件窗口测试了整套系统。最大吞吐量下的整板平均功耗为 14.93 W，输入频率为 30 Hz 时为 **7.70 W**。

权重包已含 `weights/paper/detector.onnx`。如需在 CUDA 工作站重新导出，执行以下命令。

```bash
python tools/reproduce.py onnx --data "$DATA" --upstream "$EVRT" --method augmented --seed 23
```

在 Jetson Orin Nano 上按[设备回放指南](docs/README_zh.md#设备回放)构建 TensorRT 引擎并回放录制。

## 实验结果

[EV-Flying](https://huggingface.co/datasets/GabrieleMagrini/Ev-Flying) 测试集 · [录制划分](splits/ev_flying_v1.json) · 三个随机种子的平均值（%）

| 方法 | AP50 | AP50:95 | 小鸟 AP50 | 两倍距离 AP50 | 两倍距离轨迹召回率 |
|:--|--:|--:|--:|--:|--:|
| EvRT-DETR | 73.8 | **37.0** | 14.6 | 54.3 | 40.9 |
| **+ 鸟类轨迹增广** | **75.2** | 36.2 | **18.9** | **62.1** | **51.1** |

原始分辨率下标注框面积小于 24² 像素的鸟归为小鸟。我们将空间尺度减半来模拟**两倍距离**，并在验证集上按每分钟最多 5 次误报的预算选取告警阈值。

![模拟两倍距离下的两个例子。增广模型正确识别了第一只鸟，两个模型都漏检了第二只鸟。](docs/paper/figures/detection_examples.svg)

**(a)** 基线模型将鸟误判为昆虫，使用轨迹增广训练的模型正确识别了这只鸟。**(b)** 两个模型都漏检了这只鸟。

## 引用

```bibtex
@inproceedings{ning2027embedded,
  title     = {Embedded Event-Based Bird Monitoring for Wind Turbine Curtailment},
  author    = {Ning, Zijie and Vandewalle, Patrick},
  booktitle = {International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  note      = {Accepted}
}
```

## 致谢

感谢 [EV-Flying](https://huggingface.co/datasets/GabrieleMagrini/Ev-Flying)、[EvRT-DETR](https://github.com/realtime-intelligence/evrt-detr)、[RVT](https://github.com/uzh-rpg/RVT)、[SMamba](https://github.com/Zizzzzzzz/SMamba_AAAI2025) 和 [v2e](https://github.com/SensorsINI/v2e) 的作者分享数据和代码。
