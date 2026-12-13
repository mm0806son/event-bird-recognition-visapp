[English](README.md) | 简体中文

# 实验复现

[环境和数据](#环境和数据) · [评估](#评估) · [训练](#训练) · [其他模型](#其他模型) · [设备回放](#设备回放)

![从录制的飞鸟轨迹生成增广训练窗口](paper/figures/method.svg)

[训练与推理入口](../tools/reproduce.py)调用[数据加载器](../ebr/data/dataset.py)和[检测模型](../ebr/models/evrtdetr.py)。[在线跟踪](../ebr/tracking/online_tracker.py)逐窗口更新告警，[论文指标](../ebr/evaluation/metrics.py)根据保存的预测计算检测精度和轨迹召回率。

## 环境和数据

在仓库根目录执行以下 Bash 命令。下载 [EV-Flying](https://huggingface.co/datasets/GabrieleMagrini/Ev-Flying) 后保留原目录结构，将 `DATA` 指向包含 `Train` 和 `Test` 的目录。例如，`$DATA/Train/0/` 下应有 `0.npy`、`coordinates.txt` 和 `tracks.txt`。[数据划分](../splits/ev_flying_v1.json)中，训练、验证和测试集分别包含 17、4 和 6 段录制。

训练和导出预测需要 Python 3.10 和 CUDA GPU。以下命令安装 [EvRT-DETR](https://github.com/realtime-intelligence/evrt-detr) 的依赖，包括 [psee_adt](https://github.com/realtime-intelligence/psee_adt)。每组实验使用新的输出目录，同一组内的各阶段共用该目录。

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

## 评估

在仓库根目录解包一次即可。`check` 根据验证分数重放模型选择，核对[权重清单](../configs/paper_models.json)中的轮次和文件大小。权重包保留推理所需参数，不包含续训用的优化器状态。

```bash
curl -fLO https://github.com/mm0806son/event-bird-recognition-visapp/releases/download/v1.0.0/visapp2027-weights.tar
tar -xf visapp2027-weights.tar
python tools/reproduce.py check
```

使用 `evaluate` 依次运行三个种子的 GPU 推理和 CPU 评分。只跑一个种子时加上 `--seed 23`。分机运行时，先用 `export` 导出指定种子的预测，复制预测目录，再用相同的方法和种子运行 `score`，省略 `--upstream`。

```bash
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method baseline
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method augmented
```

使用论文权重时，查看 `$EBR_WORKDIR/runs/augmented/seed-23/metrics.json`。原尺度和半尺度的 AP50 应分别约为 0.7483 和 0.6177。每分钟 5 次误报预算对应的验证阈值为 0.63，轨迹召回率分别为 0.5968 和 0.5323。每种方法的 `summary.json` 将三次训练的 AP 和召回率换算为百分比，同时报告 AP 样本标准差和每分钟误报次数。

每次导出的 `predictions/reproduction.json` 都会将验证指标与训练记录比较。原始导出中，24 组有 22 组的全部指标在绝对容差 0.0001 内。模拟事件种子 11 和完整增广种子 23 的最大差异出现在分数阈值为 0.25 的单段昆虫精确率，分别为 0.000189 和 0.000410。两组的整体鸟类 AP50:95 差异均小于 0.000001。

在两倍参考距离下，`summary.json` 同时报告保留 8 像素标注边距的 `AP50` 和等比例缩放标注框的 `AP50_uniform`。保留边距时，基线和增广模型分别为 54.3% 和 62.1%，等比例缩放时分别为 21.6% 和 39.3%。

完成两种方法全部三个种子的评估后，可比较两种模型共同检出的轨迹的告警确认时间。`compare` 使用每分钟 5 次误报预算对应的阈值，对每个种子计算从首次标注到首次匹配告警的时间中位数。三个种子的中位数取平均后，基线为 161 毫秒，增广模型为 144 毫秒。

```bash
python tools/reproduce.py compare
```

在 EvRT-DETR 环境中执行以下循环，用配套权重复现四组增广消融实验。`simulated` 与真实轨迹增广使用相同的检测器。

```bash
for method in paste scaling density simulated; do
    python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method "$method"
done
```

![不同模拟距离下的检测精度与轨迹召回率](paper/figures/range_results.svg)

每个极性按时间分为五个区间，测试集共 5,998 个窗口。空间尺度 *s* 对应模拟相对距离 *1/s*。将事件向传感器中心缩放后按 *s*² 的概率保留，35 个固定热像素保持原位。我们在原尺度验证集上分别按每分钟 1、5、10 次误报预算选择阈值，各测试尺度共用这些阈值。三个种子使用相同的录制划分。

## 训练

从头训练时换用独立目录。先从训练集提取 97 条轨迹，建立可复用的轨迹库。[轨迹增广](../configs/evrtdetr_farbird_r2m.json)发生在原始事件分箱之前。运行 `evaluate` 时加上 `--trained`，即可评估自己训练的权重。

```bash
export EBR_WORKDIR="$PWD/outputs/retrain"
python tools/reproduce.py bank --data "$DATA"
for seed in 7 11 23; do
    python tools/reproduce.py train --data "$DATA" --upstream "$EVRT" --method augmented --seed "$seed"
done
python tools/reproduce.py evaluate --data "$DATA" --upstream "$EVRT" --method augmented --trained
```

训练中断后，将对应种子目录中的 `results` 重命名为 `previous`，保留目录内的全部文件。重新运行原来的 `train` 命令，加上 `--resume "$EBR_WORKDIR/runs/augmented/seed-23/previous/epoch006.pt"`，按最后一个完整训练检查点调整方法、种子和轮次。训练器会恢复优化器、随机数状态和验证历史，并在同一文件系统内将此前的最优权重硬链接到新的 `results` 目录。

| `--method` | 训练方案 | 轨迹库 |
|---|---|---|
| `baseline` | EvRT-DETR | — |
| `paste` | 原尺度粘贴 | real |
| `scaling` | 缩小后粘贴 | real |
| `density` | 缩放与密度匹配 | real |
| `augmented` | 缩放、密度匹配与标注框校正 | real |
| `simulated` | 视频模拟事件 | simulated_interp |
| `rvt` | Recurrent Vision Transformer | — |
| `smamba` | SMamba | — |

复现其他行时，在训练、评估和汇总命令中统一替换方法名。选择验证集鸟类 AP50:95 首次达到最大值的轮次。导出时根据保存的验证历史重放早停规则，完整增广允许连续 10 轮无提升，原尺度粘贴、密度匹配和模拟事件允许 20 轮。SMamba 沿用原训练时限内的验证范围，种子 7、11、23 分别截至第 38、36、40 轮。

## 其他模型

### RVT 和 SMamba

[RVT](https://github.com/uzh-rpg/RVT) 和 [SMamba](https://github.com/Zizzzzzzz/SMamba_AAAI2025) 各用独立的 Python 3.10 环境。训练和导出预测时，`--upstream` 均指向相应源码目录。SMamba 还需用 CUDA 11.8 编译 selective scan 算子。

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

### 模拟事件

只有训练 `simulated` 对照模型时才需要 [FBD-SV-2024](https://figshare.com/articles/dataset/FBD-SV-2024/27377595/1)、libarchive 和 [v2e](https://github.com/SensorsINI/v2e)。从 ZIP 中提取 `VID/labels.rar`，保留原 ZIP 供读取视频。筛选应得到 112 条轨迹和 4,921 个有标注的帧。为 v2e 准备独立的 Python 3.10 环境和 Super SloMo 权重。确认环境中有 `bin/v2e.py`，且 `site-packages` 下有 `v2ecore`。论文转换环境使用 PyTorch 2.5.1（CUDA 12.1）、OpenCV 4.10.0.84 和 h5py 3.12.1。请使用绝对路径，转换脚本会在新目录内生成时间对齐后的 v2e 副本及轨迹库。

将 `V2E_TEST_PREFIX` 指向 v2e 环境目录，即可在运行单元测试时检查源码兼容性。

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

## 设备回放

![Jetson 上的检测、跟踪与告警流程](paper/figures/embedded_pipeline.svg)

权重包已含部署用 ONNX 模型。如需在 CUDA 工作站重新导出，使用以下命令。加上 `--trained` 可选择自己训练的模型。输入为单个 10 × 384 × 640 的事件张量。

```bash
python tools/reproduce.py onnx --data "$DATA" --upstream "$EVRT" --method augmented --seed 23
```

在 Jetson 上将 `DATA` 指向设备上的数据目录，使用带 NumPy 和 TensorRT 的系统 Python。确认设备已安装 CUDA 运行时、`trtexec` 和 `tegrastats`，再在本机生成引擎。论文使用 8 GB Orin Nano，设为最高性能模式并自动调频。默认回放 `Train` 中编号为 3、11、15、22 的录制。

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

在 `realtime` 模式下以每秒 30 个窗口比较延迟与整板功耗。比较满载模式 `saturated` 和串行模式 `serial` 的吞吐量时，对应的论文结果分别为每秒 66.38 和 23.54 个窗口。以上测量均使用已录制的事件回放。
