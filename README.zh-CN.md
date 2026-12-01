# Memento：学习型 β 训练与多卡推理

五个模型统一为 `run.py`，**默认训练 200 个样本**，模型目录、数据文件、输出目录、
样本数量、4/8 卡可调。不包含服务器账号、地址、原始样本、模型权重或历史结果。
附带 SDXL 与 SANA 的四卡、八卡共四份轻量 β，每份实际训练 200 个样本；
使用方式见 [checkpoints](checkpoints/README.md)。

## 1. 算法

每个 rank 拥有 CFG 分支和一个空间分片的有向 fresh β。对远端源 (s)，
student 使用：

```text
K/V_mix = β[t,l,c,d,s] * K/V_current_student
        + (1-β[t,l,c,d,s]) * K/V_previous_teacher
L = MSE(noise_student_local, noise_teacher_local) + λ * mean(β_remote²)
β = sigmoid(trainable_logits)
```

空间训练中模型参数冻结，只用 loss.backward() 和 Adam 更新 β；teacher 驱动 scheduler，
上一去噪步缓存 detach，不跨 denoising step 求导。首步和本地分片保持 fresh。
SANA 的通信对象是可加的线性注意力统计量，而非完整 K/V。SD3 joint-attention
使用可微 spatial gather 和 FP32 context mean；默认 BF16 以减少半精度溢出。
SD3 同样通过 teacher-student prediction MSE 更新 β。

| 模型 | 推理规格 | β 训练 | 空间主基线 | Memento | OTIL 适配 | PipeFusion/Memento |
|---|---|---|---|---|---|---|
| SDXL | 1024×1024, Euler20 | 4/8 卡 | DistriFusion | 支持 | 支持 | 不适用 |
| SVD | 1024×576, 14帧, Euler25 | 4/8 卡 | DistriFusion（SVD 适配） | 支持 | 支持 | 不适用 |
| PixArt-α | 1024×1024, 20步 | 4/8 卡 | 同步无复用空间 | 支持 | 支持 | 支持 |
| SANA-1.5 | 1024×1024, 20步 | 4/8 卡 | 同步无复用空间 | 支持 | 支持 | 支持 |
| SD3 Medium | 1024×1024, 20步（可选28） | 4/8 卡 | 同步无复用空间 | 支持 | 支持 | 支持 |

空间拓扑 CFG2×spatial2/4；流水线 CFG2×PP2/4，分别为2/4 patch。单卡 Native 也支持。
SDXL 使用开源 DistriFusion 的适配实现，SVD 使用面向视频模型的空间宽度切分扩展，
二者以异步 DistriFusion 为主对照；全同步模式仅用于数值诊断。
DiT 模型仍以同步无复用空间实现为主空间对照。

## 2. 准备数据和环境

依赖文件按 UNet 训练、UNet 推理、DiT 三类区分，不要混装不同 Diffusers 版本，
详见 [英文 README](README.md)。CUDA 版 PyTorch 需与驱动匹配。
模型使用本地 Diffusers 目录；数据集使用 JSONL（亦支持 JSON list）。

```json
{"sample_id":"text-000000","prompt":"A cabin in autumn","seed":233}
```

SVD 使用单独视频清单：`{"sample_id":"video-000000","image":"path/to/image.png","seed":233}`。
相对图片路径以清单所在目录为基准。文件不足指定数量时明确报错。

## 3. 训练

```bash
torchrun --standalone --nproc-per-node=4 run.py train \
  --model sd3 --model-dir /path/to/model \
  --data /path/to/prompts.jsonl --output runs/sd3-beta-w4 --world 4
```

更换 `--model sdxl|svd|pixart|sana|sd3` 即可；加 `--samples 500` 可改为 500，
如不提供则为 200。SVD 使用视频清单。训练和推理必须用一致去噪步数、模型、
拓扑和分辨率。4卡 β 不能冒充8卡原生训练 β。使用 `--samples 1 --lambda-beta 0`
可检查真正的数据 MSE 梯度更新。

## 4. 推理

```bash
# SDXL/SVD 主空间基线（不需要 beta；SVD 使用视频清单）
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sdxl --model-dir /path/to/sdxl --data /path/to/prompts.jsonl \
  --world 4 --method distrifusion --output runs/sdxl-distrifusion

# DiT 同步无复用空间基线（不需要 beta）
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sd3 --model-dir /path/to/model --data /path/to/prompts.jsonl \
  --world 4 --method sync --output runs/sync

# SDXL/SVD 学习型 beta 直接加载 rank0 训练导出
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sdxl --model-dir /path/to/sdxl --data /path/to/prompts.jsonl \
  --world 4 --method memento --beta runs/sdxl-beta-w4/rank0 \
  --threshold 0.60 --refresh 10 --output runs/sdxl-memento

# SD3/PixArt/SANA 用学习到的 β 门控分数构建离散集体通信计划
python policy.py --model sd3 --beta runs/sd3-beta-w4/beta.json \
  --kind spatial --reuse 0.15 --output spatial.json
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sd3 --model-dir /path/to/model --data /path/to/prompts.jsonl \
  --world 4 --method memento --policy spatial.json --output runs/memento

# 默认 PipeFusion
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sd3 --model-dir /path/to/model --data /path/to/prompts.jsonl \
  --world 4 --method pipefusion --output runs/pf

# 专用 PipeFusion β 学习（默认 200 样本）
torchrun --standalone --nproc-per-node=4 run.py train \
  --training-layout pipeline --model sd3 --model-dir /path/to/model \
  --data /path/to/prompts.jsonl --world 4 --output runs/sd3-pf-beta-w4

# PipeFusion × Memento：加载专用 β
python policy.py --model sd3 --beta runs/sd3-pf-beta-w4/pipeline_beta.json \
  --kind pipeline --pipe-steps 2 --output pipeline.json
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sd3 --model-dir /path/to/model --data /path/to/prompts.jsonl \
  --world 4 --method pipe_memento --policy pipeline.json --output runs/pf-memento
```

上面相同命令适用于 8 卡（修改 nproc、world，使用独立 8 卡训练出的 β）。
PixArt/SANA 的 β 文件为 `训练目录/training/run/beta.json`；SD3 为
`训练目录/beta.json`；SDXL/SVD 为 `训练目录/rank0/beta_pair.json`。

### 专用 PipeFusion β 与推理

专用训练支持三种 DiT 模型的 CFG2×PP2/PP4（2/4 个 patch）。β 维度为
`[step, boundary, patch, CFG]`，其中 boundary 是相邻 stage 的内部 latent
激活传输边界。不需要空间 β。

Teacher 是默认 xDiT PipeFusion；student 保持同 seed、同 teacher scheduler 轨迹，
在每个可学习边界传输混合激活：

```text
A_mix = β * A_current_student + (1-β) * A_previous_teacher
L = MSE(pred_student, pred_teacher) + λ * mean(β²)
β = sigmoid(logits)
```

损失取实际输出到 scheduler 的 CFG guided prediction，而不是激活相似度。
NCCL 点对点收发不能直接传递完整跨 stage autograd 图，因此这里使用双侧随机
方向扰动 SPSA 估计真实 MSE 对 logits 的梯度、使用 Adam 更新 β；
正则项使用解析梯度。模型参数冻结。每个样本运行一次 teacher、两次 student，
首个样本还做一次全刷新控制。若未观察到非零数据损失梯度，将拒绝导出 β。

`--pipeline-prefix`（3）、`--pipeline-refresh`（4）、`--pipeline-tail`（1）、
`--pipeline-lr`（0.01）、`--pipeline-radius`（0.2）、
`--pipeline-initial-beta`（0.9）、`--lambda-beta`（0.0001）可调。
`--samples 1 --lambda-beta 0` 用于冒烟校验；`--control` 仅验证全刷新，不训练。
训练结束 rank0 导出 `pipeline_beta.json`。推理需使用匹配模型、卡数、dtype、
步数的专用 β，经 policy.py 生成整波复用策略。

推理将选定整步的内部 latent 收发成对省略，使用独立拥有的上一刷新缓存，
保留 stage 计算、同步 warmup、scheduler 环形反馈、SD3 context 等非 latent 通信。
整波选择保护前缀、周期刷新和最后步骤，禁止连续复用。通信优化不等于
跳过整步计算，速度是否提高需要实测。

旧的空间 β 整波投影仍可兼容，但与专用训练路径区分标记。空间质量对比同
seed Native，流水线 Memento 对比同 seed 默认 PipeFusion。本包附带的四份
权重是空间 β，专用流水线 β 需自行训练。

## 5. OTIL 推理

五个模型均支持 `--method otil`，不需要训练 β 或生成 policy。

```bash
torchrun --standalone --nproc-per-node=4 run.py infer \
  --model sd3 --model-dir /path/to/sd3 --data /path/to/prompts.jsonl \
  --world 4 --method otil --fraction 0.85 \
  --otil-prefix 3 --otil-refresh 4 --otil-tile-size 4 \
  --output runs/sd3-otil
```

- `--fraction 0.85`：部分更新步骤中选择约 85% 的 tile/token 刷新，约 15% 复用。默认 0.85。
- `--otil-prefix N`：前 N 个去噪步完整刷新，包含第 0 步，至少为 1。
- `--otil-refresh R`：每隔 R 步完整刷新，0 表示取消额外周期刷新。
- `--otil-tile-size B`：SDXL/SVD 特征网格或 SD3 image token 的 tile 边长；PixArt/SANA 不使用这个参数。
- 4/8 卡、模型目录、输入清单和样本数仍可调。SVD 使用视频输入清单。

| 模型 | 默认 prefix | 默认周期刷新 | 默认 tile 边长 | 最后一步完整刷新 |
|---|---:|---:|---:|---|
| SDXL / SVD | 5 | 0 | 8 | 是 |
| SD3 | 5 | 0 | 4 | 否 |
| PixArt | 3 | 4 | — | 是 |
| SANA | 2 | 4 | — | 否 |

SDXL/SVD 采用空间 tile 的变化评分与轮询，更新 attention K/V 和卷积 halo；
SD3 根据第一个 transformer block 的 K/V 变化确定每一步的空间 tile 更新计划；
PixArt/SANA 采用固定轮换 token 子集。均为 OTIL 思路的独立模型适配，并非作者官方代码。

SDXL/SVD 的 `--otil-prefix 1` 等价于 `--sync-warmup 0`（旧参数的 p1 配置）。
周期全刷新、最后一步刷新、实际 tile/token 数量的舍入、其他通信及索引开销
都会影响总通信量。因此名义复用比例不等于全程通信字节的实际下降比例。

多机运行、单卡 Native、依赖版本、输出目录和验证状态详见英文 README 及
[VALIDATION.md](VALIDATION.md)。
