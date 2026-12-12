# MoE-NSF-HiFiGAN 歌声声码器工程说明

本工程基于 [openvpi/SingingVocoders](https://github.com/openvpi/SingingVocoders) 扩展，面向**歌声合成（SVS）**场景实现了渐进式 **MoE-NSF-HiFiGAN / MoE-PC-NSF-HiFiGAN** 架构，并已针对本地 **RTX 2080 Ti (11 GB)** + **PyTorch 2.14 / Lightning 2.6** 环境完成适配与验证。

---

## 一、目录结构

```text
H:\demo2\
├── data\
│   ├── raw_wavs\          # [放置数据] 解压后的 44.1kHz / 48kHz 干声 .wav / .flac
│   ├── npz\               # 预处理后自动生成的 .npz 特征缓存
│   └── index\             # 预处理后自动生成的 train / valid 索引
├── pretrained\            # [可选] 放置 OpenVPI 官方预训练权重 (.ckpt) 用于零残差微调
├── SingingVocoders\
│   ├── models\moe_nsf_hifigan\
│   │   ├── moe_layers.py  # V1 声学引导 MoE、V2 动态卷积核专家、V3 谐波激励门控
│   │   └── models.py      # MoEGenerator 与 Upcycling 预训练权重加载器
│   ├── training\
│   │   └── moe_nsf_hifigan_task.py  # 训练任务（含 uv 传递、辅损累加、TensorBoard 路由热力图）
│   ├── configs\
│   │   ├── moe_nsf_hifigan.yaml         # V1 从零训练配置（适配 11GB 显存）
│   │   └── moe_ft_pc_nsf_hifigan.yaml   # 基于官方 PC-NSF-HiFiGAN 的零残差微调配置
│   ├── scripts\inspect_dataset.py       # 干声数据质检脚本（采样率/时长/问题文件）
│   └── tests\test_moe_vocoder.py        # GPU 前向/反向/热启/显存综合验证脚本
└── MOE_VOCODER_GUIDE.md
```

---

## 二、快速开始（4 步跑起训练）

### 第 1 步：准备 44.1 kHz 干声数据并质检
将 `segments.zip`（需自行输入解压密码）或其他 44.1 kHz / 48 kHz 干声数据集（如 GTSinger / M4Singer / VocalSet / Opencpop）解压到 `H:\demo2\data\raw_wavs\` 下，然后运行数据质检：

```powershell
cd H:\demo2\SingingVocoders
python scripts\inspect_dataset.py --dir ..\data\raw_wavs
```

### 第 2 步：特征预处理（提取 Mel、F0、UV）

```powershell
cd H:\demo2\SingingVocoders
python process.py --config configs\moe_nsf_hifigan.yaml --num_cpu 8 --strx 1
```

预处理会在 `H:\demo2\data\npz` 生成 `.npz`（内含 `audio`, `mel`, `f0`, `uv`, `pe`），并在 `H:\demo2\data\index` 生成 `train` 和 `valid` 列表。

### 第 3 步：启动训练（二选一）

**方式 A：从零训练 V1（Pre-MoE + MiniNSF）**
```powershell
cd H:\demo2\SingingVocoders
python train.py --config configs\moe_nsf_hifigan.yaml --exp_name moe_v1_scratch
```

**方式 B（推荐，收敛更快）：基于官方 44.1k PC-NSF-HiFiGAN 预训练权重零残差热启微调**
1. 从 [openvpi/SingingVocoders Releases](https://github.com/openvpi/SingingVocoders/releases) 或 [openvpi/vocoders](https://github.com/openvpi/vocoders) 下载 `pc_nsf_hifigan_44.1k_hop512_128bin_*.ckpt` 放入 `H:\demo2\pretrained\`；
2. 核对 `configs\moe_ft_pc_nsf_hifigan.yaml` 中的 `finetune_ckpt_path` 文件名；
3. 启动微调：
```powershell
cd H:\demo2\SingingVocoders
python train.py --config configs\moe_ft_pc_nsf_hifigan.yaml --exp_name moe_v1_ft
```

### 第 4 步：TensorBoard 监控与路由分析

```powershell
tensorboard --logdir H:\demo2\SingingVocoders\experiments
```
重点观察以下几个指标与可视化图：
* `training/moe_entropy` & `metrics/val_moe_entropy`：归一化专家路由熵（越接近 `1.0` 越均衡；若持续跌破 `0.4` 说明发生专家坍塌，请调大 `moe_lb_weight`）。
* `moe_routing_{idx}`（Images 面板）：每帧路由概率热力图 + 同步叠加的 `F0` 曲线，用于直观检查专家是否按**音区（低/中/高音）与清浊音**自动分工。
* `HIFI_{idx}_` vs `gt_{idx}_`（Audio 面板）：试听合成歌声的高音泛音、颤音平滑度和咬字清晰度。

---

## 三、渐进式魔改开关说明（YAML 中一键切换）

在 `configs/moe_nsf_hifigan.yaml` 或 `configs/moe_ft_pc_nsf_hifigan.yaml` 的 `model_args` 中：
* **V1（默认开启）**：`use_pre_moe: true`，`moe_num_layers: 2`，`moe_num_experts: 6`，`moe_top_k: 2`。
* **V2（进阶：低采样率动态卷积核专家）**：将 `dynamic_conv_stages` 从 `0` 改为 `1` 或 `2`（仅作用于前 1~2 级低采样率上采样 ResBlock，后几级保持静态防高频爆音；加载官方权重时会自动把静态卷积核 Upcycle 复制到各专家中）。
* **V3（可选：谐波激励源路由门控）**：将 `use_source_gate` 设为 `true`（零初始化恒等热启）。

---

## 四、导出推理权重

```powershell
cd H:\demo2\SingingVocoders
python export_ckpt.py --exp_name moe_v1_ft --save_path ..\exported\moe_nsf_hifigan.ckpt
```
> 注意：导出权重保留了 `MoEGenerator` 的新增参数，推理加载时请使用 `models.moe_nsf_hifigan.MoEGenerator`。
