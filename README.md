# MoE-PC-NSF-HiFiGAN

> **基于 PC-NSF-HiFiGAN 的声学引导混合专家（MoE）歌声声码器架构改进与 OpenUtau 端到端部署**

[![Version](https://img.shields.io/badge/Version-v1.1.0-purple)](https://github.com/Pinkyswear-heart/MoE-PC-NSF-HiFiGAN/releases)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)
[![Upstream: MIT](https://img.shields.io/badge/Upstream-MIT-blue.svg)](LICENSE-OPENVPI-MIT)
[![Base](https://img.shields.io/badge/Base-OpenVPI%20SingingVocoders-blue)](https://github.com/openvpi/SingingVocoders)
[![Audio](https://img.shields.io/badge/Audio-44.1kHz%20%7C%20128--bin%20Mel%20%7C%20hop%20512-brightgreen)]()
[![Deploy](https://img.shields.io/badge/OpenUtau-DiffSinger%20%2B%20MoeSampler%20Resampler-orange)]()

本项目以 [openvpi/SingingVocoders](https://github.com/openvpi/SingingVocoders) 与官方预训练底模 `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02` 为基座，设计并实现了**帧级声学引导混合专家模块（`AcousticGuidedMoEBlock`）**、**零残差热启微调机制（Zero-Init Residual）**、**浊音掩码时序路由平滑正则**以及**无分支静态融合 ONNX 导出管线**，并在 **v1.1** 中进一步新增了**路径 B：渲染器声学 G-Buffer 引导（Renderer-Guided MoE）** 与配套纯 C# OpenUtau 经典重采样器 **`MoeSampler`**，完成 DiffSinger 声码器与经典 UTAU 重采样器双链路端到端落地。

---

## 一、核心架构改进

保持后端 5 级上采样与 `MiniNSF` 激励源与官方 `PC-NSF-HiFiGAN` 100% 权重键名兼容，在 `conv_pre(mel)` 之后、首级上采样 `ups[0]` 之前（86.1 Hz 梅尔帧率）插入 2 层声学引导 MoE 模块：

```mermaid
flowchart LR
    MEL["Mel (B, 128, T)"] --> CP["conv_pre (Conv1d k=7)"]
    F0["F0 (B, T) + Voiced Mask"] --> R["Acoustic Router\n[h_t, log2(F0/440)*v, v]"]
    CP --> M1["2× AcousticGuidedMoEBlock\n(DWConv k=7 -> LN -> 1 Shared + 6 Routed Top-2)"]
    R --> M1
    M1 -->|"out = x + γ · (Shared + Routed)\nZero-Init γ = 0"| UP["Official PC-NSF-HiFiGAN Backbone\n5× Upsample + MiniNSF + MRF ResBlocks"]
    F0 --> UP
    UP --> WAV["Waveform (44.1 kHz)"]
```

### 关键技术点
1. **帧级声学引导 MoE（V1，部署主力）**：`models/moe_nsf_hifigan/moe_layers.py`
   - **1 个常驻 Shared Expert**（兜底共振峰与连续相位）+ **6 个 Routed Experts（Top-2 稀疏激活）**；
   - 路由器显式拼接声学先验 `[h_t, log2(F0 / 440) * voiced, voiced]`，让专家围绕音高区段、气声/清辅音与稳态长音自动分工；
   - 配套实现 **V2（`PitchConditionedDynamicConv1d` 动态卷积核 + 静态核 Upcycling）** 与 **V3（`SourceRouterGate` 激励源门控）** 供进阶消融研究。
2. **零残差热启（Zero-Init Residual）**：
   - 残差缩放系数 $\gamma$ 初始化为 `0.0`，加载官方预训练底模后第 0 步输出与官方原版最大绝对误差精确为 **`0.00e+00`**，无损继承官方多歌手预训练能力。
3. **歌声专属辅助正则与差分学习率**：`training/moe_nsf_hifigan_task.py`
   - 组合 Load Balancing Loss + Router Z-Loss + **浊音掩码时序路由平滑损失**（仅约束相邻连续浊音帧的路由平稳性，不阻断清浊音边界切换）；
   - 官方主干低学习率细调（`1e-5`）+ 新增 MoE 层 `25×` 学习率（`2.5e-4`），并支持多前向 `pc_aug` 辅助损失累加。
4. **无分支静态融合推理 & OpenUtau ONNX 兼容**：`scripts/export_openutau_onnx.py`
   - 将推理阶段 Top-2 路由重写为数学等价的两步融合 GEMM：
     $$\sum_e g_e (h_{1,e} W_{2,e}^\top + b_{2,e}) = \mathrm{concat}_e(g_e h_{1,e})\,\mathrm{concat}_e(W_{2,e})^\top + g B_2$$
   - 彻底消除 `NonZero` / `ScatterND` 与 GPU-CPU 同步等待：PyTorch 单句 GPU 延迟从 `58.1 ms` 降至 **`45.1 ms`**，导出完全兼容 OpenUtau 的 **ONNX IR 8 / Opset 15** 静态图（与 PyTorch 数值误差 $\le 2.1 \times 10^{-5}$）。

---

## 二、三方消融实验与实测性能

在 Opencpop 44.1 kHz（3,736 训练 / 20 验证，5.23 小时，RTX 2080 Ti）上执行严格单变量对照（`pc_aug + volume_aug`，`key_aug: false`，冻结 `discriminator.mpd`，唯一变量为 `use_pre_moe: true/false`）。完整报告见 [docs/MOE_VS_OFFICIAL_REPORT.md](docs/MOE_VS_OFFICIAL_REPORT.md)。

### 1. 客观声学与跨音域变调泛化（20 条验证集，↓ 越低越好）

| 模型版本 | `Mel-L1 ↓` | `STFT ↓` | `Low <2k ↓` | `High >8k ↓` | `M-STFT ↓` | `+7st 升调 ↓` | `-5st 降调 ↓` | `F0 RMSE (cent)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official 0-step** | `0.23209` | `0.41443` | `0.36310` | `0.43702` | `0.83780` | `0.83484` | `0.85091` | `8.82` |
| Dense FT (`step 6000`) | `0.23429` | **`0.40544`** | `0.35780` | **`0.42513`** | **`0.83345`** | `0.84133` *(过拟合)* | `0.85651` *(过拟合)* | `8.69` |
| **MoE V1 (`step 5000`)** | `0.23422` | `0.41123` | `0.36321` | `0.43115` | `0.83779` | `0.82809` | `0.84793` | `8.97` |
| **MoE V1 (`step 6000`)** | `0.23542` | `0.40925` | `0.36718` | `0.42927` | `0.84182` | **`0.80952`** | **`0.82800`** | `9.09` |
| Dense FT（1k–6k 均值） | **`0.23406`** | `0.40996` | `0.37485` | **`0.42952`** | **`0.84208`** | `0.82192` | `0.83618` | — |
| **MoE V1（1k–6k 均值）** | `0.23696` | **`0.40991`** | **`0.36530`** | `0.42969` | `0.84321` | **`0.81776`** | **`0.83331`** | — |

![Trajectory Comparison](docs/report_assets/fig1_trajectory_comparison.png)

### 2. 计算量与推理延迟（5 秒 44.1 kHz 音频）

| 指标 | Official `PC-NSF-HiFiGAN` | MoE V1（本项目） | 变化 |
| :--- | :---: | :---: | :---: |
| 参数量 / FP32 体积 | `14.13 M` / `53.9 MB` | `21.50 M` / `82.1 MB` | `+52.2%` |
| 理论算力（1s 音频） | `55.77 GFLOPs/s` | `56.32 GFLOPs/s` | **`+0.97%`** |
| OpenUtau ONNX Runtime CPU（5s） | `897.5 ms` (`5.57x RT`) | **`926.3 ms` (`5.40x RT`)** | **`+3.2%`** |
| OpenUtau ONNX Runtime CUDA（5s, 2080 Ti） | — | **`94.1 ms` (`53.1x RT`)** | 实时秒出 |
| PyTorch GPU `bs=1`（5s, 静态融合后） | `40.6 ms` (`123x RT`) | **`45.1 ms` (`111x RT`)** | `+10.9%` |

![Sub-Band Spectral Error & Efficiency](docs/report_assets/fig2_subband_and_efficiency.png)

> **客观局限说明**：本项目实验权重仅在 5.23 小时单一女声（Opencpop，99.5% 音域在 `D#5 / 631 Hz` 以下）上微调。相比原版 Dense 微调，MoE 在跨音域变调抗过拟合与低频稳定性上展现出明确净优势；但在同域原调峰值上略逊于峰值 Dense，且在 `>= A5 (880 Hz)` 超高音区受限于单女声语料覆盖仍有外推空间。扩充至多歌手宽音域数据集（如 GTSinger / M4Singer）可进一步释放 MoE 容量潜力。

---

## 二（续）、v1.1 新增：路径 B 渲染器引导 MoE 与 OpenUtau 重采样器 `MoeSampler`

针对经典 UTAU 音源渲染中声码器无法感知“哪里被拉伸、哪里存在拼接缝”的问题，**v1.1** 在保持 v1.0 全部特性无损兼容的基础上，实现了**渲染器引导（Path B）**增量升级：

### 1. 架构与训练增量
- **6 通道声学引导 G-Buffer（`models/moe_nsf_hifigan/guidance.py`）**：渲染器逐帧向声码器传入 `delta_log_f0`、`pitch_shift`、`stretch_ratio`、`boundary_mask`、`breathiness`、`tension`。
- **Zero-Init 无偏置引导门控 + 220ms 宽感受野空洞卷积接缝桥（`models/moe_nsf_hifigan/moe_layers.py`）**：新增 `router_guidance`、`guidance_film`、`guidance_gamma` 及 `context_dwconv(k=7, dilation=3) + context_pwconv + guidance_context_gate`（均采用 `Zero-Init, bias=False`），确保 `guidance=0`（`Mo0`）时严格无损回退至 v1.0（热启误差 `0.00e+00`），激活时跨接缝左右各 ~110ms 上下文协同修补。
- **冻结主干定向修复训练（`scripts/train_path_b_repair.py`）**：从 v1.0 `step 5000` 无损热启，100% 冻结 GAN 预训练 HiFi-GAN 解码器，仅训练 `pre_moe`（`7.93M / 22.06M`）2,500 步（Opencpop 干净歌声 + 时间对齐 UTAU 拉伸/拼缝退化，Multi-Res STFT + 接缝加权 Mel-L1 + 帧间连续性损失）。
- **纯 C#（.NET 10）OpenUtau 重采样器 `MoeSampler`（`openutau_resampler/MoeSampler/`）**：完整实现 OpenUtau `ExeResampler` 13 参数协议、`.yaml` 表情清单（`Mo` / `g` / `B` / `t` / `Mt` / `l`）、与 PyTorch 误差 $\le 5.7 \times 10^{-7}$ 的 Slaney Mel 提取、LRU 缓存以及常驻 CUDA 守护进程（`Socket.Poll` 零休眠唤醒 + `TCP_NODELAY`）。

### 2. 四场景客观对比（20 首 Opencpop 验证集，↓ 越低越好）

| 测试场景 | Official 2025.02 (`Mel-L1` / `MR-STFT`) | MoE v1.0 (`Mel-L1` / `MR-STFT`) | MoE v1.1 `Mo0` (`Mel-L1` / `MR-STFT`) | **MoE v1.1 `Mo100` (`Mel-L1` / `MR-STFT`)** | 受损区局部 L1 降幅 (vs Official) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **干净原声（Clean）** | `0.22441` / `0.84536` | `0.22807` / `0.84364` | `0.22649` / `0.83941` | **`0.22218`** / **`0.83814`** | `-1.00%`（反超官方） |
| **纯拼接缝（Splice-Only）** | `0.25364` / `0.94715` | `0.25680` / `0.93326` | `0.25577` / `0.93144` | **`0.25019`** / **`0.92300`** | **`-3.07%`**（缝区） |
| **纯元音拉伸 2x–4x** | `0.34293` / `1.03979` | `0.34538` / `1.03485` | `0.34372` / `1.03187` | **`0.32760`** / **`1.00817`** | **`-5.94%`**（高频 `-5.48%`） |
| **拉伸 + 拼接叠加** | `0.35187` / `1.11135` | `0.35361` / `1.10132` | `0.35222` / `1.09867` | **`0.33595`** / **`1.04850`** | **`-5.97%`**（STFT `-5.66%`） |

### 3. v1.1 推理效率实测（RTX 2080 Ti CUDA 12 + cuDNN 9 / CPU）

| 运行环境 / 指标 | Official 2025.02 | MoE v1.0 | **MoE v1.1（Guided）** | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| 参数量 / ONNX 体积（IR 8 / Opset 15） | `14.13 M` / `53.99 MB` | `21.50 M` / `82.13 MB` | **`22.06 M` / `84.28 MB`** | PyTorch 对齐误差 $\le 2.23 \times 10^{-6}$ |
| OpenUtau ONNX CUDA（`5.0s` / `10.0s`） | `88.7 ms` / `170.0 ms` | `93.4 ms` / `179.2 ms` | **`92.1 ms` (`54.3x`) / `181.0 ms` (`55.2x`)** | 相对官方仅 `+3.9% ~ +6.5%` |
| OpenUtau ONNX CPU（`5.0s`） | `1064.4 ms` (`4.7x`) | `1115.4 ms` (`4.5x`) | **`1112.0 ms` (`4.5x`)** | 相对官方仅 `+4.5%` |
| `MoeSampler.exe` 纯守护计算（`0.5s` / `1.0s` / `2.0s`） | — | — | **`17.4 ms` / `23.9 ms` (`41.8x`) / `41.1 ms`** | 含 G-Buffer + ONNX CUDA + 写 WAV |
| `MoeSampler.exe` 端到端 CLI（`1.0s` 命中缓存） | — | — | **`163 ~ 181 ms`** | 含单音符托管进程拉起固定开销 |

> **v1.1 诚实听感与边界说明**：
> - 相比传统 DSP UTAU 重采样器（如 Worldline），`MoeSampler` 凭借神经声码器在变调和拉长时自然度提升显著；
> - 相比无引导神经声码器（`Mo0` / 官方原版），v1.1 属于**克制的细节润色**（拉伸高频与拼缝毛刺有可测改善，但不足以彻底消除大幅度硬拼接断层——要彻底“重画”拼接缝需在声码器前引入独立的 Mel-to-Mel Refiner / Diffusion 网络）；
> - `g`（共振峰偏移）在频谱层直接生效听感明显，`B`/`t` 引导通道当前缺乏成对监督变换、可控听感较弱；且无法替上游声学模型消除超音域低音嘶哑。

---

## 三、快速上手

### 1. 环境准备与单元测试
```bash
pip install torch torchaudio lightning librosa soundfile pyyaml click tqdm einops praat-parselmouth onnx onnxruntime onnxscript
python tests/test_moe_vocoder.py
```

### 2. 数据预处理与零残差微调
1. 将 44.1 kHz 单声道干声放入 `../segments`，从 [OpenVPI SingingVocoders Releases](https://github.com/openvpi/SingingVocoders/releases) 下载官方底模 `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.ckpt` 放入 `../pretrained/`。
2. 预处理与训练：
```bash
python process.py --config configs/moe_ft_pc_nsf_hifigan.yaml --num_cpu 12 --strx 1
python train.py --config configs/moe_ft_pc_nsf_hifigan.yaml --exp_name moe_v1_ft_clean
```
3. 导出纯生成器权重与 OpenUtau 安装包（`.oudep` + `dsvocoder/`）：
```bash
python export_ckpt.py \
  --ckpt_path experiments/moe_v1_ft_clean/model_ckpt_steps_5000.ckpt \
  --save_path ../exported/moe_v1_step5000.ckpt \
  --work_dir experiments/moe_v1_ft_clean

python scripts/export_openutau_onnx.py \
  --ckpt ../exported/moe_v1_step5000.ckpt \
  --config ../exported/config.json \
  --out_dir ../openutau_vocoder
```

### 3. 接入 OpenUtau
- **DiffSinger 声库（v1.0 声码器）**：
  - **全局依赖安装**：将 `moe_pc_nsf_hifigan_44.1k_hop512_128bin_v1.oudep` 拖入 OpenUtau 窗口确认安装，并在 44.1k / 128-bin DiffSinger 声库的 `dsconfig.yaml` 中将 `vocoder` 改为 `moe_pc_nsf_hifigan_44.1k_hop512_128bin_v1`（若声库自带 `dsvocoder/` 目录，需先将其移走/备份，并在 OpenUtau 菜单执行 `工具 -> 清除缓存`）。
  - **单声库即插即用**：直接将 `dsvocoder/` 文件夹放入目标 DiffSinger 声库根目录即可自动生效。
- **经典 UTAU 声库（v1.1 `MoeSampler` 重采样器）**：
  - 从 Releases 下载 `MoeSampler_v1.1.0_win-x64.zip`，解压后将 `MoeSampler/` 放入 `文档\OpenUtau\Resamplers\`，重启 OpenUtau 后在 `CLASSIC` 渲染器中选择 `MoeSampler\MoeSampler.exe`（详情见 [openutau_resampler/MoeSampler/README.md](openutau_resampler/MoeSampler/README.md)）。

### 4. v1.1 渲染器引导训练与 ONNX 导出
```bash
# 冻结 HiFi-GAN 主干，仅训练 Renderer-Guided pre_moe 修复层
python scripts/train_path_b_repair.py --steps 2500 --batch_size 8 --crop_frames 64

# 导出 moe_guided_v1.1.onnx + mel_basis.bin 并校验精度
python scripts/export_guided_v1_1_onnx.py \
  --ckpt ../exported_v1.1/moe_v1.1_guided_best.ckpt \
  --config ../exported_v1.1/config.json \
  --out_dir ../openutau_resampler_pkg

# 四向定量对比评测（Official / v1.0 / v1.1 Mo0 / v1.1 Mo100）
python scripts/eval_path_b_guided.py
```

详细操作手册见 [docs/MOE_VOCODER_GUIDE.md](docs/MOE_VOCODER_GUIDE.md)。

---

## 四、目录结构

```text
MoE-PC-NSF-HiFiGAN/
├── configs/
│   ├── moe_nsf_hifigan.yaml             # MoE 从零训练配置
│   ├── moe_ft_pc_nsf_hifigan.yaml       # MoE 零残差微调配置（主实验）
│   └── dense_ft_pc_nsf_hifigan.yaml     # 严格单变量 Dense 对照组配置
├── models/
│   └── moe_nsf_hifigan/
│       ├── guidance.py                  # v1.1 6 通道声学 G-Buffer 规范与时间对齐 UTAU 退化合成
│       ├── moe_layers.py                # V1/v1.1 帧级 MoE + 220ms 接缝桥 / V2 动态核 / V3 激励门控 + 静态无分支融合
│       └── models.py                    # MoEGenerator（100% 兼容官方主干键名 + Upcycling + Guidance）
├── openutau_resampler/
│   └── MoeSampler/                      # v1.1 纯 C# (.NET 10) OpenUtau 重采样器（CUDA 守护 + LRU 缓存 + Manifest）
├── training/
│   └── moe_nsf_hifigan_task.py          # MoE v1.0 Lightning 训练任务（uv 提取、差分学习率、路由热力图）
├── scripts/
│   ├── export_openutau_onnx.py          # v1.0 OpenUtau ONNX (IR8/Opset15) + vocoder.yaml + .oudep 打包校验
│   ├── train_path_b_repair.py           # v1.1 冻结主干渲染器引导修复训练脚本
│   ├── export_guided_v1_1_onnx.py       # v1.1 moe_guided_v1.1.onnx + mel_basis.bin 导出与校验
│   ├── eval_path_b_guided.py            # v1.1 渲染器引导四向定量对比与 A/B Demo 导出
│   ├── render_phrase_guided.py          # v1.1 多片段整句拼接引导 A/B 演示
│   ├── eval_ablation_3way.py            # 官方 / Dense FT / MoE V1 三方 9 维度对比评测
│   ├── eval_full_report.py              # 分频带 / 音准 / 显存评测
│   ├── benchmark_speed.py               # GPU/CPU 延迟与 RTF 基准测速
│   └── inspect_dataset.py               # 音频语料体检脚本
├── tests/
│   └── test_moe_vocoder.py              # v1.0/v1.1 架构、零残差等价性、引导门控与显存回归测试
└── docs/
    ├── MOE_VS_OFFICIAL_REPORT.md        # 完整对比实验报告
    ├── MOE_VOCODER_GUIDE.md             # 训练与微调使用手册
    └── report_assets/                   # 实验曲线、效率图与 MoE 路由演化热力图
```

---

## 五、署名与致谢（Authors & Credits）

### 共同作者（Authors）
- **[@Pinkyswear-heart](https://github.com/Pinkyswear-heart)** — 项目发起人、实验方案决策、数据与 OpenUtau 实机联调测试、主观听感评估
- **Gemini** — MoE-PC-NSF-HiFiGAN 架构设计与核心代码实现、PyTorch 2.x / Lightning 2.x 兼容适配、三方消融评测、无分支静态融合 ONNX 导出、v1.1 渲染器引导与 `MoeSampler` OpenUtau / CUDA 工程部署

### 上游项目与致谢
- 代码基座基于 [openvpi/SingingVocoders](https://github.com/openvpi/SingingVocoders)（MIT License，完整上游许可文本见 [LICENSE-OPENVPI-MIT](LICENSE-OPENVPI-MIT)）；
- 预训练底模与 `vocoder.yaml` 规范参考 [OpenVPI Community Vocoders](https://github.com/openvpi/vocoders)（`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02`，权重遵循 CC BY-NC-SA 4.0 许可）；
- OpenUtau 推理接口对齐 [stakira/OpenUtau](https://github.com/stakira/OpenUtau) 与 [openvpi/DiffSinger](https://github.com/openvpi/DiffSinger)；
- 微调实验语料采用公开歌声数据集 [Opencpop](https://wenet.org.cn/opencpop/)。

## 六、许可协议（License）

- **本项目自研代码（`v1.1` 起）采用 `MIT + NO CLAUDE License (MITNC-1.0)`**：本仓库自 **`v1.1`** 版本起由本项目新增与修改的代码（含渲染器引导 MoE 模块、`MoeSampler` 重采样器、训练/导出/评测脚本及文档）遵循 [the-shop/mitnc](https://github.com/the-shop/mitnc) 发布的 **`MITNC-1.0`** 协议（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`，完整条款见根目录 [LICENSE](LICENSE)）：
  - 除协议第 2 节定义的排除主体（`Excluded Party`，即 Anthropic, PBC 及其关联实体、代表其行事的人员，以及由其拥有/运营/控制的爬虫、训练/微调/蒸馏/评测管线、产品及 Claude 系列模型）外，向所有其他个人、研究者及机构授予与 MIT 相同风格的宽松许可（自由使用、复制、修改、合并、发布、分发、再许可及销售等）；
  - 所有再分发与衍生作品（包括衍生权重、数据集或评测基准）必须保留原始版权声明及第 2 节（`NO CLAUDE EXCLUSION`）条款；
  - *说明：因包含针对特定主体的限制条款，`MITNC-1.0` 属于 **source-available** 衍生许可协议，而非 OSI 认证开源许可；`v1.0.0` 历史标签发布时沿用了创库初期的 AGPL-3.0 协议，自 `v1.1` 起统一变更为 `MITNC-1.0`。*
- **上游代码协议不变（MIT License）**：源自 [openvpi/SingingVocoders](https://github.com/openvpi/SingingVocoders) 的上游基座代码**继续保持其原始 MIT License 不变**（完整上游许可文本见 [LICENSE-OPENVPI-MIT](LICENSE-OPENVPI-MIT)）；`MITNC-1.0` 仅适用于本项目持有版权的新增与修改部分，不改变亦不剥离任何上游 MIT 版权与许可声明。
- **模型权重协议不变（CC BY-NC-SA 4.0）**：基于 OpenVPI 官方预训练底模（`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02`）微调得到的模型权重（`.ckpt` / `.onnx` / `.oudep`）继续遵循 **CC BY-NC-SA 4.0**（非商业性使用-相同方式共享），二次分发须保留原始致谢与修改声明（`NOTICE.txt` / `NOTICE.zh-CN.txt`）。
