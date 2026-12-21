# MoeSampler v1.1 — OpenUtau Resampler

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)
[![Upstream: MIT](https://img.shields.io/badge/Upstream-MIT-blue.svg)](../../LICENSE-OPENVPI-MIT)
[![Weights: CC BY-NC-SA 4.0](https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

纯 C#（.NET 10）实现的 **Renderer-Guided MoE-PC-NSF-HiFiGAN v1.1** OpenUtau 重采样器（经典 UTAU `CLASSIC` 渲染器协议）。

## 特性
- **6 通道声学引导 G-Buffer**：渲染时向 `moe_guided_v1.1.onnx` 实时传入 `delta_log_f0`、`pitch_shift`、`stretch_ratio`、`boundary_mask`、`breathiness`、`tension`。
- **精确频谱对齐**：C# 侧 Radix-2 FFT + Slaney Mel 提取与 PyTorch `PitchAdjustableMelSpectrogram` 数值误差 $\le 5.7 \times 10^{-7}$；支持原生 `.frq` 读取及 YIN 自动基频缓存（`.moefrq`）。
- **常驻 CUDA 守护进程**：自动复用 OpenUtau 目录中的 `onnxruntime.dll` / `onnxruntime_providers_cuda.dll`（支持 CUDA 12 + cuDNN 9，无 GPU 自动回退 CPU），内置 WAV/Mel LRU 缓存与内核级 `Socket.Poll` 唤醒，空闲 5 分钟自动退出。

## 支持 Flags（见 `MoeSampler.yaml`）
| Flag | 范围 / 默认 | 说明 |
| :--- | :---: | :--- |
| `Mo` | `0 ~ 200`（默认 `100`） | MoE 渲染器引导强度（`Mo0` 关闭引导，便于 A/B 盲听对比） |
| `g` | `-100 ~ 100`（默认 `0`） | 性别 / 共振峰频谱轴偏移 |
| `B` | `0 ~ 100`（默认 `50`） | 气声引导通道偏移 |
| `t` / `Mt` | `-100 ~ 100`（默认 `0`） | 张力引导通道偏移 |
| `l` | 开关（默认关） | 强制使用线性拉伸（默认采用乒乓循环拉伸并在折返点标记 `boundary_mask`） |

## 安装与使用
1. 从本仓库 Releases 下载 `MoeSampler_v1.1.0_win-x64.zip`，解压后将整个 `MoeSampler/` 文件夹放入 OpenUtau 的 `Resamplers/` 目录（通常为 `文档\OpenUtau\Resamplers\MoeSampler\`）。
2. 重启 OpenUtau → 在经典 UTAU 音源轨道选择渲染器 **`CLASSIC`** → 重采样器选择 **`MoeSampler\MoeSampler.exe`**。
3. 如 OpenUtau 安装在非默认路径且未在运行时调用，可设置环境变量 `OPENUTAU_DIR=<你的OpenUtau安装目录>` 让 `MoeSampler` 自动复用其 CUDA ONNX Runtime。

## 从源码编译（.NET 10 SDK）
```powershell
dotnet build -c Release -p:OpenUtauDir="C:\Program Files\OpenUtau" -o ..\build
```
编译后将导出的 `moe_guided_v1.1.onnx`、`mel_basis.bin` 以及 `MoeSampler.yaml` 放入同一目录即可运行。

## 许可协议（License）
- `MoeSampler` 源码与分发包采用 **`MIT + NO CLAUDE License (MITNC-1.0)`**（`SPDX: LicenseRef-MITNC-1.0`，协议源：[the-shop/mitnc](https://github.com/the-shop/mitnc)，完整条款见仓库根目录 [LICENSE](../../LICENSE)）；
- 源自 OpenVPI SingingVocoders 的上游代码保持原始 **MIT License** 不变（见 [LICENSE-OPENVPI-MIT](../../LICENSE-OPENVPI-MIT)）；
- 内置微调模型 `moe_guided_v1.1.onnx` 衍生自 OpenVPI 官方底模，继续遵循 **CC BY-NC-SA 4.0**（附带 `NOTICE.txt` / `NOTICE.zh-CN.txt`）。
