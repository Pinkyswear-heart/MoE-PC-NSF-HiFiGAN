"""
公平对比官方原版 PC-NSF-HiFiGAN 与魔改 MoE-PC-NSF-HiFiGAN (V1 / V1+V2) 的推理速度、RTF 与参数量。
同时测试 GPU (CUDA) 与 CPU，覆盖 1s / 5s / 15s (44.1kHz) 及 batch_size=1 / 8。
"""

import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from models.moe_nsf_hifigan import MoEGenerator
from models.nsf_HiFigan.models import AttrDict, Generator
from utils.config_utils import read_full_config


def build_models(device: torch.device):
    cfg = read_full_config(REPO_ROOT / "configs/moe_ft_pc_nsf_hifigan.yaml")
    base_args = dict(cfg["model_args"])
    base_args.update(
        {
            "sampling_rate": cfg["audio_sample_rate"],
            "num_mels": cfg["audio_num_mel_bins"],
            "hop_size": cfg["hop_size"],
        }
    )

    m_official = Generator(AttrDict(base_args)).to(device).eval()
    m_official.remove_weight_norm()

    v1_args = dict(base_args, use_pre_moe=True, dynamic_conv_stages=0, use_source_gate=False)
    m_moe_v1 = MoEGenerator(AttrDict(v1_args)).to(device).eval()
    m_moe_v1.remove_weight_norm()

    v2_args = dict(base_args, use_pre_moe=True, dynamic_conv_stages=2, dynamic_num_experts=4, use_source_gate=False)
    m_moe_v2 = MoEGenerator(AttrDict(v2_args)).to(device).eval()
    m_moe_v2.remove_weight_norm()

    return {
        "Official PC-NSF-HiFiGAN": m_official,
        "MoE V1 (Pre-MoE, 6E Top-2)": m_moe_v1,
        "MoE V1+V2 (+2 DynamicStages)": m_moe_v2,
    }


@torch.no_grad()
def bench_one(model, batch_size: int, audio_sec: float, device: torch.device, warmup: int = 5, iters: int = 20):
    sr = 44100
    hop = 512
    frames = int(round(audio_sec * sr / hop))
    mel = torch.randn(batch_size, 128, frames, device=device)
    f0 = torch.linspace(180.0, 520.0, frames, device=device).unsqueeze(0).repeat(batch_size, 1)

    for _ in range(warmup):
        if hasattr(model, "reset_moe_stats"):
            model.reset_moe_stats()
        _ = model(mel, f0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        if hasattr(model, "reset_moe_stats"):
            model.reset_moe_stats()
        _ = model(mel, f0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = (time.perf_counter() - t0) / iters

    total_audio_sec = batch_size * (frames * hop / sr)
    rtf = elapsed / total_audio_sec
    return elapsed * 1000.0, rtf


def run_suite(device: torch.device, cases, warmup: int, iters: int):
    print(f"\n================ Device: {device} ================")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    models = build_models(device)
    for name, m in models.items():
        params = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"  {name:<30} | Params: {params:6.2f} M")

    print(f"\n{'Case':<16} | {'Model':<30} | {'Latency(ms)':>11} | {'RTF ↓':>8} | {'Speedup(x RT)':>13} | {'vs Official':>11}")
    print("-" * 104)
    for bs, sec in cases:
        case_name = f"bs={bs}, {sec:.0f}s"
        official_ms = None
        for name, m in models.items():
            ms, rtf = bench_one(m, bs, sec, device, warmup=warmup, iters=iters)
            if official_ms is None:
                official_ms = ms
                delta = "baseline"
            else:
                pct = (ms - official_ms) / official_ms * 100.0
                delta = f"{pct:+.1f}%"
            print(f"{case_name:<16} | {name:<30} | {ms:11.2f} | {rtf:8.5f} | {1.0/rtf:12.1f}x | {delta:>11}")
        print("-" * 104)


def main():
    if torch.cuda.is_available():
        run_suite(
            torch.device("cuda"),
            cases=[(1, 1.0), (1, 5.0), (1, 15.0), (8, 5.0)],
            warmup=5,
            iters=15,
        )
    run_suite(
        torch.device("cpu"),
        cases=[(1, 2.0)],
        warmup=1,
        iters=3,
    )


if __name__ == "__main__":
    main()
