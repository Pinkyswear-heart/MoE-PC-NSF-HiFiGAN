"""
对比评测官方原版 PC-NSF-HiFiGAN 与魔改 MoE V1 (step 5000 / 6000 / 3000) 的全维度性能：
  - 分频带 log10-STFT 误差（Low <2kHz, Mid 2-8kHz, High 8-22.05kHz）
  - F0 音准 RMSE（cent / 音分）与 V/UV 清浊音 F1
  - 纯生成器权重体积（MB）与 GPU 推理峰值显存（MB）
"""

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import parselmouth
import torch
import torch.nn.functional as F

from models.moe_nsf_hifigan import MoEGenerator
from models.nsf_HiFigan.models import AttrDict, Generator
from scripts.eval_checkpoints import load_val_samples
from utils.config_utils import read_full_config


def extract_f0_pm(wav_np: np.ndarray, sr: int = 44100) -> np.ndarray:
    s = parselmouth.Sound(wav_np.astype(np.float64), sampling_frequency=sr).to_pitch_ac(
        time_step=512 / sr,
        voicing_threshold=0.6,
        silence_threshold=0.01,
        pitch_floor=65,
        pitch_ceiling=1100,
    )
    return s.selected_array["frequency"].astype(np.float32)


def eval_extra(gen, is_moe: bool, samples, device: torch.device, sr: int = 44100):
    gen.eval()
    win = torch.hann_window(2048, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    low_errs, mid_errs, high_errs, cent_rmses, uv_f1s = [], [], [], [], []
    with torch.no_grad():
        for s in samples:
            mel = s["mel"].to(device)
            f0 = s["f0"].to(device)
            voiced = s["voiced"].to(device)
            gt = s["audio"].to(device)

            wav = (gen(mel, f0, voiced=voiced) if is_moe else gen(mel, f0)).squeeze(1)
            sp_p = torch.log10(
                torch.clamp(torch.stft(wav, 2048, 512, 2048, win, return_complex=True).abs(), min=1e-7)
            )
            sp_g = torch.log10(
                torch.clamp(torch.stft(gt, 2048, 512, 2048, win, return_complex=True).abs(), min=1e-7)
            )
            # n_fft=2048, sr=44100 => bin width = 21.533 Hz
            # Low: 0..2 kHz (0..93), Mid: 2..8 kHz (93..372), High: 8..22.05 kHz (372..1025)
            low_errs.append(F.l1_loss(sp_p[:, :93, :], sp_g[:, :93, :]).item())
            mid_errs.append(F.l1_loss(sp_p[:, 93:372, :], sp_g[:, 93:372, :]).item())
            high_errs.append(F.l1_loss(sp_p[:, 372:, :], sp_g[:, 372:, :]).item())

            f0_p = extract_f0_pm(wav[0].cpu().numpy(), sr)
            f0_g = extract_f0_pm(gt[0].cpu().numpy(), sr)
            n = min(len(f0_p), len(f0_g))
            f0_p, f0_g = f0_p[:n], f0_g[:n]
            vp, vg = f0_p > 1.0, f0_g > 1.0
            tp = np.logical_and(vp, vg).sum()
            uv_f1s.append(2.0 * tp / (vp.sum() + vg.sum() + 1e-8))

            both = np.logical_and(vp, vg)
            if both.any():
                cents = 1200.0 * np.log2(f0_p[both] / f0_g[both])
                cent_rmses.append(float(np.sqrt(np.mean(cents**2))))

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    param_mb = sum(p.numel() * p.element_size() for p in gen.parameters()) / (1024**2)
    return {
        "low": float(np.mean(low_errs)),
        "mid": float(np.mean(mid_errs)),
        "high": float(np.mean(high_errs)),
        "f0_cent": float(np.mean(cent_rmses)),
        "vuv_f1": float(np.mean(uv_f1s) * 100.0),
        "param_mb": param_mb,
        "peak_mb": peak_mb,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = read_full_config(REPO_ROOT / "configs/moe_ft_pc_nsf_hifigan.yaml")
    m_args = dict(cfg["model_args"], sampling_rate=44100, num_mels=128, hop_size=512)
    samples = load_val_samples(
        (REPO_ROOT / cfg["DataIndexPath"] / cfg["valid_set_name"]).resolve(), 512
    )

    base_gen = Generator(AttrDict(m_args)).to(device)
    base_sd = torch.load(
        (REPO_ROOT / cfg["finetune_ckpt_path"]).resolve(),
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    base_gen.load_state_dict(
        {k[len("generator.") :]: v for k, v in base_sd.items() if k.startswith("generator.")},
        strict=True,
    )
    base_gen.remove_weight_norm()

    results = [("Official PC-NSF-HiFiGAN", eval_extra(base_gen, False, samples, device))]
    del base_gen
    torch.cuda.empty_cache()

    for step in [3000, 5000, 6000]:
        ckpt_p = REPO_ROOT / "experiments" / "moe_v1_ft_clean" / f"model_ckpt_steps_{step}.ckpt"
        g = MoEGenerator(AttrDict(m_args)).to(device)
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)["state_dict"]
        g.load_state_dict(
            {k[len("generator.") :]: v for k, v in sd.items() if k.startswith("generator.")},
            strict=True,
        )
        g.remove_weight_norm()
        results.append((f"MoE V1 (step {step})", eval_extra(g, True, samples, device)))
        del g
        torch.cuda.empty_cache()

    header = (
        f"{'Model':<25} | {'Low<2k ↓':>8} | {'Mid2-8k ↓':>9} | {'High>8k ↓':>9} | "
        f"{'F0(cent) ↓':>10} | {'V/UV F1 ↑':>9} | {'Size(MB)':>8} | {'InferVRAM(MB)':>13}"
    )
    print(header)
    print("-" * len(header))
    for name, r in results:
        print(
            f"{name:<25} | {r['low']:8.5f} | {r['mid']:9.5f} | {r['high']:9.5f} | "
            f"{r['f0_cent']:10.2f} | {r['vuv_f1']:8.2f}% | {r['param_mb']:8.1f} | {r['peak_mb']:13.1f}"
        )


if __name__ == "__main__":
    main()
