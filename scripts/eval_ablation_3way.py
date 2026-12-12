"""
三方严格控制变量对比评测：
  Group 0: Official PC-NSF-HiFiGAN (0-step pretrained)
  Group 1: Controlled Dense PC-NSF-HiFiGAN FT (dense_ft_clean, steps 1000..6000)
  Group 2: MoE V1 PC-NSF-HiFiGAN FT (moe_v1_ft_clean, steps 1000..6000)

评测维度（20 条验证集全量无增强确定性评测）：
  - Mel-L1, log10-STFT, Low(<2k), Mid(2-8k), High(>8k), M-STFT
  - +7st Cycle Mel-L1 (高音外推), -5st Cycle Mel-L1 (低音外推)
  - 冠军版本额外评测：F0 RMSE (cent), V/UV F1, 以及补齐 ../demos/ 对照组音频
"""

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import parselmouth
import soundfile as sf
import torch
import torch.nn.functional as F

from models.moe_nsf_hifigan import MoEGenerator
from models.nsf_HiFigan.models import AttrDict, Generator
from modules.loss.stft_loss import MultiResolutionSTFTLoss
from scripts.eval_checkpoints import load_val_samples
from training.nsf_HiFigan_task import stftlog
from utils.config_utils import read_full_config
from utils.wav2mel import PitchAdjustableMelSpectrogram


def extract_f0_pm(wav_np: np.ndarray, sr: int = 44100) -> np.ndarray:
    s = parselmouth.Sound(wav_np.astype(np.float64), sampling_frequency=sr).to_pitch_ac(
        time_step=512 / sr,
        voicing_threshold=0.6,
        silence_threshold=0.01,
        pitch_floor=65,
        pitch_ceiling=1100,
    )
    return s.selected_array["frequency"].astype(np.float32)


@torch.no_grad()
def eval_model(gen, is_moe: bool, samples, mel_tf, stft_eval, mr_stft, max_f0, device, with_f0: bool = False):
    gen.eval()
    win = torch.hann_window(2048, device=device)
    mel_l1s, stft_l1s, lows, mids, highs, mstfts, up7s, dn5s = [], [], [], [], [], [], [], []
    cent_rmses, uv_f1s = [], []

    for s in samples:
        mel = s["mel"].to(device)
        f0 = s["f0"].to(device)
        voiced = s["voiced"].to(device)
        gt = s["audio"].to(device)

        wav = (gen(mel, f0, voiced=voiced) if is_moe else gen(mel, f0)).squeeze(1)

        mel_pred = mel_tf.dynamic_range_compression_torch(mel_tf(wav))
        mel_gt = mel_tf.dynamic_range_compression_torch(mel_tf(gt))
        mel_l1s.append(F.l1_loss(mel_pred, mel_gt).item())

        sp_pred = torch.log10(torch.clamp(stft_eval.exc(wav.float()), min=1e-7))
        sp_gt = torch.log10(torch.clamp(stft_eval.exc(gt.float()), min=1e-7))
        stft_l1s.append(F.l1_loss(sp_pred, sp_gt).item())

        sp_p2 = torch.log10(torch.clamp(torch.stft(wav, 2048, 512, 2048, win, return_complex=True).abs(), min=1e-7))
        sp_g2 = torch.log10(torch.clamp(torch.stft(gt, 2048, 512, 2048, win, return_complex=True).abs(), min=1e-7))
        lows.append(F.l1_loss(sp_p2[:, :93, :], sp_g2[:, :93, :]).item())
        mids.append(F.l1_loss(sp_p2[:, 93:372, :], sp_g2[:, 93:372, :]).item())
        highs.append(F.l1_loss(sp_p2[:, 372:, :], sp_g2[:, 372:, :]).item())

        sc, mag = mr_stft(wav.float(), gt.float())
        mstfts.append((sc + mag).item())

        # +7 semitones round-trip cycle
        f0_up = torch.clip(f0 * (2 ** (7.0 / 12.0)), max=max_f0)
        wav_up = (gen(mel, f0_up, voiced=voiced) if is_moe else gen(mel, f0_up)).squeeze(1)
        mel_up = mel_tf.dynamic_range_compression_torch(mel_tf(wav_up))
        wav_back_up = (gen(mel_up, f0, voiced=voiced) if is_moe else gen(mel_up, f0)).squeeze(1)
        mel_back_up = mel_tf.dynamic_range_compression_torch(mel_tf(wav_back_up))
        up7s.append(F.l1_loss(mel_back_up, mel_gt).item())

        # -5 semitones round-trip cycle
        f0_dn = torch.clamp(f0 * (2 ** (-5.0 / 12.0)), min=50.0)
        wav_dn = (gen(mel, f0_dn, voiced=voiced) if is_moe else gen(mel, f0_dn)).squeeze(1)
        mel_dn = mel_tf.dynamic_range_compression_torch(mel_tf(wav_dn))
        wav_back_dn = (gen(mel_dn, f0, voiced=voiced) if is_moe else gen(mel_dn, f0)).squeeze(1)
        mel_back_dn = mel_tf.dynamic_range_compression_torch(mel_tf(wav_back_dn))
        dn5s.append(F.l1_loss(mel_back_dn, mel_gt).item())

        if with_f0:
            f0_p = extract_f0_pm(wav[0].cpu().numpy())
            f0_g = extract_f0_pm(gt[0].cpu().numpy())
            n = min(len(f0_p), len(f0_g))
            f0_p, f0_g = f0_p[:n], f0_g[:n]
            vp, vg = f0_p > 1.0, f0_g > 1.0
            tp = np.logical_and(vp, vg).sum()
            uv_f1s.append(2.0 * tp / (vp.sum() + vg.sum() + 1e-8))
            both = np.logical_and(vp, vg)
            if both.any():
                cents = 1200.0 * np.log2(f0_p[both] / f0_g[both])
                cent_rmses.append(float(np.sqrt(np.mean(cents**2))))

    out = {
        "mel_l1": float(np.mean(mel_l1s)),
        "log10_stft": float(np.mean(stft_l1s)),
        "low": float(np.mean(lows)),
        "mid": float(np.mean(mids)),
        "high": float(np.mean(highs)),
        "mr_stft": float(np.mean(mstfts)),
        "up7": float(np.mean(up7s)),
        "dn5": float(np.mean(dn5s)),
    }
    if with_f0:
        out["f0_cent"] = float(np.mean(cent_rmses))
        out["vuv_f1"] = float(np.mean(uv_f1s) * 100.0)
    return out


def load_gen(ckpt_path: pathlib.Path, h_args: dict, is_moe: bool, device: torch.device):
    g = (MoEGenerator(AttrDict(h_args)) if is_moe else Generator(AttrDict(h_args))).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    gen_sd = {k[len("generator.") :]: v for k, v in sd.items() if k.startswith("generator.")}
    g.load_state_dict(gen_sd, strict=True)
    g.remove_weight_norm()
    return g


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    moe_cfg = read_full_config(REPO_ROOT / "configs/moe_ft_pc_nsf_hifigan.yaml")
    dense_cfg = read_full_config(REPO_ROOT / "configs/dense_ft_pc_nsf_hifigan.yaml")

    moe_args = dict(moe_cfg["model_args"], sampling_rate=44100, num_mels=128, hop_size=512)
    dense_args = dict(dense_cfg["model_args"], sampling_rate=44100, num_mels=128, hop_size=512)
    max_f0 = (44100 / int(np.prod(moe_args["upsample_rates"][2:]))) / 2.0

    mel_tf = PitchAdjustableMelSpectrogram(
        sample_rate=44100, n_fft=2048, win_length=2048, hop_length=512,
        f_min=40, f_max=None, n_mels=128,
    )
    stft_eval = stftlog()
    mr_stft = MultiResolutionSTFTLoss(
        fft_sizes=moe_cfg["loss_fft_sizes"],
        hop_sizes=moe_cfg["loss_hop_sizes"],
        win_lengths=moe_cfg["loss_win_lengths"],
    ).to(device)

    samples = load_val_samples((REPO_ROOT / moe_cfg["DataIndexPath"] / moe_cfg["valid_set_name"]).resolve(), 512)
    pretrained_p = (REPO_ROOT / moe_cfg["finetune_ckpt_path"]).resolve()

    header = (
        f"{'Model':<24} | {'Mel-L1':>7} | {'STFT':>7} | {'Low<2k':>7} | {'Mid2-8k':>7} | "
        f"{'Hi>8k':>7} | {'M-STFT':>7} | {'+7st':>7} | {'-5st':>7}"
    )
    print(header)
    print("-" * len(header))

    def fmt_row(label, r):
        return (
            f"{label:<24} | {r['mel_l1']:7.5f} | {r['log10_stft']:7.5f} | {r['low']:7.5f} | "
            f"{r['mid']:7.5f} | {r['high']:7.5f} | {r['mr_stft']:7.5f} | {r['up7']:7.5f} | {r['dn5']:7.5f}"
        )

    # 1. Official 0-step
    g_off = load_gen(pretrained_p, dense_args, is_moe=False, device=device)
    r_off = eval_model(g_off, False, samples, mel_tf, stft_eval, mr_stft, max_f0, device, with_f0=True)
    print(fmt_row("Official 0-step", r_off))
    del g_off
    torch.cuda.empty_cache()

    # 2. Controlled Dense FT (1000..6000)
    dense_results = {}
    for step in [1000, 2000, 3000, 4000, 5000, 6000]:
        p = REPO_ROOT / "experiments" / "dense_ft_clean" / f"model_ckpt_steps_{step}.ckpt"
        g = load_gen(p, dense_args, is_moe=True, device=device)  # saved via MoEGenerator(use_pre_moe=False)
        r = eval_model(g, True, samples, mel_tf, stft_eval, mr_stft, max_f0, device, with_f0=(step in (4000, 5000, 6000)))
        dense_results[step] = r
        print(fmt_row(f"Dense FT step {step}", r))
        del g
        torch.cuda.empty_cache()

    print("-" * len(header))

    # 3. MoE V1 FT (1000..6000)
    moe_results = {}
    for step in [1000, 2000, 3000, 4000, 5000, 6000]:
        p = REPO_ROOT / "experiments" / "moe_v1_ft_clean" / f"model_ckpt_steps_{step}.ckpt"
        g = load_gen(p, moe_args, is_moe=True, device=device)
        r = eval_model(g, True, samples, mel_tf, stft_eval, mr_stft, max_f0, device, with_f0=(step in (3000, 5000, 6000)))
        moe_results[step] = r
        print(fmt_row(f"MoE V1 step {step}", r))
        del g
        torch.cuda.empty_cache()

    # 4. Print step-averaged & best-step summary + F0/VUV comparison
    print("\n=== Mean Across Steps 1000..6000 (Stability / Overall Comparison) ===")
    for grp_name, res_dict in [("Dense FT (avg 1k-6k)", dense_results), ("MoE V1 FT (avg 1k-6k)", moe_results)]:
        avg = {k: float(np.mean([v[k] for v in res_dict.values()])) for k in ["mel_l1", "log10_stft", "low", "mid", "high", "mr_stft", "up7", "dn5"]}
        print(fmt_row(grp_name, avg))

    print("\n=== F0 Accuracy (cent ↓) & V/UV F1 (↑) on Representative Checkpoints ===")
    print(f"Official 0-step : F0={r_off['f0_cent']:.2f} cent, V/UV F1={r_off['vuv_f1']:.2f}%")
    for step in [4000, 5000, 6000]:
        r = dense_results[step]
        print(f"Dense FT {step:4d}   : F0={r['f0_cent']:.2f} cent, V/UV F1={r['vuv_f1']:.2f}%")
    for step in [3000, 5000, 6000]:
        r = moe_results[step]
        print(f"MoE V1   {step:4d}   : F0={r['f0_cent']:.2f} cent, V/UV F1={r['vuv_f1']:.2f}%")

    # 5. Export best Dense FT demos (by M-STFT) alongside existing Official & MoE demos in H:\demo2\demos
    best_dense_step = min(dense_results, key=lambda st: dense_results[st]["mr_stft"])
    best_dense_p = REPO_ROOT / "experiments" / "dense_ft_clean" / f"model_ckpt_steps_{best_dense_step}.ckpt"
    g_best_dense = load_gen(best_dense_p, dense_args, is_moe=True, device=device)
    out_dir = REPO_ROOT.parent / "demos"
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for idx in [0, 5, 12]:
            s = samples[idx]
            name = s["name"]
            mel = s["mel"].to(device)
            f0 = s["f0"].to(device)
            voiced = s["voiced"].to(device)
            y = g_best_dense(mel, f0, voiced=voiced)[0, 0].cpu().numpy()
            sf.write(out_dir / f"{name}_2b_dense_ft_step{best_dense_step}.wav", y, 44100)
            f0_up = torch.clip(f0 * (2 ** (7.0 / 12.0)), max=max_f0)
            y_up = g_best_dense(mel, f0_up, voiced=voiced)[0, 0].cpu().numpy()
            sf.write(out_dir / f"{name}_3b_dense_ft_plus7st.wav", y_up, 44100)
    print(f"\nExported best Dense FT (step {best_dense_step}) demos to {out_dir}")


if __name__ == "__main__":
    main()
