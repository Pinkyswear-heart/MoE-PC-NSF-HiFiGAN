"""
对比评测官方原版预训练底模（0步基线）与微调各步数 MoE-PC-NSF-HiFiGAN Checkpoint 在验证集上的综合客观指标：
  1. Mel-L1（梅尔重建误差，越低越好）
  2. log10-STFT L1（与训练验证集 stft_loss 同口径，越低越好）
  3. M-STFT（10组多分辨率 STFT 误差，越低越好）
  4. Pitch-Shift Cycle Mel-L1（+7半音升调后再降回原调的循环误差，检验防过拟合与大跨度变调泛化，越低越好）
  5. MoE 路由熵与 gamma 均值
"""

import argparse
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from models.moe_nsf_hifigan import MoEGenerator, load_pretrained_with_upcycling
from models.nsf_HiFigan.models import AttrDict
from modules.loss.stft_loss import MultiResolutionSTFTLoss
from training.nsf_HiFigan_task import stftlog
from utils.config_utils import read_full_config
from utils.wav2mel import PitchAdjustableMelSpectrogram


def load_val_samples(valid_index_path: pathlib.Path, hop_size: int):
    paths = valid_index_path.read_text(encoding="utf8").strip().splitlines()
    samples = []
    for p in paths:
        d = np.load(p)
        mel = d["mel"].T.astype(np.float32)  # (128, T)
        f0 = d["f0"].astype(np.float32)      # (T,)
        uv = d["uv"].astype(bool) if "uv" in d else (f0 <= 1.0)
        voiced = (~uv).astype(np.float32)
        target_len = mel.shape[-1] * hop_size
        audio = d["audio"].astype(np.float32)[:target_len]
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        samples.append(
            {
                "name": pathlib.Path(p).stem,
                "mel": torch.from_numpy(mel).unsqueeze(0),
                "f0": torch.from_numpy(f0).unsqueeze(0),
                "voiced": torch.from_numpy(voiced).unsqueeze(0),
                "audio": torch.from_numpy(audio).unsqueeze(0),
            }
        )
    return samples


@torch.no_grad()
def evaluate_model(gen, samples, mel_tf, stft_eval, mr_stft, max_f0, device):
    gen.eval()
    mel_l1s, stft_l1s, mstfts, pc_cycles, entropies = [], [], [], [], []

    for s in samples:
        mel = s["mel"].to(device)
        f0 = s["f0"].to(device)
        voiced = s["voiced"].to(device)
        gt = s["audio"].to(device)  # (1, L)

        gen.reset_moe_stats()
        wav = gen(mel, f0, voiced=voiced).squeeze(1)  # (1, L)
        aux = gen.pop_moe_aux_losses(device=device)
        entropies.append(aux["entropy"].item())

        # 1. Mel-L1
        mel_pred = mel_tf.dynamic_range_compression_torch(mel_tf(wav))
        mel_gt = mel_tf.dynamic_range_compression_torch(mel_tf(gt))
        mel_l1s.append(F.l1_loss(mel_pred, mel_gt).item())

        # 2. log10-STFT L1 (same definition as validation/stft_loss)
        sp_pred = torch.log10(torch.clamp(stft_eval.exc(wav.float()), min=1e-7))
        sp_gt = torch.log10(torch.clamp(stft_eval.exc(gt.float()), min=1e-7))
        stft_l1s.append(F.l1_loss(sp_pred, sp_gt).item())

        # 3. Multi-Resolution STFT
        sc, mag = mr_stft(wav.float(), gt.float())
        mstfts.append((sc + mag).item())

        # 4. +7 semitone pitch-shift round-trip cycle consistency (OOD pitch generalization)
        f0_up = torch.clip(f0 * (2 ** (7.0 / 12.0)), max=max_f0)
        wav_up = gen(mel, f0_up, voiced=voiced).squeeze(1)
        mel_up = mel_tf.dynamic_range_compression_torch(mel_tf(wav_up))
        wav_back = gen(mel_up, f0, voiced=voiced).squeeze(1)
        mel_back = mel_tf.dynamic_range_compression_torch(mel_tf(wav_back))
        pc_cycles.append(F.l1_loss(mel_back, mel_gt).item())

    gamma_mean = (
        torch.stack([b.gamma.detach().abs().mean() for b in gen.pre_moe]).mean().item()
        if len(gen.pre_moe) > 0
        else 0.0
    )
    return {
        "mel_l1": float(np.mean(mel_l1s)),
        "log10_stft": float(np.mean(stft_l1s)),
        "mr_stft": float(np.mean(mstfts)),
        "pc_cycle_7st": float(np.mean(pc_cycles)),
        "entropy": float(np.mean(entropies)),
        "gamma": gamma_mean,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark baseline vs MoE checkpoints")
    parser.add_argument("--exp_name", default="moe_v1_ft_clean", help="Experiment folder name under experiments/")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = read_full_config(REPO_ROOT / "configs/moe_ft_pc_nsf_hifigan.yaml")

    model_cfg = dict(cfg["model_args"])
    model_cfg.update(
        {
            "sampling_rate": cfg["audio_sample_rate"],
            "num_mels": cfg["audio_num_mel_bins"],
            "hop_size": cfg["hop_size"],
        }
    )
    h = AttrDict(model_cfg)
    max_f0 = (cfg["audio_sample_rate"] / int(np.prod(model_cfg["upsample_rates"][2:]))) / 2.0

    mel_tf = PitchAdjustableMelSpectrogram(
        sample_rate=cfg["audio_sample_rate"],
        n_fft=cfg["fft_size"],
        win_length=cfg["win_size"],
        hop_length=cfg["hop_size"],
        f_min=cfg["fmin"],
        f_max=cfg["fmax_for_loss"],
        n_mels=cfg["audio_num_mel_bins"],
    )
    stft_eval = stftlog()
    mr_stft = MultiResolutionSTFTLoss(
        fft_sizes=cfg["loss_fft_sizes"],
        hop_sizes=cfg["loss_hop_sizes"],
        win_lengths=cfg["loss_win_lengths"],
    ).to(device)

    valid_idx = (REPO_ROOT / cfg["DataIndexPath"] / cfg["valid_set_name"]).resolve()
    samples = load_val_samples(valid_idx, cfg["hop_size"])
    print(f"Loaded {len(samples)} validation samples on {device}.\n")

    exp_dir = REPO_ROOT / "experiments" / args.exp_name
    pretrained_path = (REPO_ROOT / cfg["finetune_ckpt_path"]).resolve()

    candidates = [("Baseline (0-step pretrained)", pretrained_path, True)]
    ckpt_pairs = []
    for p in exp_dir.glob("model_ckpt_steps_*.ckpt"):
        m = re.search(r"steps_(\d+)", p.name)
        if m:
            ckpt_pairs.append((int(m.group(1)), p))
    for step, p in sorted(ckpt_pairs):
        candidates.append((f"MoE step {step}", p, False))

    header = (
        f"{'Model':<28} | {'Mel-L1 ↓':>8} | {'log10-STFT ↓':>12} | "
        f"{'M-STFT ↓':>8} | {'+7st Cycle ↓':>12} | {'Entropy':>7} | {'Gamma':>7}"
    )
    print(header)
    print("-" * len(header))

    for label, path, is_base in candidates:
        gen = MoEGenerator(h).to(device)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]
        gen_sd = {k[len("generator.") :]: v for k, v in sd.items() if k.startswith("generator.")}
        if is_base:
            load_pretrained_with_upcycling(gen, gen_sd)
        else:
            gen.load_state_dict(gen_sd, strict=True)
        res = evaluate_model(gen, samples, mel_tf, stft_eval, mr_stft, max_f0, device)
        print(
            f"{label:<28} | {res['mel_l1']:8.5f} | {res['log10_stft']:12.5f} | "
            f"{res['mr_stft']:8.5f} | {res['pc_cycle_7st']:12.5f} | "
            f"{res['entropy']:7.4f} | {res['gamma']:7.5f}"
        )


if __name__ == "__main__":
    main()
