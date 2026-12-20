"""
Stage-2 Frozen-Backbone Path B Renderer-Guided MoE Repair Trainer (v1.1).

Warm-starts from clean MoE V1 (step 5000), freezes the GAN-trained NSF-HiFiGAN decoder
(preserving crisp phase/harmonics and zero clean regression), and trains ONLY the
Renderer-Guided Pre-MoE + 220ms Wide-Context Seam Bridge on paired clean + time-aligned
UTAU stretch/splice degraded singing.

Expected runtime on RTX 2080 Ti: ~4-6 minutes for 2,500 steps (batch_size=8, frames=64).
"""

import argparse
import json
import pathlib
import random
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.moe_nsf_hifigan import (
    GUIDANCE_DIM,
    MoEGenerator,
    apply_utau_degradation_np,
    compute_base_guidance_np,
    load_pretrained_with_upcycling,
)
from models.nsf_HiFigan.models import AttrDict
from scripts.eval_checkpoints import load_val_samples
from training.moe_nsf_hifigan_task import MoE_nsf_HiFigan_dataset
from utils.config_utils import read_full_config
from utils.wav2mel import PitchAdjustableMelSpectrogram


class MultiResSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(512, 1024, 2048), hop_sizes=(128, 256, 512)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        loss = y_pred.new_zeros(())
        for n_fft, hop in zip(self.fft_sizes, self.hop_sizes):
            win = torch.hann_window(n_fft, device=y_pred.device, dtype=y_pred.dtype)
            sp = torch.stft(y_pred, n_fft, hop, n_fft, window=win, return_complex=True).abs()
            st = torch.stft(y_true, n_fft, hop, n_fft, window=win, return_complex=True).abs()
            sc = torch.norm(st - sp, p="fro") / (torch.norm(st, p="fro") + 1e-6)
            mag = F.l1_loss(torch.log(sp.clamp(min=1e-5)), torch.log(st.clamp(min=1e-5)))
            loss = loss + sc + mag
        return loss / len(self.fft_sizes)


def make_repair_collater(crop_frames: int, hop_size: int, utau_prob: float = 0.70):
    def collate(samples):
        mels, f0s, voiceds, audios, guidances = [], [], [], [], []
        for s in samples:
            mel = s["spectrogram"]  # (T, 128)
            f0 = s["f0"]
            voiced = s["voiced"]
            audio = s["audio"]
            T = mel.shape[0]
            if T > crop_frames:
                st = random.randint(0, T - crop_frames)
                mel = mel[st : st + crop_frames]
                f0 = f0[st : st + crop_frames]
                voiced = voiced[st : st + crop_frames]
                audio = audio[st * hop_size : (st + crop_frames) * hop_size]
            else:
                pad = crop_frames - T
                mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
                f0 = np.pad(f0, (0, pad), mode="edge")
                voiced = np.pad(voiced, (0, pad), mode="constant")
                target_len = crop_frames * hop_size
                if len(audio) < target_len:
                    audio = np.pad(audio, (0, target_len - len(audio)))
                else:
                    audio = audio[:target_len]

            mel_ct = mel.T.astype(np.float32, copy=True)  # (128, T)
            # Random volume augmentation (preserves pitch & alignment)
            vol_scale = random.uniform(0.6, 1.25)
            audio = (audio * vol_scale).astype(np.float32)
            mel_ct = mel_ct + float(np.log(vol_scale))

            if random.random() < utau_prob:
                # 70% UTAU-degraded (stretch + splice) -> clean GT target
                mel_in, g_np = apply_utau_degradation_np(
                    mel_ct, f0, voiced, prob=1.0, stretch_prob=0.75, splice_prob=0.80
                )
            else:
                # 30% clean singing (half with base guidance, half with g=0) -> locks clean V1 fidelity
                mel_in = mel_ct
                if random.random() < 0.5:
                    g_np = compute_base_guidance_np(mel_in, f0, voiced)
                else:
                    g_np = np.zeros((crop_frames, GUIDANCE_DIM), dtype=np.float32)

            mels.append(torch.from_numpy(mel_in))
            f0s.append(torch.from_numpy(f0.astype(np.float32)))
            voiceds.append(torch.from_numpy(voiced.astype(np.float32)))
            audios.append(torch.from_numpy(audio[: crop_frames * hop_size]))
            guidances.append(torch.from_numpy(g_np))

        return {
            "mel": torch.stack(mels, dim=0),
            "f0": torch.stack(f0s, dim=0),
            "voiced": torch.stack(voiceds, dim=0),
            "audio": torch.stack(audios, dim=0),
            "guidance": torch.stack(guidances, dim=0),
        }

    return collate


@torch.no_grad()
def evaluate_val(gen: MoEGenerator, val_samples, mel_tf, device: torch.device):
    gen.eval()
    rng_py = random.getstate()
    rng_np = np.random.get_state()
    random.seed(2026)
    np.random.seed(2026)

    clean_g0, clean_g1 = [], []
    deg_g0, deg_g1 = [], []
    seam_g0, seam_g1 = [], []
    jump_gt, jump_g0, jump_g1 = [], [], []
    wav_diffs = []

    for s in val_samples:
        mel = s["mel"].to(device)
        f0 = s["f0"].to(device)
        voiced = s["voiced"].to(device)
        gt = s["audio"].to(device)
        mel_gt = mel_tf.dynamic_range_compression_torch(mel_tf(gt))

        mel_np = mel[0].cpu().numpy()
        f0_np = f0[0].cpu().numpy()
        v_np = voiced[0].cpu().numpy()

        g_clean = torch.from_numpy(compute_base_guidance_np(mel_np, f0_np, v_np)[None]).to(device)
        g_zero = torch.zeros_like(g_clean)

        w0 = gen(mel, f0, voiced=voiced, guidance=g_zero).squeeze(1)
        w1 = gen(mel, f0, voiced=voiced, guidance=g_clean).squeeze(1)
        clean_g0.append(F.l1_loss(mel_tf.dynamic_range_compression_torch(mel_tf(w0)), mel_gt).item())
        clean_g1.append(F.l1_loss(mel_tf.dynamic_range_compression_torch(mel_tf(w1)), mel_gt).item())

        mel_deg_np, g_deg_np = apply_utau_degradation_np(
            mel_np, f0_np, v_np, prob=1.0, stretch_prob=1.0, splice_prob=1.0
        )
        mel_deg = torch.from_numpy(mel_deg_np[None]).to(device)
        g_deg = torch.from_numpy(g_deg_np[None]).to(device)

        wd0 = gen(mel_deg, f0, voiced=voiced, guidance=g_zero).squeeze(1)
        wd1 = gen(mel_deg, f0, voiced=voiced, guidance=g_deg).squeeze(1)
        wav_diffs.append((wd1 - wd0).abs().mean().item())

        mp0 = mel_tf.dynamic_range_compression_torch(mel_tf(wd0))
        mp1 = mel_tf.dynamic_range_compression_torch(mel_tf(wd1))
        deg_g0.append(F.l1_loss(mp0, mel_gt).item())
        deg_g1.append(F.l1_loss(mp1, mel_gt).item())

        bmask = torch.from_numpy(g_deg_np[:, 3]).to(device)
        m_min = min(mel_gt.shape[-1], mp0.shape[-1], bmask.shape[0])
        bm = bmask[:m_min]
        if bm.max() > 0.2:
            w = (bm > 0.2).float()
            denom = w.sum() * 128.0 + 1e-6
            seam_g0.append(((mp0[:, :, :m_min] - mel_gt[:, :, :m_min]).abs() * w.view(1, 1, -1)).sum().item() / denom.item())
            seam_g1.append(((mp1[:, :, :m_min] - mel_gt[:, :, :m_min]).abs() * w.view(1, 1, -1)).sum().item() / denom.item())

            w_pair = (bm[1:] > 0.3).float()
            if w_pair.sum() > 0:
                dp = w_pair.sum().item() * 128.0
                for arr, m_cur in [(jump_gt, mel_gt), (jump_g0, mp0), (jump_g1, mp1)]:
                    d = (m_cur[:, :, 1:m_min] - m_cur[:, :, : m_min - 1]).abs()
                    arr.append((d * w_pair.view(1, 1, -1)).sum().item() / dp)

    random.setstate(rng_py)
    np.random.set_state(rng_np)
    gen.train()
    return {
        "clean_g0": float(np.mean(clean_g0)),
        "clean_g1": float(np.mean(clean_g1)),
        "deg_g0": float(np.mean(deg_g0)),
        "deg_g1": float(np.mean(deg_g1)),
        "seam_g0": float(np.mean(seam_g0)),
        "seam_g1": float(np.mean(seam_g1)),
        "jump_gt": float(np.mean(jump_gt)),
        "jump_g0": float(np.mean(jump_g0)),
        "jump_g1": float(np.mean(jump_g1)),
        "wav_diff": float(np.mean(wav_diffs)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=pathlib.Path, default=REPO_ROOT / "configs/moe_ft_pc_nsf_hifigan.yaml")
    parser.add_argument("--v1_ckpt", type=pathlib.Path, default=REPO_ROOT / "experiments/moe_v1_ft_clean/model_ckpt_steps_5000.ckpt")
    parser.add_argument("--out_dir", type=pathlib.Path, default=pathlib.Path("../exported_v1.1"))
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--crop_frames", type=int, default=64)
    parser.add_argument("--val_every", type=int, default=500)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = read_full_config(args.config)
    cfg["moe_guidance_dim"] = GUIDANCE_DIM
    cfg["moe_guidance_dropout"] = 0.0
    cfg["moe_context_dilation"] = 3
    cfg["crop_mel_frames"] = args.crop_frames
    cfg["key_aug"] = False

    ma = cfg["model_args"]
    h = AttrDict(
        sampling_rate=cfg["audio_sample_rate"],
        num_mels=cfg["audio_num_mel_bins"],
        hop_size=cfg["hop_size"],
        mini_nsf=ma["mini_nsf"],
        noise_sigma=0.0,
        upsample_rates=ma["upsample_rates"],
        upsample_kernel_sizes=ma["upsample_kernel_sizes"],
        upsample_initial_channel=ma["upsample_initial_channel"],
        resblock_kernel_sizes=ma["resblock_kernel_sizes"],
        resblock_dilation_sizes=ma["resblock_dilation_sizes"],
        resblock=ma["resblock"],
        use_pre_moe=True,
        moe_num_layers=ma["moe_num_layers"],
        moe_num_experts=ma["moe_num_experts"],
        moe_top_k=ma["moe_top_k"],
        moe_shared_hidden=ma["moe_shared_hidden"],
        moe_expert_hidden=ma["moe_expert_hidden"],
        moe_kernel_size=ma["moe_kernel_size"],
        moe_init_scale=ma["moe_init_scale"],
        moe_guidance_dim=GUIDANCE_DIM,
        moe_guidance_dropout=0.0,
        moe_context_dilation=3,
        dynamic_conv_stages=0,
        use_source_gate=ma.get("use_source_gate", False),
    )

    gen = MoEGenerator(h).to(device)
    # Warm-start cleanly from MoE V1 (step 5000)
    v1_raw = torch.load(args.v1_ckpt, map_location="cpu", weights_only=False)
    v1_sd = {k[len("generator.") :]: v for k, v in v1_raw["state_dict"].items() if k.startswith("generator.")}
    missing, unexpected = load_pretrained_with_upcycling(gen, v1_sd)
    print(f"Loaded V1 ckpt: missing(new v1.1 layers)={len(missing)}, unexpected={len(unexpected)}")

    # Freeze entire GAN-trained HiFi-GAN decoder + base V1 gamma; train ONLY pre_moe repair layers!
    for p in gen.parameters():
        p.requires_grad = False
    new_params, moe_params = [], []
    for name, p in gen.pre_moe.named_parameters():
        if name.endswith(".gamma"):
            p.requires_grad = False  # Keep V1 base residual scale anchored for g=0!
            continue
        p.requires_grad = True
        if any(k in name for k in ("guidance", "context")):
            new_params.append(p)
        else:
            moe_params.append(p)

    n_train = sum(p.numel() for p in new_params + moe_params)
    n_total = sum(p.numel() for p in gen.parameters())
    print(f"Trainable pre_moe params: {n_train/1e6:.2f}M / {n_total/1e6:.2f}M total (backbone 100% frozen)")

    optimizer = torch.optim.AdamW(
        [
            {"params": new_params, "lr": 1.0e-3, "weight_decay": 1e-4},
            {"params": moe_params, "lr": 2.5e-4, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.98),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=2e-5)

    train_ds = MoE_nsf_HiFigan_dataset(cfg, pathlib.Path(cfg["DataIndexPath"]) / "train", infer=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        collate_fn=make_repair_collater(args.crop_frames, cfg["hop_size"], utau_prob=0.72),
    )
    val_samples = load_val_samples(pathlib.Path(cfg["DataIndexPath"]) / "valid", cfg["hop_size"])
    mel_tf = PitchAdjustableMelSpectrogram()
    stft_loss_fn = MultiResSTFTLoss()

    # Step-0 baseline validation
    m0 = evaluate_val(gen, val_samples, mel_tf, device)
    print(
        f"[Step    0] clean(g0/g1)={m0['clean_g0']:.5f}/{m0['clean_g1']:.5f} | "
        f"deg(g0/g1)={m0['deg_g0']:.5f}/{m0['deg_g1']:.5f} | "
        f"seam(g0/g1)={m0['seam_g0']:.5f}/{m0['seam_g1']:.5f} | "
        f"jump(gt/g0/g1)={m0['jump_gt']:.4f}/{m0['jump_g0']:.4f}/{m0['jump_g1']:.4f}"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    best_path = args.out_dir / "moe_v1.1_guided_best.ckpt"
    cfg_path = args.out_dir / "config.json"

    # Write OpenUtau/SingingVocoders compatible config.json
    export_cfg = dict(h)
    export_cfg.update(
        n_fft=cfg["fft_size"],
        win_size=cfg["win_size"],
        fmin=cfg["fmin"],
        fmax=cfg["fmax"],
    )
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(export_cfg, f, indent=2)

    gen.train()
    data_iter = iter(train_loader)
    t_start = time.time()
    running_loss = 0.0

    for step in range(1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        mel = batch["mel"].to(device)
        f0 = batch["f0"].to(device)
        voiced = batch["voiced"].to(device)
        audio_gt = batch["audio"].to(device)
        guidance = batch["guidance"].to(device)

        optimizer.zero_grad(set_to_none=True)
        gen.reset_moe_stats()
        wav_pred = gen(mel, f0, voiced=voiced, guidance=guidance).squeeze(1)
        aux = gen.pop_moe_aux_losses(device=device)

        L = min(wav_pred.shape[-1], audio_gt.shape[-1])
        wav_pred = wav_pred[:, :L]
        audio_gt = audio_gt[:, :L]

        mel_pred = mel_tf.dynamic_range_compression_torch(mel_tf(wav_pred))
        mel_gt = mel_tf.dynamic_range_compression_torch(mel_tf(audio_gt))
        T_m = min(mel_pred.shape[-1], mel_gt.shape[-1], guidance.shape[1])
        mel_pred = mel_pred[:, :, :T_m]
        mel_gt = mel_gt[:, :, :T_m]
        g_m = guidance[:, :T_m, :]

        # Seam & stretch focused Mel-L1 loss
        w_frame = (1.0 + 4.0 * g_m[:, :, 3].clamp(0.0, 1.0) + 2.0 * g_m[:, :, 2].clamp(0.0, 2.0)).unsqueeze(1)
        loss_mel = ((mel_pred - mel_gt).abs() * w_frame).mean()

        # Seam-local frame-delta continuity loss (directly crushes splice-seam jump!)
        d_pred = mel_pred[:, :, 1:] - mel_pred[:, :, :-1]
        d_gt = mel_gt[:, :, 1:] - mel_gt[:, :, :-1]
        w_diff = (1.0 + 6.0 * g_m[:, 1:, 3].clamp(0.0, 1.0)).unsqueeze(1)
        loss_seam = ((d_pred - d_gt).abs() * w_diff).mean()

        # Multi-res STFT loss keeps harmonics sharp
        loss_stft = stft_loss_fn(wav_pred, audio_gt)

        # MoE aux losses (load balancing + z-loss + boundary-aware smoothness)
        loss_aux = 0.01 * aux["lb_loss"] + 0.001 * aux["z_loss"] + 0.005 * aux["smooth_loss"]

        loss = 2.5 * loss_mel + 1.5 * loss_seam + 0.6 * loss_stft + loss_aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(new_params + moe_params, 2.0)
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()

        if step % 100 == 0:
            elapsed = time.time() - t_start
            sps = step / max(elapsed, 1e-3)
            eta = (args.steps - step) / max(sps, 1e-3)
            print(
                f"  step {step:4d}/{args.steps} | loss={running_loss/100:.4f} "
                f"(mel={loss_mel.item():.4f} seam={loss_seam.item():.4f} stft={loss_stft.item():.4f} ent={aux['entropy'].item():.3f}) "
                f"| {sps:.1f} step/s | ETA {eta:.0f}s",
                flush=True,
            )
            running_loss = 0.0

        if step % args.val_every == 0 or step == args.steps:
            m = evaluate_val(gen, val_samples, mel_tf, device)
            print(
                f"[Step {step:4d}] clean(g0/g1)={m['clean_g0']:.5f}/{m['clean_g1']:.5f} | "
                f"deg(g0/g1)={m['deg_g0']:.5f}/{m['deg_g1']:.5f} | "
                f"seam(g0/g1)={m['seam_g0']:.5f}/{m['seam_g1']:.5f} | "
                f"jump(gt/g0/g1)={m['jump_gt']:.4f}/{m['jump_g0']:.4f}/{m['jump_g1']:.4f} | "
                f"g_wav_diff={m['wav_diff']:.5f}",
                flush=True,
            )
            score = m["deg_g1"] + m["seam_g1"] + 0.5 * m["clean_g1"]
            if score < best_score:
                best_score = score
                torch.save({"generator": gen.state_dict(), "step": step, "metrics": m}, best_path)
                print(f"  -> Saved new best checkpoint to {best_path} (score={score:.5f})", flush=True)

    print(f"Done in {time.time() - t_start:.1f}s! Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
