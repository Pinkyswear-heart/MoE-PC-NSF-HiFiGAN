r"""
Path B (Renderer-Guided MoE v1.1) Quantitative Evaluation & De-Stitching A/B Demo Generator.

Compares:
  1. Official PC-NSF-HiFiGAN (0-step pretrained, no guidance)
  2. MoE v1.0 (step 5000, unguided)
  3. Renderer-Guided MoE v1.1 (guidance=0 ablated vs guidance=active)

Across:
  - Clean 20 Opencpop val samples (ensure zero regression on clean speech/singing)
  - Realistic UTAU-degraded samples (2x-4x ping-pong/linear vowel stretch + cross-recording splice seam)
  - Seam-local Mel-L1 & frame-to-frame boundary jump discontinuity (measures de-stitching!)
  - Exports A/B listening demos to ../demos/path_b_guided/
"""

import argparse
import json
import pathlib
import random
import sys
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from models.moe_nsf_hifigan import (
    MoEGenerator,
    apply_utau_degradation_np,
    compute_base_guidance_np,
)
from models.nsf_HiFigan.models import AttrDict, Generator
from scripts.eval_checkpoints import load_val_samples
from utils.wav2mel import PitchAdjustableMelSpectrogram


def load_ckpt_into(model, ckpt_path: pathlib.Path):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        gen_sd = {k[len("generator.") :]: v for k, v in sd["state_dict"].items() if k.startswith("generator.")}
    elif "generator" in sd:
        gen_sd = sd["generator"]
    else:
        gen_sd = sd
    model.load_state_dict(gen_sd, strict=True)
    return model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--guided_ckpt", "--v2_ckpt", dest="v2_ckpt", type=pathlib.Path, default=pathlib.Path("../exported_v1.1/moe_v1.1_guided_best.ckpt"))
    parser.add_argument("--guided_config", "--v2_config", dest="v2_config", type=pathlib.Path, default=pathlib.Path("../exported_v1.1/config.json"))
    parser.add_argument("--v1_ckpt", type=pathlib.Path, default=pathlib.Path("../exported/moe_v1_step5000.ckpt"))
    parser.add_argument("--v1_config", type=pathlib.Path, default=pathlib.Path("../exported/config.json"))
    parser.add_argument("--off_ckpt", type=pathlib.Path, default=pathlib.Path("../pretrained/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.ckpt"))
    parser.add_argument("--val_index", type=pathlib.Path, default=pathlib.Path("../data/index/valid"))
    parser.add_argument("--demo_dir", type=pathlib.Path, default=pathlib.Path("../demos/path_b_guided"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = load_val_samples(args.val_index, 512)
    mel_tf = PitchAdjustableMelSpectrogram()

    with open(args.v1_config, "r", encoding="utf-8") as f:
        cfg_v1 = json.load(f)
    with open(args.v2_config, "r", encoding="utf-8") as f:
        cfg_v2 = json.load(f)

    g_off = load_ckpt_into(Generator(AttrDict(cfg_v1)), args.off_ckpt).to(device).eval()
    g_v1 = load_ckpt_into(MoEGenerator(AttrDict(cfg_v1)), args.v1_ckpt).to(device).eval()
    g_v2 = load_ckpt_into(MoEGenerator(AttrDict(cfg_v2)), args.v2_ckpt).to(device).eval()

    # Deterministic UTAU degradation benchmark across all 20 val songs
    random.seed(2026)
    np.random.seed(2026)

    clean_res = {k: [] for k in ["off", "v1", "v2_noguid", "v2_guided"]}
    utau_res = {k: [] for k in ["off", "v1", "v2_noguid", "v2_guided"]}
    seam_res = {k: [] for k in ["off", "v1", "v2_noguid", "v2_guided"]}
    jump_res = {k: [] for k in ["gt", "off", "v1", "v2_noguid", "v2_guided"]}

    args.demo_dir.mkdir(parents=True, exist_ok=True)

    for idx, s in enumerate(samples):
        mel = s["mel"].to(device)      # (1, 128, T)
        f0 = s["f0"].to(device)        # (1, T)
        voiced = s["voiced"].to(device)
        gt = s["audio"].to(device)     # (1, L)
        mel_gt = mel_tf.dynamic_range_compression_torch(mel_tf(gt))

        mel_np = mel[0].cpu().numpy()
        f0_np = f0[0].cpu().numpy()
        v_np = voiced[0].cpu().numpy()

        # --- A. Clean audio evaluation ---
        g_clean = torch.from_numpy(compute_base_guidance_np(mel_np, f0_np, v_np)[None, :, :]).to(device)
        g_zero = torch.zeros_like(g_clean)

        wavs_clean = {
            "off": g_off(mel, f0).squeeze(1),
            "v1": g_v1(mel, f0, voiced=voiced).squeeze(1),
            "v2_noguid": g_v2(mel, f0, voiced=voiced, guidance=g_zero).squeeze(1),
            "v2_guided": g_v2(mel, f0, voiced=voiced, guidance=g_clean).squeeze(1),
        }
        for k, w in wavs_clean.items():
            mp = mel_tf.dynamic_range_compression_torch(mel_tf(w))
            clean_res[k].append(F.l1_loss(mp, mel_gt).item())

        # --- B. UTAU stretch + splice seam degraded evaluation ---
        mel_deg_np, g_deg_np = apply_utau_degradation_np(
            mel_np, f0_np, v_np, prob=1.0, stretch_prob=1.0, splice_prob=1.0
        )
        mel_deg = torch.from_numpy(mel_deg_np[None, :, :]).to(device)
        g_deg = torch.from_numpy(g_deg_np[None, :, :]).to(device)
        b_mask = torch.from_numpy(g_deg_np[:, 3]).to(device)  # (T,)
        seam_frames = b_mask > 0.35

        wavs_deg = {
            "off": g_off(mel_deg, f0).squeeze(1),
            "v1": g_v1(mel_deg, f0, voiced=voiced).squeeze(1),
            "v2_noguid": g_v2(mel_deg, f0, voiced=voiced, guidance=g_zero).squeeze(1),
            "v2_guided": g_v2(mel_deg, f0, voiced=voiced, guidance=g_deg).squeeze(1),
        }

        # Measure GT frame-to-frame spectral jump at seam frames
        gt_jump = (mel_gt[0, :, 1:] - mel_gt[0, :, :-1]).abs().mean(dim=0)
        if seam_frames[:-1].any():
            jump_res["gt"].append(gt_jump[seam_frames[:-1]].mean().item())

        for k, w in wavs_deg.items():
            mp = mel_tf.dynamic_range_compression_torch(mel_tf(w))
            utau_res[k].append(F.l1_loss(mp, mel_gt).item())
            if seam_frames.any():
                T_min = min(mp.shape[-1], mel_gt.shape[-1], seam_frames.shape[0])
                sf_m = seam_frames[:T_min]
                seam_res[k].append(F.l1_loss(mp[:, :, :T_min][:, :, sf_m], mel_gt[:, :, :T_min][:, :, sf_m]).item())
                wj = (mp[0, :, 1:T_min] - mp[0, :, :T_min - 1]).abs().mean(dim=0)
                if sf_m[:-1].any():
                    jump_res[k].append(wj[sf_m[:-1]].mean().item())

        # Save 3 listening A/B demos
        if idx in (0, 5, 12):
            name = s["name"]
            sf.write(args.demo_dir / f"{name}_0_gt_clean.wav", gt[0].cpu().numpy(), 44100)
            sf.write(args.demo_dir / f"{name}_1_utau_official.wav", wavs_deg["off"][0].cpu().numpy(), 44100)
            sf.write(args.demo_dir / f"{name}_2_utau_moe_v1.0_unguided.wav", wavs_deg["v1"][0].cpu().numpy(), 44100)
            sf.write(args.demo_dir / f"{name}_3_utau_moe_v1.1_noguid.wav", wavs_deg["v2_noguid"][0].cpu().numpy(), 44100)
            sf.write(args.demo_dir / f"{name}_4_utau_moe_v1.1_guided.wav", wavs_deg["v2_guided"][0].cpu().numpy(), 44100)

    print("\n=== Path B Benchmark Results (20 Opencpop Val Samples, lower is better) ===")
    print(f'{"Model":24s} | {"Clean Mel-L1":12s} | {"UTAU-Deg Mel-L1":15s} | {"Seam-Local L1":13s} | {"Seam Jump":10s}')
    print("-" * 86)
    print(f'{"Ground Truth (Ref)":24s} | {"0.00000":12s} | {"0.00000":15s} | {"0.00000":13s} | {np.mean(jump_res["gt"]):10.4f}')
    labels = [
        ("off", "Official 2025.02"),
        ("v1", "MoE v1.0 (unguided)"),
        ("v2_noguid", "MoE v1.1 (guidance=0)"),
        ("v2_guided", "MoE v1.1 (Renderer-Guided)"),
    ]
    for k, lbl in labels:
        print(
            f"{lbl:24s} | {np.mean(clean_res[k]):12.5f} | {np.mean(utau_res[k]):15.5f} | "
            f"{np.mean(seam_res[k]):13.5f} | {np.mean(jump_res[k]):10.4f}"
        )

    # Check learned v2 parameter norms (verify guidance & dilated context actually activated!)
    print("\n=== Learned Renderer-Guidance Layer Magnitudes ===")
    for i, blk in enumerate(g_v2.pre_moe):
        gg = blk.guidance_gamma.weight.norm().item() if blk.guidance_gamma is not None else 0.0
        gcg = blk.guidance_context_gate.weight.norm().item() if blk.guidance_context_gate is not None else 0.0
        print(
            f"  pre_moe.{i}: gamma_abs_mean={blk.gamma.abs().mean().item():.5f} | "
            f"ctx_gamma_abs_mean={blk.context_gamma.abs().mean().item():.5f} | "
            f"router_guid_norm={blk.router_guidance.weight.norm().item():.5f} | "
            f"film_norm={blk.guidance_film.weight.norm().item():.5f} | "
            f"guid_gamma_norm={gg:.5f} | ctx_gate_norm={gcg:.5f}"
        )
    print(f"\nSaved listening A/B demos to: {args.demo_dir}")


if __name__ == "__main__":
    main()
