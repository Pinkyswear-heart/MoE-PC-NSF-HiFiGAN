"""
Phrase-Level Renderer-Guided MoE Synthesizer & De-Stitching Demo (Path B).

Demonstrates full phrase-level rendering where the renderer stitches multiple audio clips
together (simulating VCV/CV UTAU concatenation + vowel stretching + pitch shifting),
emits the exact 6-channel Acoustic G-Buffer (`delta_log_f0`, `pitch_shift`, `stretch_ratio`,
`boundary_mask`, `breathiness`, `tension`), and lets `moe_guided_v1.1.onnx` synthesize the
entire continuous phrase seamlessly without per-note boundary cuts.
"""

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from models.moe_nsf_hifigan.guidance import GUIDANCE_DIM, compute_base_guidance_np
from utils.wav2mel import PitchAdjustableMelSpectrogram


def add_pulse(mask: np.ndarray, center: float, sigma: float = 2.2) -> None:
    idx = np.arange(len(mask), dtype=np.float32)
    np.maximum(mask, np.exp(-0.5 * ((idx - float(center)) / sigma) ** 2), out=mask)


def stitch_phrase_with_guidance(
    clips: list,
    target_f0_shifts_st: list,
    stretch_factors: list,
    breathiness_delta: float = 0.0,
    tension_delta: float = 0.0,
):
    """
    Concatenate multiple (mel_ct [128, T_i], f0 [T_i], voiced [T_i]) segments with stretching,
    pitch shifting, and crossfade seams while emitting exact Renderer Guidance G-Buffer.
    """
    mel_parts, f0_parts, v_parts, s_parts, p_parts, seam_centers = [], [], [], [], [], []
    cursor = 0
    for mel_ct, f0, voiced, shift_st, stretch in zip(
        clips[0], clips[1], clips[2], target_f0_shifts_st, stretch_factors
    ):
        T_src = mel_ct.shape[1]
        T_out = max(4, int(round(T_src * stretch)))
        pos = np.linspace(0.0, T_src - 1, T_out, dtype=np.float32)
        i0 = np.floor(pos).astype(np.int32)
        i1 = np.minimum(i0 + 1, T_src - 1)
        a = pos - i0

        m_st = mel_ct[:, i0] * (1.0 - a[None, :]) + mel_ct[:, i1] * a[None, :]
        f_st = (f0[i0] * (1.0 - a) + f0[i1] * a) * (2.0 ** (shift_st / 12.0))
        v_st = (voiced[i0] > 0.5).astype(np.float32)

        if cursor > 0:
            seam_centers.append(cursor)
        mel_parts.append(m_st)
        f0_parts.append(np.clip(f_st, 55.0, 1200.0))
        v_parts.append(v_st)
        s_parts.append(np.full(T_out, np.clip(np.log2(stretch), -2.0, 3.0), dtype=np.float32))
        p_parts.append(np.full(T_out, np.clip(shift_st / 12.0, -2.0, 2.0), dtype=np.float32))
        cursor += T_out

    mel_all = np.concatenate(mel_parts, axis=1).astype(np.float32)
    f0_all = np.concatenate(f0_parts, axis=0).astype(np.float32)
    v_all = np.concatenate(v_parts, axis=0).astype(np.float32)

    g = compute_base_guidance_np(mel_all, f0_all, v_all)
    g[:, 1] = np.concatenate(p_parts, axis=0)
    g[:, 2] = np.concatenate(s_parts, axis=0)
    for sc in seam_centers:
        add_pulse(g[:, 3], sc, sigma=2.5)
    g[:, 4] = np.clip(g[:, 4] + breathiness_delta, -1.0, 1.0)
    g[:, 5] = np.clip(g[:, 5] + tension_delta, -1.0, 1.0)
    return mel_all.T[None, :, :], f0_all[None, :], g[None, :, :]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=pathlib.Path, default=pathlib.Path("../openutau_resampler_pkg/moe_guided_v1.1.onnx"))
    parser.add_argument("--val_index", type=pathlib.Path, default=pathlib.Path("../data/index/valid"))
    parser.add_argument("--out_dir", type=pathlib.Path, default=pathlib.Path("../demos/path_b_guided"))
    args = parser.parse_args()

    paths = [pathlib.Path(p) for p in args.val_index.read_text(encoding="utf-8").strip().splitlines()[:3]]
    mels, f0s, vs = [], [], []
    for p in paths:
        d = np.load(p)
        mel = d["mel"].astype(np.float32).T  # (128, T)
        f0 = d["f0"].astype(np.float32)
        v = (~d["uv"].astype(bool)).astype(np.float32) if "uv" in d else (f0 > 1.0).astype(np.float32)
        # Take a 45-frame (~0.52s) singing slice from the middle of each clip
        s0 = mel.shape[1] // 3
        mels.append(mel[:, s0 : s0 + 45])
        f0s.append(f0[s0 : s0 + 45])
        vs.append(v[s0 : s0 + 45])

    mel_in, f0_in, g_in = stitch_phrase_with_guidance(
        (mels, f0s, vs),
        target_f0_shifts_st=[0.0, +4.0, -2.0],
        stretch_factors=[1.0, 2.2, 1.6],
    )

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    wav_guided = sess.run(["waveform"], {"mel": mel_in, "f0": f0_in, "guidance": g_in})[0][0]
    wav_unguided = sess.run(
        ["waveform"], {"mel": mel_in, "f0": f0_in, "guidance": np.zeros_like(g_in)}
    )[0][0]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(args.out_dir / "phrase_stitched_1_guidance_OFF.wav", wav_unguided, 44100)
    sf.write(args.out_dir / "phrase_stitched_2_guidance_ON.wav", wav_guided, 44100)
    diff = np.abs(wav_guided - wav_unguided)
    print(
        f"Rendered stitched phrase ({mel_in.shape[1]} frames = {len(wav_guided)/44100:.2f}s): "
        f"guidance ON vs OFF mean_diff={diff.mean():.5f}, max_diff={diff.max():.5f}"
    )


if __name__ == "__main__":
    main()
