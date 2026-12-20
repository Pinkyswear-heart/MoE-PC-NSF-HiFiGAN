"""
Acoustic G-Buffer / Renderer Guidance specification for Renderer-Guided MoE-PC-NSF-HiFiGAN (v1.1).

Every channel is physically defined so that training-time synthesis/augmentation and
OpenUtau Resampler (MoeSampler) inference produce identically scaled inputs:

  Channel 0: delta_log_f0   - frame-to-frame log2(F0/440) velocity * 10, clamped to [-3, 3]
  Channel 1: pitch_shift    - applied semitone shift / 12.0, clamped to [-2, 2]
  Channel 2: stretch_ratio  - log2(stretch_factor), clamped to [-2, 3] (0=1x, +1=2x, +2=4x)
  Channel 3: boundary_mask  - [0, 1] Gaussian seam mask at splice / loop-turnaround boundaries
  Channel 4: breathiness    - [-1, 1] high-band vs mid-band log-mel breathiness cue + B flag delta
  Channel 5: tension        - [-1, 1] mid-high vs low-band spectral tilt cue + t/Mt flag delta
"""

import random
from typing import Tuple

import numpy as np

GUIDANCE_DIM = 6
GUIDANCE_CHANNELS = (
    "delta_log_f0",
    "pitch_shift",
    "stretch_ratio",
    "boundary_mask",
    "breathiness",
    "tension",
)


def compute_base_guidance_np(
    mel_ct: np.ndarray,
    f0: np.ndarray,
    voiced: np.ndarray,
    pitch_shift_st: float = 0.0,
) -> np.ndarray:
    """
    Compute the baseline 6-channel Renderer Guidance G-Buffer (T, 6) in float32.

    Args:
        mel_ct: (128, T) natural-log Mel spectrogram.
        f0: (T,) F0 in Hz.
        voiced: (T,) voiced mask in {0, 1}.
        pitch_shift_st: Optional scalar pitch shift in semitones.
    Returns:
        guidance: (T, 6) float32 array.
    """
    T = int(mel_ct.shape[1])
    g = np.zeros((T, GUIDANCE_DIM), dtype=np.float32)
    if T == 0:
        return g

    v = (voiced > 0.5).astype(np.float32)
    log_f0 = np.log2(np.maximum(f0.astype(np.float32), 1.0) / 440.0) * v
    if T > 1:
        df0 = np.zeros(T, dtype=np.float32)
        pair_v = v[1:] * v[:-1]
        df0[1:] = (log_f0[1:] - log_f0[:-1]) * 10.0 * pair_v
        g[:, 0] = np.clip(df0, -3.0, 3.0)

    if pitch_shift_st != 0.0:
        g[:, 1] = float(np.clip(pitch_shift_st / 12.0, -2.0, 2.0))

    # Acoustic breathiness proxy: high-freq (bins 80..128) minus mid-freq (bins 24..64) log-mel
    # Centered around typical natural singing ratio (~ -2.5) and scaled into [-1, 1]
    n_mels = mel_ct.shape[0]
    hi_s, hi_e = int(n_mels * 0.625), n_mels
    mid_s, mid_e = int(n_mels * 0.1875), int(n_mels * 0.50)
    lo_e = int(n_mels * 0.1875)
    th_s, th_e = int(n_mels * 0.3125), int(n_mels * 0.703125)

    hi_e_val = mel_ct[hi_s:hi_e].mean(axis=0)
    mid_e_val = mel_ct[mid_s:mid_e].mean(axis=0)
    lo_e_val = mel_ct[:lo_e].mean(axis=0)
    th_e_val = mel_ct[th_s:th_e].mean(axis=0)

    breath = np.clip(((hi_e_val - mid_e_val) + 2.5) / 3.0, -1.0, 1.0)
    tension = np.clip(((th_e_val - lo_e_val) + 1.5) / 3.0, -1.0, 1.0)
    g[:, 4] = breath.astype(np.float32)
    g[:, 5] = tension.astype(np.float32)
    return g


def _add_boundary_pulse(mask: np.ndarray, center: float, sigma: float = 2.2) -> None:
    T = len(mask)
    idx = np.arange(T, dtype=np.float32)
    pulse = np.exp(-0.5 * ((idx - float(center)) / sigma) ** 2)
    np.maximum(mask, pulse, out=mask)


def apply_utau_degradation_np(
    mel_ct: np.ndarray,
    f0: np.ndarray,
    voiced: np.ndarray,
    prob: float = 0.55,
    stretch_prob: float = 0.65,
    splice_prob: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Self-supervised UTAU degradation for de-stretching & de-stitching training:
    degrades ``mel_ct`` with realistic UTAU vowel time-stretching (linear or ping-pong loop)
    and/or artificial splice-seam discontinuities while recording exact ground-truth
    ``stretch_ratio`` (ch 2) and ``boundary_mask`` (ch 3) in the returned Renderer Guidance.

    The paired target waveform remains the clean continuous ground-truth audio so the
    Renderer-Guided MoE learns to repair artifacts specifically where marked by the renderer.
    """
    mel = mel_ct.astype(np.float32, copy=True)
    T = mel.shape[1]
    g = compute_base_guidance_np(mel, f0, voiced)

    if T < 16 or random.random() >= prob:
        return mel, g

    n_mels = mel.shape[0]
    freq_ramp = np.linspace(-1.0, 1.0, n_mels, dtype=np.float32)[:, None]

    # 1) Simulate time-aligned UTAU vowel stretch artifacts (linear decimate-interpolate OR
    #    local short-window ping-pong looping). Preserves macro phoneme alignment with clean GT
    #    audio while injecting realistic UTAU harmonic smearing, robotic phasing, & loop seams!
    if random.random() < stretch_prob:
        span_len = random.randint(max(10, T // 3), max(12, (2 * T) // 3))
        a = random.randint(0, T - span_len)
        b = a + span_len
        factor = random.uniform(2.0, 4.0)
        mode = "loop" if random.random() < 0.5 else "linear"

        seg = mel[:, a:b]  # (C, span_len)
        if mode == "linear":
            # Decimate by `factor` and linearly interpolate back -> naive time-stretch smearing
            n_knots = max(3, int(round(span_len / factor)))
            knot_pos = np.linspace(0, span_len - 1, n_knots, dtype=np.float32)
            knot_idx = np.round(knot_pos).astype(np.int32)
            knots = seg[:, knot_idx]  # (C, n_knots)
            # Map every output frame to fractional knot coordinate
            q = np.linspace(0.0, n_knots - 1, span_len, dtype=np.float32)
            i0 = np.floor(q).astype(np.int32)
            i1 = np.minimum(i0 + 1, n_knots - 1)
            alpha = (q - i0)[None, :]
            stretched = knots[:, i0] * (1.0 - alpha) + knots[:, i1] * alpha
            # Mild high-frequency smearing characteristic of linear Mel interpolation
            stretched = stretched - 0.12 * np.maximum(freq_ramp, 0.0) * float(np.log2(factor))
        else:
            # Local ping-pong block looping (mimics UTAU loop-turnaround metallic/robotic cadence)
            blk = max(3, min(6, int(round(span_len / factor))))
            stretched = np.empty_like(seg)
            pos_out = 0
            while pos_out < span_len:
                end_blk = min(span_len, pos_out + 2 * blk)
                local_len = end_blk - pos_out
                src_len = min(blk, max(2, local_len))
                sub = seg[:, pos_out : pos_out + src_len]
                cycle = max(1, 2 * (src_len - 1))
                idx = np.arange(local_len, dtype=np.int32) % cycle
                idx = np.where(idx < src_len, idx, cycle - idx)
                stretched[:, pos_out:end_blk] = sub[:, idx]
                if pos_out + src_len - 1 < end_blk:
                    _add_boundary_pulse(g[:, 3], a + pos_out + src_len - 1, sigma=1.6)
                pos_out = end_blk

        mel[:, a:b] = stretched
        g[a:b, 2] = np.clip(np.log2(factor), -2.0, 3.0)
        _add_boundary_pulse(g[:, 3], a, sigma=2.0)
        if b < T:
            _add_boundary_pulse(g[:, 3], b, sigma=2.0)

    # 2) Simulate UTAU cross-recording splice seam (spectral tilt + gain jump + local seam dip)
    #    Use a bounded spliced clip [s1, s2] (or half-segment) so the 220ms wide-context conv
    #    can observe surrounding clean context and smoothly bridge/equalize the splice seam!
    if random.random() < splice_prob:
        if random.random() < 0.55 and T >= 24:
            # Localized mismatched splice clip embedded inside phrase (2 seams)
            clip_len = random.randint(max(6, T // 5), max(8, T // 2))
            s1 = random.randint(max(3, T // 8), T - clip_len - max(3, T // 8))
            s2 = s1 + clip_len
            xfade = np.zeros(T, dtype=np.float32)
            xfade[s1:s2] = 1.0
            xfade[s1] = 0.65
            if s1 > 0:
                xfade[s1 - 1] = 0.25
            if s2 - 1 >= s1:
                xfade[s2 - 1] = 0.65
            if s2 < T:
                xfade[s2] = 0.25
            seams = [s1, s2]
        else:
            # Single hard splice seam with localized mismatch decaying over ~12 frames around seam
            seam = random.randint(max(5, T // 5), min(T - 6, (4 * T) // 5))
            idx = np.arange(T, dtype=np.float32)
            decay = np.exp(-np.abs(idx - seam) / 14.0).astype(np.float32)
            if random.random() < 0.5:
                step = (idx >= seam).astype(np.float32)
            else:
                step = (idx < seam).astype(np.float32)
            xfade = step * (0.45 + 0.55 * decay)
            seams = [seam]

        tilt_delta = random.uniform(-0.85, 0.85)
        gain_delta = random.uniform(-0.55, 0.55)
        mel = mel + (gain_delta + tilt_delta * freq_ramp) * xfade[None, :]
        # Add realistic 1-frame UTAU crossfade energy dip / click right at each seam
        for sm in seams:
            if 0 < sm < T:
                dip = random.uniform(-0.45, 0.25)
                mel[:, sm] = mel[:, sm] + dip
                _add_boundary_pulse(g[:, 3], sm, sigma=2.2)
        mel = np.maximum(mel, np.float32(np.log(1e-5)))

    # Recompute acoustic breathiness/tension cues from degraded mel to match inference
    base_after = compute_base_guidance_np(mel, f0, voiced)
    g[:, 4] = base_after[:, 4]
    g[:, 5] = base_after[:, 5]
    return mel, g
