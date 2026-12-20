"""
Export Renderer-Guided MoE-PC-NSF-HiFiGAN v1.1 checkpoint to:
  1. moe_guided_v1.1.onnx  (IR 8 / Opset 15, inputs: mel [1,T,128], f0 [1,T], guidance [1,T,6] -> waveform [1,T*512])
  2. mel_basis.bin       (128 x 1025 float32 exact librosa Slaney Mel filterbank for C# MoeSampler)
and verify numerical parity across dynamic lengths & active guidance channels in ONNX Runtime.
"""

import argparse
import json
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from librosa.filters import mel as librosa_mel_fn

from models.moe_nsf_hifigan import GUIDANCE_DIM, MoEGenerator
from models.nsf_HiFigan.models import AttrDict


class GuidedMoENsfHiFiGANONNX(nn.Module):
    """OpenUtau / MoeSampler ONNX wrapper: (mel [1,T,128], f0 [1,T], guidance [1,T,6]) -> waveform [1,T*512]."""

    def __init__(self, attrs: dict):
        super().__init__()
        self.generator = MoEGenerator(AttrDict(attrs))

    def forward(
        self,
        mel: torch.Tensor,
        f0: torch.Tensor,
        guidance: torch.Tensor,
    ) -> torch.Tensor:
        mel = mel.transpose(1, 2)
        wav = self.generator(mel, f0, voiced=None, guidance=guidance)
        return wav.squeeze(1)


def export_mel_basis(out_path: pathlib.Path, sr=44100, n_fft=2048, n_mels=128, fmin=40, fmax=16000):
    mel_basis = librosa_mel_fn(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax).astype(np.float32)
    assert mel_basis.shape == (n_mels, n_fft // 2 + 1)
    out_path.write_bytes(mel_basis.tobytes())
    print(f"| Exported exact Slaney mel_basis.bin: shape={mel_basis.shape} ({out_path.stat().st_size} bytes)")


def export_guided_v1_1(
    ckpt_path: pathlib.Path,
    config_path: pathlib.Path,
    out_dir: pathlib.Path,
    opset: int = 15,
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    guidance_dim = int(cfg.get("moe_guidance_dim", GUIDANCE_DIM))
    assert guidance_dim > 0, f"Expected moe_guidance_dim > 0 in {config_path}"

    print(f"| Loading v1.1 Renderer-Guided checkpoint: {ckpt_path}")
    wrapper = GuidedMoENsfHiFiGANONNX(cfg).cpu().eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    gen_sd = ckpt["generator"] if "generator" in ckpt else ckpt
    wrapper.generator.load_state_dict(gen_sd, strict=True)
    wrapper.generator.remove_weight_norm()
    wrapper.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "moe_guided_v1.1.onnx"
    export_mel_basis(
        out_dir / "mel_basis.bin",
        sr=int(cfg["sampling_rate"]),
        n_fft=int(cfg["n_fft"]),
        n_mels=int(cfg["num_mels"]),
        fmin=int(cfg["fmin"]),
        fmax=int(cfg["fmax"]),
    )

    n_frames = 32
    dummy_mel = torch.randn(1, n_frames, int(cfg["num_mels"]), dtype=torch.float32)
    dummy_f0 = torch.full((1, n_frames), 330.0, dtype=torch.float32)
    dummy_g = torch.randn(1, n_frames, guidance_dim, dtype=torch.float32) * 0.5

    print(f"| Exporting moe_guided_v1.1.onnx (opset={opset}, TorchScript exporter)...")
    export_kwargs = dict(
        input_names=["mel", "f0", "guidance"],
        output_names=["waveform"],
        dynamic_axes={
            "mel": {1: "n_frames"},
            "f0": {1: "n_frames"},
            "guidance": {1: "n_frames"},
            "waveform": {1: "n_samples"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, (dummy_mel, dummy_f0, dummy_g), str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_mel, dummy_f0, dummy_g), str(onnx_path), **export_kwargs)

    model_onnx = onnx.load(str(onnx_path))
    out_dim0 = model_onnx.graph.output[0].type.tensor_type.shape.dim[0]
    out_dim0.ClearField("dim_param")
    out_dim0.dim_value = 1
    onnx.checker.check_model(model_onnx)
    onnx.save(model_onnx, str(onnx_path))

    print(f"| ONNX IR version : {model_onnx.ir_version}")
    print(f"| ONNX Opset      : {[(o.domain, o.version) for o in model_onnx.opset_import]}")
    print(f"| ONNX Size       : {onnx_path.stat().st_size / 1024 / 1024:.2f} MB")
    for inp in model_onnx.graph.input:
        dims = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"|   Input  {inp.name:10s}: dtype={inp.type.tensor_type.elem_type}, shape={dims}")
    for out in model_onnx.graph.output:
        dims = [d.dim_param or d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"|   Output {out.name:10s}: dtype={out.type.tensor_type.elem_type}, shape={dims}")

    # Verify numerical parity across multiple dynamic lengths & active guidance channels
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    hop_size = int(cfg["hop_size"])
    num_mels = int(cfg["num_mels"])
    torch.manual_seed(123)
    worst = 0.0
    for label, T in [("edge_T4", 4), ("note_T48", 48), ("phrase_T200", 200), ("long_T430", 430)]:
        mel_t = torch.randn(1, T, num_mels) * 2.0 - 4.0
        f0_t = torch.rand(1, T) * 350.0 + 140.0
        g_t = torch.randn(1, T, guidance_dim) * 0.5
        g_t[:, :, 3] = torch.sigmoid(g_t[:, :, 3])
        with torch.no_grad():
            pt_w = wrapper(mel_t, f0_t, g_t).numpy()
        ort_w = sess.run(["waveform"], {"mel": mel_t.numpy(), "f0": f0_t.numpy(), "guidance": g_t.numpy()})[0]
        assert ort_w.shape == (1, T * hop_size) and np.isfinite(ort_w).all()
        diff = np.abs(pt_w - ort_w)
        worst = max(worst, float(diff.max()))
        print(f"|   [{label:12s}] shape={ort_w.shape} max_diff={diff.max():.3e} mean_diff={diff.mean():.3e}")

    assert worst < 1e-4, f"Parity error too large: {worst}"
    print(f"| PASS: Guided v1.1 ONNX parity verified (worst max_diff={worst:.3e})!")

    # Verify guidance sensitivity (does non-zero guidance actually change output?)
    mel_s = torch.randn(1, 64, num_mels) * 2.0 - 4.0
    f0_s = torch.full((1, 64), 330.0)
    g_zero = torch.zeros(1, 64, guidance_dim)
    g_act = torch.zeros(1, 64, guidance_dim)
    g_act[:, :, 2] = 1.5   # 2.8x stretch
    g_act[:, 30:35, 3] = 1.0  # splice boundary
    w0 = sess.run(["waveform"], {"mel": mel_s.numpy(), "f0": f0_s.numpy(), "guidance": g_zero.numpy()})[0]
    w1 = sess.run(["waveform"], {"mel": mel_s.numpy(), "f0": f0_s.numpy(), "guidance": g_act.numpy()})[0]
    print(f"| Guidance sensitivity (g=active vs g=0): mean_abs_diff={np.abs(w1 - w0).mean():.5f}, max_diff={np.abs(w1 - w0).max():.5f}")

    # CPU speed check (1s note = 86 frames)
    m86 = np.random.randn(1, 86, num_mels).astype(np.float32)
    f86 = np.full((1, 86), 330.0, dtype=np.float32)
    g86 = np.zeros((1, 86, guidance_dim), dtype=np.float32)
    for _ in range(2):
        sess.run(["waveform"], {"mel": m86, "f0": f86, "guidance": g86})
    t0 = time.perf_counter()
    for _ in range(5):
        sess.run(["waveform"], {"mel": m86, "f0": f86, "guidance": g86})
    ms = (time.perf_counter() - t0) / 5 * 1000.0
    print(f"| ONNX CPU 1s note latency: {ms:.1f} ms ({1000.0/ms:.2f}x real-time)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=pathlib.Path, default=pathlib.Path("../exported_v1.1/moe_v1.1_guided_best.ckpt"))
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("../exported_v1.1/config.json"))
    parser.add_argument("--out_dir", type=pathlib.Path, default=pathlib.Path("../openutau_resampler_pkg"))
    parser.add_argument("--opset", type=int, default=15)
    args = parser.parse_args()
    export_guided_v1_1(args.ckpt, args.config, args.out_dir, args.opset)


if __name__ == "__main__":
    main()
