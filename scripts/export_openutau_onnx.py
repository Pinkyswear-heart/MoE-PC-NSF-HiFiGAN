"""
Export MoE-PC-NSF-HiFiGAN checkpoint to OpenUtau-compatible ONNX + vocoder.yaml + .oudep package.

Verified against:
  - stakira/OpenUtau (DiffSingerVocoder.cs, DiffSingerRenderer.cs, DiffSingerSinger.cs, PackageManager.cs)
  - openvpi/DiffSinger (deployment/exporters/nsf_hifigan_exporter.py, deployment/modules/nsf_hifigan.py)
  - openvpi/vocoders official release pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep
"""

import argparse
import json
import pathlib
import shutil
import sys
import time
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import yaml

from models.moe_nsf_hifigan import MoEGenerator
from models.nsf_HiFigan.models import AttrDict


class MoENsfHiFiGANONNX(nn.Module):
    """Thin OpenUtau/DiffSinger ONNX wrapper: (mel [1, T, 128], f0 [1, T]) -> waveform [1, T*512]."""

    def __init__(self, attrs: dict):
        super().__init__()
        self.generator = MoEGenerator(AttrDict(attrs))

    def forward(self, mel: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(1, 2)
        wav = self.generator(mel, f0)
        return wav.squeeze(1)


def build_notice_files(official_oudep: pathlib.Path, mod_note_en: str, mod_note_zh: str):
    """Preserve OpenVPI CC BY-NC-SA 4.0 notices and append our fine-tuning/architecture modification notice."""
    notice_en, notice_zh = None, None
    if official_oudep is not None and official_oudep.is_file():
        with zipfile.ZipFile(official_oudep, "r") as z:
            if "NOTICE.txt" in z.namelist():
                notice_en = z.read("NOTICE.txt").decode("utf-8") + "\n\n" + mod_note_en
            if "NOTICE.zh-CN.txt" in z.namelist():
                notice_zh = z.read("NOTICE.zh-CN.txt").decode("utf-8") + "\n\n" + mod_note_zh
    if notice_en is None:
        notice_en = (
            "Derived from OpenVPI PC-NSF-HiFiGAN (pc_nsf_hifigan_44.1k_hop512_128bin_2025.02), "
            "licensed under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).\n\n"
            + mod_note_en
        )
    if notice_zh is None:
        notice_zh = (
            "基于 OpenVPI 官方 PC-NSF-HiFiGAN (pc_nsf_hifigan_44.1k_hop512_128bin_2025.02) 二次微调，"
            "遵循 CC BY-NC-SA 4.0 许可协议 (https://creativecommons.org/licenses/by-nc-sa/4.0/)。\n\n"
            + mod_note_zh
        )
    return notice_en, notice_zh


def export_onnx(
    ckpt_path: pathlib.Path,
    config_path: pathlib.Path,
    out_dir: pathlib.Path,
    pkg_id: str,
    version: str,
    opset: int = 15,
    official_oudep: pathlib.Path = None,
    val_index: pathlib.Path = None,
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print(f"| Loading checkpoint: {ckpt_path}")
    wrapper = MoENsfHiFiGANONNX(cfg).cpu().eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    gen_sd = ckpt["generator"] if "generator" in ckpt else ckpt
    wrapper.generator.load_state_dict(gen_sd, strict=True)
    wrapper.generator.remove_weight_norm()
    wrapper.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_name = f"{pkg_id}.onnx"
    onnx_path = out_dir / onnx_name

    # Dummy inputs matching OpenUtau contract: mel (1, n_frames, 128), f0 (1, n_frames)
    n_frames = 32
    dummy_mel = torch.randn(1, n_frames, int(cfg["num_mels"]), dtype=torch.float32)
    dummy_f0 = torch.full((1, n_frames), 330.0, dtype=torch.float32)

    print(f"| Exporting ONNX (opset={opset}, TorchScript exporter, do_constant_folding=True)...")
    export_kwargs = dict(
        input_names=["mel", "f0"],
        output_names=["waveform"],
        dynamic_axes={
            "mel": {1: "n_frames"},
            "f0": {1: "n_frames"},
            "waveform": {1: "n_samples"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.6+ defaults dynamo=True; force classic TorchScript exporter for IR<=8 & opset 15 compatibility
    try:
        torch.onnx.export(wrapper, (dummy_mel, dummy_f0), str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_mel, dummy_f0), str(onnx_path), **export_kwargs)

    # Validate ONNX graph metadata & structure
    model_onnx = onnx.load(str(onnx_path))
    # Fix batch output dim metadata to concrete 1 (matching official pc_nsf_hifigan ONNX)
    out_dim0 = model_onnx.graph.output[0].type.tensor_type.shape.dim[0]
    out_dim0.ClearField("dim_param")
    out_dim0.dim_value = 1
    onnx.checker.check_model(model_onnx)
    onnx.save(model_onnx, str(onnx_path))

    op_types = sorted(set(n.op_type for n in model_onnx.graph.node))
    print(f"| ONNX IR version : {model_onnx.ir_version}")
    print(f"| ONNX Opset      : {[(o.domain, o.version) for o in model_onnx.opset_import]}")
    print(f"| ONNX Total nodes: {len(model_onnx.graph.node)}")
    print(f"| ONNX Op types   : {op_types}")
    print(f"| ONNX Size       : {onnx_path.stat().st_size / 1024 / 1024:.2f} MB")
    for inp in model_onnx.graph.input:
        dims = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"|   Input  {inp.name}: dtype={inp.type.tensor_type.elem_type}, shape={dims}")
    for out in model_onnx.graph.output:
        dims = [d.dim_param or d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"|   Output {out.name}: dtype={out.type.tensor_type.elem_type}, shape={dims}")

    # Verify numerical parity across multiple lengths and edge cases in ONNX Runtime
    print("| Verifying numerical parity with ONNX Runtime (CPUExecutionProvider)...")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    hop_size = int(cfg["hop_size"])
    num_mels = int(cfg["num_mels"])

    test_cases = [
        ("edge_T1_single_frame", 1, False),
        ("short_T10_voiced", 10, False),
        ("medium_T64_mixed_uv", 64, True),
        ("phrase_T200_voiced", 200, False),
        ("long_T430_5sec", 430, True),
    ]
    torch.manual_seed(42)
    max_err_all = 0.0
    for name, T, has_uv in test_cases:
        mel_t = torch.randn(1, T, num_mels, dtype=torch.float32) * 2.0 - 4.0
        f0_t = torch.rand(1, T, dtype=torch.float32) * 400.0 + 120.0
        if has_uv:
            f0_t[:, : T // 4] = 0.0  # test unvoiced F0=0 handling
        with torch.no_grad():
            pt_wav = wrapper(mel_t, f0_t).numpy()
        ort_wav = sess.run(["waveform"], {"mel": mel_t.numpy(), "f0": f0_t.numpy()})[0]
        assert ort_wav.shape == (1, T * hop_size), f"Unexpected shape {ort_wav.shape}"
        assert np.isfinite(ort_wav).all(), f"NaN/Inf in {name}"
        diff = np.abs(pt_wav - ort_wav)
        max_d, mean_d = float(diff.max()), float(diff.mean())
        max_err_all = max(max_err_all, max_d)
        print(f"|   [{name:20s}] shape={ort_wav.shape}  max_diff={max_d:.3e}  mean_diff={mean_d:.3e}")

    assert max_err_all < 1e-4, f"ONNX parity error too large: {max_err_all:.3e}"
    print(f"| PASS: All synthetic dynamic-length parity checks passed (worst max_diff={max_err_all:.3e})!")

    # Real validation audio parity check (optional)
    if val_index is not None and val_index.exists():
        first_npz = pathlib.Path(val_index.read_text(encoding="utf-8").strip().splitlines()[0])
        if first_npz.exists():
            d = np.load(first_npz)
            mel_np = d["mel"].astype(np.float32)[None, :, :]  # (1, T, 128)
            f0_np = d["f0"].astype(np.float32)[None, :]       # (1, T)
            with torch.no_grad():
                pt_real = wrapper(torch.from_numpy(mel_np), torch.from_numpy(f0_np)).numpy()
            ort_real = sess.run(["waveform"], {"mel": mel_np, "f0": f0_np})[0]
            r_diff = np.abs(pt_real - ort_real)
            print(
                f"|   [real_val_sample    ] T={mel_np.shape[1]} shape={ort_real.shape} "
                f"max_diff={r_diff.max():.3e}  mean_diff={r_diff.mean():.3e}"
            )

    # Benchmark ONNX Runtime CPU speed (5s audio = 430 frames)
    mel_5s = np.random.randn(1, 430, num_mels).astype(np.float32)
    f0_5s = np.full((1, 430), 330.0, dtype=np.float32)
    for _ in range(2):
        _ = sess.run(["waveform"], {"mel": mel_5s, "f0": f0_5s})
    t0 = time.perf_counter()
    runs = 5
    for _ in range(runs):
        _ = sess.run(["waveform"], {"mel": mel_5s, "f0": f0_5s})
    ort_ms = (time.perf_counter() - t0) / runs * 1000.0
    print(f"| ONNX Runtime CPU 5s latency: {ort_ms:.1f} ms (RTF={ort_ms/5000:.3f}, {5000/ort_ms:.2f}x real-time)")

    # Write vocoder.yaml matching OpenUtau DsVocoderConfig & official 2025.02 spec
    vocoder_yaml_text = (
        f'name: "{pkg_id}"\n'
        f'model: "{onnx_name}"\n'
        f'sample_rate: {int(cfg["sampling_rate"])}\n'
        f'hop_size: {int(cfg["hop_size"])}\n'
        f'win_size: {int(cfg["win_size"])}\n'
        f'fft_size: {int(cfg["n_fft"])}\n'
        f'num_mel_bins: {int(cfg["num_mels"])}\n'
        f'mel_fmin: {int(cfg["fmin"])}\n'
        f'mel_fmax: {int(cfg["fmax"])}\n'
        f'mel_base: e\n'
        f'mel_scale: slaney\n'
        f'pitch_controllable: {"true" if cfg.get("pc_aug", True) else "false"}\n'
        f'force_on_cpu: false\n'
    )
    oudep_yaml_text = (
        f'id: "{pkg_id}"\n'
        f'name: "{pkg_id}"\n'
        f'version: "{version}"\n'
        f"description: 'MoE-PC-NSF-HiFiGAN V1 (44.1k, hop512, 128bin, fine-tuned on Opencpop)'\n"
        f'class: PcNsfHifiGanVocoder\n'
    )

    mod_note_en = (
        "--- MODIFICATION NOTICE ---\n"
        "Modified & fine-tuned from OpenVPI pc_nsf_hifigan_44.1k_hop512_128bin_2025.02:\n"
        "1. Added 2 frame-level Acoustic-Guided MoE blocks (1 shared + 6 routed Top-2 experts) after conv_pre.\n"
        "2. Fine-tuned on Opencpop (5.23h) with pc_aug + volume_aug for 5000 steps.\n"
        "3. Exported with branch-free static Top-2 dispatch for OpenUtau ONNX Runtime compatibility.\n"
    )
    mod_note_zh = (
        "--- 修改说明 ---\n"
        "本模型基于 OpenVPI 官方 pc_nsf_hifigan_44.1k_hop512_128bin_2025.02 修改微调：\n"
        "1. 在 conv_pre 后插入 2 层帧级声学引导 MoE 模块（1 共享专家 + 6 路由专家 Top-2）。\n"
        "2. 在 Opencpop（5.23 小时）上仅开启 pc_aug + volume_aug 微调 5000 步。\n"
        "3. 推理采用无分支静态 Top-2 路由导出，完全兼容 OpenUtau ONNX Runtime 接口。\n"
    )
    notice_en, notice_zh = build_notice_files(
        official_oudep,
        mod_note_en,
        mod_note_zh,
    )

    # 1) Build drop-in dsvocoder/ folder (for per-voicebank instant testing)
    dsvocoder_dir = out_dir / "dsvocoder"
    dsvocoder_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, dsvocoder_dir / onnx_name)
    (dsvocoder_dir / "vocoder.yaml").write_text(vocoder_yaml_text, encoding="utf-8")
    (dsvocoder_dir / "NOTICE.txt").write_text(notice_en, encoding="utf-8")
    (dsvocoder_dir / "NOTICE.zh-CN.txt").write_text(notice_zh, encoding="utf-8")

    # 2) Build global .oudep package (drag-and-drop into OpenUtau window)
    oudep_path = out_dir / f"{pkg_id}.oudep"
    with zipfile.ZipFile(oudep_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("oudep.yaml", oudep_yaml_text)
        zf.writestr("vocoder.yaml", vocoder_yaml_text)
        zf.writestr("NOTICE.txt", notice_en)
        zf.writestr("NOTICE.zh-CN.txt", notice_zh)
        zf.write(onnx_path, arcname=onnx_name)

    # Remove standalone duplicate onnx at top level (kept inside dsvocoder/ and .oudep)
    onnx_path.unlink()

    print(f"| DONE! OpenUtau .oudep package : {oudep_path} ({oudep_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"| DONE! Drop-in dsvocoder dir   : {dsvocoder_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Export MoE-PC-NSF-HiFiGAN checkpoint to OpenUtau ONNX + vocoder.yaml + .oudep package."
    )
    parser.add_argument("--ckpt", type=pathlib.Path, default=pathlib.Path("../exported/moe_v1_step5000.ckpt"))
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("../exported/config.json"))
    parser.add_argument("--out_dir", type=pathlib.Path, default=pathlib.Path("../openutau_vocoder"))
    parser.add_argument("--pkg_id", type=str, default="moe_pc_nsf_hifigan_44.1k_hop512_128bin_v1")
    parser.add_argument("--version", type=str, default="1.0")
    parser.add_argument("--opset", type=int, default=15)
    parser.add_argument(
        "--official_oudep",
        type=pathlib.Path,
        default=None,
        help="Optional path to official OpenVPI .oudep archive to preserve full NOTICE files.",
    )
    parser.add_argument(
        "--val_index",
        type=pathlib.Path,
        default=None,
        help="Optional validation index file to run an additional real-audio parity check.",
    )
    args = parser.parse_args()
    export_onnx(
        ckpt_path=args.ckpt,
        config_path=args.config,
        out_dir=args.out_dir,
        pkg_id=args.pkg_id,
        version=args.version,
        opset=args.opset,
        official_oudep=args.official_oudep,
        val_index=args.val_index,
    )


if __name__ == "__main__":
    main()
