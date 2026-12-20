"""
MoE-NSF-HiFiGAN / MoE-PC-NSF-HiFiGAN 综合验证测试：
  1. V1 Pre-MoE 前向/反向/梯度与辅助损失检查
  2. Zero-Init 预训练权重无损热启等价性检查（对比原版 Generator）
  3. V1 + V2 DynamicConv + V3 SourceGate Upcycling 及长音频分块推理检查
  4. 完整 MoE_nsf_HiFigan Lightning Task（含 pc_aug=False 与 pc_aug=True）在 CUDA 上的显存与训练步冒烟测试
  5. train.py 中 get_strategy 在 Lightning 2.6+ 下的兼容性检查
"""

import pathlib
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import lightning.pytorch as pl

from models.moe_nsf_hifigan import MoEGenerator, load_pretrained_with_upcycling
from models.nsf_HiFigan.models import AttrDict, Generator
from training.moe_nsf_hifigan_task import MoE_nsf_HiFigan
from utils.config_utils import read_full_config
from utils.training_utils import get_strategy


def make_base_h(**overrides):
    cfg = dict(
        sampling_rate=44100,
        num_mels=128,
        hop_size=512,
        mini_nsf=True,
        noise_sigma=0.0,
        upsample_rates=[8, 8, 2, 2, 2],
        upsample_kernel_sizes=[16, 16, 4, 4, 4],
        upsample_initial_channel=512,
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        resblock="1",
    )
    cfg.update(overrides)
    return AttrDict(cfg)


def make_dummy_batch(batch_size: int, frames: int, device: torch.device):
    mel = torch.randn(batch_size, 128, frames, device=device)
    # Mix low, mid, high singing pitches + unvoiced spans
    t = torch.linspace(0, 1, frames, device=device)
    f0_base = 110.0 + 700.0 * (0.5 + 0.5 * torch.sin(2 * np.pi * t))
    f0 = f0_base.unsqueeze(0).repeat(batch_size, 1)
    voiced = torch.ones(batch_size, frames, device=device)
    voiced[:, : max(2, frames // 8)] = 0.0
    voiced[:, -max(2, frames // 8) :] = 0.0
    audio = torch.randn(batch_size, 1, frames * 512, device=device) * 0.2
    return {"mel": mel, "f0": f0, "voiced": voiced, "audio": audio}


def test_v1_forward_backward(device: torch.device):
    print("\n[Test 1] V1 Pre-MoE forward/backward & aux losses...")
    h = make_base_h(
        use_pre_moe=True,
        moe_num_layers=2,
        moe_num_experts=6,
        moe_top_k=2,
        moe_init_scale=0.05,
        dynamic_conv_stages=0,
    )
    gen = MoEGenerator(h).to(device)
    batch = make_dummy_batch(batch_size=2, frames=32, device=device)

    gen.reset_moe_stats()
    wav = gen(batch["mel"], batch["f0"], voiced=batch["voiced"])
    aux = gen.pop_moe_aux_losses(device=device)

    assert wav.shape == (2, 1, 32 * 512), f"Unexpected wav shape: {wav.shape}"
    assert torch.isfinite(wav).all(), "NaN/Inf in output waveform"
    assert aux["router_probs"] is not None and aux["router_probs"].shape == (2, 32, 6)

    loss = wav.abs().mean() + 0.01 * aux["lb_loss"] + 0.001 * aux["z_loss"] + 0.005 * aux["smooth_loss"]
    loss.backward()

    router_grads = [b.router.weight.grad for b in gen.pre_moe]
    assert all(g is not None and g.abs().sum() > 0 for g in router_grads), "Router did not receive gradients"
    shared_grads = [b.shared_expert.fc1.weight.grad for b in gen.pre_moe]
    assert all(g is not None and g.abs().sum() > 0 for g in shared_grads), "Shared expert missing gradients"

    total_params = sum(p.numel() for p in gen.parameters()) / 1e6
    print(
        f"  PASS | params={total_params:.2f}M, lb={aux['lb_loss'].item():.4f}, "
        f"z={aux['z_loss'].item():.4f}, smooth={aux['smooth_loss'].item():.6f}, "
        f"entropy={aux['entropy'].item():.4f}"
    )


def test_zero_init_equivalence(device: torch.device):
    print("\n[Test 2] Zero-Init residual lossless equivalence with baseline NSF-HiFiGAN...")
    torch.manual_seed(42)
    base_h = make_base_h()
    base_gen = Generator(base_h).to(device).eval()

    moe_h = make_base_h(
        use_pre_moe=True,
        moe_num_layers=2,
        moe_num_experts=6,
        moe_top_k=2,
        moe_init_scale=0.0,
        dynamic_conv_stages=0,
        use_source_gate=True,
    )
    moe_gen = MoEGenerator(moe_h).to(device).eval()
    load_pretrained_with_upcycling(moe_gen, base_gen.state_dict())

    batch = make_dummy_batch(batch_size=2, frames=32, device=device)
    with torch.no_grad():
        y_base = base_gen(batch["mel"], batch["f0"])
        y_moe = moe_gen(batch["mel"], batch["f0"], voiced=batch["voiced"])
        max_diff = (y_base - y_moe).abs().max().item()

    assert max_diff < 1e-5, f"Expected lossless zero-init start, got max_diff={max_diff}"
    print(f"  PASS | max_abs_diff={max_diff:.2e} (< 1e-5)")


def test_v2_dynamic_conv_and_long_inference(device: torch.device):
    print("\n[Test 3] V1+V2 DynamicConv + Upcycling + long-audio chunked inference...")
    torch.manual_seed(7)
    base_gen = Generator(make_base_h()).to(device).eval()

    moe_h = make_base_h(
        use_pre_moe=True,
        moe_num_layers=2,
        moe_num_experts=4,
        moe_top_k=2,
        moe_init_scale=0.0,
        dynamic_conv_stages=2,
        dynamic_num_experts=4,
        use_source_gate=True,
    )
    moe_gen = MoEGenerator(moe_h).to(device)
    load_pretrained_with_upcycling(moe_gen, base_gen.state_dict(), noise_std=0.0)

    # Check equivalence right after noise-free upcycling
    moe_gen.eval()
    batch_short = make_dummy_batch(batch_size=2, frames=32, device=device)
    with torch.no_grad():
        y_base = base_gen(batch_short["mel"], batch_short["f0"])
        y_moe = moe_gen(batch_short["mel"], batch_short["f0"], voiced=batch_short["voiced"])
        max_diff = (y_base - y_moe).abs().max().item()
    assert max_diff < 2e-4, f"V2 upcycling mismatch too large: {max_diff}"

    # Check long inference (> chunk_size)
    batch_long = make_dummy_batch(batch_size=1, frames=150, device=device)
    with torch.no_grad():
        y_long = moe_gen(batch_long["mel"], batch_long["f0"])  # also verify voiced=None compatibility
    assert y_long.shape == (1, 1, 150 * 512) and torch.isfinite(y_long).all()

    # Check backward through dynamic conv routers & expert weights
    moe_gen.train()
    moe_gen.reset_moe_stats()
    y_train = moe_gen(batch_short["mel"], batch_short["f0"], voiced=batch_short["voiced"])
    aux = moe_gen.pop_moe_aux_losses(device=device)
    (y_train.abs().mean() + 0.01 * aux["lb_loss"]).backward()
    dyn_conv = moe_gen.resblocks[0].convs1[0]
    assert dyn_conv.weight.grad is not None and dyn_conv.weight.grad.abs().sum() > 0
    assert dyn_conv.router[-1].weight.grad is not None
    print(f"  PASS | upcycle_diff={max_diff:.2e}, long_wav_shape={tuple(y_long.shape)}, dyn_grad=OK")


def test_lightning_task_and_vram(device: torch.device):
    print("\n[Test 4] Full MoE_nsf_HiFigan Lightning task smoke test & VRAM profile...")
    for cfg_name in ["configs/moe_nsf_hifigan.yaml", "configs/moe_ft_pc_nsf_hifigan.yaml"]:
        cfg = read_full_config(REPO_ROOT / cfg_name)
        cfg["finetune_enabled"] = False
        cfg["moe_aux_warmup_steps"] = 0

        # Test get_strategy compatibility with installed Lightning version
        strat = get_strategy(
            cfg["pl_trainer_devices"],
            cfg["pl_trainer_num_nodes"],
            cfg["pl_trainer_accelerator"],
            cfg["pl_trainer_strategy"],
            cfg["pl_trainer_precision"],
        )
        assert strat is not None

        task = MoE_nsf_HiFigan(cfg).to(device)
        task.build_model()
        task.build_losses_and_metrics()
        task.to(device)

        # Attach minimal dummy trainer/optimizers to exercise _training_step & _validation_step
        opt_g, opt_d = task.configure_optimizers()
        task.optimizers = lambda: (opt_g, opt_d)
        task.manual_backward = lambda loss: loss.backward()
        task.clip_gradients = lambda opt, gradient_clip_val=None, gradient_clip_algorithm="norm": torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"] if p.grad is not None],
            gradient_clip_val,
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        batch = make_dummy_batch(
            batch_size=cfg["batch_size"],
            frames=cfg["crop_mel_frames"],
            device=device,
        )
        log_dict = task._training_step(batch, batch_idx=0)
        assert "aux_mel_loss" in log_dict and "moe_lb_loss" in log_dict

        # Validation step with batch_size=1
        val_batch = make_dummy_batch(batch_size=1, frames=80, device=device)
        val_losses, weight = task._validation_step(val_batch, batch_idx=0)
        assert "stft_loss" in val_losses and "moe_entropy" not in val_losses
        assert weight == 1

        peak_gb = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        print(
            f"  PASS | {cfg_name} (bs={cfg['batch_size']}, frames={cfg['crop_mel_frames']}, "
            f"pc_aug={cfg['pc_aug']}) | peak_VRAM={peak_gb:.2f} GB | strategy={type(strat).__name__}"
        )


def test_v1_1_renderer_guided_gbuffer(device: torch.device):
    print("\n[Test 5] Renderer-Guided MoE v1.1 (Path B G-Buffer + UTAU degradation + parity)...")
    from models.moe_nsf_hifigan import GUIDANCE_DIM, apply_utau_degradation_np
    import numpy as np

    h_v1 = make_base_h(use_pre_moe=True, moe_init_scale=0.05)
    h_v2 = make_base_h(
        use_pre_moe=True,
        moe_init_scale=0.05,
        moe_guidance_dim=GUIDANCE_DIM,
        moe_guidance_dropout=0.0,
        moe_context_dilation=3,
    )
    g1 = MoEGenerator(h_v1).to(device).eval()
    g2 = MoEGenerator(h_v2).to(device).eval()
    missing, unexpected = load_pretrained_with_upcycling(g2, g1.state_dict())
    assert len(unexpected) == 0 and len(missing) > 0

    batch = make_dummy_batch(batch_size=2, frames=48, device=device)
    guid = torch.randn(2, 48, GUIDANCE_DIM, device=device)
    with torch.no_grad():
        y1 = g1(batch["mel"], batch["f0"], voiced=batch["voiced"])
        y2 = g2(batch["mel"], batch["f0"], voiced=batch["voiced"], guidance=guid)
    init_diff = (y1 - y2).abs().max().item()
    assert init_diff < 1e-6, f"V1->V2 Zero-Init warm-start mismatch: {init_diff}"

    # Activate guidance weights and check static vs sparse parity + gradients
    for blk in g2.pre_moe:
        blk.router_guidance.weight.data.normal_(0, 0.05)
        blk.guidance_film.weight.data.normal_(0, 0.05)
        blk.guidance_gamma.weight.data.normal_(0, 0.05)
        blk.guidance_context_gate.weight.data.normal_(0, 0.05)
        blk.context_gamma.data.fill_(0.05)
    g2.train()
    y_sp = g2(batch["mel"], batch["f0"], voiced=batch["voiced"], guidance=guid)
    y_sp.pow(2).mean().backward()
    assert g2.pre_moe[0].router_guidance.weight.grad.abs().sum() > 0
    assert g2.pre_moe[0].guidance_film.weight.grad.abs().sum() > 0
    assert g2.pre_moe[0].guidance_gamma.weight.grad.abs().sum() > 0
    assert g2.pre_moe[0].guidance_context_gate.weight.grad.abs().sum() > 0
    assert g2.pre_moe[0].context_gamma.grad.abs().sum() > 0

    with torch.no_grad():
        g2.train()
        y_a = g2(batch["mel"], batch["f0"], voiced=batch["voiced"], guidance=guid)
        g2.eval()
        y_b = g2(batch["mel"], batch["f0"], voiced=batch["voiced"], guidance=guid)
    parity = (y_a - y_b).abs().max().item()
    assert parity < 1e-4, f"V2 static/sparse parity failed: {parity}"

    # Verify UTAU synthetic degradation generates valid non-zero stretch & boundary guidance
    mel_np = np.random.randn(128, 48).astype(np.float32) * 2.0 - 4.0
    f0_np = np.full(48, 330.0, dtype=np.float32)
    v_np = np.ones(48, dtype=np.float32)
    mel_deg, g_deg = apply_utau_degradation_np(mel_np, f0_np, v_np, prob=1.0, stretch_prob=1.0, splice_prob=1.0)
    assert mel_deg.shape == (128, 48) and g_deg.shape == (48, GUIDANCE_DIM)
    assert g_deg[:, 2].max() > 0.1 and g_deg[:, 3].max() > 0.5
    print(f"  PASS | v1.0->v1.1_diff={init_diff:.2e}, static_parity={parity:.2e}, utau_deg=OK")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running MoE-NSF-HiFiGAN verification suite on device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    test_v1_forward_backward(device)
    test_zero_init_equivalence(device)
    test_v2_dynamic_conv_and_long_inference(device)
    test_lightning_task_and_vram(device)
    test_v1_1_renderer_guided_gbuffer(device)
    print("\nALL TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
