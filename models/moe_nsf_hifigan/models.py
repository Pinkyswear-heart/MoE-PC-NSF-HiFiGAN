from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import remove_weight_norm, weight_norm

from models.nsf_HiFigan.models import (
    AttrDict,
    LRELU_SLOPE,
    ResBlock1,
    ResBlock2,
    SourceModuleHnNSF,
    init_weights,
)
from .moe_layers import (
    AcousticGuidedMoEBlock,
    DynamicResBlock1,
    DynamicResBlock2,
    SourceRouterGate,
)


class MoEGenerator(nn.Module):
    """
    MoE-NSF-HiFiGAN / MoE-PC-NSF-HiFiGAN Generator.

    Key design features:
      - Keeps 100% parameter-name compatibility with OpenVPI's NSF-HiFiGAN / PC-NSF-HiFiGAN
        for ``conv_pre``, ``ups``, ``resblocks`` (static stages), ``conv_post``, ``m_source``,
        ``noise_convs``, and ``source_conv``.
      - V1 (``use_pre_moe=True``): Frame-level AcousticGuidedMoEBlock stack after ``conv_pre``.
      - V2 (``dynamic_conv_stages > 0``): Pitch-conditioned DynamicResBlock in the first
        ``dynamic_conv_stages`` low-sample-rate upsampling stages; high-sample-rate stages
        remain static for artifact-free audio and low RTF.
      - V3 (``use_source_gate=True``): Pitch/voiced-conditioned gating on NSF source injection.
      - Accumulates MoE auxiliary losses across multiple forward passes per step (required
        for PC-NSF-HiFiGAN's 4-pass ``pc_aug`` training).
    """

    def __init__(self, h):
        super().__init__()
        self.h = h
        self.num_kernels = len(h.resblock_kernel_sizes)
        self.num_upsamples = len(h.upsample_rates)
        self.mini_nsf = getattr(h, "mini_nsf", False)
        self.noise_sigma = getattr(h, "noise_sigma", 0.0)

        # MoE configuration knobs with sensible defaults
        self.use_pre_moe = getattr(h, "use_pre_moe", True)
        self.moe_num_layers = getattr(h, "moe_num_layers", 2)
        self.moe_num_experts = getattr(h, "moe_num_experts", 6)
        self.moe_top_k = getattr(h, "moe_top_k", 2)
        self.moe_shared_hidden = getattr(h, "moe_shared_hidden", h.upsample_initial_channel)
        self.moe_expert_hidden = getattr(h, "moe_expert_hidden", h.upsample_initial_channel)
        self.moe_kernel_size = getattr(h, "moe_kernel_size", 7)
        self.moe_init_scale = getattr(h, "moe_init_scale", 0.0)
        self.moe_guidance_dim = getattr(h, "moe_guidance_dim", 0)
        self.moe_guidance_dropout = getattr(h, "moe_guidance_dropout", 0.2)
        self.moe_context_dilation = getattr(h, "moe_context_dilation", 0)

        self.dynamic_conv_stages = getattr(h, "dynamic_conv_stages", 0)
        self.dynamic_num_experts = getattr(h, "dynamic_num_experts", 4)
        self.use_source_gate = getattr(h, "use_source_gate", False)

        # Harmonic excitation source (identical to OpenVPI Generator)
        if self.mini_nsf:
            self.source_sr = h.sampling_rate / int(np.prod(h.upsample_rates[2:]))
            self.upp = int(np.prod(h.upsample_rates[:2]))
        else:
            self.source_sr = h.sampling_rate
            self.upp = int(np.prod(h.upsample_rates))
            self.m_source = SourceModuleHnNSF(
                sampling_rate=h.sampling_rate,
                harmonic_num=8,
            )
            self.noise_convs = nn.ModuleList()

        self.conv_pre = weight_norm(
            Conv1d(h.num_mels, h.upsample_initial_channel, 7, 1, padding=3)
        )

        # V1: Frame-level Acoustic-Guided MoE blocks right after conv_pre
        self.pre_moe = nn.ModuleList()
        if self.use_pre_moe and self.moe_num_layers > 0:
            for _ in range(self.moe_num_layers):
                self.pre_moe.append(
                    AcousticGuidedMoEBlock(
                        dim=h.upsample_initial_channel,
                        shared_hidden=self.moe_shared_hidden,
                        expert_hidden=self.moe_expert_hidden,
                        num_experts=self.moe_num_experts,
                        top_k=self.moe_top_k,
                        kernel_size=self.moe_kernel_size,
                        init_scale=self.moe_init_scale,
                        guidance_dim=self.moe_guidance_dim,
                        guidance_dropout=self.moe_guidance_dropout,
                        context_dilation=self.moe_context_dilation,
                    )
                )

        # Upsampling + Static/Dynamic ResBlocks
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        self.resblock_is_dynamic: List[bool] = []
        self.source_gates = nn.ModuleDict()

        static_resblock_cls = ResBlock1 if h.resblock == "1" else ResBlock2
        dynamic_resblock_cls = DynamicResBlock1 if h.resblock == "1" else DynamicResBlock2

        ch = h.upsample_initial_channel
        cum_up = 1
        for i, (u, k) in enumerate(zip(h.upsample_rates, h.upsample_kernel_sizes)):
            ch //= 2
            cum_up *= u
            self.ups.append(
                weight_norm(ConvTranspose1d(2 * ch, ch, k, u, padding=(k - u) // 2))
            )

            use_dyn = i < self.dynamic_conv_stages
            # Chunk size roughly matches ~32 mel frames at this upsampling stage
            stage_chunk = max(256, 32 * cum_up)
            for rk, rd in zip(h.resblock_kernel_sizes, h.resblock_dilation_sizes):
                if use_dyn:
                    self.resblocks.append(
                        dynamic_resblock_cls(
                            h,
                            ch,
                            rk,
                            rd,
                            num_experts=self.dynamic_num_experts,
                            chunk_size=stage_chunk,
                        )
                    )
                else:
                    self.resblocks.append(static_resblock_cls(h, ch, rk, rd))
                self.resblock_is_dynamic.append(use_dyn)

            if not self.mini_nsf:
                if i + 1 < len(h.upsample_rates):
                    stride_f0 = int(np.prod(h.upsample_rates[i + 1 :]))
                    self.noise_convs.append(
                        Conv1d(
                            1,
                            ch,
                            kernel_size=stride_f0 * 2,
                            stride=stride_f0,
                            padding=stride_f0 // 2,
                        )
                    )
                else:
                    self.noise_convs.append(Conv1d(1, ch, kernel_size=1))
                if self.use_source_gate:
                    self.source_gates[str(i)] = SourceRouterGate(ch)
            elif i == 1:
                self.source_conv = Conv1d(1, ch, 1)
                self.source_conv.apply(init_weights)
                if self.use_source_gate:
                    self.source_gates[str(i)] = SourceRouterGate(ch)

        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

        # Runtime accumulators for MoE auxiliary losses (safe for multi-call pc_aug)
        self._acc_lb_losses: List[torch.Tensor] = []
        self._acc_z_losses: List[torch.Tensor] = []
        self._acc_smooth_losses: List[torch.Tensor] = []
        self._acc_entropies: List[torch.Tensor] = []
        self._last_router_probs: Optional[torch.Tensor] = None

    def reset_moe_stats(self) -> None:
        self._acc_lb_losses.clear()
        self._acc_z_losses.clear()
        self._acc_smooth_losses.clear()
        self._acc_entropies.clear()
        self._last_router_probs = None

    def pop_moe_aux_losses(self, device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
        if device is None:
            device = self.conv_pre.weight.device
        zero = torch.zeros((), device=device, dtype=torch.float32)
        if not self._acc_lb_losses:
            out = {
                "lb_loss": zero,
                "z_loss": zero,
                "smooth_loss": zero,
                "entropy": zero,
                "router_probs": self._last_router_probs,
            }
        else:
            out = {
                "lb_loss": torch.stack(self._acc_lb_losses).mean(),
                "z_loss": torch.stack(self._acc_z_losses).mean(),
                "smooth_loss": torch.stack(self._acc_smooth_losses).mean(),
                "entropy": torch.stack(self._acc_entropies).mean(),
                "router_probs": self._last_router_probs,
            }
        self.reset_moe_stats()
        return out

    def _record_aux(self, aux: Dict[str, torch.Tensor]) -> None:
        self._acc_lb_losses.append(aux["lb_loss"])
        self._acc_z_losses.append(aux["z_loss"])
        self._acc_smooth_losses.append(aux["smooth_loss"])
        self._acc_entropies.append(aux["entropy"])
        if "router_probs" in aux:
            self._last_router_probs = aux["router_probs"]

    def fastsinegen(self, f0: torch.Tensor) -> torch.Tensor:
        n = torch.arange(1, self.upp + 1, device=f0.device)
        s0 = f0.unsqueeze(-1) / self.source_sr
        ds0 = F.pad(s0[:, 1:, :] - s0[:, :-1, :], (0, 0, 0, 1))
        rad = s0 * n + 0.5 * ds0 * n * (n - 1) / self.upp
        rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        rad += F.pad(rad_acc[:, :-1, :], (0, 0, 1, 0))
        rad = rad.reshape(f0.shape[0], 1, -1)
        sines = torch.sin(2 * np.pi * rad)
        return sines

    def forward(
        self,
        x: torch.Tensor,
        f0: torch.Tensor,
        voiced: Optional[torch.Tensor] = None,
        guidance: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Mel-spectrogram (B, num_mels, T)
            f0: Fundamental frequency in Hz (B, T)
            voiced: Optional voiced mask (B, T) with 1.0 = voiced, 0.0 = unvoiced.
                    Kept optional so standard ``generator(mel, f0)`` inference works seamlessly.
            guidance: Optional Renderer Guidance G-Buffer (B, T, moe_guidance_dim).
        """
        if self.mini_nsf:
            har_source = self.fastsinegen(f0)
        else:
            har_source = self.m_source(f0, self.upp).transpose(1, 2)

        x = self.conv_pre(x)
        if self.noise_sigma is not None and self.noise_sigma > 0:
            x = x + self.noise_sigma * torch.randn_like(x)

        # v1.0 / v1.1-Guided: Frame-level Acoustic / Renderer-Guided MoE
        in_onnx = torch.onnx.is_in_onnx_export()
        for moe_block in self.pre_moe:
            x, aux = moe_block(x, f0, voiced=voiced, guidance=guidance)
            if not in_onnx:
                self._record_aux(aux)

        # Upsampling + NSF Source Injection + Static/Dynamic MRF ResBlocks
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)

            if not self.mini_nsf:
                x_source = self.noise_convs[i](har_source)
                if self.use_source_gate and str(i) in self.source_gates:
                    x_source = self.source_gates[str(i)](x_source, f0, voiced=voiced)
                x = x + x_source
            elif i == 1:
                x_source = self.source_conv(har_source)
                if self.use_source_gate and str(i) in self.source_gates:
                    x_source = self.source_gates[str(i)](x_source, f0, voiced=voiced)
                x = x + x_source

            xs = None
            for j in range(self.num_kernels):
                idx = i * self.num_kernels + j
                block = self.resblocks[idx]
                if self.resblock_is_dynamic[idx]:
                    xb, aux = block(x, f0, voiced=voiced)
                    if not in_onnx:
                        self._record_aux(aux)
                else:
                    xb = block(x)
                xs = xb if xs is None else xs + xb
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def remove_weight_norm(self) -> None:
        print("Removing weight norm...")
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)


def _reconstruct_weight_norm(state_dict: Dict[str, torch.Tensor], prefix: str) -> Optional[torch.Tensor]:
    """Reconstruct effective weight from weight_norm (weight_g, weight_v) or plain weight."""
    w_key = f"{prefix}.weight"
    g_key = f"{prefix}.weight_g"
    v_key = f"{prefix}.weight_v"
    if g_key in state_dict and v_key in state_dict:
        g = state_dict[g_key]
        v = state_dict[v_key]
        # PyTorch weight_norm dim=0 normalization
        norm_v = torch.norm(v.reshape(v.shape[0], -1), dim=1).reshape(g.shape)
        return g * (v / (norm_v + 1e-12))
    if w_key in state_dict:
        return state_dict[w_key]
    return None


@torch.no_grad()
def load_pretrained_with_upcycling(
    generator: MoEGenerator,
    gen_state_dict: Dict[str, torch.Tensor],
    noise_std: float = 1e-4,
) -> Tuple[List[str], List[str]]:
    """
    Load a pretrained NSF-HiFiGAN / PC-NSF-HiFiGAN generator state_dict into MoEGenerator.
    Automatically upcycles static ResBlock conv weights into DynamicResBlock expert kernels
    when ``dynamic_conv_stages > 0``.
    """
    target_sd = generator.state_dict()
    loadable = {}

    for k, v in gen_state_dict.items():
        if k in target_sd and target_sd[k].shape == v.shape:
            loadable[k] = v

    missing, unexpected = generator.load_state_dict(loadable, strict=False)

    # Upcycle static ResBlock conv weights into V2 DynamicResBlock experts if applicable
    upcycled_count = 0
    for idx, is_dyn in enumerate(generator.resblock_is_dynamic):
        if not is_dyn:
            continue
        block = generator.resblocks[idx]
        if isinstance(block, DynamicResBlock1):
            conv_groups = [("convs1", block.convs1), ("convs2", block.convs2)]
        elif isinstance(block, DynamicResBlock2):
            conv_groups = [("convs", block.convs)]
        else:
            continue

        for grp_name, conv_list in conv_groups:
            for c_idx, dyn_conv in enumerate(conv_list):
                src_prefix = f"resblocks.{idx}.{grp_name}.{c_idx}"
                w = _reconstruct_weight_norm(gen_state_dict, src_prefix)
                b = gen_state_dict.get(f"{src_prefix}.bias", None)
                if w is not None and w.shape == dyn_conv.weight.shape[1:]:
                    dyn_conv.weight.copy_(
                        w.to(dyn_conv.weight.device, dyn_conv.weight.dtype)
                        .unsqueeze(0)
                        .expand_as(dyn_conv.weight)
                        + torch.randn_like(dyn_conv.weight) * noise_std
                    )
                    if b is not None and b.shape == dyn_conv.bias.shape[1:]:
                        dyn_conv.bias.copy_(
                            b.to(dyn_conv.bias.device, dyn_conv.bias.dtype)
                            .unsqueeze(0)
                            .expand_as(dyn_conv.bias)
                        )
                    upcycled_count += 1

    if upcycled_count > 0:
        print(f"| Upcycled {upcycled_count} static ResBlock convs into DynamicConv experts.")

    return list(missing), list(unexpected)
