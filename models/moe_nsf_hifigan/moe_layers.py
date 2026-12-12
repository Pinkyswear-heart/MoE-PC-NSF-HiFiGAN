import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LRELU_SLOPE = 0.1


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def extract_pitch_cond(
    f0: torch.Tensor,
    target_len: int,
    voiced: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract normalized log-F0 and voiced mask aligned to ``target_len``.

    Args:
        f0: (B, T_f0) or (B, 1, T_f0) in Hz.
        target_len: Target temporal length.
        voiced: Optional (B, T_f0) or (B, 1, T_f0) mask where 1.0 = voiced, 0.0 = unvoiced.
                If None, inferred via ``(f0 > 1.0)``.
    Returns:
        log_f0: (B, 1, target_len) normalized around A4=440Hz, zeroed on unvoiced frames.
        voiced: (B, 1, target_len) float mask in {0.0, 1.0}.
    """
    if f0.dim() == 2:
        f0 = f0.unsqueeze(1)
    f0 = f0.float()

    if voiced is None:
        v = (f0 > 1.0).float()
    else:
        if voiced.dim() == 2:
            voiced = voiced.unsqueeze(1)
        v = voiced.float()

    if f0.shape[-1] != target_len:
        f0 = F.interpolate(f0, size=target_len, mode="nearest")
    if v.shape[-1] != target_len:
        v = F.interpolate(v, size=target_len, mode="nearest")

    log_f0 = torch.log2(torch.clamp(f0, min=1.0) / 440.0) * v
    return log_f0, v


class ExpertFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class AcousticGuidedMoEBlock(nn.Module):
    """
    Frame-level Acoustic-Guided Mixture-of-Experts ConvNeXt block (V1).

    Placed after ``conv_pre`` (mel frame rate ~86 Hz) and before the first upsampling layer.
    Uses 1 always-active Shared Expert + N Routed Experts (Top-K) guided by [h_t, log_f0, voiced].
    Supports zero-init residual scaling (``init_scale=0.0``) for lossless pretrained fine-tuning.
    """

    def __init__(
        self,
        dim: int = 512,
        shared_hidden: int = 512,
        expert_hidden: int = 512,
        num_experts: int = 6,
        top_k: int = 2,
        kernel_size: int = 7,
        init_scale: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)

        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm = nn.LayerNorm(dim)

        # Router receives hidden frame state + normalized log-F0 + voiced mask
        self.router = nn.Linear(dim + 2, num_experts)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.router.bias)

        self.shared_expert = ExpertFFN(dim, shared_hidden)
        self.experts = nn.ModuleList(
            [ExpertFFN(dim, expert_hidden) for _ in range(num_experts)]
        )
        self.gamma = nn.Parameter(torch.full((dim,), float(init_scale)))
        self.force_static_dispatch: bool = False

    def _forward_routed_static(
        self,
        h: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Branch-free Top-K expert evaluation mathematically equivalent to sparse index_add_.
        Avoids GPU-CPU sync (nonzero/any) and ScatterND, making it ONNX/DirectML-friendly
        and faster for single-utterance inference at mel frame rate (~86 Hz).
        """
        B, T, _ = h.shape
        e_ids = torch.arange(self.num_experts, device=h.device, dtype=topk_idx.dtype)
        match = (topk_idx.unsqueeze(-1) == e_ids).to(dtype=topk_weights.dtype)  # (B, T, K, E)
        gate = (match * topk_weights.unsqueeze(-1)).sum(dim=-2).to(dtype=h.dtype)  # (B, T, E)

        # Fused two-GEMM algebra:
        #   sum_e g_e * (h1_e @ W2_e^T + b2_e)
        # = concat_e(g_e * h1_e) @ concat_e(W2_e)^T + gate @ stack_e(b2_e)
        w1 = torch.cat([exp.fc1.weight for exp in self.experts], dim=0)  # (E*H, C)
        b1 = torch.cat([exp.fc1.bias for exp in self.experts], dim=0)  # (E*H,)
        h1 = F.gelu(F.linear(h, w1, b1))  # (B, T, E*H)
        h1 = h1.view(B, T, self.num_experts, -1) * gate.unsqueeze(-1)  # (B, T, E, H)
        h1 = h1.reshape(B, T, -1)  # (B, T, E*H)

        w2 = torch.cat([exp.fc2.weight for exp in self.experts], dim=1)  # (C, E*H)
        b2 = torch.stack([exp.fc2.bias for exp in self.experts], dim=0)  # (E, C)
        return F.linear(h1, w2) + torch.matmul(gate, b2)

    def forward(
        self,
        x: torch.Tensor,
        f0: torch.Tensor,
        voiced: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            x: (B, C, T)
            f0: (B, T) or (B, 1, T)
            voiced: Optional (B, T) or (B, 1, T), 1.0 = voiced, 0.0 = unvoiced
        """
        B, C, T = x.shape
        log_f0, v = extract_pitch_cond(f0, T, voiced=voiced)
        log_f0 = log_f0.to(dtype=x.dtype)
        v = v.to(dtype=x.dtype)

        h = self.dwconv(x).transpose(1, 2)  # (B, T, C)
        h = self.norm(h)

        # 1. Acoustic-guided routing
        router_in = torch.cat([h, log_f0.transpose(1, 2), v.transpose(1, 2)], dim=-1)
        logits = self.router(router_in)  # (B, T, E)
        probs = F.softmax(logits.float(), dim=-1)  # compute routing in fp32 for stability

        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-6)

        # 2. Shared + Routed experts
        shared_out = self.shared_expert(h)
        in_onnx = torch.onnx.is_in_onnx_export()
        if in_onnx or self.force_static_dispatch or not self.training:
            routed_out = self._forward_routed_static(h, topk_idx, topk_weights)
        else:
            flat_h = h.reshape(-1, C)
            flat_routed = torch.zeros_like(flat_h)

            for e in range(self.num_experts):
                mask_e = topk_idx == e  # (B, T, K)
                if not mask_e.any():
                    continue
                token_mask = mask_e.any(dim=-1).reshape(-1)  # (B*T,)
                idx_e = token_mask.nonzero(as_tuple=False).squeeze(-1)
                w_e = (
                    (topk_weights * mask_e.float())
                    .sum(dim=-1)
                    .reshape(-1)[idx_e]
                    .unsqueeze(-1)
                    .to(dtype=flat_h.dtype)
                )
                y_e = (self.experts[e](flat_h[idx_e]) * w_e).to(dtype=flat_routed.dtype)
                flat_routed.index_add_(0, idx_e, y_e)

            routed_out = flat_routed.view(B, T, C)

        scale = self.gamma.to(dtype=x.dtype)
        out = x + (scale * (shared_out + routed_out)).transpose(1, 2)

        if in_onnx:
            return out, {}

        # 3. Auxiliary losses (in fp32)
        hits = F.one_hot(topk_idx, self.num_experts).float().sum(dim=-2)  # (B, T, E)
        f_i = hits.mean(dim=(0, 1)) / float(self.top_k)
        p_i = probs.mean(dim=(0, 1))
        lb_loss = float(self.num_experts) * (f_i * p_i).sum()

        z_loss = torch.logsumexp(logits.float(), dim=-1).pow(2).mean()

        if T > 1:
            v_fp32 = v.float()
            uv_pair = v_fp32[:, 0, 1:] * v_fp32[:, 0, :-1]  # (B, T-1)
            diff_sq = (probs[:, 1:, :] - probs[:, :-1, :]).pow(2).sum(dim=-1)
            smooth_loss = (diff_sq * uv_pair).sum() / (uv_pair.sum() + 1e-6)
        else:
            smooth_loss = probs.new_zeros(())

        # Normalized routing entropy in [0, 1] for monitoring expert utilization
        ent = -(p_i * torch.log(p_i.clamp(min=1e-8))).sum()
        norm_entropy = ent / math.log(max(self.num_experts, 2))

        aux = {
            "lb_loss": lb_loss,
            "z_loss": z_loss,
            "smooth_loss": smooth_loss,
            "entropy": norm_entropy.detach(),
            "router_probs": probs.detach(),
        }
        return out, aux


class PitchConditionedDynamicConv1d(nn.Module):
    """
    CondConv / Dynamic Convolution 1D with Pitch & Voiced Conditioning (V2).

    Maintains K expert convolution kernels and computes a soft mixture conditioned on
    [pooled_x, pooled_log_f0, pooled_voiced], then executes a single grouped Conv1d.
    For long inference audio, automatically runs chunked context-padded convolution to
    match training receptive timescale without boundary clicks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        num_experts: int = 4,
        chunk_size: int = 2048,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = get_padding(kernel_size, dilation)
        self.num_experts = num_experts
        self.chunk_size = chunk_size
        self.temperature = temperature

        self.weight = nn.Parameter(
            torch.empty(num_experts, out_channels, in_channels, kernel_size)
        )
        self.bias = nn.Parameter(torch.empty(num_experts, out_channels))
        nn.init.normal_(self.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.bias, mean=0.0, std=0.01)

        router_hidden = max(32, min(128, in_channels // 4))
        self.router = nn.Sequential(
            nn.Linear(in_channels + 2, router_hidden),
            nn.GELU(),
            nn.Linear(router_hidden, num_experts),
        )
        # Initialize last router layer to zero so initial mixture is uniform (1/K)
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

    @torch.no_grad()
    def init_from_static_conv(self, conv: nn.Conv1d, noise_std: float = 1e-4) -> None:
        """Upcycle weights from a pretrained static (or weight_norm) Conv1d layer."""
        w = conv.weight.detach()
        b = conv.bias.detach() if conv.bias is not None else torch.zeros(self.out_channels, device=w.device)
        assert w.shape == self.weight.shape[1:], f"Shape mismatch: {w.shape} vs {self.weight.shape[1:]}"
        self.weight.copy_(w.unsqueeze(0).expand_as(self.weight) + torch.randn_like(self.weight) * noise_std)
        self.bias.copy_(b.unsqueeze(0).expand_as(self.bias))

    def _conv_chunk(
        self,
        x_chunk: torch.Tensor,
        x_padded_chunk: torch.Tensor,
        log_f0_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C_in, _ = x_chunk.shape
        cond = torch.cat(
            [
                x_chunk.mean(dim=-1),
                log_f0_chunk.mean(dim=-1),
                v_chunk.mean(dim=-1),
            ],
            dim=-1,
        )  # (B, C_in + 2)
        logits = self.router(cond)  # (B, K)
        alpha = F.softmax(logits.float() / self.temperature, dim=-1).to(dtype=x_chunk.dtype)

        # Mix expert kernels per batch element: (B, C_out, C_in, K_s)
        agg_weight = torch.einsum("bk,koil->boil", alpha, self.weight).reshape(
            B * self.out_channels, self.in_channels, self.kernel_size
        )
        agg_bias = torch.einsum("bk,ko->bo", alpha, self.bias).reshape(B * self.out_channels)

        x_grouped = x_padded_chunk.reshape(1, B * C_in, -1)
        y = F.conv1d(
            x_grouped,
            agg_weight,
            bias=agg_bias,
            stride=1,
            padding=0,
            dilation=self.dilation,
            groups=B,
        )
        y = y.reshape(B, self.out_channels, -1)
        return y, alpha.float(), logits.float()

    def forward(
        self,
        x: torch.Tensor,
        f0: torch.Tensor,
        voiced: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, C, T = x.shape
        log_f0, v = extract_pitch_cond(f0, T, voiced=voiced)
        log_f0 = log_f0.to(dtype=x.dtype)
        v = v.to(dtype=x.dtype)

        x_pad = F.pad(x, (self.padding, self.padding))

        if T <= self.chunk_size or self.training:
            y, alpha, logits = self._conv_chunk(x, x_pad, log_f0, v)
            alphas = [alpha]
            logits_list = [logits]
        else:
            outs = []
            alphas = []
            logits_list = []
            for start in range(0, T, self.chunk_size):
                end = min(start + self.chunk_size, T)
                x_c = x[:, :, start:end]
                x_p = x_pad[:, :, start : end + 2 * self.padding]
                lf_c = log_f0[:, :, start:end]
                v_c = v[:, :, start:end]
                y_c, a_c, l_c = self._conv_chunk(x_c, x_p, lf_c, v_c)
                outs.append(y_c)
                alphas.append(a_c)
                logits_list.append(l_c)
            y = torch.cat(outs, dim=-1)

        all_alpha = torch.cat(alphas, dim=0)
        all_logits = torch.cat(logits_list, dim=0)
        p_i = all_alpha.mean(dim=0)
        # Soft load balancing pushes average expert probability toward uniform 1/K
        lb_loss = float(self.num_experts) * (p_i * p_i).sum()
        z_loss = torch.logsumexp(all_logits, dim=-1).pow(2).mean()
        ent = -(p_i * torch.log(p_i.clamp(min=1e-8))).sum() / math.log(max(self.num_experts, 2))

        return y, {
            "lb_loss": lb_loss,
            "z_loss": z_loss,
            "smooth_loss": all_alpha.new_zeros(()),
            "entropy": ent.detach(),
        }


class DynamicResBlock1(nn.Module):
    """Drop-in V2 replacement for HiFi-GAN ResBlock1 using PitchConditionedDynamicConv1d."""

    def __init__(
        self,
        h,
        channels: int,
        kernel_size: int = 3,
        dilation: Tuple[int, int, int] = (1, 3, 5),
        num_experts: int = 4,
        chunk_size: int = 2048,
    ):
        super().__init__()
        self.h = h
        self.convs1 = nn.ModuleList(
            [
                PitchConditionedDynamicConv1d(
                    channels, channels, kernel_size, dilation=d,
                    num_experts=num_experts, chunk_size=chunk_size,
                )
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                PitchConditionedDynamicConv1d(
                    channels, channels, kernel_size, dilation=1,
                    num_experts=num_experts, chunk_size=chunk_size,
                )
                for _ in dilation
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        f0: torch.Tensor,
        voiced: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        lb_sum = x.new_zeros((), dtype=torch.float32)
        z_sum = x.new_zeros((), dtype=torch.float32)
        ent_sum = x.new_zeros((), dtype=torch.float32)
        count = 0

        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt, aux1 = c1(xt, f0, voiced=voiced)
            xt = F.leaky_relu(xt, LRELU_SLOPE, True)
            xt, aux2 = c2(xt, f0, voiced=voiced)
            x = xt + x
            lb_sum = lb_sum + aux1["lb_loss"] + aux2["lb_loss"]
            z_sum = z_sum + aux1["z_loss"] + aux2["z_loss"]
            ent_sum = ent_sum + aux1["entropy"] + aux2["entropy"]
            count += 2

        return x, {
            "lb_loss": lb_sum / count,
            "z_loss": z_sum / count,
            "smooth_loss": x.new_zeros((), dtype=torch.float32),
            "entropy": (ent_sum / count).detach(),
        }

    def remove_weight_norm(self):
        # DynamicConv1d does not wrap weights with weight_norm
        pass


class DynamicResBlock2(nn.Module):
    """Drop-in V2 replacement for HiFi-GAN ResBlock2 using PitchConditionedDynamicConv1d."""

    def __init__(
        self,
        h,
        channels: int,
        kernel_size: int = 3,
        dilation: Tuple[int, int] = (1, 3),
        num_experts: int = 4,
        chunk_size: int = 2048,
    ):
        super().__init__()
        self.h = h
        self.convs = nn.ModuleList(
            [
                PitchConditionedDynamicConv1d(
                    channels, channels, kernel_size, dilation=d,
                    num_experts=num_experts, chunk_size=chunk_size,
                )
                for d in dilation
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        f0: torch.Tensor,
        voiced: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        lb_sum = x.new_zeros((), dtype=torch.float32)
        z_sum = x.new_zeros((), dtype=torch.float32)
        ent_sum = x.new_zeros((), dtype=torch.float32)
        count = 0

        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt, aux = c(xt, f0, voiced=voiced)
            x = xt + x
            lb_sum = lb_sum + aux["lb_loss"]
            z_sum = z_sum + aux["z_loss"]
            ent_sum = ent_sum + aux["entropy"]
            count += 1

        return x, {
            "lb_loss": lb_sum / count,
            "z_loss": z_sum / count,
            "smooth_loss": x.new_zeros((), dtype=torch.float32),
            "entropy": (ent_sum / count).detach(),
        }

    def remove_weight_norm(self):
        pass


class SourceRouterGate(nn.Module):
    """
    Optional V3 pitch/voiced-conditioned channel gate for NSF harmonic source injection.
    Zero-initialized so initial gate multiplier equals 1.0 (lossless pretrained start).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, max(16, channels // 8), kernel_size=1),
            nn.GELU(),
            nn.Conv1d(max(16, channels // 8), channels, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        x_source: torch.Tensor,
        f0: torch.Tensor,
        voiced: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        T = x_source.shape[-1]
        log_f0, v = extract_pitch_cond(f0, T, voiced=voiced)
        cond = torch.cat([log_f0, v], dim=1).to(dtype=x_source.dtype)
        gate = 1.0 + torch.tanh(self.net(cond))
        return x_source * gate
