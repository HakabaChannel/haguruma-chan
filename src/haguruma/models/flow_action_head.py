"""4-Step Conditional Flow Matching / Reflow Action Head (`M7`).

Generates H=8 step (chunk_dim=32) continuous joint-target trajectories for the
`phys_world_v0.2` 4-DOF crawler from conditioning vectors `cond` produced by
`EmbodiedSyncCTM`:
- Standardized action-chunk space (`act_mean`, `act_std`)
- 4-dim Fourier time embedding `[sin(pi*t), cos(pi*t), sin(2*pi*t), cos(2*pi*t)]`
- Bounded FiLM conditioning on `(cond, t_feat)` across two residual MLP blocks
- 4-step Euler / 2-Rectify (Reflow) ODE integration yielding 5 denoising fan
  snapshots `s = 0..4` (`s=0` noise cloud -> `s=4` crystallized action chunk)
- Matching `MSEActionHead` baseline for INV-7 unimodal vs multimodal ablation
- Guarded ONNX export (`importlib.util.find_spec("onnx")`) and Vanilla JS weights export
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from haguruma.models.latent_world import _round_list
from haguruma.models.recurrent_core import DeltaWHook, apply_delta_w

FLOW_ACTION_SCHEMA_VERSION = "flow_action_v1"
ACTION_DIM = 4
ACTION_HORIZON = 8
CHUNK_DIM = ACTION_DIM * ACTION_HORIZON
TIME_FOURIER_DIM = 4
DEFAULT_FLOW_STEPS = 4


@dataclass(frozen=True)
class FlowActionConfig:
    """Architecture configuration for the 4-step Conditional Flow Action Head."""

    schema_version: str = FLOW_ACTION_SCHEMA_VERSION
    d_cond: int = 48
    action_dim: int = ACTION_DIM
    horizon: int = ACTION_HORIZON
    hidden_dim: int = 80
    time_dim: int = TIME_FOURIER_DIM
    n_flow_steps: int = DEFAULT_FLOW_STEPS

    @property
    def chunk_dim(self) -> int:
        return self.action_dim * self.horizon

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlowActionConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def fourier_time_features(t: torch.Tensor) -> torch.Tensor:
    """Compute 4-dim Fourier time features on ``t in [0, 1]`` without t=0/t=1 aliasing."""
    if t.ndim >= 1 and t.shape[-1] == 1:
        t_scalar = t
    else:
        t_scalar = t.unsqueeze(-1)
    p1 = math.pi * t_scalar
    p2 = (2.0 * math.pi) * t_scalar
    return torch.cat(
        [torch.sin(p1), torch.cos(p1), torch.sin(p2), torch.cos(p2)],
        dim=-1,
    )


def _apply_flow_delta_w(u: torch.Tensor, delta_w: Any) -> torch.Tensor:
    """Apply either M8 ``EmbodiedDeltaW`` flow component or legacy ``DeltaWHook``."""
    if hasattr(delta_w, "apply_flow_torch"):
        return delta_w.apply_flow_torch(u)
    return apply_delta_w(u, delta_w)


class FlowActionHead(nn.Module):
    """Lightweight 4-step Conditional Flow Matching / Reflow action-chunk generator."""

    def __init__(self, config: FlowActionConfig | None = None) -> None:
        super().__init__()
        self.config = config or FlowActionConfig()
        c = self.config
        cdim = c.chunk_dim
        hdim = c.hidden_dim
        cond_t_dim = c.d_cond + c.time_dim

        self.register_buffer("act_mean", torch.zeros(cdim, dtype=torch.float32))
        self.register_buffer("act_std", torch.ones(cdim, dtype=torch.float32))

        self.in_proj = nn.Linear(cdim, hdim)
        self.time_proj = nn.Linear(c.time_dim, hdim)

        self.norm1 = nn.LayerNorm(hdim)
        self.film1 = nn.Linear(cond_t_dim, 2 * hdim)
        self.block1_in = nn.Linear(hdim, hdim)
        self.block1_out = nn.Linear(hdim, hdim)

        self.norm2 = nn.LayerNorm(hdim)
        self.film2 = nn.Linear(cond_t_dim, 2 * hdim)
        self.block2_in = nn.Linear(hdim, hdim)
        self.block2_out = nn.Linear(hdim, hdim)

        self.out_norm = nn.LayerNorm(hdim)
        self.out_proj = nn.Linear(hdim, cdim)
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    @torch.no_grad()
    def set_action_stats(
        self,
        mean_32: np.ndarray | torch.Tensor,
        std_32: np.ndarray | torch.Tensor,
    ) -> None:
        m = torch.as_tensor(mean_32, dtype=torch.float32, device=self.act_mean.device).reshape(-1)
        s = (
            torch.as_tensor(std_32, dtype=torch.float32, device=self.act_std.device)
            .reshape(-1)
            .clamp(min=1e-3)
        )
        if m.shape != (self.config.chunk_dim,) or s.shape != (self.config.chunk_dim,):
            raise ValueError(
                f"Expected ({self.config.chunk_dim},) stats, got mean={tuple(m.shape)}, std={tuple(s.shape)}"
            )
        self.act_mean.copy_(m)
        self.act_std.copy_(s)

    def standardize(self, chunk: torch.Tensor) -> torch.Tensor:
        """Flatten `(..., H, 4)` or `(..., 32)` and normalize to standardized flow space."""
        if chunk.ndim >= 2 and chunk.shape[-2:] == (self.config.horizon, self.config.action_dim):
            flat = chunk.reshape(*chunk.shape[:-2], self.config.chunk_dim)
        elif chunk.shape[-1] == self.config.chunk_dim:
            flat = chunk
        else:
            raise ValueError(
                f"Expected chunk ending in ({self.config.horizon}, {self.config.action_dim}) or ({self.config.chunk_dim},), got {tuple(chunk.shape)}"
            )
        return (flat.to(torch.float32) - self.act_mean) / self.act_std

    def unstandardize(self, x_std: torch.Tensor) -> torch.Tensor:
        """Map standardized `(..., 32)` tensor back to physical `[-1, 1]` action chunks."""
        return (x_std * self.act_std + self.act_mean).clamp(-1.0, 1.0)

    def velocity(
        self,
        x_t: torch.Tensor,
        t_flow: torch.Tensor,
        cond: torch.Tensor,
        *,
        delta_w: DeltaWHook = None,
    ) -> torch.Tensor:
        """Predict conditional flow velocity ``v_theta(x_t, t, cond)`` of shape ``(..., 32)``."""
        t_feat = fourier_time_features(t_flow.to(dtype=x_t.dtype, device=x_t.device))
        cond_t = torch.cat([cond.to(dtype=x_t.dtype), t_feat], dim=-1)

        h = self.in_proj(x_t) + self.time_proj(t_feat)

        g1, b1 = self.film1(cond_t).chunk(2, dim=-1)
        u1 = self.norm1(h) * (1.0 + 0.5 * torch.tanh(g1)) + 0.5 * torch.tanh(b1)
        h = h + self.block1_out(F.silu(self.block1_in(u1)))

        g2, b2 = self.film2(cond_t).chunk(2, dim=-1)
        u2 = self.norm2(h) * (1.0 + 0.5 * torch.tanh(g2)) + 0.5 * torch.tanh(b2)
        d2 = self.block2_out(F.silu(self.block2_in(u2)))
        if delta_w is not None:
            d2 = d2 + _apply_flow_delta_w(u2, delta_w)
        h = h + d2

        return self.out_proj(F.silu(self.out_norm(h)))

    def compute_flow_loss(
        self,
        cond: torch.Tensor,
        target_chunk: torch.Tensor,
        *,
        x0: torch.Tensor | None = None,
        t_flow: torch.Tensor | None = None,
        is_standardized: bool = False,
        delta_w: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-sample Flow Matching MSE `(B,)` and scalar mean loss.

        Supports passing explicit shared `(x0, t_flow)` so all ticks of `EmbodiedSyncCTM`
        can be evaluated against the exact same noise coupling in CTM 2-point loss.
        """
        x1 = target_chunk.reshape(-1, self.config.chunk_dim) if is_standardized else self.standardize(target_chunk)
        bsz = x1.shape[0]
        if x0 is None:
            x0 = torch.randn_like(x1)
        if t_flow is None:
            t_flow = torch.rand((bsz, 1), dtype=x1.dtype, device=x1.device)
        elif t_flow.ndim == 1:
            t_flow = t_flow.unsqueeze(-1)

        x_t = (1.0 - t_flow) * x0 + t_flow * x1
        v_target = x1 - x0
        v_pred = self.velocity(x_t, t_flow, cond, delta_w=delta_w)
        per_sample = ((v_pred - v_target) ** 2).mean(dim=-1)
        return per_sample, per_sample.mean()

    def sample(
        self,
        cond: torch.Tensor,
        *,
        num_samples: int = 1,
        n_steps: int | None = None,
        noise: torch.Tensor | None = None,
        temperature: float = 1.0,
        return_stages: bool = False,
        return_std_final: bool = False,
        delta_w: DeltaWHook = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Integrate the 4-step Conditional Flow ODE from Gaussian noise to action chunks.

        Args:
            cond: `(B, d_cond)` or `(d_cond,)` conditioning vector.
            num_samples: `K` candidate trajectories per batch element (default 1; MPC uses e.g. 6).
            n_steps: Number of Euler ODE integration steps (defaults to `config.n_flow_steps = 4`).
            noise: Optional pre-sampled initial noise `(B, K, 32)` or `(K, 32)` in standardized space.
            temperature: Multiplier on sampled initial noise std.
            return_stages: If True, also return `(B, K, n_steps+1, H, 4)` denoising fan stages `s=0..n_steps`.
            return_std_final: If True, also return final standardized vector `(B, K, 32)` (for Reflow pairing).
        """
        single = cond.ndim == 1
        cond_b = cond.unsqueeze(0) if single else cond
        bsz = cond_b.shape[0]
        k = int(num_samples)
        steps = int(self.config.n_flow_steps if n_steps is None else n_steps)
        if steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {steps}")

        if noise is None:
            x = torch.randn(
                (bsz, k, self.config.chunk_dim),
                dtype=cond_b.dtype,
                device=cond_b.device,
            ) * float(temperature)
        else:
            if noise.ndim == 2:
                if noise.shape != (k, self.config.chunk_dim):
                    raise ValueError(
                        f"Expected 2D noise shape ({k}, {self.config.chunk_dim}), got {tuple(noise.shape)}"
                    )
                x = noise.to(dtype=cond_b.dtype, device=cond_b.device).unsqueeze(0).expand(bsz, -1, -1).clone()
            elif noise.ndim == 3:
                if noise.shape != (bsz, k, self.config.chunk_dim):
                    raise ValueError(
                        f"Expected 3D noise shape ({bsz}, {k}, {self.config.chunk_dim}), got {tuple(noise.shape)}"
                    )
                x = noise.to(dtype=cond_b.dtype, device=cond_b.device).clone()
            else:
                raise ValueError(f"Expected 2D or 3D noise tensor, got shape {tuple(noise.shape)}")

        cond_exp = cond_b.unsqueeze(1).expand(bsz, k, self.config.d_cond)
        dt = 1.0 / float(steps)

        stages: list[torch.Tensor] = []
        if return_stages:
            stages.append(
                self.unstandardize(x).view(bsz, k, self.config.horizon, self.config.action_dim)
            )

        for s in range(steps):
            t_val = float(s) * dt
            t_tensor = torch.full((bsz, k, 1), t_val, dtype=x.dtype, device=x.device)
            v = self.velocity(x, t_tensor, cond_exp, delta_w=delta_w)
            x = x + dt * v
            if return_stages:
                stages.append(
                    self.unstandardize(x).view(bsz, k, self.config.horizon, self.config.action_dim)
                )

        chunks = self.unstandardize(x).view(bsz, k, self.config.horizon, self.config.action_dim)
        if single:
            chunks = chunks.squeeze(0)
        outs: list[torch.Tensor] = [chunks]
        if return_stages:
            st = torch.stack(stages, dim=2)
            outs.append(st.squeeze(0) if single else st)
        if return_std_final:
            outs.append(x.squeeze(0) if single else x)
        if len(outs) == 1:
            return outs[0]
        return tuple(outs)


class MSEActionHead(nn.Module):
    """Unimodal MSE regression action-chunk head baseline for strict INV-7 2x2 ablation."""

    def __init__(self, config: FlowActionConfig | None = None) -> None:
        super().__init__()
        self.config = config or FlowActionConfig()
        c = self.config
        cdim = c.chunk_dim
        hdim = c.hidden_dim

        self.register_buffer("act_mean", torch.zeros(cdim, dtype=torch.float32))
        self.register_buffer("act_std", torch.ones(cdim, dtype=torch.float32))

        self.fc1 = nn.Linear(c.d_cond, hdim)
        self.norm1 = nn.LayerNorm(hdim)
        self.fc2 = nn.Linear(hdim, hdim)
        self.norm2 = nn.LayerNorm(hdim)
        self.fc3 = nn.Linear(hdim, hdim)
        self.out_proj = nn.Linear(hdim, cdim)

    @torch.no_grad()
    def set_action_stats(
        self,
        mean_32: np.ndarray | torch.Tensor,
        std_32: np.ndarray | torch.Tensor,
    ) -> None:
        m = torch.as_tensor(mean_32, dtype=torch.float32, device=self.act_mean.device).reshape(-1)
        s = (
            torch.as_tensor(std_32, dtype=torch.float32, device=self.act_std.device)
            .reshape(-1)
            .clamp(min=1e-3)
        )
        self.act_mean.copy_(m)
        self.act_std.copy_(s)

    def standardize(self, chunk: torch.Tensor) -> torch.Tensor:
        if chunk.ndim >= 2 and chunk.shape[-2:] == (self.config.horizon, self.config.action_dim):
            flat = chunk.reshape(*chunk.shape[:-2], self.config.chunk_dim)
        else:
            flat = chunk
        return (flat.to(torch.float32) - self.act_mean) / self.act_std

    def forward_std(self, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.fc1(cond)))
        h = h + F.silu(self.norm2(self.fc2(h)))
        h = h + F.silu(self.fc3(h))
        return self.out_proj(h)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        pred_std = self.forward_std(cond)
        phys = (pred_std * self.act_std + self.act_mean).clamp(-1.0, 1.0)
        if cond.ndim == 1:
            return phys.view(self.config.horizon, self.config.action_dim)
        return phys.view(cond.shape[0], self.config.horizon, self.config.action_dim)

    def compute_mse_loss(self, cond: torch.Tensor, target_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        target_std = self.standardize(target_chunk)
        pred_std = self.forward_std(cond)
        per_sample = ((pred_std - target_std) ** 2).mean(dim=-1)
        return per_sample, per_sample.mean()


def _export_linear(layer: nn.Linear, sig_digits: int = 7) -> dict[str, Any]:
    return {
        "w": _round_list(layer.weight, sig_digits),
        "b": _round_list(layer.bias, sig_digits) if layer.bias is not None else None,
    }


def _export_ln(layer: nn.LayerNorm, sig_digits: int = 7) -> dict[str, Any]:
    return {
        "w": _round_list(layer.weight, sig_digits),
        "b": _round_list(layer.bias, sig_digits),
        "eps": float(layer.eps),
    }


def export_flow_weights_dict(head: FlowActionHead, sig_digits: int = 7) -> dict[str, Any]:
    """Serialize compact Vanilla-JS weights for FlowActionHead."""
    head.eval()
    return {
        "schema_version": FLOW_ACTION_SCHEMA_VERSION,
        "config": head.config.to_dict(),
        "act_mean": _round_list(head.act_mean, sig_digits),
        "act_std": _round_list(head.act_std, sig_digits),
        "in_proj": _export_linear(head.in_proj, sig_digits),
        "time_proj": _export_linear(head.time_proj, sig_digits),
        "norm1": _export_ln(head.norm1, sig_digits),
        "film1": _export_linear(head.film1, sig_digits),
        "block1_in": _export_linear(head.block1_in, sig_digits),
        "block1_out": _export_linear(head.block1_out, sig_digits),
        "norm2": _export_ln(head.norm2, sig_digits),
        "film2": _export_linear(head.film2, sig_digits),
        "block2_in": _export_linear(head.block2_in, sig_digits),
        "block2_out": _export_linear(head.block2_out, sig_digits),
        "out_norm": _export_ln(head.out_norm, sig_digits),
        "out_proj": _export_linear(head.out_proj, sig_digits),
    }


def export_mse_weights_dict(head: MSEActionHead, sig_digits: int = 7) -> dict[str, Any]:
    """Serialize compact Vanilla-JS weights for MSEActionHead baseline."""
    head.eval()
    return {
        "config": head.config.to_dict(),
        "act_mean": _round_list(head.act_mean, sig_digits),
        "act_std": _round_list(head.act_std, sig_digits),
        "fc1": _export_linear(head.fc1, sig_digits),
        "norm1": _export_ln(head.norm1, sig_digits),
        "fc2": _export_linear(head.fc2, sig_digits),
        "norm2": _export_ln(head.norm2, sig_digits),
        "fc3": _export_linear(head.fc3, sig_digits),
        "out_proj": _export_linear(head.out_proj, sig_digits),
    }


class _OnnxFlowSampleWrapper(nn.Module):
    """Exportable 4-step Flow sampler: (cond, noise_k) -> action_chunks (B, K, H, 4)."""

    def __init__(self, head: FlowActionHead, n_steps: int = DEFAULT_FLOW_STEPS) -> None:
        super().__init__()
        self.head = head
        self.n_steps = int(n_steps)

    def forward(self, cond: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        bsz = cond.shape[0]
        k = noise.shape[1]
        x = noise
        cond_exp = cond.unsqueeze(1).expand(bsz, k, self.head.config.d_cond)
        dt = 1.0 / float(self.n_steps)
        for s in range(self.n_steps):
            t_tensor = torch.full(
                (bsz, k, 1), float(s) * dt, dtype=x.dtype, device=x.device
            )
            v = self.head.velocity(x, t_tensor, cond_exp)
            x = x + dt * v
        return self.head.unstandardize(x).view(
            bsz, k, self.head.config.horizon, self.head.config.action_dim
        )


def export_flow_head_onnx(
    head: FlowActionHead,
    path: str | Path,
    *,
    num_samples: int = 6,
    strict: bool = False,
) -> dict[str, Any]:
    """Guarded ONNX export for 4-step FlowActionHead."""
    has_onnx = importlib.util.find_spec("onnx") is not None
    has_onnxscript = importlib.util.find_spec("onnxscript") is not None
    if not has_onnx:
        status = {
            "exported": False,
            "backend": "onnx",
            "path": str(path),
            "onnx_installed": False,
            "onnxscript_installed": has_onnxscript,
            "reason": "Optional `onnx` package is not installed; using embedded Vanilla JS weights JSON fallback.",
        }
        if strict:
            raise RuntimeError(status["reason"])
        return status

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    head.eval()
    wrapper = _OnnxFlowSampleWrapper(head, n_steps=head.config.n_flow_steps).eval()
    dummy_cond = torch.zeros(1, head.config.d_cond, dtype=torch.float32)
    dummy_noise = torch.zeros(1, int(num_samples), head.config.chunk_dim, dtype=torch.float32)
    try:
        torch.onnx.export(
            wrapper,
            (dummy_cond, dummy_noise),
            str(p),
            input_names=["cond", "noise"],
            output_names=["action_chunks"],
            opset_version=18,
            dynamo=False,
        )
    except Exception as exc:
        status = {
            "exported": False,
            "backend": "onnx",
            "path": str(p),
            "onnx_installed": has_onnx,
            "onnxscript_installed": has_onnxscript,
            "reason": f"torch.onnx.export failed: {exc}",
        }
        if strict:
            raise RuntimeError(status["reason"]) from exc
        return status

    return {
        "exported": True,
        "backend": "onnx",
        "path": str(p),
        "bytes": p.stat().st_size,
        "onnx_installed": True,
        "onnxscript_installed": has_onnxscript,
    }
