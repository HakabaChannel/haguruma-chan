"""V-JEPA-style Latent World Model (EMA target + VICReg) and Causal Mahalanobis Surprise (`M6`).

Architecture & Constitution invariants:
- External API accepts 28-dim `obs` and 4-dim `action` in [-1, 1].
- Internal encoder strictly excludes `obs[20:22]` (`rel_food_x`, `rel_food_y`) -> 26-dim physical
  channels, and constructs a 2-frame causal transition representation `[x_t, x_t - x_{t-1}]` (52-dim)
  using linear (uncompressed) IMU channels so momentum-IMU laws `(vy_t - vy_{t-1}) - g0*dt*imu_ay`
  remain linearly discoverable under self-supervised V-JEPA + VICReg.
- Target encoder is a stop-gradient EMA copy of the context encoder (annealed during training).
- VICReg (variance + covariance regularization) + sensory-Lipschitz regularization prevent collapse.
- Detached 10-channel pose decoder (`z.detach()`) projects latent states to physical pose
  `[torso_y, vx, vy, sin_th, cos_th, omega, q0_norm..q3_norm]` without backpropagating
  reconstruction gradients into the world model encoder/predictor.
- Causal Multi-Horizon Mahalanobis Surprise (`s_1, s_3, z_1, z_3, z_score`) uses regularized
  Cholesky whitening on 1-step residual `r_1` and 3-step rollout residual `r_3`, calibrated
  strictly on disjoint standard-physics rollouts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_WORLD_SCHEMA_VERSION = "latent_world_v2"
RAW_OBS_DIM = 28
WORLD_OBS_DIM = 26
TRANSITION_OBS_DIM = WORLD_OBS_DIM * 2
ACTION_DIM = 4
POSE_DIM = 10

# Exclude obs[20:22] = (rel_food_x, rel_food_y) so world physics dynamics are goal-agnostic
WORLD_OBS_INDICES: tuple[int, ...] = tuple(list(range(0, 20)) + list(range(22, 28)))

# Detached 10-channel pose targets:
# [torso_y, torso_vx, torso_vy, sin_theta, cos_theta, omega, q0_norm, q1_norm, q2_norm, q3_norm]
POSE_OBS_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8, 9, 10, 11)
POSE_CHANNEL_NAMES: tuple[str, ...] = (
    "torso_y",
    "torso_vx",
    "torso_vy",
    "sin_theta",
    "cos_theta",
    "omega",
    "q_front_hip_norm",
    "q_front_knee_norm",
    "q_rear_hip_norm",
    "q_rear_knee_norm",
)

# A4 Efference-Copy Reafference Decoder (16 -> 18 continuous inertial/kinematic/friction channels).
# Explicitly excludes binary contacts [16:18], food [20:22], and terrain scan [22:28] (RISK-13 #4).
REAFF_CHANNELS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19)
REAFF_DIM = len(REAFF_CHANNELS)  # 18
REAFF_INERTIAL_SLICE = slice(0, 8)
REAFF_KINEMATIC_SLICE = slice(8, 16)
REAFF_FRICTION_SLICE = slice(16, 18)

# Sensory-Lipschitz focus channel indices in 52-dim [x_t (0..25), dx_t (26..51)]:
# Core channels (always included) protect momentum-IMU conservation laws;
# Auxiliary channels rotate across velocities, joint rates, contacts, slip, and terrain scans.
CORE_FOCUS_CHANNELS: tuple[int, ...] = (26 + 2, 26 + 7)
AUX_FOCUS_CHANNELS: tuple[int, ...] = (1, 2, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 24, 25)


@dataclass
class LatentWorldConfig:
    raw_obs_dim: int = RAW_OBS_DIM
    input_obs_dim: int = WORLD_OBS_DIM
    transition_dim: int = TRANSITION_OBS_DIM
    action_dim: int = ACTION_DIM
    pose_dim: int = POSE_DIM
    latent_dim: int = 16
    con_dim: int = 2
    con_hidden_dim: int = 32
    hidden_dim: int = 84
    pose_hidden_dim: int = 56
    ema_decay: float = 0.990
    vicreg_sim_weight: float = 25.0
    vicreg_roll_weight: float = 25.0
    vicreg_log_weight: float = 4.0
    vicreg_var_weight: float = 35.0
    vicreg_cov_weight: float = 7.2
    vicreg_gamma: float = 1.0
    sensory_lipschitz_weight: float = 12.0
    sensory_lipschitz_target: float = 1.5
    rollout_horizon: int = 3
    mahalanobis_reg: float = 1e-5
    use_log1p_z: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LatentWorldConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def extract_world_obs_26_np(obs: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convert raw 28-dim observation(s) to 26-dim linear world channels (float32).

    Excludes `obs[..., 20:22]` (`rel_food_x`, `rel_food_y`) without nonlinear IMU distortion.
    """
    arr = np.asarray(obs, dtype=np.float32)
    if arr.shape[-1] != RAW_OBS_DIM:
        raise ValueError(f"Expected last dim {RAW_OBS_DIM}, got shape {arr.shape}")
    return arr[..., WORLD_OBS_INDICES].copy()


def extract_world_obs_26_torch(obs: torch.Tensor) -> torch.Tensor:
    """Differentiable/batched PyTorch version of 28->26 goal-agnostic world feature extraction."""
    if obs.shape[-1] != RAW_OBS_DIM:
        raise ValueError(f"Expected last dim {RAW_OBS_DIM}, got shape {tuple(obs.shape)}")
    idx = torch.tensor(WORLD_OBS_INDICES, dtype=torch.long, device=obs.device)
    return obs.index_select(-1, idx).to(torch.float32)


def extract_pose_10_np(obs: np.ndarray | Sequence[float]) -> np.ndarray:
    """Extract 10-channel kinematic pose target from 28-dim observation(s)."""
    arr = np.asarray(obs, dtype=np.float32)
    if arr.shape[-1] != RAW_OBS_DIM:
        raise ValueError(f"Expected last dim {RAW_OBS_DIM}, got shape {arr.shape}")
    return arr[..., POSE_OBS_INDICES].copy()


def extract_pose_10_torch(obs: torch.Tensor) -> torch.Tensor:
    """Extract 10-channel kinematic pose target from 28-dim observation tensor."""
    if obs.shape[-1] != RAW_OBS_DIM:
        raise ValueError(f"Expected last dim {RAW_OBS_DIM}, got shape {tuple(obs.shape)}")
    idx = torch.tensor(POSE_OBS_INDICES, dtype=torch.long, device=obs.device)
    return obs.index_select(-1, idx).to(torch.float32)


def transition_hash(
    obs_t: np.ndarray | Sequence[float],
    action_t: np.ndarray | Sequence[float],
    obs_next: np.ndarray | Sequence[float],
    decimals: int = 4,
) -> str:
    """Compute BLAKE2b transition hash on 26-dim obs + action + next 26-dim obs."""
    x0 = np.round(extract_world_obs_26_np(obs_t), decimals=decimals).astype(np.float32)
    act = np.round(np.asarray(action_t, dtype=np.float32), decimals=decimals).astype(np.float32)
    x1 = np.round(extract_world_obs_26_np(obs_next), decimals=decimals).astype(np.float32)
    h = hashlib.blake2b(digest_size=16)
    h.update(x0.tobytes())
    h.update(act.tobytes())
    h.update(x1.tobytes())
    return h.hexdigest()


def effective_rank(z: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute effective rank exp(H(sigma)) of centered latent representations."""
    if z.ndim != 2 or z.shape[0] < 2:
        return 0.0
    zc = z.detach().to(torch.float32) - z.detach().to(torch.float32).mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc)
    s_sum = float(s.sum().item())
    if s_sum <= eps:
        return 0.0
    p = (s / s_sum).clamp(min=eps)
    entropy = -torch.sum(p * torch.log(p)).item()
    return float(math.exp(entropy))


class _MLPBlock(nn.Module):
    """Lightweight 3-layer SiLU MLP without LayerNorm (preserves independent channel invariants)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return self.fc3(h)


class _DualSubspaceEncoder(nn.Module):
    """Two-branch encoder isolating conservation-law dims (uncontaminated by covariance loss)
    from full-variance orthogonal VICReg state dims, concatenated into a single D-dim latent vector."""

    def __init__(self, in_dim: int, con_hidden: int, con_dim: int, vic_hidden: int, total_dim: int) -> None:
        super().__init__()
        self.con_dim = con_dim
        self.con = _MLPBlock(in_dim, con_hidden, con_dim)
        self.vic = _MLPBlock(in_dim, vic_hidden, total_dim - con_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.con(x), self.vic(x)], dim=-1)


class _FullPredictorBlock(nn.Module):
    """Action-conditioned predictor combining linear dynamics skip and nonlinear SiLU MLP."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        in_dim = latent_dim + action_dim
        self.lin = nn.Linear(in_dim, latent_dim)
        self.mlp = _MLPBlock(in_dim, hidden_dim, latent_dim)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        za = torch.cat([z, action], dim=-1)
        return self.lin(za) + self.mlp(za)


class LatentWorldModel(nn.Module):
    """V-JEPA Latent World Model with EMA target, VICReg, full linear+MLP predictor, and detached pose decoder."""

    def __init__(self, config: LatentWorldConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else LatentWorldConfig()
        c = self.config

        self.encoder = _DualSubspaceEncoder(
            c.transition_dim, c.con_hidden_dim, c.con_dim, c.hidden_dim, c.latent_dim
        )
        self.target_encoder = _DualSubspaceEncoder(
            c.transition_dim, c.con_hidden_dim, c.con_dim, c.hidden_dim, c.latent_dim
        )
        self.target_encoder.load_state_dict(self.encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.predictor = _FullPredictorBlock(c.latent_dim, c.action_dim, c.hidden_dim)
        self.pose_decoder = _MLPBlock(c.latent_dim, c.pose_hidden_dim, c.pose_dim)
        # Non-module holder preserves M6 state_dict(), strict=True, and parameter count (INV-4)
        object.__setattr__(self, "_reaff_holder", [None])

        # Cached index tensor for zero-allocation fast forward
        self.register_buffer("_world_idx", torch.tensor(WORLD_OBS_INDICES, dtype=torch.long), persistent=False)

        # Standardization buffers (26-dim world obs)
        self.register_buffer("obs_mean", torch.zeros(c.input_obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(c.input_obs_dim, dtype=torch.float32))

        # Causal Mahalanobis whitening & z-score calibration buffers
        self.register_buffer("r1_mean", torch.zeros(c.latent_dim, dtype=torch.float32))
        self.register_buffer("r1_whiten", torch.eye(c.latent_dim, dtype=torch.float32))
        self.register_buffer("s1_base_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("s1_base_std", torch.tensor(1.0, dtype=torch.float32))

        self.register_buffer("r3_mean", torch.zeros(c.latent_dim, dtype=torch.float32))
        self.register_buffer("r3_whiten", torch.eye(c.latent_dim, dtype=torch.float32))
        self.register_buffer("s3_base_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("s3_base_std", torch.tensor(1.0, dtype=torch.float32))

        self.register_buffer("calibrated", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("use_log1p_z", torch.tensor(1 if c.use_log1p_z else 0, dtype=torch.int64))

    def set_obs_stats(self, mean_26: np.ndarray | torch.Tensor, std_26: np.ndarray | torch.Tensor) -> None:
        m = torch.as_tensor(mean_26, dtype=torch.float32, device=self.obs_mean.device)
        s = torch.as_tensor(std_26, dtype=torch.float32, device=self.obs_std.device).clamp(min=1e-3)
        if m.shape != (self.config.input_obs_dim,) or s.shape != (self.config.input_obs_dim,):
            raise ValueError(f"Expected 26-dim stats, got mean={m.shape}, std={s.shape}")
        self.obs_mean.copy_(m)
        self.obs_std.copy_(s)

    def preprocess_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-1] != RAW_OBS_DIM:
            raise ValueError(f"Expected last dim {RAW_OBS_DIM}, got shape {tuple(obs.shape)}")
        x26 = obs.index_select(-1, self._world_idx).to(torch.float32)
        return (x26 - self.obs_mean) / self.obs_std

    def build_transition_features(self, obs: torch.Tensor, obs_prev: torch.Tensor | None = None) -> torch.Tensor:
        """Build 52-dim transition input `[x_t, x_t - x_{t-1}]` (defaults `obs_prev=obs` if omitted)."""
        x_curr = self.preprocess_obs(obs)
        if obs_prev is None:
            dx = torch.zeros_like(x_curr)
        else:
            x_prev = self.preprocess_obs(obs_prev)
            dx = x_curr - x_prev
        return torch.cat([x_curr, dx], dim=-1)

    def encode(self, obs: torch.Tensor, obs_prev: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.build_transition_features(obs, obs_prev=obs_prev)
        return self.encoder(feat)

    @torch.no_grad()
    def encode_target(self, obs: torch.Tensor, obs_prev: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.build_transition_features(obs, obs_prev=obs_prev)
        return self.target_encoder(feat)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        act = action.to(torch.float32).clamp(-1.0, 1.0)
        return self.predictor(z, act)

    def rollout_latent(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll latent forward over `actions` of shape (..., H, 4) -> (..., H, D)."""
        if actions.ndim == 2:
            z = z0
            zs = []
            for k in range(actions.shape[0]):
                z = self.predict_next(z, actions[k])
                zs.append(z)
            return torch.stack(zs, dim=0)
        z = z0
        zs = []
        for k in range(actions.shape[1]):
            z = self.predict_next(z, actions[:, k])
            zs.append(z)
        return torch.stack(zs, dim=1)

    def decode_pose(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent state(s) into 10-channel pose vector."""
        return self.pose_decoder(z)

    def decode_pose_detached(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent state(s) with stop-gradient on z (for detached pose training)."""
        return self.pose_decoder(z.detach())

    @property
    def reaff_decoder(self) -> "ReafferenceDecoder | None":
        """Optional attached M8 linear reafference decoder (kept outside M6 state_dict)."""
        return self._reaff_holder[0]

    def attach_reaff_decoder(self, decoder: "ReafferenceDecoder | None") -> None:
        """Attach or detach an optional ReafferenceDecoder without mutating M6 state_dict."""
        self._reaff_holder[0] = decoder

    @torch.no_grad()
    def update_ema(self, decay: float | None = None) -> None:
        m = float(self.config.ema_decay if decay is None else decay)
        for p_ctx, p_tgt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(m).add_(p_ctx.data, alpha=1.0 - m)

    def compute_residual_surprise(
        self,
        r1: torch.Tensor,
        r3: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute whitened Mahalanobis surprise `s_1, s_3` and standardized `z_1, z_3, z_score`."""
        use_log = bool(int(self.use_log1p_z.item()) != 0)

        d1 = r1.to(torch.float32) - self.r1_mean
        w1 = d1 @ self.r1_whiten.T
        s1 = torch.linalg.vector_norm(w1, dim=-1)
        u1 = torch.log1p(s1) if use_log else s1
        z1 = (u1 - self.s1_base_mean) / self.s1_base_std.clamp(min=1e-6)

        if r3 is not None:
            d3 = r3.to(torch.float32) - self.r3_mean
            w3 = d3 @ self.r3_whiten.T
            s3 = torch.linalg.vector_norm(w3, dim=-1)
            u3 = torch.log1p(s3) if use_log else s3
            z3 = (u3 - self.s3_base_mean) / self.s3_base_std.clamp(min=1e-6)
            z_score = torch.maximum(z1, z3)
        else:
            s3 = torch.zeros_like(s1)
            z3 = torch.zeros_like(z1)
            z_score = z1

        return {
            "s_1": s1,
            "s_3": s3,
            "z_1": z1,
            "z_3": z3,
            "z_score": z_score,
        }

    @torch.no_grad()
    def fit_calibration(
        self,
        r1_samples: np.ndarray | torch.Tensor,
        r3_samples: np.ndarray | torch.Tensor,
        reg: float | None = None,
        use_log1p: bool | None = None,
    ) -> dict[str, float]:
        """Fit regularized inverse-covariance Cholesky whitening and baseline z-score stats.

        Must be called strictly on disjoint `standard`-physics calibration residuals.
        """
        r1 = torch.as_tensor(r1_samples, dtype=torch.float64, device=self.r1_mean.device)
        r3 = torch.as_tensor(r3_samples, dtype=torch.float64, device=self.r3_mean.device)
        if r1.ndim != 2 or r1.shape[1] != self.config.latent_dim or r1.shape[0] < 10:
            raise ValueError(f"Expected r1_samples shape (N>=10, {self.config.latent_dim}), got {tuple(r1.shape)}")
        if r3.ndim != 2 or r3.shape[1] != self.config.latent_dim or r3.shape[0] < 10:
            raise ValueError(f"Expected r3_samples shape (N>=10, {self.config.latent_dim}), got {tuple(r3.shape)}")

        lam_base = float(self.config.mahalanobis_reg if reg is None else reg)
        use_log = bool(self.config.use_log1p_z if use_log1p is None else use_log1p)
        self.use_log1p_z.fill_(1 if use_log else 0)

        def _fit_one(r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
            mu = r.mean(dim=0)
            rc = r - mu
            cov = (rc.T @ rc) / float(max(1, r.shape[0] - 1))
            diag_mean = float(torch.diag(cov).mean().item())
            lam = max(lam_base, 1e-5 * diag_mean)
            cov_reg = cov + lam * torch.eye(r.shape[1], dtype=torch.float64, device=r.device)
            L = torch.linalg.cholesky(cov_reg)
            eye = torch.eye(r.shape[1], dtype=torch.float64, device=r.device)
            whiten = torch.linalg.solve_triangular(L, eye, upper=False)
            w = rc @ whiten.T
            s = torch.linalg.vector_norm(w, dim=-1)
            u = torch.log1p(s) if use_log else s
            # 99.0%-trimmed calibration scale keeps normal walking tail clean without
            # allowing top 1% obstacle-impact spikes to over-inflate baseline std.
            q_hi = torch.quantile(u, 0.985)
            u_trim = u[u <= q_hi]
            b_mean = float(u_trim.mean().item())
            b_std = max(1e-5, float(u_trim.std(unbiased=False).item()))
            z = (u - b_mean) / b_std
            fpr = float((z >= 3.0).to(torch.float64).mean().item())
            return mu.to(torch.float32), whiten.to(torch.float32), b_mean, b_std, fpr

        mu1, w1, m1, sd1, fpr1 = _fit_one(r1)
        mu3, w3, m3, sd3, fpr3 = _fit_one(r3)

        self.r1_mean.copy_(mu1)
        self.r1_whiten.copy_(w1)
        self.s1_base_mean.fill_(m1)
        self.s1_base_std.fill_(sd1)

        self.r3_mean.copy_(mu3)
        self.r3_whiten.copy_(w3)
        self.s3_base_mean.fill_(m3)
        self.s3_base_std.fill_(sd3)
        self.calibrated.fill_(1)

        return {
            "s1_base_mean": m1,
            "s1_base_std": sd1,
            "s1_calib_fpr": fpr1,
            "s3_base_mean": m3,
            "s3_base_std": sd3,
            "s3_calib_fpr": fpr3,
        }


def compute_vicreg_jepa_loss(
    model: LatentWorldModel,
    obs_seq: torch.Tensor,
    act_seq: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute bidirectional V-JEPA + multi-step rollout + VICReg + sensory-Lipschitz loss.

    Args:
        obs_seq: shape (B, H+2, 28) covering `(t-1, t, t+1, ..., t+H)`
        act_seq: shape (B, H+1, 4) covering `(a_{t-1}, a_t, ..., a_{t+H-1})`
    """
    if obs_seq.ndim != 3 or act_seq.ndim != 3:
        raise ValueError("Expected obs_seq (B, H+2, 28) and act_seq (B, H+1, 4)")
    B, Hp2, _ = obs_seq.shape
    H = Hp2 - 2
    if H < 1 or act_seq.shape[0] != B or act_seq.shape[1] != H + 1:
        raise ValueError(f"Shape mismatch: obs_seq={tuple(obs_seq.shape)}, act_seq={tuple(act_seq.shape)}")

    c = model.config
    f0 = model.build_transition_features(obs_seq[:, 1], obs_seq[:, 0])
    f1 = model.build_transition_features(obs_seq[:, 2], obs_seq[:, 1])
    z0 = model.encoder(f0)
    z1_enc = model.encoder(f1)

    zp1 = model.predict_next(z0, act_seq[:, 1])
    with torch.no_grad():
        z1_tgt = model.target_encoder(f1)

    dm_ema = ((zp1 - z1_tgt) ** 2).mean(dim=0)
    dm_onl = ((model.predict_next(z0.detach(), act_seq[:, 1]) - z1_enc) ** 2).mean(dim=0)
    mse_1 = 0.5 * (dm_ema.mean() + dm_onl.mean())
    log_1 = 0.5 * (torch.log(dm_ema + 1e-6).mean() + torch.log(dm_onl + 1e-6).mean())

    # Multi-step detached rollout against EMA target
    roll_weights = (0.25, 0.20)
    zc = model.predict_next(z0.detach(), act_seq[:, 1])
    mse_roll = torch.zeros((), dtype=torch.float32, device=obs_seq.device)
    for k in range(1, min(H, 3)):
        w_k = roll_weights[k - 1] if (k - 1) < len(roll_weights) else 0.15
        zc = model.predict_next(zc, act_seq[:, k + 1])
        with torch.no_grad():
            zt = model.encode_target(obs_seq[:, k + 2], obs_seq[:, k + 1])
        mse_roll = mse_roll + w_k * F.mse_loss(zc, zt)

    # VICReg Variance + Covariance terms across batch:
    # Keep VICReg branch at unit-scale orthogonal variance while keeping conservation branch tight & non-zero.
    k_con = c.con_dim
    def _var_cov(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zc_ = z - z.mean(dim=0, keepdim=True)
        sd = torch.sqrt(zc_.var(dim=0, unbiased=False) + 1e-4)
        v_loss = (
            torch.mean(F.relu(c.vicreg_gamma - sd[k_con:]))
            + 1.5 * torch.mean(F.relu(0.65 - sd[k_con:]).pow(2))
            + 0.3 * torch.mean(F.relu(0.12 - sd[:k_con]).pow(2))
        )
        zc_v = zc_[:, k_con:]
        cov = (zc_v.T @ zc_v) / float(max(1, B - 1))
        off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        c_loss = off_diag / float(max(1, c.latent_dim - k_con))
        return v_loss, c_loss, sd

    var0, cov0, std0 = _var_cov(z0)
    var1, cov1, _ = _var_cov(z1_enc)
    var_loss = 0.5 * (var0 + var1)
    cov_loss = 0.5 * (cov0 + cov1)

    # Sensory-Lipschitz regularizer keeping both conservation (dvy, dimu_ay) & state/scan channels responsive
    core_chs = torch.tensor(CORE_FOCUS_CHANNELS, dtype=torch.long, device=obs_seq.device)
    aux_chs = torch.tensor(AUX_FOCUS_CHANNELS, dtype=torch.long, device=obs_seq.device)
    perm = torch.randperm(aux_chs.numel(), generator=generator)
    eye = torch.eye(c.transition_dim, dtype=torch.float32, device=obs_seq.device)
    sub_b = min(32, B)
    pert_core = f0[:sub_b].unsqueeze(1) + 0.5 * eye[core_chs].unsqueeze(0)
    dz_core = (model.encoder.con(pert_core) - z0[:sub_b, :k_con].unsqueeze(1)).norm(dim=-1) / 0.5
    ch_aux = aux_chs[perm[:4].to(obs_seq.device)]
    scan_chs = torch.tensor((24, 25), dtype=torch.long, device=obs_seq.device)
    scan_pick = scan_chs[torch.randint(0, 2, (1,), generator=generator).to(obs_seq.device)]
    ch_vic = torch.cat([ch_aux, scan_pick])
    pert_aux = f0[:sub_b].unsqueeze(1) + 0.5 * eye[ch_vic].unsqueeze(0)
    dz_aux = (model.encoder.vic(pert_aux) - z0[:sub_b, k_con:].unsqueeze(1)).norm(dim=-1) / 0.5
    sl_loss = F.relu(0.6 - dz_core).pow(2).mean() + F.relu(1.5 - dz_aux).pow(2).mean()

    total_loss = (
        c.vicreg_sim_weight * mse_1
        + c.vicreg_roll_weight * mse_roll
        + c.vicreg_log_weight * log_1
        + c.vicreg_var_weight * var_loss
        + c.vicreg_cov_weight * cov_loss
        + c.sensory_lipschitz_weight * sl_loss
    )

    with torch.no_grad():
        eff_r = effective_rank(z0)
        z_std_mean = float(std0.mean().item())
        z_std_min = float(std0.min().item())
        metrics = {
            "loss": float(total_loss.item()),
            "mse_1": float(mse_1.item()),
            "mse_roll": float(mse_roll.item()),
            "log_1": float(log_1.item()),
            "var_loss": float(var_loss.item()),
            "cov_loss": float(cov_loss.item()),
            "sl_loss": float(sl_loss.item()),
            "z_std_mean": z_std_mean,
            "z_std_min": z_std_min,
            "effective_rank": eff_r,
        }
    return total_loss, metrics


class WorldSurpriseTracker:
    """Causal online latent surprise & retrospective dream tracker (matches Browser JS runtime)."""

    def __init__(self, model: LatentWorldModel, horizon: int = 8) -> None:
        self.model = model
        self.horizon = max(1, int(horizon))
        self.max_hist = max(self.horizon, 3) + 1
        self._buf: deque[dict[str, Any]] = deque(maxlen=self.max_hist)
        self._np_cache_sig: tuple[int, ...] | None = None
        self._np_cache: dict[str, Any] | None = None
        self._idx26 = np.asarray(WORLD_OBS_INDICES, dtype=np.int64)
        self._feat_scratch = np.empty(TRANSITION_OBS_DIM, dtype=np.float32)
        self._za_scratch = np.empty(model.config.latent_dim + ACTION_DIM, dtype=np.float32)

    @staticmethod
    def _extract_mlp_np(blk: _MLPBlock) -> tuple[np.ndarray, ...]:
        return (
            blk.fc1.weight.detach().numpy().T.copy(),
            blk.fc1.bias.detach().numpy().copy(),
            blk.fc2.weight.detach().numpy().T.copy(),
            blk.fc2.bias.detach().numpy().copy(),
            blk.fc3.weight.detach().numpy().T.copy(),
            blk.fc3.bias.detach().numpy().copy(),
        )

    @staticmethod
    def _mlp_np(w: tuple[np.ndarray, ...], x: np.ndarray) -> np.ndarray:
        w1, b1, w2, b2, w3, b3 = w
        h1 = x @ w1 + b1
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -60.0, 60.0)))
        h2 = h1 @ w2 + b2
        h2 = h2 / (1.0 + np.exp(-np.clip(h2, -60.0, 60.0)))
        return h2 @ w3 + b3

    def _sync_np_cache(self) -> dict[str, Any] | None:
        m = self.model
        if m.training or m.obs_mean.device.type != "cpu":
            return None
        sig = tuple(t._version for t in (*m.parameters(), *m.buffers()))
        if self._np_cache is not None and self._np_cache_sig == sig:
            return self._np_cache
        self._np_cache = {
            "D": int(m.config.latent_dim),
            "obs_mean": m.obs_mean.detach().numpy().copy(),
            "obs_std": m.obs_std.detach().numpy().copy(),
            "enc_con": self._extract_mlp_np(m.encoder.con),
            "enc_vic": self._extract_mlp_np(m.encoder.vic),
            "tgt_con": self._extract_mlp_np(m.target_encoder.con),
            "tgt_vic": self._extract_mlp_np(m.target_encoder.vic),
            "pred_mlp": self._extract_mlp_np(m.predictor.mlp),
            "pred_lin_w": m.predictor.lin.weight.detach().numpy().T.copy(),
            "pred_lin_b": m.predictor.lin.bias.detach().numpy().copy(),
            "pose_mlp": self._extract_mlp_np(m.pose_decoder),
            "r1_mean": m.r1_mean.detach().numpy().copy(),
            "r1_whiten_t": m.r1_whiten.detach().numpy().T.copy(),
            "r3_mean": m.r3_mean.detach().numpy().copy(),
            "r3_whiten_t": m.r3_whiten.detach().numpy().T.copy(),
            "s1_m": float(m.s1_base_mean.item()),
            "s1_s": max(1e-6, float(m.s1_base_std.item())),
            "s3_m": float(m.s3_base_mean.item()),
            "s3_s": max(1e-6, float(m.s3_base_std.item())),
            "use_log": bool(int(m.use_log1p_z.item()) != 0),
        }
        self._np_cache_sig = sig
        return self._np_cache

    def _np_encode_both(self, cache: dict[str, Any], obs_curr: np.ndarray, obs_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xc = (obs_curr[self._idx26] - cache["obs_mean"]) / cache["obs_std"]
        xp = (obs_prev[self._idx26] - cache["obs_mean"]) / cache["obs_std"]
        feat = self._feat_scratch
        feat[:WORLD_OBS_DIM] = xc
        feat[WORLD_OBS_DIM:] = xc - xp
        D = cache["D"]
        k_con = self.model.config.con_dim
        zc = np.empty(D, dtype=np.float32)
        zc[:k_con] = self._mlp_np(cache["enc_con"], feat)
        zc[k_con:] = self._mlp_np(cache["enc_vic"], feat)
        zt = np.empty(D, dtype=np.float32)
        zt[:k_con] = self._mlp_np(cache["tgt_con"], feat)
        zt[k_con:] = self._mlp_np(cache["tgt_vic"], feat)
        return zc, zt

    def _np_predict_next(self, cache: dict[str, Any], z: np.ndarray, act: np.ndarray) -> np.ndarray:
        D = cache["D"]
        za = self._za_scratch
        za[:D] = z
        za[D:] = act
        return za @ cache["pred_lin_w"] + cache["pred_lin_b"] + self._mlp_np(cache["pred_mlp"], za)

    def reset(self, obs0: np.ndarray | Sequence[float] | None = None, x0: float = 0.0) -> None:
        """Clear dream ring buffer cleanly (call on reset/switchMode/rescue)."""
        self._buf.clear()
        if obs0 is not None:
            self.push_initial(obs0, x0=x0)

    @torch.inference_mode()
    def push_initial(self, obs0: np.ndarray | Sequence[float], x0: float = 0.0) -> torch.Tensor:
        cache = self._sync_np_cache()
        if cache is not None:
            obs_np = np.asarray(obs0, dtype=np.float32)
            if obs_np.shape != (RAW_OBS_DIM,):
                raise ValueError(f"Expected ({RAW_OBS_DIM},) obs0, got {obs_np.shape}")
            z0_np, z0_tgt_np = self._np_encode_both(cache, obs_np, obs_np)
            self._buf.clear()
            self._buf.append({"obs": obs_np.copy(), "x": float(x0), "z": z0_np, "z_tgt": z0_tgt_np, "action": None})
            return torch.from_numpy(z0_np.copy())

        obs_t = torch.as_tensor(obs0, dtype=torch.float32)
        z0 = self.model.encode(obs_t, obs_t)
        z0_tgt = self.model.encode_target(obs_t, obs_t)
        self._buf.clear()
        self._buf.append({"obs": obs_t, "x": float(x0), "z": z0, "z_tgt": z0_tgt, "action": None})
        return z0

    @torch.inference_mode()
    def observe_transition(
        self,
        action_prev: np.ndarray | Sequence[float],
        obs_now: np.ndarray | Sequence[float],
        x_now: float,
    ) -> dict[str, float]:
        """Record `(action_prev -> obs_now)` and return causal 1-step & 3-step surprise."""
        if len(self._buf) == 0:
            self.push_initial(obs_now, x0=x_now)
            return {"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}

        cache = self._sync_np_cache()
        if cache is not None and isinstance(self._buf[-1]["obs"], np.ndarray):
            act_np = np.clip(np.asarray(action_prev, dtype=np.float32), -1.0, 1.0)
            if act_np.shape != (ACTION_DIM,):
                raise ValueError(f"Expected ({ACTION_DIM},) action_prev, got {act_np.shape}")
            obs_np = np.asarray(obs_now, dtype=np.float32)
            if obs_np.shape != (RAW_OBS_DIM,):
                raise ValueError(f"Expected ({RAW_OBS_DIM},) obs_now, got {obs_np.shape}")
            self._buf[-1]["action"] = act_np.copy()

            last = self._buf[-1]
            z_ctx_now, z_tgt_now = self._np_encode_both(cache, obs_np, last["obs"])
            z_pred_1 = self._np_predict_next(cache, last["z"], act_np)
            r1 = z_tgt_now - z_pred_1
            w1 = (r1 - cache["r1_mean"]) @ cache["r1_whiten_t"]
            s1 = float(np.sqrt(np.dot(w1, w1)))
            u1 = math.log1p(s1) if cache["use_log"] else s1
            z1 = (u1 - cache["s1_m"]) / cache["s1_s"]

            if len(self._buf) >= 3:
                e0 = self._buf[-3]
                e1 = self._buf[-2]
                e2 = self._buf[-1]
                zh1 = self._np_predict_next(cache, e0["z"], e0["action"])
                zh2 = self._np_predict_next(cache, zh1, e1["action"])
                zh3 = self._np_predict_next(cache, zh2, e2["action"])
                r3 = ((e1["z_tgt"] - zh1) + (e2["z_tgt"] - zh2) + (z_tgt_now - zh3)) / 3.0
                w3 = (r3 - cache["r3_mean"]) @ cache["r3_whiten_t"]
                s3 = float(np.sqrt(np.dot(w3, w3)))
                u3 = math.log1p(s3) if cache["use_log"] else s3
                z3 = (u3 - cache["s3_m"]) / cache["s3_s"]
                z_score = max(z1, z3)
            else:
                s3 = 0.0
                z3 = 0.0
                z_score = z1

            self._buf.append({"obs": obs_np.copy(), "x": float(x_now), "z": z_ctx_now, "z_tgt": z_tgt_now, "action": None})
            return {"s_1": s1, "s_3": s3, "z_1": z1, "z_3": z3, "z_score": z_score}

        act_t = torch.as_tensor(action_prev, dtype=torch.float32).clamp(-1.0, 1.0)
        self._buf[-1]["action"] = act_t

        obs_prev_t = torch.as_tensor(self._buf[-1]["obs"], dtype=torch.float32)
        obs_t = torch.as_tensor(obs_now, dtype=torch.float32)
        feat_now = self.model.build_transition_features(obs_t, obs_prev_t)
        z_ctx_now = self.model.encoder(feat_now)
        z_tgt_now = self.model.target_encoder(feat_now)

        z_prev = torch.as_tensor(self._buf[-1]["z"], dtype=torch.float32)
        z_pred_1 = self.model.predict_next(z_prev, act_t)
        r1 = z_tgt_now - z_pred_1

        r3: torch.Tensor | None = None
        if len(self._buf) >= 3:
            e0 = self._buf[-3]
            e1 = self._buf[-2]
            e2 = self._buf[-1]
            zh1 = self.model.predict_next(torch.as_tensor(e0["z"], dtype=torch.float32), torch.as_tensor(e0["action"], dtype=torch.float32))
            zh2 = self.model.predict_next(zh1, torch.as_tensor(e1["action"], dtype=torch.float32))
            zh3 = self.model.predict_next(zh2, torch.as_tensor(e2["action"], dtype=torch.float32))
            err1 = torch.as_tensor(e1["z_tgt"], dtype=torch.float32) - zh1
            err2 = torch.as_tensor(e2["z_tgt"], dtype=torch.float32) - zh2
            err3 = z_tgt_now - zh3
            r3 = (err1 + err2 + err3) / 3.0

        surp = self.model.compute_residual_surprise(r1, r3)
        self._buf.append({"obs": obs_t, "x": float(x_now), "z": z_ctx_now, "z_tgt": z_tgt_now, "action": None})

        return {
            "s_1": float(surp["s_1"].item()),
            "s_3": float(surp["s_3"].item()),
            "z_1": float(surp["z_1"].item()),
            "z_3": float(surp["z_3"].item()),
            "z_score": float(surp["z_score"].item()),
        }

    @torch.inference_mode()
    def retrospective_predicted_now(self, horizon: int | None = None, dt: float = 1.0 / 60.0) -> dict[str, Any] | None:
        """Roll forward `H` steps from `(x_{t-H}, z_{t-H})` using actual actions to predict pose at `t`."""
        H = self.horizon if horizon is None else max(1, int(horizon))
        if len(self._buf) < 2:
            return None
        b_list = list(self._buf)
        steps_avail = min(H, len(b_list) - 1)
        start_idx = len(b_list) - 1 - steps_avail

        cache = self._sync_np_cache()
        if cache is not None and isinstance(b_list[start_idx]["z"], np.ndarray):
            z = b_list[start_idx]["z"]
            x_hat = float(b_list[start_idx]["x"])
            zs = np.empty((steps_avail + 1, cache["D"]), dtype=np.float32)
            zs[0] = z
            for k, idx in enumerate(range(start_idx, len(b_list) - 1), start=1):
                z = self._np_predict_next(cache, z, b_list[idx]["action"])
                zs[k] = z
            poses = self._mlp_np(cache["pose_mlp"], zs)
            trail = [(x_hat, float(poses[0, 0]))]
            for k in range(1, poses.shape[0]):
                x_hat += float(poses[k, 1]) * dt
                trail.append((x_hat, float(poses[k, 0])))
            return {
                "horizon_used": steps_avail,
                "x": x_hat,
                "pose": poses[-1],
                "trail": trail,
            }

        z = torch.as_tensor(b_list[start_idx]["z"], dtype=torch.float32)
        x_hat = float(b_list[start_idx]["x"])
        zs_t = [z]
        for idx in range(start_idx, len(b_list) - 1):
            z = self.model.predict_next(z, torch.as_tensor(b_list[idx]["action"], dtype=torch.float32))
            zs_t.append(z)
        poses = self.model.decode_pose(torch.stack(zs_t, dim=0)).cpu().numpy()
        trail = [(x_hat, float(poses[0, 0]))]
        for k in range(1, poses.shape[0]):
            x_hat += float(poses[k, 1]) * dt
            trail.append((x_hat, float(poses[k, 0])))
        return {
            "horizon_used": steps_avail,
            "x": x_hat,
            "pose": poses[-1],
            "trail": trail,
        }


def _round_list(arr: np.ndarray | torch.Tensor, sig_digits: int = 7) -> list[Any]:
    np_arr = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
    if np_arr.ndim == 0:
        return float(f"{float(np_arr):.{sig_digits}g}")  # type: ignore[return-value]
    flat = [float(f"{float(v):.{sig_digits}g}") for v in np_arr.reshape(-1)]
    if np_arr.ndim == 1:
        return flat

    def _nest(data: list[float], shape: tuple[int, ...]) -> list[Any]:
        if len(shape) == 1:
            return data
        stride = int(np.prod(shape[1:]))
        return [_nest(data[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]

    return _nest(flat, np_arr.shape)


def _export_mlp_dict(mlp: _MLPBlock, sig_digits: int = 7) -> dict[str, Any]:
    return {
        "fc1_w": _round_list(mlp.fc1.weight, sig_digits),
        "fc1_b": _round_list(mlp.fc1.bias, sig_digits),
        "fc2_w": _round_list(mlp.fc2.weight, sig_digits),
        "fc2_b": _round_list(mlp.fc2.bias, sig_digits),
        "fc3_w": _round_list(mlp.fc3.weight, sig_digits),
        "fc3_b": _round_list(mlp.fc3.bias, sig_digits),
    }


def _export_dual_encoder_dict(enc: _DualSubspaceEncoder, sig_digits: int = 7) -> dict[str, Any]:
    return {
        "con": _export_mlp_dict(enc.con, sig_digits),
        "vic": _export_mlp_dict(enc.vic, sig_digits),
    }


def _export_predictor_dict(pred: _FullPredictorBlock, sig_digits: int = 7) -> dict[str, Any]:
    out = _export_mlp_dict(pred.mlp, sig_digits)
    out["lin_w"] = _round_list(pred.lin.weight, sig_digits)
    out["lin_b"] = _round_list(pred.lin.bias, sig_digits)
    return out


class ReafferenceDecoder(nn.Module):
    """Optional detached linear decoder `z_pred (16) -> x_reaff (18)` with Z-whitening (A4)."""

    def __init__(self, latent_dim: int = 16, out_dim: int = REAFF_DIM) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.out_dim = int(out_dim)
        self.linear = nn.Linear(self.latent_dim, self.out_dim)
        self.register_buffer("res_mean", torch.zeros(self.out_dim, dtype=torch.float32))
        self.register_buffer("res_std", torch.ones(self.out_dim, dtype=torch.float32))
        self.register_buffer("_reaff_idx", torch.tensor(REAFF_CHANNELS, dtype=torch.long), persistent=False)
        self._np_cache_sig: tuple[int, ...] | None = None
        self._np_cache: dict[str, np.ndarray] | None = None

    def forward(self, z_pred: torch.Tensor) -> torch.Tensor:
        return self.linear(z_pred.detach().to(torch.float32))

    def compute_exafference(self, z_pred: torch.Tensor, obs_now: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute Z-whitened 18-ch exafference and 3 semantic sub-band magnitudes."""
        x_hat = self.forward(z_pred)
        x_true = obs_now.index_select(-1, self._reaff_idx).to(torch.float32)
        e_whitened = (x_true - x_hat - self.res_mean) / self.res_std.clamp(min=1e-4)
        return {
            "x_hat": x_hat,
            "e_exaff": e_whitened,
            "inertial_rms": torch.sqrt((e_whitened[..., REAFF_INERTIAL_SLICE] ** 2).mean(dim=-1) + 1e-8),
            "kinematic_rms": torch.sqrt((e_whitened[..., REAFF_KINEMATIC_SLICE] ** 2).mean(dim=-1) + 1e-8),
            "friction_rms": torch.sqrt((e_whitened[..., REAFF_FRICTION_SLICE] ** 2).mean(dim=-1) + 1e-8),
            "exaff_rms": torch.sqrt((e_whitened ** 2).mean(dim=-1) + 1e-8),
        }

    def _sync_np_cache(self) -> dict[str, np.ndarray]:
        sig = (
            self.linear.weight._version,
            self.linear.bias._version,
            self.res_mean._version,
            self.res_std._version,
        )
        if self._np_cache is None or self._np_cache_sig != sig:
            res_mean = self.res_mean.detach().cpu().numpy().astype(np.float32, copy=True)
            res_std = np.maximum(1e-4, self.res_std.detach().cpu().numpy().astype(np.float32, copy=True))
            inv_std = (1.0 / res_std).astype(np.float32, copy=True)
            wt = self.linear.weight.detach().cpu().numpy().T.astype(np.float32, copy=True)
            b = self.linear.bias.detach().cpu().numpy().astype(np.float32, copy=True)
            self._np_cache = {
                "wt": wt,
                "b": b,
                "res_mean": res_mean,
                "res_std": res_std,
                "inv_std": inv_std,
                "wt_inv": (wt * inv_std[None, :]).astype(np.float32, copy=True),
                "b_inv": ((b + res_mean) * inv_std).astype(np.float32, copy=True),
                "idx18": np.asarray(REAFF_CHANNELS, dtype=np.int64),
                "buf18": np.empty(18, dtype=np.float32),
            }
            self._np_cache_sig = sig
        return self._np_cache

    def exafference_np(self, z_pred_np: np.ndarray, obs_now_np: np.ndarray) -> np.ndarray:
        """Fast 1-step NumPy Z-whitened 18-ch exafference `(x18 - (z_pred @ W^T + b) - mean) / std`."""
        c = self._sync_np_cache()
        zp = z_pred_np if isinstance(z_pred_np, np.ndarray) and z_pred_np.dtype == np.float32 else np.asarray(z_pred_np, dtype=np.float32)
        ob = obs_now_np if isinstance(obs_now_np, np.ndarray) and obs_now_np.dtype == np.float32 else np.asarray(obs_now_np, dtype=np.float32)
        if ob.ndim == 1:
            buf = c["buf18"]
            buf[:16] = ob[:16]
            buf[16] = ob[18]
            buf[17] = ob[19]
            return buf * c["inv_std"] - (zp @ c["wt_inv"] + c["b_inv"])
        return ob[..., c["idx18"]] * c["inv_std"] - (zp @ c["wt_inv"] + c["b_inv"])

    def export_weights_dict(self, sig_digits: int = 7) -> dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "out_dim": self.out_dim,
            "reaff_channels": list(REAFF_CHANNELS),
            "weight": _round_list(self.linear.weight, sig_digits),
            "bias": _round_list(self.linear.bias, sig_digits),
            "res_mean": _round_list(self.res_mean, sig_digits),
            "res_std": _round_list(self.res_std, sig_digits),
        }

    @classmethod
    def from_weights_dict(cls, data: dict[str, Any]) -> "ReafferenceDecoder":
        dec = cls(latent_dim=int(data["latent_dim"]), out_dim=int(data["out_dim"]))
        with torch.no_grad():
            dec.linear.weight.copy_(torch.tensor(data["weight"], dtype=torch.float32))
            dec.linear.bias.copy_(torch.tensor(data["bias"], dtype=torch.float32))
            dec.res_mean.copy_(torch.tensor(data["res_mean"], dtype=torch.float32))
            dec.res_std.copy_(torch.tensor(data["res_std"], dtype=torch.float32))
        dec.eval()
        return dec


@torch.no_grad()
def fit_reafference_decoder(
    model: LatentWorldModel,
    obs_episodes: Sequence[np.ndarray],
    act_episodes: Sequence[np.ndarray],
    *,
    ridge: float = 1e-2,
    calib_split: float = 0.25,
) -> tuple[ReafferenceDecoder, dict[str, Any]]:
    """Fit detached linear `ReafferenceDecoder (16->18)` strictly on standard-physics transitions."""
    model.eval()
    zs_list: list[torch.Tensor] = []
    ys_list: list[torch.Tensor] = []
    idx18 = torch.tensor(REAFF_CHANNELS, dtype=torch.long)

    for obs_ep, act_ep in zip(obs_episodes, act_episodes):
        obs_t = torch.as_tensor(obs_ep, dtype=torch.float32)
        act_t = torch.as_tensor(act_ep, dtype=torch.float32).clamp(-1.0, 1.0)
        n_steps = min(obs_t.shape[0] - 2, act_t.shape[0] - 1)
        if n_steps <= 0:
            continue
        z_prev = model.encode(obs_t[1 : 1 + n_steps], obs_t[0:n_steps]).detach()
        z_pred = model.predict_next(z_prev, act_t[1 : 1 + n_steps]).detach()
        y_18 = obs_t[2 : 2 + n_steps].index_select(-1, idx18)
        zs_list.append(z_pred)
        ys_list.append(y_18)

    if not zs_list:
        raise ValueError("No valid transitions provided to fit_reafference_decoder")

    z_all = torch.cat(zs_list, dim=0)
    y_all = torch.cat(ys_list, dim=0)
    n_tot = z_all.shape[0]
    n_cal = max(64, min(n_tot // 2, int(round(n_tot * calib_split))))
    z_tr, y_tr = z_all[:-n_cal], y_all[:-n_cal]
    z_cal, y_cal = z_all[-n_cal:], y_all[-n_cal:]

    ones = torch.ones((z_tr.shape[0], 1), dtype=torch.float32)
    x_aug = torch.cat([z_tr, ones], dim=-1)  # (N, 17)
    xtx = x_aug.T @ x_aug
    reg_diag = torch.full((x_aug.shape[1],), float(ridge), dtype=torch.float32)
    reg_diag[-1] = 1e-6  # minimal penalty on bias
    wb = torch.linalg.solve(xtx + torch.diag(reg_diag), x_aug.T @ y_tr)  # (17, 18)

    dec = ReafferenceDecoder(latent_dim=model.config.latent_dim, out_dim=REAFF_DIM)
    dec.linear.weight.copy_(wb[:-1].T)
    dec.linear.bias.copy_(wb[-1])

    res_cal = y_cal - dec.forward(z_cal)
    r_mean = res_cal.mean(dim=0)
    r_std = res_cal.std(dim=0, unbiased=False).clamp(min=1e-3)
    dec.res_mean.copy_(r_mean)
    dec.res_std.copy_(r_std)
    dec.eval()

    stats = {
        "train_samples": int(z_tr.shape[0]),
        "calib_samples": int(z_cal.shape[0]),
        "calib_rmse": float(torch.sqrt((res_cal ** 2).mean()).item()),
        "res_std_min": float(r_std.min().item()),
        "res_std_max": float(r_std.max().item()),
    }
    return dec, stats


def export_browser_weights_dict(
    model: LatentWorldModel,
    sig_digits: int = 7,
    *,
    include_reaff: bool = False,
) -> dict[str, Any]:
    """Serialize compact Vanilla-JS-compatible weights & calibration buffers."""
    model.eval()
    out: dict[str, Any] = {
        "schema_version": LATENT_WORLD_SCHEMA_VERSION,
        "config": model.config.to_dict(),
        "world_obs_indices": list(WORLD_OBS_INDICES),
        "pose_channel_names": list(POSE_CHANNEL_NAMES),
        "obs_mean": _round_list(model.obs_mean, sig_digits),
        "obs_std": _round_list(model.obs_std, sig_digits),
        "encoder": _export_dual_encoder_dict(model.encoder, sig_digits),
        "target_encoder": _export_dual_encoder_dict(model.target_encoder, sig_digits),
        "predictor": _export_predictor_dict(model.predictor, sig_digits),
        "pose_decoder": _export_mlp_dict(model.pose_decoder, sig_digits),
        "calibration": {
            "calibrated": bool(int(model.calibrated.item()) != 0),
            "use_log1p_z": bool(int(model.use_log1p_z.item()) != 0),
            "r1_mean": _round_list(model.r1_mean, sig_digits),
            "r1_whiten": _round_list(model.r1_whiten, sig_digits),
            "s1_base_mean": float(model.s1_base_mean.item()),
            "s1_base_std": float(model.s1_base_std.item()),
            "r3_mean": _round_list(model.r3_mean, sig_digits),
            "r3_whiten": _round_list(model.r3_whiten, sig_digits),
            "s3_base_mean": float(model.s3_base_mean.item()),
            "s3_base_std": float(model.s3_base_std.item()),
        },
    }
    if include_reaff and model.reaff_decoder is not None:
        out["reaff_decoder"] = model.reaff_decoder.export_weights_dict(sig_digits=sig_digits)
    return out


def save_browser_weights_json(model: LatentWorldModel, path: str | Path, sig_digits: int = 7) -> int:
    """Save compact browser weights JSON and return file byte size."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = export_browser_weights_dict(model, sig_digits=sig_digits)
    text = json.dumps(payload, separators=(",", ":"))
    p.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


class _OnnxStepWrapper(nn.Module):
    """Single-step exportable wrapper: (obs_prev2, obs_prev, action_prev, obs_now) -> (z_tgt, z_pred, pose_pred, z_score)."""

    def __init__(self, model: LatentWorldModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        obs_prev2: torch.Tensor,
        obs_prev: torch.Tensor,
        action_prev: torch.Tensor,
        obs_now: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_prev = self.model.encode(obs_prev, obs_prev2)
        z_pred = self.model.predict_next(z_prev, action_prev)
        z_tgt = self.model.encode_target(obs_now, obs_prev)
        pose_pred = self.model.decode_pose(z_pred)
        surp = self.model.compute_residual_surprise(z_tgt - z_pred, None)
        return z_tgt, z_pred, pose_pred, surp["z_score"]


def export_onnx(model: LatentWorldModel, path: str | Path, strict: bool = False) -> dict[str, Any]:
    """Guarded ONNX export using `torch.onnx.export` when `onnx` is installed."""
    has_onnx = importlib.util.find_spec("onnx") is not None
    has_onnxscript = importlib.util.find_spec("onnxscript") is not None
    if not has_onnx:
        status = {
            "exported": False,
            "backend": "onnx",
            "path": str(path),
            "onnx_installed": False,
            "onnxscript_installed": has_onnxscript,
            "reason": "Optional `onnx` package is not installed in this environment; using embedded Vanilla JS weights JSON fallback.",
        }
        if strict:
            raise RuntimeError(status["reason"])
        return status

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    wrapper = _OnnxStepWrapper(model).eval()
    dummy_obs = torch.zeros(1, model.config.raw_obs_dim, dtype=torch.float32)
    dummy_act = torch.zeros(1, model.config.action_dim, dtype=torch.float32)
    try:
        torch.onnx.export(
            wrapper,
            (dummy_obs, dummy_obs, dummy_act, dummy_obs),
            str(p),
            input_names=["obs_prev2", "obs_prev", "action_prev", "obs_now"],
            output_names=["z_tgt", "z_pred", "pose_pred", "z_score"],
            dynamic_axes={
                "obs_prev2": {0: "batch"},
                "obs_prev": {0: "batch"},
                "action_prev": {0: "batch"},
                "obs_now": {0: "batch"},
            },
            opset_version=17,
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


def save_checkpoint(
    model: LatentWorldModel,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": LATENT_WORLD_SCHEMA_VERSION,
            "config": model.config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        p,
    )


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[LatentWorldModel, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    cfg = LatentWorldConfig.from_dict(ckpt["config"])
    model = LatentWorldModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("metadata", {})
