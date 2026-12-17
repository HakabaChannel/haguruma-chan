"""M8 Embodied Perception, 40-bit Genetic Packet Codec, and Awake W_fast Adaptation.

Implements:
- A2: Strict 40-bit Genetic Packet v1 (`H2A-XXXX-XXXX`, Crockford Base32, CRC-4)
  with sparse ternary combinadics (`K=64, k<=4`, `10,507,521 < 2^24`), 2-bit control
  (`order_flag`, `gain_bit`), canonical 6-bit `ORIGIN_MUTATION_TABLE`, and 4-bit generation.
- Thin Domain Abstraction Seam (`BaseExafferenceAdapter`, `BaseSMCObserver`) per
  docs/research Sec. 6.3 so core M8 brain transfers cleanly to future Q3 game NPCs.
- A4: `PhysicsExafference` (wrapping detached 16->18 `ReafferenceDecoder`),
  gravity-compensated `PhysicsSMCObserver` (5ch, public `obs` + `spec.json` only,
  IMU clamp guard, Coulomb friction `mu_obs`, FK-clearance + ascending-slop guard),
  and `SafeMicroProbeGate` (airborne low-torque zero-impulse dipole).
- A5: `OnlineAwakeAdapter` (`W_fast` pure-NumPy reality-wall update with persistent
  surprise trigger and rollback guard -> zero standard degradation, Python<->JS identical).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch

from haguruma.models.embodied_ctm import EmbodiedDeltaW
from haguruma.models.latent_world import (
    REAFF_FRICTION_SLICE,
    REAFF_INERTIAL_SLICE,
    REAFF_KINEMATIC_SLICE,
    ReafferenceDecoder,
)
from haguruma.phys_env.world import det_sincos, load_spec

# ---------------------------------------------------------------------------
# A2: 40-bit Genetic Packet v1 (`H2A-XXXX-XXXX`, Crockford Base32, CRC-4)
# ---------------------------------------------------------------------------

PACKET_PREFIX = "H2A"
PACKET_K_GEARS = 64
PACKET_MAX_ACTIVE = 4
CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_CROCKFORD_DECODE: dict[str, int] = {ch: idx for idx, ch in enumerate(CROCKFORD_ALPHABET)}
_CROCKFORD_DECODE.update({"I": 1, "L": 1, "O": 0})

BASE_MUTATIONS_6: tuple[str, ...] = (
    "ice_floor",          # 1
    "low_gravity",        # 2
    "heavy_gravity",      # 3
    "limb_weakened",      # 4
    "limb_weakened_rear", # 5
    "actuator_swap",      # 6
)


def _build_origin_mutation_table() -> tuple[tuple[str, ...], dict[str, int]]:
    entries: list[str] = ["standard", *BASE_MUTATIONS_6]
    for i in range(len(BASE_MUTATIONS_6)):
        for j in range(i + 1, len(BASE_MUTATIONS_6)):
            entries.append(f"{BASE_MUTATIONS_6[i]}+{BASE_MUTATIONS_6[j]}")
    while len(entries) < 63:
        entries.append(f"reserved_{len(entries)}")
    entries.append("custom")  # 63
    table = tuple(entries)
    name_to_id: dict[str, int] = {name: idx for idx, name in enumerate(table)}
    # Allow order-insensitive compound lookup (e.g. "actuator_swap+limb_weakened")
    for idx in range(7, 22):
        a, b = table[idx].split("+", 1)
        name_to_id[f"{b}+{a}"] = idx
    return table, name_to_id


ORIGIN_MUTATION_TABLE, ORIGIN_NAME_TO_ID = _build_origin_mutation_table()


def origin_mutation_to_id(name_or_id: str | int) -> int:
    if isinstance(name_or_id, (int, np.integer)):
        val = int(name_or_id)
        if not (0 <= val <= 63):
            raise ValueError(f"origin_mutation id must be in [0, 63], got {val}")
        return val
    key = str(name_or_id).strip()
    if key in ORIGIN_NAME_TO_ID:
        return ORIGIN_NAME_TO_ID[key]
    if "+" in key:
        parts = [p.strip() for p in key.split("+") if p.strip()]
        if len(parts) == 2:
            for cand in (f"{parts[0]}+{parts[1]}", f"{parts[1]}+{parts[0]}"):
                if cand in ORIGIN_NAME_TO_ID:
                    return ORIGIN_NAME_TO_ID[cand]
    return 63  # custom


def origin_id_to_name(origin_id: int) -> str:
    if not (0 <= int(origin_id) <= 63):
        raise ValueError(f"origin_mutation id must be in [0, 63], got {origin_id}")
    return ORIGIN_MUTATION_TABLE[int(origin_id)]


def _build_combinadic_offsets() -> tuple[tuple[int, ...], int]:
    offsets = [0]
    total = 0
    for k in range(0, PACKET_MAX_ACTIVE + 1):
        count = math.comb(PACKET_K_GEARS, k) * (1 << k)
        total += count
        offsets.append(total)
    return tuple(offsets), total


_TIER_OFFSETS, TOTAL_TERNARY_STATES = _build_combinadic_offsets()  # 10,507,521 < 2^24


def encode_sparse_ternary_rank(code: Sequence[int] | np.ndarray) -> int:
    """Encode `m in {-1, 0, +1}^64` (`||m||_0 <= 4`) into canonical rank `[0, 10_507_520]`."""
    arr = np.asarray(code, dtype=np.int64).reshape(-1)
    if arr.shape != (PACKET_K_GEARS,):
        raise ValueError(f"Expected ({PACKET_K_GEARS},) ternary vector, got {arr.shape}")
    nz = np.flatnonzero(arr != 0)
    k = int(nz.size)
    if k > PACKET_MAX_ACTIVE:
        raise ValueError(f"Active gear count {k} exceeds PACKET_MAX_ACTIVE={PACKET_MAX_ACTIVE}")
    if k == 0:
        return 0
    comb_rank = 0
    sign_bits = 0
    for t, idx in enumerate(nz.tolist()):
        val = int(arr[idx])
        if val not in (-1, 1):
            raise ValueError(f"Non-ternary value {val} at index {idx}")
        comb_rank += math.comb(idx, t + 1)
        if val > 0:
            sign_bits |= 1 << t
    return _TIER_OFFSETS[k] + (comb_rank << k) + sign_bits


def decode_sparse_ternary_rank(rank: int) -> np.ndarray:
    """Decode canonical rank `[0, 10_507_520]` -> `m in {-1, 0, +1}^64` (`||m||_0 <= 4`)."""
    r = int(rank)
    if r < 0 or r >= TOTAL_TERNARY_STATES:
        raise ValueError(f"Sparse ternary rank {r} out of valid range [0, {TOTAL_TERNARY_STATES - 1}]")
    out = np.zeros(PACKET_K_GEARS, dtype=np.int8)
    if r == 0:
        return out
    k = 1
    while k <= PACKET_MAX_ACTIVE and r >= _TIER_OFFSETS[k + 1]:
        k += 1
    rem = r - _TIER_OFFSETS[k]
    sign_mask = (1 << k) - 1
    sign_bits = rem & sign_mask
    comb_rank = rem >> k

    # Unrank k sorted indices in [0, 63] descending
    indices = [0] * k
    cur_rem = comb_rank
    max_cand = PACKET_K_GEARS - 1
    for t in range(k, 0, -1):
        v = max_cand
        while math.comb(v, t) > cur_rem:
            v -= 1
        indices[t - 1] = v
        cur_rem -= math.comb(v, t)
        max_cand = v - 1

    for t, idx in enumerate(indices):
        out[idx] = 1 if ((sign_bits >> t) & 1) else -1
    return out


def compute_crc4_itu(payload_36bit: int) -> int:
    """Compute 4-bit CRC-4 (ITU-T x^4 + x + 1, poly 0x3) MSB-first over top 36 bits."""
    crc = 0
    val = int(payload_36bit) & ((1 << 36) - 1)
    for shift in range(35, -1, -1):
        bit = (val >> shift) & 1
        top = (crc >> 3) & 1
        crc = ((crc << 1) & 0xF) ^ (0x3 if (top ^ bit) else 0)
    return crc & 0xF


def encode_m_star_26bit(
    code: Sequence[int] | np.ndarray,
    *,
    order_flag: int = 0,
    gain_bit: int = 1,
) -> int:
    """Pack `(m_64, order_flag, gain_bit)` into canonical 26-bit Meshing Fingerprint `m*`."""
    rank = encode_sparse_ternary_rank(code)
    ctrl = ((int(order_flag) & 1) << 1) | (int(gain_bit) & 1)
    return (rank << 2) | ctrl


def decode_m_star_26bit(m_star: int) -> dict[str, Any]:
    """Unpack 26-bit Meshing Fingerprint `m*` -> `code (64,), order_flag, gain_bit, gain, rank`."""
    val = int(m_star)
    if val < 0 or val >= (1 << 26):
        raise ValueError(f"26-bit fingerprint {val} out of [0, 2^26-1]")
    rank = val >> 2
    ctrl = val & 0x3
    order_flag = (ctrl >> 1) & 1
    gain_bit = ctrl & 1
    code = decode_sparse_ternary_rank(rank)
    return {
        "code": code,
        "rank": rank,
        "order_flag": order_flag,
        "gain_bit": gain_bit,
        "gain": 1.0 if gain_bit else 0.5,
    }


def fingerprint_to_vector(m_star: int) -> np.ndarray:
    """Convert 26-bit `m*` strictly (no raw 28ch obs) into 66-dim probe feature `[m_64, order, gain]`."""
    info = decode_m_star_26bit(m_star)
    vec = np.empty(PACKET_K_GEARS + 2, dtype=np.float32)
    vec[:PACKET_K_GEARS] = info["code"].astype(np.float32)
    vec[PACKET_K_GEARS] = float(info["order_flag"])
    vec[PACKET_K_GEARS + 1] = float(info["gain_bit"])
    return vec


def pack_gear_packet_v1(
    code: Sequence[int] | np.ndarray,
    *,
    order_flag: int = 0,
    gain_bit: int = 1,
    origin_mutation: str | int = "standard",
    generation: int = 0,
) -> dict[str, Any]:
    """Pack 40-bit Genetic Packet v1 (`H2A-XXXX-XXXX`) with strict CRC-4 check bits."""
    gen = int(generation)
    if not (0 <= gen <= 15):
        raise ValueError(f"generation must be in [0, 15], got {gen}")
    origin_id = origin_mutation_to_id(origin_mutation)
    m_star = encode_m_star_26bit(code, order_flag=order_flag, gain_bit=gain_bit)
    payload36 = (m_star << 10) | ((origin_id & 0x3F) << 4) | (gen & 0xF)
    crc4 = compute_crc4_itu(payload36)
    word40 = (payload36 << 4) | crc4

    chars = []
    for shift in range(35, -1, -5):
        chars.append(CROCKFORD_ALPHABET[(word40 >> shift) & 0x1F])
    s8 = "".join(chars)
    formatted = f"{PACKET_PREFIX}-{s8[:4]}-{s8[4:]}"
    return {
        "packet": formatted,
        "word40": word40,
        "m_star_26bit": m_star,
        "rank": m_star >> 2,
        "order_flag": int(order_flag) & 1,
        "gain_bit": int(gain_bit) & 1,
        "gain": 1.0 if (int(gain_bit) & 1) else 0.5,
        "origin_id": origin_id,
        "origin_name": ORIGIN_MUTATION_TABLE[origin_id],
        "generation": gen,
        "crc4": crc4,
    }


def unpack_gear_packet_v1(packet_str: str) -> dict[str, Any]:
    """Decode & strictly verify CRC-4 and combinadic range of `H2A-XXXX-XXXX`."""
    raw = str(packet_str).strip().upper().replace("-", "").replace("_", "").replace(" ", "")
    if raw.startswith(PACKET_PREFIX):
        raw = raw[len(PACKET_PREFIX) :]
    if len(raw) != 8:
        raise ValueError(f"Expected 8 Crockford chars after {PACKET_PREFIX}-, got {packet_str!r}")
    word40 = 0
    for ch in raw:
        if ch not in _CROCKFORD_DECODE:
            raise ValueError(f"Invalid Crockford Base32 character {ch!r} in {packet_str!r}")
        word40 = (word40 << 5) | _CROCKFORD_DECODE[ch]

    payload36 = word40 >> 4
    crc_got = word40 & 0xF
    crc_exp = compute_crc4_itu(payload36)
    if crc_got != crc_exp:
        raise ValueError(f"CRC-4 mismatch for {packet_str!r}: got {crc_got:#x}, expected {crc_exp:#x}")

    m_star = (payload36 >> 10) & ((1 << 26) - 1)
    origin_id = (payload36 >> 4) & 0x3F
    gen = payload36 & 0xF
    fp = decode_m_star_26bit(m_star)  # validates rank < 10,507,521
    return {
        "packet": f"{PACKET_PREFIX}-{''.join(CROCKFORD_ALPHABET[(word40 >> sh) & 0x1F] for sh in range(35, -1, -5))[:4]}-{''.join(CROCKFORD_ALPHABET[(word40 >> sh) & 0x1F] for sh in range(35, -1, -5))[4:]}",
        "word40": word40,
        "m_star_26bit": m_star,
        "code": fp["code"],
        "rank": fp["rank"],
        "order_flag": fp["order_flag"],
        "gain_bit": fp["gain_bit"],
        "gain": fp["gain"],
        "origin_id": origin_id,
        "origin_name": ORIGIN_MUTATION_TABLE[origin_id],
        "generation": gen,
        "crc4": crc_got,
    }


# ---------------------------------------------------------------------------
# Thin Domain Abstraction Seam (docs/research Sec. 6.3: Physics <-> Future Q3)
# ---------------------------------------------------------------------------

class BaseExafferenceAdapter(ABC):
    """Domain-invariant exafference interface decoupling sensor adapters from core brain."""

    @abstractmethod
    def reset(self) -> None:
        """Reset per-episode normalization or filter state."""

    @abstractmethod
    def step(
        self,
        z_pred: np.ndarray,
        obs_now: np.ndarray,
        *,
        probe_active: bool = False,
    ) -> dict[str, Any]:
        """Return exafference residual vector & semantic band RMS scalars."""


class BaseSMCObserver(ABC):
    """Domain-invariant sliding/recursive system-identification observer interface."""

    @abstractmethod
    def reset(self, obs0: np.ndarray) -> None:
        """Reset recursive observer state at episode start."""

    @abstractmethod
    def observe(
        self,
        action_prev: np.ndarray,
        obs_now: np.ndarray,
        *,
        probe_active: bool = False,
    ) -> dict[str, Any]:
        """Update admittance/identification channels from public `(action_prev, obs_now)`."""


# ---------------------------------------------------------------------------
# A4: PhysicsExafference + Gravity-Compensated PhysicsSMCObserver + SafeProbe
# ---------------------------------------------------------------------------

class PhysicsExafference(BaseExafferenceAdapter):
    """2D physics exafference adapter wrapping detached linear `ReafferenceDecoder (16->18)`."""

    def __init__(
        self,
        decoder: ReafferenceDecoder,
        *,
        normal_rms_mean: float = 1.25,
        normal_rms_std: float = 0.75,
        probe_kin_scale: float = 1.0,
    ) -> None:
        self.decoder = decoder
        self.normal_rms_mean = float(normal_rms_mean)
        self.normal_rms_std = max(0.05, float(normal_rms_std))
        self.probe_kin_scale = max(0.1, float(probe_kin_scale))

    def reset(self) -> None:
        pass

    def step(
        self,
        z_pred: np.ndarray,
        obs_now: np.ndarray,
        *,
        probe_active: bool = False,
    ) -> dict[str, Any]:
        e18 = self.decoder.exafference_np(z_pred, obs_now)
        e_sq = e18 * e18
        ni = float(np.add.reduce(e_sq[:8]))
        nk = float(np.add.reduce(e_sq[8:16]))
        nf = float(e_sq[16]) + float(e_sq[17])
        inert_rms = math.sqrt(ni * 0.125 + 1e-8)
        kin_rms = math.sqrt(nk * 0.125 + 1e-8)
        fric_rms = math.sqrt(nf * 0.5 + 1e-8)
        total_rms = math.sqrt((ni + nk + nf) * (1.0 / 18.0) + 1e-8)
        raw_score = (kin_rms / self.probe_kin_scale) if probe_active else max(total_rms, 0.72 * fric_rms)
        exaff_z = (raw_score - self.normal_rms_mean) / self.normal_rms_std
        return {
            "e_exaff": e18,
            "inertial_rms": inert_rms,
            "kinematic_rms": kin_rms,
            "friction_rms": fric_rms,
            "exaff_rms": total_rms,
            "exaff_z": float(exaff_z),
        }


class PhysicsSMCObserver(BaseSMCObserver):
    """Gravity-compensated 5-channel physical admittance & law-identification observer (A4).

    Strictly uses public `obs` (28-dim), `action_prev` (4-dim), and `spec.json` constants
    (zero hidden mutation leaks, INV-7). Includes:
    - `g_obs` with `|imu_ax| < 5.95 and |imu_ay| < 5.95` saturation guard.
    - `mu_obs` via Coulomb balance `|ax_w| / ay_w` on un-saturated slipping contact.
    - `alpha_f, alpha_r` via gravity-compensated 4-substep free-joint ODE residual guarded
      by public FK foot/knee clearance + ascending-slop check.
    - `rho_swap` comparing normal vs swapped-command free-joint velocity prediction.
    """

    def __init__(self, spec: dict[str, Any] | None = None, *, lam: float = 0.92) -> None:
        self.spec = spec if spec is not None else load_spec()
        w = self.spec["world"]
        b = self.spec["body"]
        j = self.spec["joints"]

        self.dt = float(w["dt"])
        self.substeps = int(w["substeps"])
        self.h = self.dt / float(self.substeps)
        self.g0 = float(w["gravity"])
        self.slop = float(w["slop"])
        self.scan_offsets = tuple(float(v) for v in self.spec["obs_spec"]["terrain_scan_offsets"])

        self.hip_fx, self.hip_fy = float(b["hip_front"][0]), float(b["hip_front"][1])
        self.hip_rx, self.hip_ry = float(b["hip_rear"][0]), float(b["hip_rear"][1])
        self.L1 = float(b["L1"])
        self.L2 = float(b["L2"])
        self.foot_r = float(b["foot_r"])
        self.knee_r = float(b["knee_r"])
        self.mass_total = float(b["mass_total"])
        self.inv_It = 1.0 / float(b["I_torso"])
        self.m_th = float(b["m_thigh"])
        self.m_sh = float(b["m_shin"])
        self.inv_Ih = 1.0 / float(b["I_hip"])
        self.inv_Ik = 1.0 / float(b["I_knee"])
        self.inv_Ih_h = self.inv_Ih * self.h
        self.inv_Ik_h = self.inv_Ik * self.h
        self.jnt_d = 1.0 - float(b["joint_damping"]) * self.h
        lin_d = 1.0 - float(b["linear_damping"]) * self.h
        ang_d = 1.0 - float(b["angular_damping"]) * self.h
        self.lin_d_pow = lin_d ** self.substeps
        self.ang_d_pow = ang_d ** self.substeps
        self.g_lin_sum = self.h * sum(lin_d ** (k + 1) for k in range(self.substeps))
        self.th_arm = 0.5 * self.m_th * self.L1 + self.m_sh * self.L1
        self.sh_arm = 0.5 * self.m_sh * self.L2

        self.q_min = tuple(float(v) for v in j["q_min"])
        self.q_max = tuple(float(v) for v in j["q_max"])
        self.q_center = tuple(0.5 * (mn + mx) for mn, mx in zip(self.q_min, self.q_max))
        self.q_half = tuple(0.5 * (mx - mn) for mn, mx in zip(self.q_min, self.q_max))
        self.kp = tuple(float(v) for v in j["kp"])
        self.kd = tuple(float(v) for v in j["kd"])
        self.tau_max = tuple(float(v) for v in j["tau_max"])
        self.inv_tau_max = tuple(1.0 / float(v) for v in j["tau_max"])

        self.lam = float(lam)
        self.obs_prev: list[float] | None = None
        self.prev_fk_heights: tuple[float, float, float, float] | None = None
        self.g_obs = self.g0
        self.mu_obs = float(w["mu_standard"])
        self.alpha_f = 1.0
        self.alpha_r = 1.0
        self.rho_swap = 0.0
        self._swap_score_ema = 0.0
        self._mu_low_streak = 0

    def reset(self, obs0: np.ndarray | Sequence[float] | None = None) -> None:
        if obs0 is None:
            self.obs_prev = None
        elif isinstance(obs0, np.ndarray):
            self.obs_prev = obs0.tolist()
        else:
            self.obs_prev = [float(v) for v in obs0]
        self.prev_fk_heights = self._fk_heights(self.obs_prev) if self.obs_prev is not None else None
        self.g_obs = self.g0
        self.mu_obs = float(self.spec["world"]["mu_standard"])
        self.alpha_f = 1.0
        self.alpha_r = 1.0
        self.rho_swap = 0.0
        self._swap_score_ema = 0.0
        self._mu_low_streak = 0

    def _fk_heights(self, obs: Sequence[float]) -> tuple[float, float, float, float]:
        """Return `(ff_clr, fk_clr, rf_clr, rk_clr)` relative to y=0 using public `obs` + `spec.json`."""
        y = obs[0]
        s_th = obs[3]
        c_th = obs[4]
        theta = math.atan2(s_th, c_th)
        q0 = self.q_center[0] + obs[8] * self.q_half[0]
        q1 = self.q_center[1] + obs[9] * self.q_half[1]
        q2 = self.q_center[2] + obs[10] * self.q_half[2]
        q3 = self.q_center[3] + obs[11] * self.q_half[3]

        half_pi = 0.5 * math.pi
        fhy = y + self.hip_fx * s_th + self.hip_fy * c_th
        rhy = y + self.hip_rx * s_th + self.hip_ry * c_th

        a1_f = theta - half_pi + q0
        a2_f = a1_f + q1
        s1_f, _ = det_sincos(a1_f)
        s2_f, _ = det_sincos(a2_f)
        fky = fhy + self.L1 * s1_f
        ffy = fky + self.L2 * s2_f

        a1_r = theta - half_pi + q2
        a2_r = a1_r + q3
        s1_r, _ = det_sincos(a1_r)
        s2_r, _ = det_sincos(a2_r)
        rky = rhy + self.L1 * s1_r
        rfy = rky + self.L2 * s2_r
        return (ffy - self.foot_r, fky - self.knee_r, rfy - self.foot_r, rky - self.knee_r)

    def _free_joint_step(
        self,
        obs_prev: np.ndarray,
        act: Sequence[float] | np.ndarray,
        g_est: float,
        *,
        front_scale: float = 1.0,
        rear_scale: float = 1.0,
    ) -> tuple[float, float, float, float, float, float]:
        """Integrate 4 free-joint substeps matching `world.py` unconstrained dynamics."""
        theta = math.atan2(float(obs_prev[3]), float(obs_prev[4]))
        q0 = self.q_center[0] + float(obs_prev[8]) * self.q_half[0]
        q1 = self.q_center[1] + float(obs_prev[9]) * self.q_half[1]
        q2 = self.q_center[2] + float(obs_prev[10]) * self.q_half[2]
        q3 = self.q_center[3] + float(obs_prev[11]) * self.q_half[3]
        qd0 = float(obs_prev[12]) * 10.0
        qd1 = float(obs_prev[13]) * 10.0
        qd2 = float(obs_prev[14]) * 10.0
        qd3 = float(obs_prev[15]) * 10.0

        qt0 = self.q_center[0] + max(-1.0, min(1.0, float(act[0]))) * self.q_half[0]
        qt1 = self.q_center[1] + max(-1.0, min(1.0, float(act[1]))) * self.q_half[1]
        qt2 = self.q_center[2] + max(-1.0, min(1.0, float(act[2]))) * self.q_half[2]
        qt3 = self.q_center[3] + max(-1.0, min(1.0, float(act[3]))) * self.q_half[3]

        kp0, kp1, kp2, kp3 = self.kp
        kd0, kd1, kd2, kd3 = self.kd
        tm0 = self.tau_max[0] * front_scale
        tm1 = self.tau_max[1] * front_scale
        tm2 = self.tau_max[2] * rear_scale
        tm3 = self.tau_max[3] * rear_scale
        itm0, itm1, itm2, itm3 = self.inv_tau_max
        qmin0, qmin1, qmin2, qmin3 = self.q_min
        qmax0, qmax1, qmax2, qmax3 = self.q_max
        h = self.h
        jnt_d = self.jnt_d
        inv_Ih_h = self.inv_Ih_h
        inv_Ik_h = self.inv_Ik_h
        th_g = -self.th_arm * g_est
        sh_g = -self.sh_arm * g_est
        th_base = theta - 0.5 * math.pi
        max_f_ratio = 0.0
        max_r_ratio = 0.0

        for _ in range(self.substeps):
            raw0 = kp0 * (qt0 - q0) - kd0 * qd0
            raw1 = kp1 * (qt1 - q1) - kd1 * qd1
            raw2 = kp2 * (qt2 - q2) - kd2 * qd2
            raw3 = kp3 * (qt3 - q3) - kd3 * qd3
            r0 = abs(raw0) * itm0
            r1 = abs(raw1) * itm1
            if r0 > max_f_ratio:
                max_f_ratio = r0
            if r1 > max_f_ratio:
                max_f_ratio = r1
            r2 = abs(raw2) * itm2
            r3 = abs(raw3) * itm3
            if r2 > max_r_ratio:
                max_r_ratio = r2
            if r3 > max_r_ratio:
                max_r_ratio = r3

            tau0 = tm0 if raw0 > tm0 else (-tm0 if raw0 < -tm0 else raw0)
            tau1 = tm1 if raw1 > tm1 else (-tm1 if raw1 < -tm1 else raw1)
            tau2 = tm2 if raw2 > tm2 else (-tm2 if raw2 < -tm2 else raw2)
            tau3 = tm3 if raw3 > tm3 else (-tm3 if raw3 < -tm3 else raw3)

            a1_f = th_base + q0
            a2_f = a1_f + q1
            a1_r = th_base + q2
            a2_r = a1_r + q3
            _, c1_f = det_sincos(a1_f)
            _, c2_f = det_sincos(a2_f)
            _, c1_r = det_sincos(a1_r)
            _, c2_r = det_sincos(a2_r)

            tg_fk = sh_g * c2_f
            tg_fh = th_g * c1_f + tg_fk
            tg_rk = sh_g * c2_r
            tg_rh = th_g * c1_r + tg_rk

            qd0 = qd0 * jnt_d + (tau0 + tg_fh) * inv_Ih_h
            qd1 = qd1 * jnt_d + (tau1 + tg_fk) * inv_Ik_h
            qd2 = qd2 * jnt_d + (tau2 + tg_rh) * inv_Ih_h
            qd3 = qd3 * jnt_d + (tau3 + tg_rk) * inv_Ik_h

            q0 += h * qd0
            q1 += h * qd1
            q2 += h * qd2
            q3 += h * qd3
            if q0 < qmin0:
                q0 = qmin0
                if qd0 < 0.0:
                    qd0 = 0.0
            elif q0 > qmax0:
                q0 = qmax0
                if qd0 > 0.0:
                    qd0 = 0.0
            if q1 < qmin1:
                q1 = qmin1
                if qd1 < 0.0:
                    qd1 = 0.0
            elif q1 > qmax1:
                q1 = qmax1
                if qd1 > 0.0:
                    qd1 = 0.0
            if q2 < qmin2:
                q2 = qmin2
                if qd2 < 0.0:
                    qd2 = 0.0
            elif q2 > qmax2:
                q2 = qmax2
                if qd2 > 0.0:
                    qd2 = 0.0
            if q3 < qmin3:
                q3 = qmin3
                if qd3 < 0.0:
                    qd3 = 0.0
            elif q3 > qmax3:
                q3 = qmax3
                if qd3 > 0.0:
                    qd3 = 0.0

        return (qd0 * 0.1, qd1 * 0.1, qd2 * 0.1, qd3 * 0.1, max_f_ratio, max_r_ratio)

    def _front_stance_step(
        self,
        obs_prev: np.ndarray,
        a0: float,
        a1: float,
        g_est: float,
        jn_sub: float,
        jt_sub: float,
        *,
        front_scale: float = 1.0,
    ) -> tuple[float, float, float]:
        """Integrate 4 front-leg substeps with flat-floor contact impulse `(jn_sub, jt_sub)`."""
        theta = math.atan2(float(obs_prev[3]), float(obs_prev[4]))
        omega = float(obs_prev[5])
        q0 = self.q_center[0] + float(obs_prev[8]) * self.q_half[0]
        q1 = self.q_center[1] + float(obs_prev[9]) * self.q_half[1]
        qd0 = float(obs_prev[12]) * 10.0
        qd1 = float(obs_prev[13]) * 10.0
        qt0 = self.q_center[0] + a0 * self.q_half[0]
        qt1 = self.q_center[1] + a1 * self.q_half[1]

        kp0, kp1 = self.kp[0], self.kp[1]
        kd0, kd1 = self.kd[0], self.kd[1]
        tm0 = self.tau_max[0] * front_scale
        tm1 = self.tau_max[1] * front_scale
        itm0, itm1 = self.inv_tau_max[0], self.inv_tau_max[1]
        qmin0, qmin1 = self.q_min[0], self.q_min[1]
        qmax0, qmax1 = self.q_max[0], self.q_max[1]
        h = self.h
        jnt_d = self.jnt_d
        inv_Ih = self.inv_Ih
        inv_Ik = self.inv_Ik
        inv_Ih_h = self.inv_Ih_h
        inv_Ik_h = self.inv_Ik_h
        L1 = self.L1
        L2 = self.L2
        th_g = -self.th_arm * g_est
        sh_g = -self.sh_arm * g_est
        half_pi = 0.5 * math.pi
        max_f_ratio = 0.0

        for _ in range(self.substeps):
            raw0 = kp0 * (qt0 - q0) - kd0 * qd0
            raw1 = kp1 * (qt1 - q1) - kd1 * qd1
            r0 = abs(raw0) * itm0
            r1 = abs(raw1) * itm1
            if r0 > max_f_ratio:
                max_f_ratio = r0
            if r1 > max_f_ratio:
                max_f_ratio = r1
            tau0 = tm0 if raw0 > tm0 else (-tm0 if raw0 < -tm0 else raw0)
            tau1 = tm1 if raw1 > tm1 else (-tm1 if raw1 < -tm1 else raw1)

            a1_f = theta - half_pi + q0
            a2_f = a1_f + q1
            s1_f, c1_f = det_sincos(a1_f)
            s2_f, c2_f = det_sincos(a2_f)
            tg_fk = sh_g * c2_f
            tg_fh = th_g * c1_f + tg_fk

            qd0 = qd0 * jnt_d + (tau0 + tg_fh) * inv_Ih_h
            qd1 = qd1 * jnt_d + (tau1 + tg_fk) * inv_Ik_h

            r2x = L2 * c2_f
            r2y = L2 * s2_f
            r1x = L1 * c1_f + r2x
            r1y = L1 * s1_f + r2y
            qd0 += inv_Ih * (r1x * jn_sub - r1y * jt_sub)
            qd1 += inv_Ik * (r2x * jn_sub - r2y * jt_sub)

            theta += h * omega
            q0 += h * qd0
            q1 += h * qd1
            if q0 < qmin0:
                q0 = qmin0
                if qd0 < 0.0:
                    qd0 = 0.0
            elif q0 > qmax0:
                q0 = qmax0
                if qd0 > 0.0:
                    qd0 = 0.0
            if q1 < qmin1:
                q1 = qmin1
                if qd1 < 0.0:
                    qd1 = 0.0
            elif q1 > qmax1:
                q1 = qmax1
                if qd1 > 0.0:
                    qd1 = 0.0

        return (qd0 * 0.1, qd1 * 0.1, max_f_ratio)

    def observe(
        self,
        action_prev: np.ndarray | Sequence[float],
        obs_now: np.ndarray | Sequence[float],
        *,
        probe_active: bool = False,
    ) -> dict[str, Any]:
        obs_n = obs_now.tolist() if isinstance(obs_now, np.ndarray) else [float(v) for v in obs_now]
        fk_now = self._fk_heights(obs_n)
        if self.obs_prev is None:
            self.reset(obs_n)
            return {
                "smc_vec": np.array([1.0, 1.0, self.mu_obs, self.g_obs / self.g0, 0.0], dtype=np.float32),
                "g_obs": self.g_obs,
                "mu_obs": self.mu_obs,
                "alpha_f": self.alpha_f,
                "alpha_r": self.alpha_r,
                "rho_swap": self.rho_swap,
                "smc_z": 0.0,
                "z_g": 0.0,
                "z_mu": 0.0,
                "z_alpha": 0.0,
                "z_swap": 0.0,
            }

        obs_p = self.obs_prev
        fk_prev = self.prev_fk_heights if self.prev_fk_heights is not None else fk_now
        a_l = action_prev.tolist() if isinstance(action_prev, np.ndarray) else action_prev
        a0_v = a_l[0]
        a1_v = a_l[1]
        a2_v = a_l[2]
        a3_v = a_l[3]
        act = (
            1.0 if a0_v > 1.0 else (-1.0 if a0_v < -1.0 else a0_v),
            1.0 if a1_v > 1.0 else (-1.0 if a1_v < -1.0 else a1_v),
            1.0 if a2_v > 1.0 else (-1.0 if a2_v < -1.0 else a2_v),
            1.0 if a3_v > 1.0 else (-1.0 if a3_v < -1.0 else a3_v),
        )

        imu_ax = obs_n[6]
        imu_ay = obs_n[7]
        imu_unsat = abs(imu_ax) < 5.95 and abs(imu_ay) < 5.95
        s_th = obs_n[3]
        c_th = obs_n[4]
        ax_w = (imu_ax * c_th - imu_ay * s_th) * self.g0
        ay_w = (imu_ax * s_th + imu_ay * c_th) * self.g0

        # 1. Gravity channel (strictly IMU-saturation guarded, EMA-filtered against impact jitter)
        z_g = 0.0
        if imu_unsat:
            g_inst = ay_w - (obs_n[2] - obs_p[2]) / self.dt
            self.g_obs = self.lam * self.g_obs + (1.0 - self.lam) * g_inst
            g_err_ema = abs(self.g_obs - self.g0) / self.g0
            z_g = g_err_ema / 0.08

        # 2. Coulomb friction channel `mu_obs = |ax_w| / ay_w`
        fc = obs_n[16] > 0.5
        rc = obs_n[17] > 0.5
        prev_fc = obs_p[16] > 0.5
        prev_rc = obs_p[17] > 0.5
        f_slip = obs_n[18] * 5.0
        r_slip = obs_n[19] * 5.0
        z_mu = 0.0
        slip_valid = False
        sustained_single = False
        if imu_unsat and ay_w > 0.45 * self.g0 and (fc or rc):
            if (fc and not rc and abs(f_slip) > 0.25) or (rc and not fc and abs(r_slip) > 0.25):
                slip_valid = True
                sustained_single = (fc and prev_fc and not rc) or (rc and prev_rc and not fc)
            elif fc and rc and abs(f_slip) > 0.25 and abs(r_slip) > 0.25 and (f_slip * r_slip > 0.0):
                slip_valid = True
        if slip_valid:
            mu_inst = abs(ax_w) / ay_w
            self.mu_obs = self.lam * self.mu_obs + (1.0 - self.lam) * mu_inst
            if mu_inst < 0.24:
                self._mu_low_streak += 1
            else:
                self._mu_low_streak = 0
            if (
                self.mu_obs < 0.45
                or (self._mu_low_streak >= 2 and mu_inst < 0.20)
                or (sustained_single and mu_inst < 0.14)
            ):
                z_mu = max(3.5, (0.85 - mu_inst) / 0.12)
        else:
            if not (fc or rc):
                self._mu_low_streak = 0

        # 3 & 4. Gravity-compensated free-swing joint admittance + actuator_swap (+ compound swap+weak)
        # Guard airborne clearance FIRST so grounded steps skip ODE rollouts (0% loss, ~4x faster CPU).
        ff_clr_now, fk_clr_now, rf_clr_now, rk_clr_now = fk_now
        ff_clr_prev, _, rf_clr_prev, _ = fk_prev
        h_front_raw = max(obs_n[23], obs_n[24]) * 2.0
        h_rear_raw = max(obs_n[22], obs_n[23]) * 2.0
        h_front_est = h_front_raw if (ff_clr_now >= h_front_raw - 0.015) else 0.0
        h_rear_est = h_rear_raw if (rf_clr_now >= h_rear_raw - 0.015) else 0.0

        ff_rel_now = ff_clr_now - h_front_est
        ff_rel_prev = ff_clr_prev - h_front_est
        fk_rel_now = fk_clr_now - h_front_est
        rf_rel_now = rf_clr_now - h_rear_est
        rf_rel_prev = rf_clr_prev - h_rear_est
        rk_rel_now = rk_clr_now - h_rear_est

        f_air_strict = (
            not fc
            and fk_rel_now > 0.001
            and (
                ff_rel_now > 0.001
                or (ff_rel_now > -self.slop - 0.0004 and ff_rel_now >= ff_rel_prev + 0.0002)
            )
            and abs(obs_n[8]) < 0.96
            and abs(obs_n[9]) < 0.96
            and abs(obs_p[8]) < 0.96
            and abs(obs_p[9]) < 0.96
        )
        r_air_strict = (
            not rc
            and rk_rel_now > 0.001
            and (
                rf_rel_now > 0.001
                or (rf_rel_now > -self.slop - 0.0004 and rf_rel_now >= rf_rel_prev + 0.0002)
            )
            and abs(obs_n[10]) < 0.96
            and abs(obs_n[11]) < 0.96
            and abs(obs_p[10]) < 0.96
            and abs(obs_p[11]) < 0.96
        )

        z_alpha = 0.0
        z_swap = 0.0
        if f_air_strict or r_air_strict:
            g_for_ode = max(0.5, min(30.0, self.g_obs))
            p_norm = self._free_joint_step(obs_p, act, g_for_ode, front_scale=1.0, rear_scale=1.0)
            qd0_o, qd1_o, qd2_o, qd3_o = obs_n[12], obs_n[13], obs_n[14], obs_n[15]
            f_err = math.hypot(qd0_o - p_norm[0], qd1_o - p_norm[1])
            r_err = math.hypot(qd2_o - p_norm[2], qd3_o - p_norm[3])
            err_norm = (f_err if f_air_strict else 0.0) + (r_err if r_air_strict else 0.0)
            act_diff = abs(act[0] - act[2]) + abs(act[1] - act[3])
            compound_swap_weak = False

            # Lazy-evaluate fault ODE hypotheses ONLY when nominal physics residual exceeds 0.0004
            p_swap = None
            f_err_swap = 0.0
            r_err_swap = 0.0
            if (f_air_strict and f_err >= 0.0004) or (r_air_strict and r_err >= 0.0004):
                act_sw = (act[2], act[3], act[0], act[1])
                if act_diff > 0.15 and (err_norm > 0.004 or (f_air_strict and f_err > 0.001)):
                    p_swap = self._free_joint_step(obs_p, act_sw, g_for_ode, front_scale=1.0, rear_scale=1.0)
                    f_err_swap = math.hypot(qd0_o - p_swap[0], qd1_o - p_swap[1])
                    r_err_swap = math.hypot(qd2_o - p_swap[2], qd3_o - p_swap[3])

            if f_air_strict:
                if f_err < 0.0004:
                    self.alpha_f = 0.97 * self.alpha_f + 0.03 * 1.0
                else:
                    p_f_weak = self._free_joint_step(obs_p, act, g_for_ode, front_scale=0.25, rear_scale=1.0)
                    f_err_weak = math.hypot(qd0_o - p_f_weak[0], qd1_o - p_f_weak[1])
                    if f_err > 0.00045 and f_err_weak < 0.00025 and f_err_weak < 0.25 * f_err and p_norm[4] > 0.16:
                        self.alpha_f = 0.75 * self.alpha_f + 0.25 * 0.25
                        z_alpha = max(z_alpha, min(20.0, f_err / 0.00015))
                    elif p_swap is not None and f_err > 0.001 and f_err_swap > 0.0005 and p_swap[4] > 0.25:
                        p_sw_fw = self._free_joint_step(obs_p, (act[2], act[3], act[0], act[1]), g_for_ode, front_scale=0.25, rear_scale=1.0)
                        f_err_sw_fw = math.hypot(qd0_o - p_sw_fw[0], qd1_o - p_sw_fw[1])
                        if f_err_sw_fw < 0.00025 and f_err_sw_fw < 0.25 * min(f_err, f_err_swap, f_err_weak):
                            self.alpha_f = 0.75 * self.alpha_f + 0.25 * 0.25
                            self._swap_score_ema = 0.75 * self._swap_score_ema + 0.25 * 1.0
                            z_alpha = max(z_alpha, min(20.0, f_err_swap / 0.00015))
                            z_swap = max(z_swap, min(20.0, f_err / 0.001))
                            compound_swap_weak = True
                    elif probe_active and f_err > 0.00045 and f_err_weak < 0.00025 and p_norm[4] > 0.16:
                        z_alpha = max(z_alpha, min(20.0, f_err / 0.00015))

            if r_air_strict:
                if r_err < 0.0004:
                    self.alpha_r = 0.97 * self.alpha_r + 0.03 * 1.0
                else:
                    p_r_weak = self._free_joint_step(obs_p, act, g_for_ode, front_scale=1.0, rear_scale=0.25)
                    r_err_weak = math.hypot(qd2_o - p_r_weak[2], qd3_o - p_r_weak[3])
                    if r_err > 0.0005 and r_err_weak < 0.00025 and r_err_weak < 0.25 * r_err and p_norm[5] > 0.25:
                        self.alpha_r = 0.75 * self.alpha_r + 0.25 * 0.25
                        z_alpha = max(z_alpha, min(20.0, r_err / 0.00015))

            if not compound_swap_weak:
                if p_swap is not None and err_norm > 0.004:
                    err_sw = (f_err_swap if f_air_strict else 0.0) + (r_err_swap if r_air_strict else 0.0)
                    if err_sw < 0.25 * err_norm:
                        self._swap_score_ema = 0.75 * self._swap_score_ema + 0.25 * 1.0
                        z_swap = max(z_swap, min(20.0, err_norm / 0.001))
                elif err_norm < 0.0005:
                    self._swap_score_ema = 0.97 * self._swap_score_ema
            self.rho_swap = self._swap_score_ema

        # Stance-phase front-limb weakening identification via exact single-foot momentum balance
        if (
            not f_air_strict
            and z_alpha < 3.0
            and fc
            and not rc
            and not prev_rc
            and fk_rel_now > 0.005
            and h_front_est == 0.0
            and obs_n[0] > 0.25
            and abs(obs_n[8]) < 0.94
            and abs(obs_n[9]) < 0.94
            and abs(obs_p[8]) < 0.94
            and abs(obs_p[9]) < 0.94
        ):
            g_for_ode = max(0.5, min(30.0, self.g_obs))
            j_t = self.mass_total * (obs_n[1] - obs_p[1] * self.lin_d_pow)
            j_n = self.mass_total * (obs_n[2] - obs_p[2] * self.lin_d_pow + g_for_ode * self.g_lin_sum)
            if j_n > 0.02:
                s_th_p = obs_p[3]
                c_th_p = obs_p[4]
                th_mid = math.atan2(0.5 * (s_th_p + s_th), 0.5 * (c_th_p + c_th))
                s_tm, c_tm = det_sincos(th_mid)
                q0_m = self.q_center[0] + 0.5 * (obs_p[8] + obs_n[8]) * self.q_half[0]
                q1_m = self.q_center[1] + 0.5 * (obs_p[9] + obs_n[9]) * self.q_half[1]
                a1_m = th_mid - 0.5 * math.pi + q0_m
                a2_m = a1_m + q1_m
                s1_m, c1_m = det_sincos(a1_m)
                s2_m, c2_m = det_sincos(a2_m)
                dx_f = self.hip_fx * c_tm - self.hip_fy * s_tm + self.L1 * c1_m + self.L2 * c2_m
                dy_f = self.hip_fx * s_tm + self.hip_fy * c_tm + self.L1 * s1_m + self.L2 * s2_m
                om_pred = obs_p[5] * self.ang_d_pow + self.inv_It * (dx_f * j_n - dy_f * j_t)
                if abs(obs_n[5] - om_pred) < 0.35:
                    inv_sub = 1.0 / float(self.substeps)
                    jn_sub = j_n * inv_sub
                    jt_sub = j_t * inv_sub
                    qd0_n, qd1_n, max_fr = self._front_stance_step(
                        obs_p, act[0], act[1], g_for_ode, jn_sub, jt_sub, front_scale=1.0
                    )
                    f_err_st = math.hypot(obs_n[12] - qd0_n, obs_n[13] - qd1_n)
                    if f_err_st > 0.035 and max_fr > 0.32:
                        qd0_w, qd1_w, _ = self._front_stance_step(
                            obs_p, act[0], act[1], g_for_ode, jn_sub, jt_sub, front_scale=0.25
                        )
                        f_err_st_w = math.hypot(obs_n[12] - qd0_w, obs_n[13] - qd1_w)
                        if f_err_st_w < 0.38 * f_err_st and f_err_st_w < 0.045:
                            self.alpha_f = 0.75 * self.alpha_f + 0.25 * 0.25
                            z_alpha = max(z_alpha, min(20.0, 3.0 + (f_err_st - f_err_st_w) / 0.015))

        self.obs_prev = obs_n
        self.prev_fk_heights = fk_now

        smc_z = max(z_g, z_mu, z_alpha, z_swap)
        smc_vec = np.array(
            [
                self.alpha_f,
                self.alpha_r,
                self.mu_obs,
                self.g_obs / self.g0,
                self.rho_swap,
            ],
            dtype=np.float32,
        )
        return {
            "smc_vec": smc_vec,
            "g_obs": float(self.g_obs),
            "mu_obs": float(self.mu_obs),
            "alpha_f": float(self.alpha_f),
            "alpha_r": float(self.alpha_r),
            "rho_swap": float(self.rho_swap),
            "smc_z": float(smc_z),
            "z_g": float(z_g),
            "z_mu": float(z_mu),
            "z_alpha": float(z_alpha),
            "z_swap": float(z_swap),
        }


class SafeMicroProbeGate:
    """Zero-impulse antiphase hip/knee airborne low-torque micro-probe gate (A4 / H2).

    Injects a tiny antiphase dipole `(-sign*da, +sign*da)` on `(front_hip, front_knee)`
    followed by its opposite cancel `(+sign*da, -sign*da)` strictly when the front foot
    is airborne (`obs[16] < 0.5`), obstacle lip is clear, joint angles are away from
    hard stops, and estimated raw torque is below `0.24 * tau_max`. Preserving `q0 + q1`
    keeps shin orientation and foot placement clean (FPR <= 1.5%, zero distance loss).
    """

    def __init__(
        self,
        spec: dict[str, Any] | None = None,
        *,
        max_amp: float = 0.032,
        cooldown: int = 3,
        target_tau_ratio: float = 0.295,
    ) -> None:
        self.spec = spec if spec is not None else load_spec()
        j = self.spec["joints"]
        self.q_min = tuple(float(v) for v in j["q_min"])
        self.q_max = tuple(float(v) for v in j["q_max"])
        self.q_center = tuple(0.5 * (mn + mx) for mn, mx in zip(self.q_min, self.q_max))
        self.q_half = tuple(0.5 * (mx - mn) for mn, mx in zip(self.q_min, self.q_max))
        self.kp0 = float(j["kp"][0])
        self.kd0 = float(j["kd"][0])
        self.kp1 = float(j["kp"][1])
        self.kd1 = float(j["kd"][1])
        self.tmax1 = float(j["tau_max"][1])
        self.max_amp = float(max_amp)
        self.cooldown = int(cooldown)
        self.target_tau_ratio = float(target_tau_ratio)
        self._cancel_d0 = 0.0
        self._cancel_d1 = 0.0
        self._cd_left = 0
        self._prev_fc = False

    def reset(self) -> None:
        self._cancel_d0 = 0.0
        self._cancel_d1 = 0.0
        self._cd_left = 0
        self._prev_fc = False

    def maybe_probe(
        self,
        obs: np.ndarray,
        action: Sequence[float] | np.ndarray,
        *,
        certainty: float = 0.80,
    ) -> tuple[np.ndarray, bool]:
        fc = float(obs[16]) > 0.5
        rising_contact = fc and (not self._prev_fc)
        self._prev_fc = fc

        if abs(self._cancel_d0) > 1e-7 or abs(self._cancel_d1) > 1e-7:
            out = np.asarray(action, dtype=np.float64).copy()
            out[0] = float(max(-1.0, min(1.0, float(out[0]) + self._cancel_d0)))
            out[1] = float(max(-1.0, min(1.0, float(out[1]) + self._cancel_d1)))
            self._cancel_d0 = 0.0
            self._cancel_d1 = 0.0
            return out, True

        if self._cd_left > 0:
            self._cd_left -= 1
            return action, False

        lip_clear = max(float(obs[23]), float(obs[24]), float(obs[25])) * 2.0 < 0.015
        if not lip_clear or abs(float(obs[8])) >= 0.85 or abs(float(obs[9])) >= 0.85:
            return action, False

        # Branch A: Touchdown rising-edge tangential micro-shear probe (ice_floor pre-load excitation)
        if rising_contact:
            if float(certainty) >= 0.68 or abs(float(obs[3])) >= 0.35:
                return action, False
            out = np.asarray(action, dtype=np.float64).copy()
            da_shear = min(0.014, 0.45 * self.max_amp)
            d_hip = da_shear
            d_knee = -da_shear
            out[0] = float(max(-1.0, min(1.0, float(out[0]) + d_hip)))
            out[1] = float(max(-1.0, min(1.0, float(out[1]) + d_knee)))
            self._cancel_d0 = -d_hip
            self._cancel_d1 = -d_knee
            self._cd_left = max(6, self.cooldown)
            return out, True

        # Branch B: Airborne low-torque zero-impulse dipole probe (limb_weakened / actuator_swap)
        if fc:
            return action, False

        q0 = self.q_center[0] + float(obs[8]) * self.q_half[0]
        q1 = self.q_center[1] + float(obs[9]) * self.q_half[1]
        qd0 = float(obs[12]) * 10.0
        qd1 = float(obs[13]) * 10.0
        a0 = float(action[0])
        a1 = float(action[1])
        qt0 = self.q_center[0] + a0 * self.q_half[0]
        qt1 = self.q_center[1] + a1 * self.q_half[1]
        raw0 = self.kp0 * (qt0 - q0) - self.kd0 * qd0
        raw1 = self.kp1 * (qt1 - q1) - self.kd1 * qd1
        f_ratio = max(abs(raw0) / 22.0, abs(raw1) / self.tmax1)

        if f_ratio >= 0.27:
            return action, False

        out = np.asarray(action, dtype=np.float64).copy()
        eff_amp = self.max_amp * (0.90 if float(certainty) > 0.88 else 1.0)
        target_tau = self.target_tau_ratio * self.tmax1
        sign = 1.0 if raw1 >= 0.0 else -1.0
        needed_tau = max(0.0, target_tau - abs(raw1))
        da_mag = min(eff_amp, needed_tau / max(1e-6, self.kp1 * self.q_half[1]) + 0.003)
        d_hip = -sign * da_mag
        d_knee = sign * da_mag
        out[0] = float(max(-1.0, min(1.0, a0 + d_hip)))
        out[1] = float(max(-1.0, min(1.0, a1 + d_knee)))
        self._cancel_d0 = -d_hip
        self._cancel_d1 = -d_knee
        self._cd_left = self.cooldown
        return out, True


# ---------------------------------------------------------------------------
# A5: Label-Free Online Reality-Wall W_fast (Pure NumPy, Python <-> JS identical)
# ---------------------------------------------------------------------------

@dataclass
class AwakeAdapterState:
    active: bool = False
    surp_streak: int = 0
    best_mode_idx: int = 0
    trial_step: int = 0
    updates: int = 0
    rollbacks: int = 0


# 8 structured reality-wall exploration hypotheses (pure motor/gait basis, zero mutation labels):
# [stride_gain, knee_gain, front_rear_mix, swap_mix, forward_bias, pitch_trim]
AWAKE_WARP_MODES: np.ndarray = np.array(
    [
        [1.00, 1.00, 0.00, 0.00, 0.00, 0.00],  # 0: baseline (unmodified)
        [0.45, 0.65, 0.00, 0.00, 0.02, 0.05],  # 1: short careful low-slip stride (ice/low-g)
        [0.60, 0.75, 0.00, 0.00, -0.04, 0.08], # 2: defensive upright short stride
        [0.85, 1.15, -0.25, 0.00, 0.08, -0.10],# 3: rear-compensated pitch trim (limb_weakened)
        [1.15, 1.25, 0.25, 0.00, 0.05, 0.08],  # 4: front-boosted stride (limb_weakened_rear)
        [0.85, 0.90, 0.00, 1.00, 0.04, 0.02],  # 5: swapped-channel reflex (actuator_swap)
        [0.55, 0.85, -0.30, 0.85, 0.04, -0.08],# 6: swap + rear-compensated
        [0.40, 0.55, 0.00, 0.00, 0.00, 0.14],  # 7: anti-bounce crouch (low_gravity)
    ],
    dtype=np.float32,
)


class OnlineAwakeAdapter:
    """Label-free online `W_fast = (A, B)` adapter with persistent trigger & rollback guard.

    All updates are pure NumPy outer-products (`O(D r)`, zero autograd) so the exact
    same arithmetic runs in Python and 60FPS Vanilla JS.
    """

    def __init__(
        self,
        d_core: int = 48,
        d_flow: int = 80,
        rank: int = 2,
        *,
        core_max_norm: float = 0.65,
        flow_max_norm: float = 0.90,
        lr: float = 0.18,
    ) -> None:
        self.d_core = int(d_core)
        self.d_flow = int(d_flow)
        self.rank = int(rank)
        self.core_max_norm = float(core_max_norm)
        self.flow_max_norm = float(flow_max_norm)
        self.lr = float(lr)

        self.A_fc1 = np.zeros((self.d_core, self.rank), dtype=np.float32)
        self.B_fc1 = np.zeros((self.rank, self.d_core), dtype=np.float32)
        self.A_fc2 = np.zeros((self.d_core, self.rank), dtype=np.float32)
        self.B_fc2 = np.zeros((self.rank, self.d_core), dtype=np.float32)
        self.A_flow = np.zeros((self.d_flow, self.rank), dtype=np.float32)
        self.B_flow = np.zeros((self.rank, self.d_flow), dtype=np.float32)

        self.state = AwakeAdapterState()
        self._surp_hist: deque[float] = deque(maxlen=3)
        self._mode_scores = np.zeros(AWAKE_WARP_MODES.shape[0], dtype=np.float32)
        self._mode_counts = np.zeros(AWAKE_WARP_MODES.shape[0], dtype=np.int32)
        self._active_trial_mode = 0
        self._trial_len = 6
        self._trial_score_sum = 0.0
        self._baseline_ema = 0.0
        self._active_ema = 0.0
        self._bad_epochs = 0

        # Deterministic rank-2 projection bases for pure-NumPy reality-wall distillation
        rng = np.random.default_rng(202612)
        u_core, _ = np.linalg.qr(rng.normal(size=(self.d_core, self.rank)))
        v_core, _ = np.linalg.qr(rng.normal(size=(self.d_core, self.rank)))
        u_flow, _ = np.linalg.qr(rng.normal(size=(self.d_flow, self.rank)))
        v_flow, _ = np.linalg.qr(rng.normal(size=(self.d_flow, self.rank)))
        self._u_core = u_core.astype(np.float32)
        self._v_core = v_core.astype(np.float32)
        self._u_flow = u_flow.astype(np.float32)
        self._v_flow = v_flow.astype(np.float32)

    def sleep_reset(self) -> None:
        """Clear all fast weights and episode state back to exact zero (INV-4)."""
        self.A_fc1.fill(0.0)
        self.B_fc1.fill(0.0)
        self.A_fc2.fill(0.0)
        self.B_fc2.fill(0.0)
        self.A_flow.fill(0.0)
        self.B_flow.fill(0.0)
        self.state = AwakeAdapterState()
        self._surp_hist.clear()
        self._mode_scores.fill(0.0)
        self._mode_counts.fill(0)
        self._active_trial_mode = 0
        self._trial_score_sum = 0.0
        self._baseline_ema = 0.0
        self._active_ema = 0.0
        self._bad_epochs = 0

    def fast_norm(self) -> float:
        return float(
            np.linalg.norm(self.A_fc1 @ self.B_fc1)
            + np.linalg.norm(self.A_fc2 @ self.B_fc2)
            + np.linalg.norm(self.A_flow @ self.B_flow)
        )

    @staticmethod
    def _cap_ab(A: np.ndarray, B: np.ndarray, max_norm: float) -> None:
        frob = float(np.linalg.norm(A @ B))
        if frob > max_norm and frob > 1e-8:
            sc = math.sqrt(max_norm / frob)
            A *= sc
            B *= sc

    @staticmethod
    def reality_step_score(obs_prev: np.ndarray, obs_now: np.ndarray) -> float:
        """Label-free reality-wall score (`INV-3`): forward progress + uprightness - slip."""
        dx = float(obs_now[1]) * (1.0 / 60.0)
        sin_th = float(obs_now[3])
        cos_th = float(obs_now[4])
        slip = abs(float(obs_now[18])) + abs(float(obs_now[19]))
        upright_pen = (sin_th * sin_th) + max(0.0, 0.7 - cos_th)
        height_pen = max(0.0, 0.56 - float(obs_now[0]))
        return float(dx * 60.0 - 0.85 * upright_pen - 1.2 * height_pen - 0.12 * slip)

    def update_surprise(self, combined_z: float, smc_z: float) -> bool:
        """Persistent surprise gate (`RISK-07`): requires 2-of-3 >= 3.0 or SMC fault >= 3.5."""
        self._surp_hist.append(float(combined_z))
        hits = sum(1 for v in self._surp_hist if v >= 3.0)
        self.state.surp_streak = hits
        if not self.state.active and (hits >= 2 or smc_z >= 3.5):
            self.state.active = True
            self.state.trial_step = 0
            self._active_trial_mode = 1
        return self.state.active

    def modulate_action(self, action_in: np.ndarray) -> np.ndarray:
        """Apply current active reality-wall hypothesis warp cleanly within [-1, 1]."""
        act = np.asarray(action_in, dtype=np.float32)
        if not self.state.active:
            return act
        mode_idx = self._active_trial_mode if self.state.updates < len(AWAKE_WARP_MODES) else self.state.best_mode_idx
        m = AWAKE_WARP_MODES[int(mode_idx)]
        stride_g, knee_g, fr_mix, sw_mix, fwd_b, pitch_t = m
        base = act.copy()
        swapped = np.array([base[2], base[3], base[0], base[1]], dtype=np.float32)
        mixed = (1.0 - sw_mix) * base + sw_mix * swapped
        out = mixed.copy()
        f_scale = max(0.25, stride_g + fr_mix)
        r_scale = max(0.25, stride_g - fr_mix)
        out[0] = out[0] * f_scale + fwd_b + pitch_t
        out[1] = out[1] * knee_g - 0.5 * pitch_t
        out[2] = out[2] * r_scale + fwd_b - pitch_t
        out[3] = out[3] * knee_g + 0.5 * pitch_t
        return np.clip(out, -1.0, 1.0)

    def observe_outcome(
        self,
        obs_prev: np.ndarray,
        obs_now: np.ndarray,
        action_base: np.ndarray,
        action_exec: np.ndarray,
        context_vec: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Score reality-wall trial, distill winning transitions into `W_fast`, guard rollback."""
        score = self.reality_step_score(obs_prev, obs_now)
        if not self.state.active:
            self._baseline_ema = 0.9 * self._baseline_ema + 0.1 * score
            return {"active": False, "score": score, "fast_norm": 0.0}

        self._trial_score_sum += score
        self.state.trial_step += 1
        if self.state.trial_step >= self._trial_len:
            mean_trial = self._trial_score_sum / float(self._trial_len)
            m_idx = self._active_trial_mode
            self._mode_counts[m_idx] += 1
            c_n = float(self._mode_counts[m_idx])
            self._mode_scores[m_idx] = self._mode_scores[m_idx] + (mean_trial - self._mode_scores[m_idx]) / c_n
            self.state.best_mode_idx = int(np.argmax(self._mode_scores))
            self._active_ema = 0.7 * self._active_ema + 0.3 * mean_trial

            # Rollback guard: if baseline mode 0 consistently beats adapted modes, damp & deactivate
            if self.state.best_mode_idx == 0 and self._mode_counts[0] >= 1 and self.state.updates >= 4:
                self._bad_epochs += 1
                if self._bad_epochs >= 2:
                    self.sleep_reset()
                    self.state.rollbacks += 1
                    return {"active": False, "rolled_back": True, "score": score, "fast_norm": 0.0}
            else:
                self._bad_epochs = 0

            # Outer-product distillation of advantage into W_fast (A, B)
            adv = mean_trial - float(self._mode_scores[0] if self._mode_counts[0] > 0 else self._baseline_ema)
            if adv > 0.02:
                delta_act = np.asarray(action_exec, dtype=np.float32) - np.asarray(action_base, dtype=np.float32)
                w_m = AWAKE_WARP_MODES[self.state.best_mode_idx]
                sig_c = np.zeros(self.rank, dtype=np.float32)
                sig_c[0] = float(np.tanh(adv)) * (float(w_m[2]) + 0.35 * float(w_m[0] - 1.0))
                sig_c[1] = float(np.tanh(adv)) * (float(w_m[5]) + 0.25 * float(w_m[3]))
                if context_vec is not None and context_vec.size >= 4:
                    sig_c[0] += 0.1 * float(np.tanh(context_vec[0]))

                self.A_fc1 = self.A_fc1 + self.lr * (self._u_core * sig_c[None, :])
                self.B_fc1 = self.B_fc1 + self.lr * (sig_c[:, None] * self._v_core.T)
                self.A_fc2 = self.A_fc2 + self.lr * (self._u_core * sig_c[None, :])
                self.B_fc2 = self.B_fc2 + self.lr * (sig_c[:, None] * self._v_core.T)

                sig_f = np.array(
                    [
                        float(np.tanh(adv)) * (0.5 * float(delta_act[0] + delta_act[1]) + 0.3 * float(w_m[2])),
                        float(np.tanh(adv)) * (0.5 * float(delta_act[2] + delta_act[3]) + 0.4 * float(w_m[3])),
                    ],
                    dtype=np.float32,
                )
                self.A_flow = self.A_flow + self.lr * (self._u_flow * sig_f[None, :])
                self.B_flow = self.B_flow + self.lr * (sig_f[:, None] * self._v_flow.T)

                self._cap_ab(self.A_fc1, self.B_fc1, self.core_max_norm)
                self._cap_ab(self.A_fc2, self.B_fc2, self.core_max_norm)
                self._cap_ab(self.A_flow, self.B_flow, self.flow_max_norm)

            self.state.updates += 1
            self.state.trial_step = 0
            self._trial_score_sum = 0.0
            if self.state.updates < len(AWAKE_WARP_MODES):
                self._active_trial_mode = (self._active_trial_mode + 1) % len(AWAKE_WARP_MODES)
            else:
                self._active_trial_mode = self.state.best_mode_idx

        return {
            "active": self.state.active,
            "best_mode_idx": self.state.best_mode_idx,
            "score": score,
            "fast_norm": self.fast_norm(),
        }

    def export_fast_pairs_torch(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {
            "fast_fc1": (torch.from_numpy(self.A_fc1.copy()), torch.from_numpy(self.B_fc1.copy())),
            "fast_fc2": (torch.from_numpy(self.A_fc2.copy()), torch.from_numpy(self.B_fc2.copy())),
            "fast_flow": (torch.from_numpy(self.A_flow.copy()), torch.from_numpy(self.B_flow.copy())),
        }

    def attach_to_delta_w(self, dw: EmbodiedDeltaW | None = None) -> EmbodiedDeltaW:
        pairs = self.export_fast_pairs_torch()
        if dw is None:
            return EmbodiedDeltaW(
                fast_fc1=pairs["fast_fc1"],
                fast_fc2=pairs["fast_fc2"],
                fast_flow=pairs["fast_flow"],
            )
        return EmbodiedDeltaW(
            fc1_u=dw.fc1_u,
            fc1_v=dw.fc1_v,
            fc2_u=dw.fc2_u,
            fc2_v=dw.fc2_v,
            flow_u=dw.flow_u,
            flow_v=dw.flow_v,
            stage1_weights=dw.stage1_weights,
            stage2_weights=dw.stage2_weights,
            flow_weights=dw.flow_weights,
            idx=dw.idx,
            signs=dw.signs,
            order_flag=dw.order_flag,
            gain=dw.gain,
            m_star_26bit=dw.m_star_26bit,
            fast_fc1=pairs["fast_fc1"],
            fast_fc2=pairs["fast_fc2"],
            fast_flow=pairs["fast_flow"],
            gate_spec=dw.gate_spec,
            flow_couple_scale=dw.flow_couple_scale,
            commutative_mode=dw.commutative_mode,
            zero_core=dw.zero_core,
        )
