"""Layer 1: Game-Agnostic Lightweight Iterative Synchrony Core (`GearBrainCore`).

Pure Python / IEEE-754 float64 implementation (zero external ML/array dependencies,
zero domain-specific logic) designed for bit-exact JS parity and <= 0.3 ms/step CPU latency.

Core mechanisms:
- True iterative latent state dynamics `z^(t) in R^8` (t = 1..4) driven by frozen
  deterministic core matrices, 26-bit sparse ternary gear operator G(m*), and
  arbitrary-pair non-commutative order operator, with synchrony & margin early exit.
- Pure functional step `step_gear_brain(state, inp, cfg) -> (next_state, out)` over
  immutable `GearBrainState`, wrapped by thin stateful facade `GearBrainCore`.
- Strictly causal Exafference surprise observer & surprise-accelerated forgetting.
- Generic event-free online continuous parameter exploration in `[-1, 1]^P` via
  signed perturbation search with keep-on-improve and sign-flip rollback.
- Arbitrary-pair online non-commutative ordering `V(a -> b) - V(b -> a)`.
- Top-4 sparse ternary quantization (`k <= 4, {-1,0,+1}^64`) into canonical 26-bit `m*`
  with hysteresis switching, post-switch rollback guard, permanent `W_prior` soul anchor
  inheritance (`load_soul_anchor`), and bit-exact `sleep_reset()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Sequence

PACKET_K_GEARS = 64
PACKET_MAX_ACTIVE = 4
_ZERO_ROW_8: tuple[float, ...] = (0.0,) * 8
_ZERO_MAT_8X8: tuple[tuple[float, ...], ...] = (_ZERO_ROW_8,) * 8
_ZERO_GEAR_64: tuple[int, ...] = (0,) * PACKET_K_GEARS


def _build_combinadic_offsets() -> tuple[tuple[int, ...], int]:
    offsets = [0]
    total = 0
    for k in range(0, PACKET_MAX_ACTIVE + 1):
        total += math.comb(PACKET_K_GEARS, k) * (1 << k)
        offsets.append(total)
    return tuple(offsets), total


_TIER_OFFSETS, _TOTAL_TERNARY_STATES = _build_combinadic_offsets()


def encode_sparse_ternary_rank(code: Sequence[int]) -> int:
    if len(code) != PACKET_K_GEARS:
        raise ValueError(f"Expected length {PACKET_K_GEARS}, got {len(code)}")
    nz = [i for i, v in enumerate(code) if v != 0]
    k = len(nz)
    if k > PACKET_MAX_ACTIVE:
        raise ValueError(f"Sparsity violation: {k} > {PACKET_MAX_ACTIVE}")
    if k == 0:
        return 0
    comb_rank = 0
    sign_bits = 0
    for t, idx in enumerate(nz):
        val = int(code[idx])
        if val not in (-1, 1):
            raise ValueError(f"Non-ternary value {val} at {idx}")
        comb_rank += math.comb(idx, t + 1)
        if val > 0:
            sign_bits |= 1 << t
    return _TIER_OFFSETS[k] + (comb_rank << k) + sign_bits


def encode_m_star_26bit(code: Sequence[int], *, order_flag: int = 0, gain_bit: int = 1) -> int:
    rank = encode_sparse_ternary_rank(code)
    ctrl = ((int(order_flag) & 1) << 1) | (int(gain_bit) & 1)
    return (rank << 2) | ctrl


_DEFAULT_M_STAR = encode_m_star_26bit(_ZERO_GEAR_64, order_flag=0, gain_bit=1)


def _clamp_finite(val: float, lo: float, hi: float, default: float = 0.0) -> float:
    f = float(val)
    if not math.isfinite(f):
        return default
    if f < lo:
        return lo
    if f > hi:
        return hi
    return f


def _mulberry32_next(state: int) -> tuple[int, float]:
    """Deterministic 32-bit PRNG producing IEEE-754 float64 in [-1.0, +1.0) (JS bit-exact)."""
    state = (state + 0x6D2B79F5) & 0xFFFFFFFF
    t = state
    t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
    t = (t ^ ((t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF)) & 0xFFFFFFFF
    u = (t ^ (t >> 14)) & 0xFFFFFFFF
    return state, (u / 4294967296.0) * 2.0 - 1.0


@lru_cache(maxsize=16)
def _frozen_core_weights(
    seed: int,
) -> tuple[
    tuple[tuple[float, ...], ...],  # W_rec (8x8)
    tuple[tuple[float, ...], ...],  # W_in  (8x8)
    tuple[tuple[float, ...], ...],  # W_obs (8x4)
    tuple[tuple[float, ...], ...],  # W_out (8x8)
    tuple[tuple[float, ...], ...],  # W_sync (8x8)
]:
    """Generate frozen deterministic lightweight core matrices for iterative dynamics."""
    st = seed & 0xFFFFFFFF

    def _mat(rows: int, cols: int, scale: float) -> tuple[tuple[float, ...], ...]:
        nonlocal st
        out_rows = []
        for _ in range(rows):
            row = []
            for _ in range(cols):
                st, v = _mulberry32_next(st)
                row.append(v * scale)
            out_rows.append(tuple(row))
        return tuple(out_rows)

    w_rec = _mat(8, 8, 0.24)
    w_in = _mat(8, 8, 0.32)
    w_obs = _mat(8, 4, 0.28)
    w_out = _mat(8, 8, 0.22)
    w_sync = _mat(8, 8, 0.18)
    return w_rec, w_in, w_obs, w_out, w_sync


@dataclass(frozen=True)
class GearBrainConfig:
    num_conditions: int = 8
    num_actions: int = 8
    latent_dim: int = 8
    max_think_ticks: int = 4
    param_dim: int = 2
    delay_frames: int = 10
    forgetting_lambda: float = 0.9975
    surprise_forgetting_lambda: float = 0.972
    surprise_z_threshold: float = 2.2
    gear_switch_cooldown: int = 24
    gear_switch_hysteresis: float = 0.15
    gear_quant_threshold: float = 0.42
    probe_uncertainty_threshold: float = 0.52
    probe_cooldown: int = 36
    prior_anchor_weight: float = 1.25
    sync_exit_margin: float = 0.75
    sync_exit_coherence: float = 0.72
    param_init_step: float = 0.76
    param_min_step: float = 0.04
    param_max_step: float = 0.76
    normal_rms_mean: float = 0.085
    normal_rms_std: float = 0.095
    core_seed: int = 20260401


@dataclass(frozen=True)
class GearBrainInput:
    obs_vec: tuple[float, ...]
    z_pred: tuple[float, ...]
    phi: tuple[float, ...]
    base_logits: tuple[float, ...]
    valid_action_mask: tuple[bool, ...]
    reward_signal: float = 0.0
    probe_mask: tuple[bool, ...] | None = None
    commit_actions_mask: tuple[bool, ...] | None = None
    can_decide: bool = True
    adaptive: bool = True


@dataclass(frozen=True)
class GearBrainOutput:
    action_idx: int
    param_vec: tuple[float, ...] = (0.0, 0.0)
    probe_active: bool = False
    m_star_26bit: int = _DEFAULT_M_STAR
    gear_code: tuple[int, ...] = _ZERO_GEAR_64
    order_flag: int = 0
    gain_bit: int = 1
    surprise_z: float = 0.0
    ema_surprise_z: float = 0.0
    uncertainty: float = 0.8
    think_ticks: int = 1
    synchrony: float = 0.0
    latent_z: tuple[float, ...] = _ZERO_ROW_8
    tick1_latent_z: tuple[float, ...] = _ZERO_ROW_8
    action_logits: tuple[float, ...] = _ZERO_ROW_8
    tick1_logits: tuple[float, ...] = _ZERO_ROW_8
    generation: int = 0
    gear_switched: bool = False
    rolled_back: bool = False


@dataclass(frozen=True)
class GearBrainState:
    # Permanent soul anchor (W_prior)
    has_loaded_soul: bool = False
    w_prior: tuple[tuple[float, ...], ...] = _ZERO_MAT_8X8
    loaded_soul_code: tuple[int, ...] = _ZERO_GEAR_64
    order_prior: int = 0
    gain_prior: int = 1
    loaded_generation: int = 0

    # Awake fast-adaptation state (strictly zeroed by sleep_reset_state)
    w_fast: tuple[tuple[float, ...], ...] = _ZERO_MAT_8X8
    visit_counts: tuple[tuple[float, ...], ...] = _ZERO_MAT_8X8
    gear_code: tuple[int, ...] = _ZERO_GEAR_64
    order_flag: int = 0
    gain_bit: int = 1
    m_star_26bit: int = _DEFAULT_M_STAR

    # Iterative latent & synchrony state
    latent_z: tuple[float, ...] = _ZERO_ROW_8
    sync_history: tuple[tuple[float, ...], ...] = ()

    # Causal delay & commit traces
    pred_queue: tuple[tuple[float, float, float, float], ...] = ()
    action_trace: tuple[tuple[int, tuple[float, ...], int], ...] = ()
    commit_history: tuple[tuple[int, tuple[float, ...], int, int, bool], ...] = ()

    # Counters, surprise, uncertainty
    step_count: int = 0
    ema_surprise: float = 0.0
    surprise_streak: int = 0
    evidence_mass: float = 0.0
    switch_cd: int = 0
    probe_cd: int = 0
    last_probe: bool = False
    last_commit_action: int = -1
    frames_since_commit: int = 999

    # Arbitrary-pair non-commutative ordering
    trans_ema: tuple[tuple[float, ...], ...] = _ZERO_MAT_8X8
    trans_counts: tuple[tuple[float, ...], ...] = _ZERO_MAT_8X8
    dominant_order_pair: tuple[int, int] = (-1, -1)
    order_asym_score: float = 0.0

    # Generic online continuous parameter exploration in [-1, 1]^P
    param_center: tuple[float, ...] = (0.0, 0.0)
    param_vec: tuple[float, ...] = (0.0, 0.0)
    param_baseline_rew: float = 0.0
    param_has_baseline: bool = False
    param_axis_cursor: int = 0
    param_sign: float = -1.0
    param_step_scale: float = 0.76
    param_trial_samples: int = 0
    param_trial_rew_sum: float = 0.0
    param_switch_step: int = 0
    param_bad_streak: int = 0
    param_axis_flipped: bool = False

    # Rollback guard
    prior_scale: float = 1.0
    reward_ema: float = 0.0
    rollback_snapshot: tuple[tuple[int, ...], int, int, float] | None = None
    rollback_window: int = 0
    rollback_neg_events: int = 0


def should_switch_gear_code(
    *,
    active_m_star: int,
    candidate_m_star: int,
    cur_score: float,
    candidate_score: float,
    hyst_margin: float,
    ema_surprise_z: float,
    switch_cd: int,
    candidate_nonzero: bool = True,
    surprise_threshold: float = 1.2,
) -> bool:
    """Pure gear-switch hysteresis + surprise OR condition."""
    if switch_cd > 0:
        return False
    if candidate_m_star == active_m_star:
        return False
    return (candidate_score >= cur_score + hyst_margin) or (
        ema_surprise_z > surprise_threshold and candidate_nonzero
    )


def init_gear_brain_state(cfg: GearBrainConfig | None = None) -> GearBrainState:
    c = cfg if cfg is not None else GearBrainConfig()
    if c.num_conditions != 8 or c.num_actions != 8:
        raise ValueError("GearBrainCore requires 8x8 = 64 gear slots")
    if c.latent_dim != 8:
        raise ValueError("GearBrainCore requires latent_dim == 8")
    if c.max_think_ticks < 1 or c.max_think_ticks > 4:
        raise ValueError("max_think_ticks must be in 1..4")
    if c.param_dim < 1:
        raise ValueError("param_dim must be >= 1")
    zero_p = (0.0,) * c.param_dim
    return GearBrainState(
        param_center=zero_p,
        param_vec=zero_p,
        param_step_scale=c.param_init_step,
    )


def sleep_reset_state(state: GearBrainState, cfg: GearBrainConfig | None = None) -> GearBrainState:
    """Strictly zero W_fast and awake transient state while preserving loaded W_prior soul."""
    c = cfg if cfg is not None else GearBrainConfig()
    zero_p = (0.0,) * c.param_dim
    if state.has_loaded_soul:
        gear_code = state.loaded_soul_code
        order_flag = state.order_prior
        gain_bit = state.gain_prior
    else:
        gear_code = _ZERO_GEAR_64
        order_flag = 0
        gain_bit = 1
    m_star = encode_m_star_26bit(gear_code, order_flag=order_flag, gain_bit=gain_bit)
    return GearBrainState(
        has_loaded_soul=state.has_loaded_soul,
        w_prior=state.w_prior,
        loaded_soul_code=state.loaded_soul_code,
        order_prior=state.order_prior,
        gain_prior=state.gain_prior,
        loaded_generation=state.loaded_generation,
        w_fast=_ZERO_MAT_8X8,
        visit_counts=_ZERO_MAT_8X8,
        gear_code=gear_code,
        order_flag=order_flag,
        gain_bit=gain_bit,
        m_star_26bit=m_star,
        latent_z=_ZERO_ROW_8,
        sync_history=(),
        pred_queue=(),
        action_trace=(),
        commit_history=(),
        step_count=0,
        ema_surprise=0.0,
        surprise_streak=0,
        evidence_mass=0.0,
        switch_cd=0,
        probe_cd=0,
        last_probe=False,
        last_commit_action=-1,
        frames_since_commit=999,
        trans_ema=_ZERO_MAT_8X8,
        trans_counts=_ZERO_MAT_8X8,
        dominant_order_pair=(-1, -1),
        order_asym_score=0.0,
        param_center=zero_p,
        param_vec=zero_p,
        param_baseline_rew=0.0,
        param_has_baseline=False,
        param_axis_cursor=0,
        param_sign=-1.0,
        param_step_scale=c.param_init_step,
        param_trial_samples=0,
        param_trial_rew_sum=0.0,
        param_switch_step=0,
        param_bad_streak=0,
        param_axis_flipped=False,
        prior_scale=1.0,
        reward_ema=0.0,
        rollback_snapshot=None,
        rollback_window=0,
        rollback_neg_events=0,
    )


def load_soul_anchor_state(
    state: GearBrainState,
    code: Sequence[int],
    *,
    cfg: GearBrainConfig | None = None,
    order_flag: int = 0,
    gain_bit: int = 1,
    generation: int = 1,
) -> GearBrainState:
    """Permanently install a 26-bit sparse gear as W_prior anchor and sleep-reset awake buffers."""
    c = cfg if cfg is not None else GearBrainConfig()
    if len(code) != PACKET_K_GEARS:
        raise ValueError(f"Expected 64-element gear code, got {len(code)}")
    norm_code = tuple(int(v) for v in code)
    # Validate sparsity and ternary encoding
    encode_sparse_ternary_rank(norm_code)
    w_p = c.prior_anchor_weight
    w_prior = tuple(
        tuple(float(norm_code[r * 8 + a]) * w_p for a in range(8))
        for r in range(8)
    )
    anchored = GearBrainState(
        has_loaded_soul=True,
        w_prior=w_prior,
        loaded_soul_code=norm_code,
        order_prior=int(order_flag) & 1,
        gain_prior=int(gain_bit) & 1,
        loaded_generation=max(0, min(15, int(generation))),
    )
    return sleep_reset_state(anchored, c)


def clear_soul_anchor_state(cfg: GearBrainConfig | None = None) -> GearBrainState:
    """Remove loaded soul anchor and revert to pure blank slate."""
    return init_gear_brain_state(cfg)


def state_has_mutated(state: GearBrainState) -> bool:
    if not state.has_loaded_soul:
        return any(v != 0 for v in state.gear_code)
    return (
        state.gear_code != state.loaded_soul_code
        or state.order_flag != state.order_prior
        or state.gain_bit != state.gain_prior
    )


def state_current_generation(state: GearBrainState) -> int:
    if state.has_loaded_soul:
        if state_has_mutated(state):
            return min(15, state.loaded_generation + 1)
        return state.loaded_generation
    return 1 if any(v != 0 for v in state.gear_code) else 0


def _quantize_top4(
    w_prior: tuple[tuple[float, ...], ...],
    w_fast: list[list[float]],
    prior_scale: float,
    thresh: float,
) -> tuple[tuple[int, ...], float]:
    cands: list[tuple[float, int, int]] = []
    for c in range(8):
        pr_row = w_prior[c]
        fa_row = w_fast[c]
        base = c << 3
        for a in range(8):
            val = pr_row[a] * prior_scale + fa_row[a]
            av = abs(val)
            if av >= thresh:
                cands.append((av, base + a, 1 if val > 0.0 else -1))
    cands.sort(key=lambda item: (-item[0], item[1]))
    code = [0] * 64
    score = 0.0
    for av, idx, sgn in cands[:PACKET_MAX_ACTIVE]:
        code[idx] = sgn
        score += av
    return tuple(code), score


def _score_code(
    code: tuple[int, ...],
    w_prior: tuple[tuple[float, ...], ...],
    w_fast: list[list[float]],
    prior_scale: float,
) -> float:
    s = 0.0
    for idx, v in enumerate(code):
        if v != 0:
            c = idx >> 3
            a = idx & 7
            s += float(v) * (w_prior[c][a] * prior_scale + w_fast[c][a])
    return s


def _cosine_sync(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(8):
        ai = a[i]
        bi = b[i]
        dot += ai * bi
        na += ai * ai
        nb += bi * bi
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(na * nb)))


def _update_generic_param_search(
    *,
    param_center: tuple[float, ...],
    param_vec: tuple[float, ...],
    baseline_rew: float,
    has_baseline: bool,
    axis_cursor: int,
    sign: float,
    step_scale: float,
    trial_samples: int,
    trial_rew_sum: float,
    switch_step: int,
    bad_streak: int,
    axis_flipped: bool,
    rew: float,
    reward_ema: float,
    ema_surprise: float,
    surprise_streak: int,
    step_count: int,
    primary_commit_step: int,
    cfg: GearBrainConfig,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    float,
    bool,
    int,
    float,
    float,
    int,
    float,
    int,
    int,
    bool,
]:
    """Causal, windowed signed coordinate perturbation search with origin-revert & exploit lock."""
    p_dim = len(param_center)
    center = list(param_center)
    cur_vec = list(param_vec)

    if surprise_streak >= 4:
        step_scale = max(step_scale, cfg.param_init_step)
        if has_baseline and rew != 0.0:
            baseline_rew = max(0.0, 0.75 * baseline_rew + 0.25 * max(0.0, rew))

    if rew == 0.0:
        return (
            tuple(center),
            tuple(cur_vec),
            baseline_rew,
            has_baseline,
            axis_cursor,
            sign,
            step_scale,
            trial_samples,
            trial_rew_sum,
            switch_step,
            bad_streak,
            axis_flipped,
        )

    if not has_baseline:
        if rew <= -1.2:
            has_baseline = True
            baseline_rew = 0.0
            axis_cursor = 0
            sign = -1.0
            axis_flipped = False
            trial_samples = 0
            trial_rew_sum = 0.0
            bad_streak = 0
            cur_vec = list(center)
            cur_vec[0] = _clamp_finite(center[0] + sign * step_scale, -1.0, 1.0)
            switch_step = step_count
            return (
                tuple(center),
                tuple(cur_vec),
                baseline_rew,
                has_baseline,
                axis_cursor,
                sign,
                step_scale,
                trial_samples,
                trial_rew_sum,
                switch_step,
                bad_streak,
                axis_flipped,
            )
        trial_samples += 1
        trial_rew_sum += rew
        if trial_samples < 2:
            return (
                tuple(center),
                tuple(cur_vec),
                baseline_rew,
                has_baseline,
                axis_cursor,
                sign,
                step_scale,
                trial_samples,
                trial_rew_sum,
                switch_step,
                bad_streak,
                axis_flipped,
            )
        mean_init = trial_rew_sum / float(trial_samples)
        trial_samples = 0
        trial_rew_sum = 0.0
        bad_streak = 0
        if mean_init >= 0.3:
            baseline_rew = max(baseline_rew, mean_init)
            switch_step = step_count
            return (
                tuple(center),
                tuple(center),
                baseline_rew,
                False,
                axis_cursor,
                sign,
                step_scale,
                trial_samples,
                trial_rew_sum,
                switch_step,
                bad_streak,
                axis_flipped,
            )
        has_baseline = True
        baseline_rew = max(0.0, mean_init)
        axis_cursor = 0
        sign = -1.0
        axis_flipped = False
        cur_vec = list(center)
        cur_vec[0] = _clamp_finite(center[0] + sign * step_scale, -1.0, 1.0)
        switch_step = step_count
        return (
            tuple(center),
            tuple(cur_vec),
            baseline_rew,
            has_baseline,
            axis_cursor,
            sign,
            step_scale,
            trial_samples,
            trial_rew_sum,
            switch_step,
            bad_streak,
            axis_flipped,
        )

    # 1. Causal delay alignment: ignore rewards caused before the current param_vec switch
    if primary_commit_step >= 0:
        causal_ok = primary_commit_step >= switch_step
    else:
        causal_ok = (step_count - switch_step) >= cfg.delay_frames
    if not causal_ok:
        return (
            tuple(center),
            tuple(cur_vec),
            baseline_rew,
            has_baseline,
            axis_cursor,
            sign,
            step_scale,
            trial_samples,
            trial_rew_sum,
            switch_step,
            bad_streak,
            axis_flipped,
        )

    # 3. Strong penalty safety: pull center back toward origin and immediately flip sign
    if rew <= -1.2:
        trial_samples = 0
        trial_rew_sum = 0.0
        bad_streak = 0
        for d in range(p_dim):
            center[d] *= 0.5
            if abs(center[d]) < 0.05:
                center[d] = 0.0
        delta_ax = cur_vec[axis_cursor] - param_center[axis_cursor]
        if delta_ax * center[axis_cursor] >= 0.0:
            center[axis_cursor] = 0.0
        if abs(delta_ax) >= 1e-6:
            sign = -1.0 if delta_ax > 0.0 else 1.0
        else:
            sign = -1.0 if param_center[axis_cursor] >= 0.0 else 1.0
        axis_flipped = True
        step_scale = max(cfg.param_init_step, step_scale)
        baseline_rew = max(0.0, baseline_rew * 0.5)
        cur_vec = list(center)
        proposed = _clamp_finite(center[axis_cursor] + sign * step_scale, -1.0, 1.0)
        if abs(proposed - center[axis_cursor]) < 1e-6:
            sign = -sign
            proposed = _clamp_finite(center[axis_cursor] + sign * step_scale, -1.0, 1.0)
        cur_vec[axis_cursor] = proposed
        switch_step = step_count
        return (
            tuple(center),
            tuple(cur_vec),
            baseline_rew,
            has_baseline,
            axis_cursor,
            sign,
            step_scale,
            trial_samples,
            trial_rew_sum,
            switch_step,
            bad_streak,
            axis_flipped,
        )

    # High-reward stable exploitation: hold settled center without destructive perturbation
    if baseline_rew >= 0.80 and reward_ema >= 0.35 and ema_surprise < 0.8 and rew > 0.0:
        trial_samples = 0
        trial_rew_sum = 0.0
        bad_streak = 0
        return (
            tuple(center),
            tuple(center),
            baseline_rew,
            has_baseline,
            axis_cursor,
            sign,
            step_scale,
            trial_samples,
            trial_rew_sum,
            switch_step,
            bad_streak,
            axis_flipped,
        )

    # 2. Windowed moving-average evaluation (prevent false negative-to-negative improvement)
    trial_samples += 1
    trial_rew_sum += rew
    if trial_samples < 2:
        return (
            tuple(center),
            tuple(cur_vec),
            baseline_rew,
            has_baseline,
            axis_cursor,
            sign,
            step_scale,
            trial_samples,
            trial_rew_sum,
            switch_step,
            bad_streak,
            axis_flipped,
        )

    mean_rew = trial_rew_sum / float(trial_samples)
    trial_samples = 0
    trial_rew_sum = 0.0

    if mean_rew > baseline_rew + 1e-6 and mean_rew > 0.0:
        # Verified improvement: keep candidate, advance axis, preserve learned sign bias
        center = list(cur_vec)
        baseline_rew = mean_rew
        bad_streak = 0
        step_scale = min(cfg.param_max_step, step_scale * 1.04)
        axis_cursor = (axis_cursor + 1) % p_dim
        sign = -1.0 if center[axis_cursor] < -1e-6 else 1.0
        axis_flipped = False
    elif mean_rew < baseline_rew - 1e-6 or mean_rew <= 0.0:
        # Degradation or stuck in non-positive region
        bad_streak += 1
        if bad_streak >= 2 and mean_rew < -0.15:
            for d in range(p_dim):
                center[d] *= 0.5
                if abs(center[d]) < 0.05:
                    center[d] = 0.0
            sign = -sign
            axis_flipped = True
            step_scale = max(cfg.param_init_step, step_scale)
            baseline_rew = max(0.0, baseline_rew * 0.5)
            bad_streak = 0
        elif not axis_flipped:
            sign = -sign
            axis_flipped = True
        else:
            step_scale = max(cfg.param_min_step, step_scale * 0.72)
            axis_cursor = (axis_cursor + 1) % p_dim
            sign = -1.0 if center[axis_cursor] < -1e-6 else 1.0
            axis_flipped = False
    else:
        # Flat positive reward: rotate axis & flip sign
        bad_streak = 0
        axis_cursor = (axis_cursor + 1) % p_dim
        sign = -sign
        axis_flipped = False

    # Construct next candidate perturbation clamped strictly to [-1.0, +1.0]^P
    cur_vec = list(center)
    proposed = _clamp_finite(center[axis_cursor] + sign * step_scale, -1.0, 1.0)
    if abs(proposed - center[axis_cursor]) < 1e-6:
        # Boundary hit: flip sign to stay inside [-1, 1]
        sign = -sign
        proposed = _clamp_finite(center[axis_cursor] + sign * step_scale, -1.0, 1.0)
    cur_vec[axis_cursor] = proposed
    switch_step = step_count

    return (
        tuple(center),
        tuple(cur_vec),
        baseline_rew,
        has_baseline,
        axis_cursor,
        sign,
        step_scale,
        trial_samples,
        trial_rew_sum,
        switch_step,
        bad_streak,
        axis_flipped,
    )


def step_gear_brain(
    state: GearBrainState,
    inp: GearBrainInput,
    cfg: GearBrainConfig,
) -> tuple[GearBrainState, GearBrainOutput]:
    """Pure, side-effect-free single-step inference & online adaptation."""
    step_count = state.step_count + 1
    frames_since_commit = min(999, state.frames_since_commit + 1)
    switch_cd = max(0, state.switch_cd - 1)
    probe_cd = max(0, state.probe_cd - 1)

    # Sanitize inputs for strict finiteness & boundedness (Invariant 2)
    act4 = (
        _clamp_finite(inp.obs_vec[0], -1e4, 1e4),
        _clamp_finite(inp.obs_vec[1], -1e4, 1e4),
        _clamp_finite(inp.obs_vec[2], -1e4, 1e4),
        _clamp_finite(inp.obs_vec[3], -1e4, 1e4),
    )
    pred4 = (
        _clamp_finite(inp.z_pred[0], -1e4, 1e4),
        _clamp_finite(inp.z_pred[1], -1e4, 1e4),
        _clamp_finite(inp.z_pred[2], -1e4, 1e4),
        _clamp_finite(inp.z_pred[3], -1e4, 1e4),
    )
    phi_t = tuple(_clamp_finite(inp.phi[c], -10.0, 10.0) for c in range(8))
    base_logits_t = tuple(_clamp_finite(inp.base_logits[a], -1e4, 1e4) for a in range(8))
    valid_mask = tuple(bool(inp.valid_action_mask[a]) for a in range(8))
    rew = _clamp_finite(inp.reward_signal, -10.0, 10.0)

    # 1. Strictly Causal Exafference Observer
    if len(state.pred_queue) >= cfg.delay_frames:
        past_pred = state.pred_queue[0]
    else:
        past_pred = act4
    pred_maxlen = cfg.delay_frames + 1
    if len(state.pred_queue) >= pred_maxlen:
        new_pred_queue = state.pred_queue[-(pred_maxlen - 1) :] + (pred4,)
    else:
        new_pred_queue = state.pred_queue + (pred4,)

    e0 = act4[0] - past_pred[0]
    e1 = act4[1] - past_pred[1]
    e2 = act4[2] - past_pred[2]
    e3 = act4[3] - past_pred[3]
    rms = math.sqrt((e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3) * 0.25 + 1e-8)
    if state.last_probe:
        rms *= 1.35
    surprise_z = (rms - cfg.normal_rms_mean) / cfg.normal_rms_std
    ema_surprise = 0.72 * state.ema_surprise + 0.28 * max(0.0, surprise_z)

    if ema_surprise > cfg.surprise_z_threshold:
        surprise_streak = min(60, state.surprise_streak + 1)
    else:
        surprise_streak = max(0, state.surprise_streak - 1)

    # Working mutable copies scoped strictly to this pure call
    w_fast = [list(row) for row in state.w_fast]
    visit_counts = [list(row) for row in state.visit_counts]
    trans_ema = [list(row) for row in state.trans_ema]
    trans_counts = [list(row) for row in state.trans_counts]

    evidence_mass = state.evidence_mass
    prior_scale = state.prior_scale
    reward_ema = state.reward_ema
    gear_code = state.gear_code
    order_flag = state.order_flag
    gain_bit = state.gain_bit
    m_star = state.m_star_26bit
    rollback_snapshot = state.rollback_snapshot
    rollback_window = state.rollback_window
    rollback_neg_events = state.rollback_neg_events

    # 2. Online W_fast & Transition Forgetting (accelerated under sustained surprise)
    decay = cfg.surprise_forgetting_lambda if surprise_streak >= 4 else cfg.forgetting_lambda
    if inp.adaptive:
        for c in range(8):
            f_row = w_fast[c]
            t_row = trans_ema[c]
            for a in range(8):
                f_row[a] *= decay
                if surprise_streak >= 4:
                    t_row[a] *= 0.96
                else:
                    t_row[a] *= 0.999
        if surprise_streak >= 4:
            evidence_mass = max(0.0, evidence_mass * 0.96)
            if state.has_loaded_soul:
                prior_scale = max(0.15, prior_scale * 0.94)

    # 3. Causal Credit Assignment & Arbitrary-Pair Non-Commutative Transition Learning
    rolled_back = False
    gear_switched = False
    primary_commit_step = -1

    if inp.adaptive and rew != 0.0:
        reward_ema = 0.82 * reward_ema + 0.18 * rew
        if rew > 0.0:
            evidence_mass = min(20.0, evidence_mass + 1.6)
        elif rew <= -1.0:
            evidence_mass = max(0.0, evidence_mass * 0.35)
        else:
            evidence_mass = min(20.0, evidence_mass + 0.5)

        primary_commit = None
        secondary_commit = None
        for idx_c in range(len(state.commit_history) - 1, -1, -1):
            entry = state.commit_history[idx_c]
            age = step_count - entry[0]
            if cfg.delay_frames <= age <= 75:
                if primary_commit is None:
                    primary_commit = entry
                elif secondary_commit is None and age <= 95:
                    secondary_commit = entry
                    break

        if primary_commit is not None:
            primary_commit_step = primary_commit[0]
            _, phi_c, act_c, prev_act_c, was_probe_c = primary_commit
            eta = 0.42 * (1.55 if was_probe_c else 1.0)
            for c in range(8):
                pc = phi_c[c]
                if pc > 0.0:
                    cond_w = 0.30 if c == 0 else 1.0
                    nv = w_fast[c][act_c] + eta * cond_w * pc * rew
                    w_fast[c][act_c] = max(-3.5, min(3.5, nv))

            # Arbitrary-pair non-commutative transition update V(prev_act -> act)
            if 0 <= prev_act_c < 8 and prev_act_c != act_c:
                trans_ema[prev_act_c][act_c] = 0.68 * trans_ema[prev_act_c][act_c] + 0.32 * rew
                trans_counts[prev_act_c][act_c] += 1.0

            if rew <= -1.2 or (was_probe_c and rew > 0.5):
                switch_cd = min(switch_cd, 2)

            if secondary_commit is not None:
                _, phi_s, act_s, _, _ = secondary_commit
                eta_s = 0.15
                for c in range(8):
                    ps = phi_s[c]
                    if ps > 0.0:
                        cond_w = 0.25 if c == 0 else 1.0
                        nv = w_fast[c][act_s] + eta_s * cond_w * ps * rew
                        w_fast[c][act_s] = max(-3.5, min(3.5, nv))
        elif len(state.action_trace) >= cfg.delay_frames:
            _, phi_d, act_d = state.action_trace[0]
            eta_d = 0.34
            for c in range(8):
                pd = phi_d[c]
                if pd > 0.0:
                    cond_w = 0.30 if c == 0 else 1.0
                    nv = w_fast[c][act_d] + eta_d * cond_w * pd * rew
                    w_fast[c][act_d] = max(-3.5, min(3.5, nv))

        # Rollback guard monitoring after a recent gear switch
        if rollback_window > 0:
            if rew < -0.2:
                rollback_neg_events += 1
            if rollback_snapshot is not None:
                prev_code, prev_ord, prev_gain, ref_ema = rollback_snapshot
                if rollback_neg_events >= 2 and ref_ema >= -0.05 and reward_ema < ref_ema - 0.35:
                    gear_code = prev_code
                    order_flag = prev_ord
                    gain_bit = prev_gain
                    m_star = encode_m_star_26bit(gear_code, order_flag=order_flag, gain_bit=gain_bit)
                    for c in range(8):
                        for a in range(8):
                            w_fast[c][a] *= 0.85
                    rollback_snapshot = None
                    rollback_window = 0
                    rollback_neg_events = 0
                    switch_cd = cfg.gear_switch_cooldown
                    rolled_back = True

    if rollback_window > 0:
        rollback_window -= 1
        if rollback_window == 0:
            rollback_snapshot = None
            rollback_neg_events = 0

    # Discover dominant non-commutative pair (a*, b*) maximizing V(a->b) - V(b->a)
    best_pair = (-1, -1)
    best_asym = 0.0
    for a in range(8):
        row_a = trans_ema[a]
        for b in range(a + 1, 8):
            diff = row_a[b] - trans_ema[b][a]
            adiff = abs(diff)
            if adiff > best_asym:
                best_asym = adiff
                best_pair = (a, b) if diff > 0.0 else (b, a)

    # 4. Generic Event-Free Continuous Parameter Exploration ([-1.0, +1.0]^P)
    if inp.adaptive:
        (
            param_center,
            param_vec,
            param_baseline_rew,
            param_has_baseline,
            param_axis_cursor,
            param_sign,
            param_step_scale,
            param_trial_samples,
            param_trial_rew_sum,
            param_switch_step,
            param_bad_streak,
            param_axis_flipped,
        ) = _update_generic_param_search(
            param_center=state.param_center,
            param_vec=state.param_vec,
            baseline_rew=state.param_baseline_rew,
            has_baseline=state.param_has_baseline,
            axis_cursor=state.param_axis_cursor,
            sign=state.param_sign,
            step_scale=state.param_step_scale,
            trial_samples=state.param_trial_samples,
            trial_rew_sum=state.param_trial_rew_sum,
            switch_step=state.param_switch_step,
            bad_streak=state.param_bad_streak,
            axis_flipped=state.param_axis_flipped,
            rew=rew,
            reward_ema=reward_ema,
            ema_surprise=ema_surprise,
            surprise_streak=surprise_streak,
            step_count=step_count,
            primary_commit_step=primary_commit_step,
            cfg=cfg,
        )
    else:
        param_center = state.param_center
        param_vec = state.param_vec
        param_baseline_rew = state.param_baseline_rew
        param_has_baseline = state.param_has_baseline
        param_axis_cursor = state.param_axis_cursor
        param_sign = state.param_sign
        param_step_scale = state.param_step_scale
        param_trial_samples = state.param_trial_samples
        param_trial_rew_sum = state.param_trial_rew_sum
        param_switch_step = state.param_switch_step
        param_bad_streak = state.param_bad_streak
        param_axis_flipped = state.param_axis_flipped

    if inp.adaptive and rew <= -1.2 and param_vec != state.param_vec:
        for c in range(8):
            for a in range(8):
                w_fast[c][a] *= 0.75

    # 5. Top-4 Sparse Ternary Quantization & Hysteresis Gear Switching
    if inp.adaptive and not rolled_back:
        cand_code, cand_score = _quantize_top4(
            state.w_prior, w_fast, prior_scale, cfg.gear_quant_threshold
        )
        if state.has_loaded_soul and best_asym < 0.15:
            cand_order = state.order_prior
        elif best_asym >= 0.08:
            # 1 if ascending pair (a < b) dominates, 0 if descending pair (a > b) dominates
            cand_order = 1 if best_pair[0] < best_pair[1] else 0
        else:
            cand_order = order_flag
        cand_gain = state.gain_prior if state.has_loaded_soul else 1
        cand_m_star = encode_m_star_26bit(cand_code, order_flag=cand_order, gain_bit=cand_gain)
        cur_score = _score_code(gear_code, state.w_prior, w_fast, prior_scale)
        cand_nonzero = any(v != 0 for v in cand_code)

        soul_adversity = (
            (not state.has_loaded_soul)
            or (reward_ema < -0.10)
            or (ema_surprise > 1.5)
        )
        if soul_adversity and should_switch_gear_code(
            active_m_star=m_star,
            candidate_m_star=cand_m_star,
            cur_score=cur_score,
            candidate_score=cand_score,
            hyst_margin=cfg.gear_switch_hysteresis,
            ema_surprise_z=ema_surprise,
            switch_cd=switch_cd,
            candidate_nonzero=cand_nonzero,
        ):
            rollback_snapshot = (gear_code, order_flag, gain_bit, reward_ema)
            rollback_window = 90
            rollback_neg_events = 0
            gear_code = cand_code
            order_flag = cand_order
            gain_bit = cand_gain
            m_star = cand_m_star
            switch_cd = cfg.gear_switch_cooldown
            gear_switched = True

    # 6. Epistemic Uncertainty
    max_abs_w = 0.0
    for c in range(8):
        pr_row = state.w_prior[c]
        fa_row = w_fast[c]
        for a in range(8):
            av = abs(pr_row[a] + fa_row[a])
            if av > max_abs_w:
                max_abs_w = av
    peak_norm = min(1.0, max_abs_w / 1.4)
    uncertainty = max(
        0.05,
        min(1.0, math.exp(-0.20 * evidence_mass) * 0.75 + (1.0 - peak_norm) * 0.35),
    )

    # 7. True Iterative Latent & Synchrony Core Loop (t = 1..max_think_ticks)
    w_rec, w_in, w_obs, w_out, w_sync = _frozen_core_weights(cfg.core_seed)

    # Precompute input drive from phi and obs_vec
    in_drive = [0.0] * 8
    for i in range(8):
        wi = w_in[i]
        wo = w_obs[i]
        acc = (
            wi[0] * phi_t[0]
            + wi[1] * phi_t[1]
            + wi[2] * phi_t[2]
            + wi[3] * phi_t[3]
            + wi[4] * phi_t[4]
            + wi[5] * phi_t[5]
            + wi[6] * phi_t[6]
            + wi[7] * phi_t[7]
            + wo[0] * math.tanh(act4[0])
            + wo[1] * math.tanh(act4[1])
            + wo[2] * math.tanh(act4[2])
            + wo[3] * math.tanh(act4[3])
        )
        in_drive[i] = math.tanh(acc)

    # Precompute active sparse gear indices (at most 4)
    active_gears: list[tuple[int, int, float]] = []
    gain = 1.35 if gain_bit else 0.70
    for idx, gv in enumerate(gear_code):
        if gv != 0:
            active_gears.append((idx >> 3, idx & 7, float(gv) * gain))

    # Precompute continuous W_eff readout & arbitrary-pair non-commutative order vector
    w_eff_bias = [0.0] * 8
    order_drive = [0.0] * 8
    if inp.adaptive:
        for a in range(8):
            w_dot = 0.0
            for c in range(8):
                pc = phi_t[c]
                if pc != 0.0:
                    w_dot += (state.w_prior[c][a] * prior_scale + w_fast[c][a]) * pc
            w_eff_bias[a] = 0.55 * math.tanh(w_dot * 0.65)

        prev_a = state.last_commit_action
        if 0 <= prev_a < 8 and frames_since_commit <= 28:
            row_prev = trans_ema[prev_a]
            for a in range(8):
                if a == prev_a:
                    # Mild penalty against repeating the initiator when a follow-up dominates
                    if best_pair[0] == prev_a and best_asym > 0.15:
                        order_drive[a] -= 0.65 * min(2.0, best_asym) * gain
                else:
                    asym = row_prev[a] - trans_ema[a][prev_a]
                    if abs(asym) > 0.05:
                        order_drive[a] += 1.45 * math.tanh(asym * 0.85) * gain
        # Lookahead initiation bonus for dominant sequence starter
        if best_pair[0] >= 0 and best_asym > 0.15:
            order_drive[best_pair[0]] += 0.45 * math.tanh(best_asym * 0.65)

    # Historical mean latent vector for temporal synchrony
    hist_len = len(state.sync_history)
    if hist_len > 0:
        inv_h = 1.0 / float(hist_len)
        z_hist_mean = [
            sum(h[i] for h in state.sync_history) * inv_h for i in range(8)
        ]
    else:
        z_hist_mean = None

    # Raw input logit margin (used to tighten synchrony convergence under competing inputs)
    raw_valid = sorted(
        (base_logits_t[a] for a in range(8) if valid_mask[a]),
        reverse=True,
    )
    raw_margin = (raw_valid[0] - raw_valid[1]) if len(raw_valid) >= 2 else 10.0

    # Initialize z^(0)
    z_curr = [0.55 * state.latent_z[i] + 0.45 * in_drive[i] for i in range(8)]
    tick1_z: tuple[float, ...] = tuple(z_curr)
    tick1_q: tuple[float, ...] = base_logits_t
    q_vals = list(base_logits_t)
    synchrony = 0.0
    think_ticks = 1
    probe_active = False

    max_ticks = cfg.max_think_ticks if inp.can_decide else 1
    exploit_stable = (reward_ema > 0.35) and (ema_surprise < 0.80)
    probe_needed = (
        inp.adaptive
        and inp.can_decide
        and inp.probe_mask is not None
        and probe_cd == 0
        and uncertainty >= cfg.probe_uncertainty_threshold
        and (not exploit_stable)
    )

    for tick in range(1, max_ticks + 1):
        think_ticks = tick
        z_prev = z_curr

        # Sparse gear operator G(m*) acting on (phi, z_prev)
        gear_act = [0.0] * 8
        if inp.adaptive and active_gears:
            for c, a, g_val in active_gears:
                gear_act[a] += g_val * (phi_t[c] + 0.35 * z_prev[c])

        # Recurrent latent state transition z^(t-1) -> z^(t)
        z_next = [0.0] * 8
        max_dz = 0.0
        for i in range(8):
            wr = w_rec[i]
            rec_sum = (
                wr[0] * z_prev[0]
                + wr[1] * z_prev[1]
                + wr[2] * z_prev[2]
                + wr[3] * z_prev[3]
                + wr[4] * z_prev[4]
                + wr[5] * z_prev[5]
                + wr[6] * z_prev[6]
                + wr[7] * z_prev[7]
            )
            u_i = rec_sum + in_drive[i] + 0.28 * gear_act[i] + 0.22 * order_drive[i]
            zi = math.tanh(0.65 * z_prev[i] + 0.55 * u_i)
            z_next[i] = zi
            dz = abs(zi - z_prev[i])
            if dz > max_dz:
                max_dz = dz
        z_curr = z_next

        # Pairwise synchrony vector s_i = z_i * z_{(i+1)%8} & scalar synchrony
        pair_sync = [z_curr[i] * z_curr[(i + 1) & 7] for i in range(8)]
        temporal_sync = _cosine_sync(z_curr, z_prev)
        if z_hist_mean is not None:
            hist_sync = _cosine_sync(z_curr, z_hist_mean)
            synchrony = 0.60 * temporal_sync + 0.40 * hist_sync
        else:
            synchrony = temporal_sync

        # Action logit readout from z^(t), pair_sync, G(m*), W_eff, and order operator
        q_vals = [-1e4] * 8
        for a in range(8):
            if not valid_mask[a]:
                continue
            wo = w_out[a]
            ws = w_sync[a]
            z_read = (
                wo[0] * z_curr[0]
                + wo[1] * z_curr[1]
                + wo[2] * z_curr[2]
                + wo[3] * z_curr[3]
                + wo[4] * z_curr[4]
                + wo[5] * z_curr[5]
                + wo[6] * z_curr[6]
                + wo[7] * z_curr[7]
            )
            s_read = (
                ws[0] * pair_sync[0]
                + ws[1] * pair_sync[1]
                + ws[2] * pair_sync[2]
                + ws[3] * pair_sync[3]
                + ws[4] * pair_sync[4]
                + ws[5] * pair_sync[5]
                + ws[6] * pair_sync[6]
                + ws[7] * pair_sync[7]
            )
            qa = base_logits_t[a] + 0.45 * z_read + 0.35 * s_read
            if inp.adaptive:
                qa += 1.60 * gear_act[a] + w_eff_bias[a] + order_drive[a]
                if tick >= 2:
                    # Epistemic exploration & risk refinement on deeper ticks
                    visits = 0.0
                    for c in range(1, 8):
                        if phi_t[c] > 0.0:
                            visits += visit_counts[c][a]
                    qa += 0.28 * uncertainty / math.sqrt(1.0 + visits)
                    if ema_surprise > 1.2 or reward_ema < -0.25:
                        neg_risk = 0.0
                        for c in range(1, 8):
                            if phi_t[c] > 0.0 and w_fast[c][a] < 0.0:
                                neg_risk += w_fast[c][a]
                        qa += 0.30 * neg_risk
                if probe_needed and tick >= 2 and inp.probe_mask is not None and inp.probe_mask[a]:
                    qa += 3.10 * max(0.65, uncertainty)
                    probe_active = True
            q_vals[a] = _clamp_finite(qa, -1e4, 1e4)

        if tick == 1:
            tick1_z = tuple(z_curr)
            tick1_q = tuple(q_vals)

        if not inp.can_decide:
            break

        # Early-exit convergence check: margin + synchrony + low surprise + no pending probe
        sorted_q = sorted((q_vals[a] for a in range(8) if valid_mask[a]), reverse=True)
        q_margin = (sorted_q[0] - sorted_q[1]) if len(sorted_q) >= 2 else 10.0

        is_competing = raw_margin < 0.50
        eff_sync_thresh = 0.995 if is_competing else cfg.sync_exit_coherence
        eff_dz_thresh = 0.015 if is_competing else 0.14
        low_surprise = ema_surprise <= cfg.surprise_z_threshold * 0.50 and surprise_z <= cfg.surprise_z_threshold * 0.65

        if (
            not probe_needed
            and low_surprise
            and uncertainty < 0.48
            and q_margin >= cfg.sync_exit_margin
            and synchrony >= eff_sync_thresh
            and max_dz <= eff_dz_thresh
        ):
            break

    # 8. Deterministic Action Selection & Trace Recording
    action_idx = 0
    if inp.can_decide:
        best_a = 0
        best_q = -1e12
        found_valid = False
        for a in range(8):
            if valid_mask[a]:
                if (not found_valid) or (q_vals[a] > best_q):
                    best_q = q_vals[a]
                    best_a = a
                    found_valid = True
        action_idx = best_a if found_valid else 0

        if inp.probe_mask is not None and inp.probe_mask[action_idx]:
            probe_active = True
        if probe_active and probe_cd == 0:
            probe_cd = cfg.probe_cooldown

        for c in range(8):
            if phi_t[c] > 0.0:
                visit_counts[c][action_idx] += 1.0

    last_commit_action = state.last_commit_action
    new_commit_history = state.commit_history
    if inp.can_decide:
        is_commit = (
            bool(inp.commit_actions_mask[action_idx])
            if inp.commit_actions_mask is not None
            else True
        )
        if is_commit:
            commit_max = max(24, cfg.delay_frames + 16)
            entry = (step_count, phi_t, action_idx, last_commit_action, probe_active)
            if len(state.commit_history) >= commit_max:
                new_commit_history = state.commit_history[-(commit_max - 1) :] + (entry,)
            else:
                new_commit_history = state.commit_history + (entry,)
            last_commit_action = action_idx
            frames_since_commit = 0

    trace_max = cfg.delay_frames + 1
    trace_entry = (step_count, phi_t, action_idx)
    if len(state.action_trace) >= trace_max:
        new_action_trace = state.action_trace[-(trace_max - 1) :] + (trace_entry,)
    else:
        new_action_trace = state.action_trace + (trace_entry,)

    latent_z_t = tuple(z_curr)
    if len(state.sync_history) >= 4:
        new_sync_history = state.sync_history[-3:] + (latent_z_t,)
    else:
        new_sync_history = state.sync_history + (latent_z_t,)

    next_state = GearBrainState(
        has_loaded_soul=state.has_loaded_soul,
        w_prior=state.w_prior,
        loaded_soul_code=state.loaded_soul_code,
        order_prior=state.order_prior,
        gain_prior=state.gain_prior,
        loaded_generation=state.loaded_generation,
        w_fast=tuple(tuple(row) for row in w_fast),
        visit_counts=tuple(tuple(row) for row in visit_counts),
        gear_code=gear_code,
        order_flag=order_flag,
        gain_bit=gain_bit,
        m_star_26bit=m_star,
        latent_z=latent_z_t,
        sync_history=new_sync_history,
        pred_queue=new_pred_queue,
        action_trace=new_action_trace,
        commit_history=new_commit_history,
        step_count=step_count,
        ema_surprise=ema_surprise,
        surprise_streak=surprise_streak,
        evidence_mass=evidence_mass,
        switch_cd=switch_cd,
        probe_cd=probe_cd,
        last_probe=probe_active,
        last_commit_action=last_commit_action,
        frames_since_commit=frames_since_commit,
        trans_ema=tuple(tuple(row) for row in trans_ema),
        trans_counts=tuple(tuple(row) for row in trans_counts),
        dominant_order_pair=best_pair,
        order_asym_score=best_asym,
        param_center=param_center,
        param_vec=param_vec,
        param_baseline_rew=param_baseline_rew,
        param_has_baseline=param_has_baseline,
        param_axis_cursor=param_axis_cursor,
        param_sign=param_sign,
        param_step_scale=param_step_scale,
        param_trial_samples=param_trial_samples,
        param_trial_rew_sum=param_trial_rew_sum,
        param_switch_step=param_switch_step,
        param_bad_streak=param_bad_streak,
        param_axis_flipped=param_axis_flipped,
        prior_scale=prior_scale,
        reward_ema=reward_ema,
        rollback_snapshot=rollback_snapshot,
        rollback_window=rollback_window,
        rollback_neg_events=rollback_neg_events,
    )

    out = GearBrainOutput(
        action_idx=action_idx,
        param_vec=param_vec,
        probe_active=probe_active,
        m_star_26bit=m_star,
        gear_code=gear_code,
        order_flag=order_flag,
        gain_bit=gain_bit,
        surprise_z=surprise_z,
        ema_surprise_z=ema_surprise,
        uncertainty=uncertainty,
        think_ticks=think_ticks,
        synchrony=synchrony,
        latent_z=latent_z_t,
        tick1_latent_z=tick1_z,
        action_logits=tuple(q_vals),
        tick1_logits=tick1_q,
        generation=state_current_generation(next_state),
        gear_switched=gear_switched,
        rolled_back=rolled_back,
    )
    return next_state, out


class GearBrainCore:
    """Thin stateful facade delegating strictly to pure function `step_gear_brain`."""

    def __init__(self, config: GearBrainConfig | None = None) -> None:
        self.cfg = config if config is not None else GearBrainConfig()
        self._state: GearBrainState = init_gear_brain_state(self.cfg)

    @property
    def state(self) -> GearBrainState:
        return self._state

    @property
    def w_fast(self) -> tuple[tuple[float, ...], ...]:
        return self._state.w_fast

    @property
    def w_prior(self) -> tuple[tuple[float, ...], ...]:
        return self._state.w_prior

    @property
    def gear_code(self) -> tuple[int, ...]:
        return self._state.gear_code

    @property
    def order_flag(self) -> int:
        return self._state.order_flag

    @property
    def gain_bit(self) -> int:
        return self._state.gain_bit

    @property
    def m_star_26bit(self) -> int:
        return self._state.m_star_26bit

    @property
    def param_vec(self) -> tuple[float, ...]:
        return self._state.param_vec

    def has_mutated(self) -> bool:
        return state_has_mutated(self._state)

    def current_generation(self) -> int:
        return state_current_generation(self._state)

    def load_soul_anchor(
        self,
        code: Sequence[int],
        *,
        order_flag: int = 0,
        gain_bit: int = 1,
        generation: int = 1,
    ) -> None:
        self._state = load_soul_anchor_state(
            self._state,
            code,
            cfg=self.cfg,
            order_flag=order_flag,
            gain_bit=gain_bit,
            generation=generation,
        )

    def clear_soul_anchor(self) -> None:
        self._state = clear_soul_anchor_state(self.cfg)

    def sleep_reset(self) -> None:
        self._state = sleep_reset_state(self._state, self.cfg)

    def reset(self) -> None:
        self.sleep_reset()

    def step(
        self,
        *,
        obs_vec: Sequence[float],
        z_pred: Sequence[float],
        phi: Sequence[float],
        base_logits: Sequence[float],
        valid_action_mask: Sequence[bool],
        reward_signal: float = 0.0,
        probe_mask: Sequence[bool] | None = None,
        commit_actions_mask: Sequence[bool] | None = None,
        can_decide: bool = True,
        adaptive: bool = True,
    ) -> GearBrainOutput:
        inp = GearBrainInput(
            obs_vec=tuple(float(v) for v in obs_vec),
            z_pred=tuple(float(v) for v in z_pred),
            phi=tuple(float(v) for v in phi),
            base_logits=tuple(float(v) for v in base_logits),
            valid_action_mask=tuple(bool(v) for v in valid_action_mask),
            reward_signal=float(reward_signal),
            probe_mask=tuple(bool(v) for v in probe_mask) if probe_mask is not None else None,
            commit_actions_mask=(
                tuple(bool(v) for v in commit_actions_mask)
                if commit_actions_mask is not None
                else None
            ),
            can_decide=bool(can_decide),
            adaptive=bool(adaptive),
        )
        self._state, out = step_gear_brain(self._state, inp, self.cfg)
        return out
