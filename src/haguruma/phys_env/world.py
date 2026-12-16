"""Deterministic 2D Generalized-Coordinate Physics World (`phys_world_v0.2`).

Designed for exact Python <-> Vanilla JS numerical parity (< 1e-5 after 1,000 steps)
using identical IEEE-754 float64 Semi-Implicit Euler + Sequential Impulse math,
with a 4-DOF 2-leg crawler (front/rear hip+knee) matching future M8.5 4-servo + IMU hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from haguruma.phys_env.mutations import (
    MutationConfig,
    MutationSchedule,
    load_spec,
    make_mutation,
)

HALF_PI = 0.5 * math.pi
TWO_PI = 2.0 * math.pi

# Deterministic IEEE-754 float64 trig constants (bit-identical across Python & V8 JS)
_PIO2_HI = 1.57079632673412561417
_PIO2_LO = 6.07710050650619224932e-11
_INV_PIO2 = 0.63661977236758134308
_SQRT3 = 1.73205080756887729353
_TAN_PI12 = 0.26794919243112270647
_PI_6 = 0.52359877559829887308
_PI_2 = 1.57079632679489661923

_S1 = -1.0 / 6.0
_S2 = 1.0 / 120.0
_S3 = -1.0 / 5040.0
_S4 = 1.0 / 362880.0
_S5 = -1.0 / 39916800.0
_S6 = 1.0 / 6227020800.0
_S7 = -1.0 / 1307674368000.0

_C1 = -0.5
_C2 = 1.0 / 24.0
_C3 = -1.0 / 720.0
_C4 = 1.0 / 40320.0
_C5 = -1.0 / 3628800.0
_C6 = 1.0 / 479001600.0
_C7 = -1.0 / 87178291200.0
_C8 = 1.0 / 20922789888000.0

_A1 = -1.0 / 3.0
_A2 = 1.0 / 5.0
_A3 = -1.0 / 7.0
_A4 = 1.0 / 9.0
_A5 = -1.0 / 11.0
_A6 = 1.0 / 13.0
_A7 = -1.0 / 15.0
_A8 = 1.0 / 17.0
_A9 = -1.0 / 19.0
_A10 = 1.0 / 21.0
_A11 = -1.0 / 23.0


def det_sincos(x: float) -> tuple[float, float]:
    """IEEE-754 bit-exact sin/cos (accuracy <= 1.2e-16) using only +, -, *, /."""
    k = int(math.floor(x * _INV_PIO2 + 0.5))
    r = (x - k * _PIO2_HI) - k * _PIO2_LO
    r2 = r * r
    sr = r * (1.0 + r2 * (_S1 + r2 * (_S2 + r2 * (_S3 + r2 * (_S4 + r2 * (_S5 + r2 * (_S6 + r2 * _S7)))))))
    cr = 1.0 + r2 * (_C1 + r2 * (_C2 + r2 * (_C3 + r2 * (_C4 + r2 * (_C5 + r2 * (_C6 + r2 * (_C7 + r2 * _C8)))))))
    q = k & 3
    if q == 0:
        return sr, cr
    if q == 1:
        return cr, -sr
    if q == 2:
        return -sr, -cr
    return -cr, sr


def _det_atan_pos(z: float) -> float:
    inv = False
    if z > 1.0:
        z = 1.0 / z
        inv = True
    hi = False
    if z > _TAN_PI12:
        z = (z * _SQRT3 - 1.0) / (z + _SQRT3)
        hi = True
    z2 = z * z
    a = z * (
        1.0
        + z2
        * (
            _A1
            + z2
            * (
                _A2
                + z2
                * (
                    _A3
                    + z2
                    * (
                        _A4
                        + z2
                        * (
                            _A5
                            + z2
                            * (
                                _A6
                                + z2
                                * (
                                    _A7
                                    + z2 * (_A8 + z2 * (_A9 + z2 * (_A10 + z2 * _A11)))
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    if hi:
        a = a + _PI_6
    if inv:
        a = _PI_2 - a
    return a


def det_atan2(y: float, x: float) -> float:
    """IEEE-754 bit-exact atan2 (accuracy <= 5e-16) using only +, -, *, /."""
    if x > 0.0:
        return _det_atan_pos(y / x) if y >= 0.0 else -_det_atan_pos(-y / x)
    if x < 0.0:
        return (math.pi - _det_atan_pos(y / (-x))) if y >= 0.0 else (-math.pi + _det_atan_pos((-y) / (-x)))
    if y > 0.0:
        return _PI_2
    if y < 0.0:
        return -_PI_2
    return 0.0


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _xorshift32(state: int) -> int:
    s = state & 0xFFFFFFFF
    if s == 0:
        s = 0x9E3779B9
    s = (s ^ ((s << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
    s = (s ^ (s >> 17)) & 0xFFFFFFFF
    s = (s ^ ((s << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return s


@dataclass
class Obstacle:
    """Axis-aligned solid block in world coordinates (x, y = bottom-left corner)."""

    x: float
    y: float
    w: float
    h: float

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


class CPGController:
    """Lightweight deterministic CPG + PD pitch-stabilizing walking controller.

    Uses ONLY the public observation vector `obs` and simulation step index `step`
    (never reads hidden mutation parameters). Mirrors the JS implementation identically.
    """

    def __init__(self, spec: dict[str, Any] | None = None) -> None:
        full = spec if spec is not None else load_spec()
        cfg = full["cpg"]
        wcfg = full["world"]
        self.dt = float(wcfg["dt"])
        self.freq_hz = float(cfg["freq_hz"])
        self.phase_offset = float(cfg["phase_offset_pi"]) * math.pi
        self.hip_amp = float(cfg["hip_amp"])
        self.hip_bias = float(cfg["hip_bias"])
        self.knee_stance = float(cfg["knee_stance"])
        self.knee_lift = float(cfg["knee_lift"])
        self.swing_thresh = float(cfg["swing_thresh"])
        self.pitch_kp = float(cfg["pitch_kp"])
        self.pitch_kd = float(cfg["pitch_kd"])
        self.pitch_knee_gain = float(cfg["pitch_knee_gain"])

    def act(self, obs: Sequence[float] | np.ndarray, step: int) -> tuple[float, float, float, float]:
        sin_th = float(obs[3])
        cos_th = float(obs[4])
        omega = float(obs[5])
        rel_food_x = float(obs[20])

        # Choose walk direction toward target food/carrot (deadband avoids jitter)
        direction = 1.0
        if rel_food_x < -0.04:
            direction = -1.0

        # Pitch stabilization from IMU sin/cos + gyro omega
        theta = det_atan2(sin_th, cos_th)
        pitch_corr = -self.pitch_kp * theta - self.pitch_kd * omega

        t = float(step) * self.dt
        phi = TWO_PI * self.freq_hz * t

        # Direction-dependent phase lead so rear swing does not overlap front swing
        p_f = phi
        p_r = phi - direction * self.phase_offset

        sf, cf = det_sincos(p_f)
        sr, cr = det_sincos(p_r)

        inv_sw = 1.0 / (1.0 - self.swing_thresh)
        sw_f = _clamp((-sf - self.swing_thresh) * inv_sw, 0.0, 1.0)
        sw_r = _clamp((-sr - self.swing_thresh) * inv_sw, 0.0, 1.0)

        a0 = _clamp(self.hip_bias + direction * self.hip_amp * cf, -1.0, 1.0)
        a2 = _clamp(-self.hip_bias + direction * self.hip_amp * cr, -1.0, 1.0)
        a1 = _clamp(-self.knee_stance - self.knee_lift * sw_f + pitch_corr * self.pitch_knee_gain, -1.0, 1.0)
        a3 = _clamp(self.knee_stance + self.knee_lift * sw_r + pitch_corr * self.pitch_knee_gain, -1.0, 1.0)

        return (a0, a1, a2, a3)


class PhysWorld:
    """Deterministic 2D physics terrarium (`phys_world_v0.2`) for Haguruma-chan."""

    def __init__(
        self,
        *,
        mode: str = "obstacle_course",
        mutation: str | MutationConfig = "standard",
        weakened_limb: str = "front",
        schedule: MutationSchedule | None = None,
        seed: int = 42,
        spec: dict[str, Any] | None = None,
    ) -> None:
        self.spec: dict[str, Any] = spec if spec is not None else load_spec()
        self.schema_version: str = str(self.spec["schema_version"])

        w = self.spec["world"]
        b = self.spec["body"]
        j = self.spec["joints"]
        o = self.spec["obs_spec"]

        # World constants
        self.dt: float = float(w["dt"])
        self.substeps: int = int(w["substeps"])
        self.h: float = self.dt / float(self.substeps)
        self.solver_iters: int = int(w["solver_iters"])
        self.gravity: float = float(w["gravity"])
        self.mu_standard: float = float(w["mu_standard"])
        self.mu_ice: float = float(w["mu_ice"])
        self.restitution: float = float(w["restitution"])
        self.restitution_vel_thresh: float = float(w["restitution_vel_thresh"])
        self.baumgarte: float = float(w["baumgarte"])
        self.max_baumgarte_vel: float = float(w.get("max_baumgarte_vel", 3.0))
        self.slop: float = float(w["slop"])
        self.min_x: float = float(w["min_x"])
        self.max_x: float = float(w["max_x"])
        self.cell_size: float = float(w["cell_size"])
        self.num_cells: int = int(w["num_cells"])
        self.food_radius: float = float(w["food_radius"])
        self.food_default_x: float = float(w["food_default_x"])
        self.food_default_y: float = float(w["food_default_y"])
        self.course_carrot_dx: float = float(w["course_carrot_dx"])

        # Body constants
        self.torso_hx: float = float(b["torso_hx"])
        self.torso_hy: float = float(b["torso_hy"])
        self.torso_corner_r: float = float(b["torso_corner_r"])
        self.gear_radius: float = float(b["gear_radius"])
        self.hip_fx: float = float(b["hip_front"][0])
        self.hip_fy: float = float(b["hip_front"][1])
        self.hip_rx: float = float(b["hip_rear"][0])
        self.hip_ry: float = float(b["hip_rear"][1])
        self.L1: float = float(b["L1"])
        self.L2: float = float(b["L2"])
        self.foot_r: float = float(b["foot_r"])
        self.knee_r: float = float(b["knee_r"])
        self.mass_total: float = float(b["mass_total"])
        self.inv_mass: float = 1.0 / self.mass_total
        self.I_torso: float = float(b["I_torso"])
        self.inv_I_torso: float = 1.0 / self.I_torso
        self.I_hip: float = float(b["I_hip"])
        self.inv_I_hip: float = 1.0 / self.I_hip
        self.I_knee: float = float(b["I_knee"])
        self.inv_I_knee: float = 1.0 / self.I_knee
        self.m_thigh: float = float(b["m_thigh"])
        self.m_shin: float = float(b["m_shin"])
        self.linear_damping: float = float(b["linear_damping"])
        self.angular_damping: float = float(b["angular_damping"])
        self.joint_damping: float = float(b["joint_damping"])
        self.init_x: float = float(b["init_x"])
        self.init_y: float = float(b["init_y"])
        self.init_theta: float = float(b["init_theta"])
        self.init_q: tuple[float, float, float, float] = tuple(float(v) for v in b["init_q"])  # type: ignore[assignment]

        # Joint constants
        self.q_min: tuple[float, float, float, float] = tuple(float(v) for v in j["q_min"])  # type: ignore[assignment]
        self.q_max: tuple[float, float, float, float] = tuple(float(v) for v in j["q_max"])  # type: ignore[assignment]
        self.q_center: tuple[float, float, float, float] = tuple(
            0.5 * (self.q_min[i] + self.q_max[i]) for i in range(4)
        )  # type: ignore[assignment]
        self.q_half: tuple[float, float, float, float] = tuple(
            0.5 * (self.q_max[i] - self.q_min[i]) for i in range(4)
        )  # type: ignore[assignment]
        self.kp: tuple[float, float, float, float] = tuple(float(v) for v in j["kp"])  # type: ignore[assignment]
        self.kd: tuple[float, float, float, float] = tuple(float(v) for v in j["kd"])  # type: ignore[assignment]
        self.tau_max: tuple[float, float, float, float] = tuple(float(v) for v in j["tau_max"])  # type: ignore[assignment]

        # Observation / terrain scan constants
        self.obs_dim: int = int(o["dim"])
        self.action_dim: int = int(o["action_dim"])
        self.scan_offsets: tuple[float, ...] = tuple(float(v) for v in o["terrain_scan_offsets"])

        fb = self.spec["food_spawn_bounds"]
        self.food_min_x: float = float(fb["min_x"])
        self.food_max_x: float = float(fb["max_x"])
        self.food_min_y: float = float(fb["min_y"])
        self.food_max_y: float = float(fb["max_y"])

        # Mutable runtime configuration
        self.mode: str = mode
        self.weakened_limb: str = weakened_limb
        self.mutation: MutationConfig = (
            mutation
            if isinstance(mutation, MutationConfig)
            else make_mutation(mutation, weakened_limb=weakened_limb, spec=self.spec)
        )
        self.schedule: MutationSchedule | None = schedule
        self.seed: int = int(seed)

        # Dynamic state variables (initialized in reset)
        self.x: float = 0.0
        self.y: float = 0.0
        self.theta: float = 0.0
        self.q0: float = 0.0
        self.q1: float = 0.0
        self.q2: float = 0.0
        self.q3: float = 0.0
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.omega: float = 0.0
        self.qd0: float = 0.0
        self.qd1: float = 0.0
        self.qd2: float = 0.0
        self.qd3: float = 0.0

        self.step_count: int = 0
        self.gear_angle: float = 0.0
        self.imu_ax: float = 0.0
        self.imu_ay: float = 0.0
        self.front_contact: float = 0.0
        self.rear_contact: float = 0.0
        self.front_slip: float = 0.0
        self.rear_slip: float = 0.0

        self.ice_cells: list[int] = [0] * self.num_cells
        self.obstacles: list[Obstacle] = []
        self.food_x: float = self.food_default_x
        self.food_y: float = self.food_default_y
        self.food_eaten: int = 0
        self.rng_state: int = 1
        self.last_shock_step: int = -1

        self.reset(mode=mode, mutation=self.mutation, seed=seed)

    def reset(
        self,
        *,
        mode: str | None = None,
        mutation: str | MutationConfig | None = None,
        weakened_limb: str | None = None,
        schedule: MutationSchedule | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        if mode is not None:
            if mode not in ("obstacle_course", "food_chase"):
                raise ValueError(f"Unknown mode {mode!r}; expected 'obstacle_course' or 'food_chase'")
            self.mode = mode
        if weakened_limb is not None:
            self.weakened_limb = weakened_limb
        if mutation is not None:
            self.mutation = (
                mutation
                if isinstance(mutation, MutationConfig)
                else make_mutation(mutation, weakened_limb=self.weakened_limb, spec=self.spec)
            )
        if schedule is not None:
            self.schedule = schedule
        if seed is not None:
            self.seed = int(seed)

        self.x = self.init_x
        self.y = self.init_y
        self.theta = self.init_theta
        self.q0, self.q1, self.q2, self.q3 = self.init_q
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0
        self.qd0 = 0.0
        self.qd1 = 0.0
        self.qd2 = 0.0
        self.qd3 = 0.0

        self.step_count = 0
        self.gear_angle = 0.0
        self.imu_ax = 0.0
        self.imu_ay = 0.0
        self.front_contact = 0.0
        self.rear_contact = 0.0
        self.front_slip = 0.0
        self.rear_slip = 0.0
        self.last_shock_step = -1

        self.ice_cells = [0] * self.num_cells
        if self.mode == "obstacle_course":
            self.obstacles = [
                Obstacle(
                    x=float(ob["x"]),
                    y=float(ob["y"]),
                    w=float(ob["w"]),
                    h=float(ob["h"]),
                )
                for ob in self.spec["course_obstacles"]
            ]
        else:
            self.obstacles = []

        self.food_x = self.food_default_x
        self.food_y = self.food_default_y
        self.food_eaten = 0
        self.rng_state = (self.seed ^ 0xA5A5A5A5) & 0xFFFFFFFF
        if self.rng_state == 0:
            self.rng_state = 1

        # Apply any step-0 shock if a schedule starts at step 0
        if self.schedule is not None:
            ev = self.schedule.shock_at(0)
            if ev is not None:
                self.mutation = ev.mutation
                self.last_shock_step = 0

        return self.get_obs()

    # ------------------------------------------------------------------
    # Live Interactive World Editing (Mouse / Programmatic Interventions)
    # ------------------------------------------------------------------
    def set_mutation(
        self,
        mutation: str | MutationConfig,
        *,
        weakened_limb: str | None = None,
    ) -> MutationConfig:
        limb = weakened_limb if weakened_limb is not None else self.weakened_limb
        cfg = (
            mutation
            if isinstance(mutation, MutationConfig)
            else make_mutation(mutation, weakened_limb=limb, spec=self.spec)
        )
        self.mutation = cfg
        self.last_shock_step = self.step_count
        return cfg

    def paint_ice(self, world_x: float, is_ice: bool = True, radius_cells: int = 0) -> None:
        fx = float(world_x)
        if not math.isfinite(fx):
            raise ValueError("paint_ice world_x must be a finite number")
        rad = int(radius_cells)
        if rad < 0:
            raise ValueError(f"paint_ice radius_cells must be >= 0, got {rad}")
        idx = int(math.floor((fx - self.min_x) / self.cell_size))
        val = 1 if is_ice else 0
        for d in range(-rad, rad + 1):
            ci = idx + d
            if 0 <= ci < self.num_cells:
                self.ice_cells[ci] = val

    def clear_ice(self) -> None:
        self.ice_cells = [0] * self.num_cells

    def add_obstacle(self, x: float, y: float, w: float, h: float) -> Obstacle:
        fx, fy, fw, fh = float(x), float(y), float(w), float(h)
        if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fw) and math.isfinite(fh)):
            raise ValueError("Obstacle coordinates and dimensions must be finite numbers")
        if fw <= 0.0 or fh <= 0.0:
            raise ValueError(f"Obstacle width and height must be > 0, got w={fw}, h={fh}")
        ob = Obstacle(x=fx, y=fy, w=fw, h=fh)
        self.obstacles.append(ob)
        return ob

    def remove_obstacle_at(self, world_x: float, world_y: float) -> bool:
        for i in range(len(self.obstacles) - 1, -1, -1):
            ob = self.obstacles[i]
            if ob.x <= world_x <= ob.x + ob.w and ob.y <= world_y <= ob.y + ob.h:
                self.obstacles.pop(i)
                return True
        return False

    def clear_obstacles(self) -> None:
        self.obstacles = []

    def set_food(self, x: float, y: float) -> None:
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError("Food coordinates must be finite numbers")
        self.food_x = _clamp(fx, self.min_x + 0.5, self.max_x - 0.5)
        self.food_y = _clamp(fy, 0.30, 3.0)

    def _cell_friction(self, world_x: float) -> float:
        if self.mutation.global_ice:
            return self.mu_ice
        idx = int(math.floor((world_x - self.min_x) / self.cell_size))
        if 0 <= idx < self.num_cells and self.ice_cells[idx] != 0:
            return self.mu_ice
        return self.mu_standard

    def _next_rand(self) -> float:
        self.rng_state = _xorshift32(self.rng_state)
        return self.rng_state / 4294967296.0

    def _respawn_food(self) -> None:
        if self.mode == "obstacle_course":
            nxt = self.x + self.course_carrot_dx
            if nxt > self.max_x - 1.5:
                nxt = self.min_x + 2.5
            self.food_x = nxt
            self.food_y = self.food_default_y
            return

        # Food chase: pick deterministic target at least 2.2m away from current x
        fx = self.food_x
        for _ in range(8):
            u = self._next_rand()
            cand = self.food_min_x + u * (self.food_max_x - self.food_min_x)
            if abs(cand - self.x) >= 2.2:
                fx = cand
                break
        else:
            fx = self.x + (3.2 if self.x < 5.0 else -3.2)
            fx = _clamp(fx, self.food_min_x, self.food_max_x)
        uy = self._next_rand()
        fy = self.food_min_y + uy * (self.food_max_y - self.food_min_y)
        self.food_x = fx
        self.food_y = fy

    # ------------------------------------------------------------------
    # Core Deterministic Physics Step (Identical to Vanilla JS)
    # ------------------------------------------------------------------
    def step(self, action: Sequence[float] | np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        # Check scheduled mid-episode shock BEFORE stepping
        shock_triggered: str | None = None
        if self.schedule is not None:
            ev = self.schedule.shock_at(self.step_count)
            if ev is not None and self.last_shock_step != self.step_count:
                self.mutation = ev.mutation
                self.last_shock_step = self.step_count
                shock_triggered = ev.mutation.name

        # Validate & clip action + optional actuator swap
        if len(action) != 4:
            raise ValueError(f"Expected 4-dim action, got length {len(action)}")
        raw0 = float(action[0])
        raw1 = float(action[1])
        raw2 = float(action[2])
        raw3 = float(action[3])
        if not (math.isfinite(raw0) and math.isfinite(raw1) and math.isfinite(raw2) and math.isfinite(raw3)):
            raise ValueError("Action values must be finite numbers")
        a0 = _clamp(raw0, -1.0, 1.0)
        a1 = _clamp(raw1, -1.0, 1.0)
        a2 = _clamp(raw2, -1.0, 1.0)
        a3 = _clamp(raw3, -1.0, 1.0)
        if self.mutation.actuator_swap:
            ae0, ae1, ae2, ae3 = a2, a3, a0, a1
        else:
            ae0, ae1, ae2, ae3 = a0, a1, a2, a3

        # Target joint angles (fixed across substeps of this control step)
        q_min0, q_min1, q_min2, q_min3 = self.q_min
        q_max0, q_max1, q_max2, q_max3 = self.q_max
        qc0, qc1, qc2, qc3 = self.q_center
        qh0, qh1, qh2, qh3 = self.q_half

        qt0 = qc0 + ae0 * qh0
        qt1 = qc1 + ae1 * qh1
        qt2 = qc2 + ae2 * qh2
        qt3 = qc3 + ae3 * qh3

        kp0, kp1, kp2, kp3 = self.kp
        kd0, kd1, kd2, kd3 = self.kd
        f_scale = self.mutation.front_torque_scale
        r_scale = self.mutation.rear_torque_scale
        tmax0 = self.tau_max[0] * f_scale
        tmax1 = self.tau_max[1] * f_scale
        tmax2 = self.tau_max[2] * r_scale
        tmax3 = self.tau_max[3] * r_scale

        h = self.h
        inv_h = 1.0 / h
        g_eff = self.gravity * self.mutation.gravity_scale
        lin_d = 1.0 - self.linear_damping * h
        ang_d = 1.0 - self.angular_damping * h
        jnt_d = 1.0 - self.joint_damping * h

        inv_m = self.inv_mass
        inv_It = self.inv_I_torso
        inv_Ih = self.inv_I_hip
        inv_Ik = self.inv_I_knee
        L1 = self.L1
        L2 = self.L2
        m_th = self.m_thigh
        m_sh = self.m_shin
        hip_fx, hip_fy = self.hip_fx, self.hip_fy
        hip_rx, hip_ry = self.hip_rx, self.hip_ry
        thx, thy = self.torso_hx, self.torso_hy
        foot_r = self.foot_r
        knee_r = self.knee_r
        corner_r = self.torso_corner_r

        min_x = self.min_x
        max_x = self.max_x
        cell_size = self.cell_size
        num_cells = self.num_cells
        mu_std = self.mu_standard
        mu_ice = self.mu_ice
        global_ice = self.mutation.global_ice
        ice_cells = self.ice_cells
        obstacles = self.obstacles
        mu_obs = mu_ice if global_ice else mu_std
        baumgarte_inv_h = self.baumgarte * inv_h
        max_bias = self.max_baumgarte_vel
        slop = self.slop
        rest = self.restitution
        rest_thresh = self.restitution_vel_thresh
        solver_iters = self.solver_iters

        # Local scalar copies for speed and exact parity
        x = self.x
        y = self.y
        theta = self.theta
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3
        vx, vy, omega = self.vx, self.vy, self.omega
        qd0, qd1, qd2, qd3 = self.qd0, self.qd1, self.qd2, self.qd3

        x_prev = x
        vx_prev = vx
        vy_prev = vy
        gear_angle = self.gear_angle

        front_contact = 0.0
        rear_contact = 0.0
        front_slip = 0.0
        rear_slip = 0.0

        sincos = det_sincos
        sqrt = math.sqrt
        floor = math.floor

        for sub in range(self.substeps):
            # 1. Servo PD torques (with torque limit)
            tau0 = _clamp(kp0 * (qt0 - q0) - kd0 * qd0, -tmax0, tmax0)
            tau1 = _clamp(kp1 * (qt1 - q1) - kd1 * qd1, -tmax1, tmax1)
            tau2 = _clamp(kp2 * (qt2 - q2) - kd2 * qd2, -tmax2, tmax2)
            tau3 = _clamp(kp3 * (qt3 - q3) - kd3 * qd3, -tmax3, tmax3)

            # 2. Unconstrained velocity update (Semi-Implicit Euler)
            a1_f = theta - HALF_PI + q0
            a2_f = a1_f + q1
            a1_r = theta - HALF_PI + q2
            a2_r = a1_r + q3

            s1_f, c1_f = sincos(a1_f)
            s2_f, c2_f = sincos(a2_f)
            s1_r, c1_r = sincos(a1_r)
            s2_r, c2_r = sincos(a2_r)

            tg_fh = -m_th * g_eff * (0.5 * L1 * c1_f) - m_sh * g_eff * (L1 * c1_f + 0.5 * L2 * c2_f)
            tg_fk = -m_sh * g_eff * (0.5 * L2 * c2_f)
            tg_rh = -m_th * g_eff * (0.5 * L1 * c1_r) - m_sh * g_eff * (L1 * c1_r + 0.5 * L2 * c2_r)
            tg_rk = -m_sh * g_eff * (0.5 * L2 * c2_r)

            vx = vx * lin_d
            vy = (vy - g_eff * h) * lin_d
            omega = omega * ang_d

            qd0 = qd0 * jnt_d + (tau0 + tg_fh) * inv_Ih * h
            qd1 = qd1 * jnt_d + (tau1 + tg_fk) * inv_Ik * h
            qd2 = qd2 * jnt_d + (tau2 + tg_rh) * inv_Ih * h
            qd3 = qd3 * jnt_d + (tau3 + tg_rk) * inv_Ik * h

            # 3. Forward kinematics for the 8 contact points
            st, ct = sincos(theta)

            fhx = x + hip_fx * ct - hip_fy * st
            fhy = y + hip_fx * st + hip_fy * ct
            rhx = x + hip_rx * ct - hip_ry * st
            rhy = y + hip_rx * st + hip_ry * ct

            fkx = fhx + L1 * c1_f
            fky = fhy + L1 * s1_f
            ffx = fkx + L2 * c2_f
            ffy = fky + L2 * s2_f

            rkx = rhx + L1 * c1_r
            rky = rhy + L1 * s1_r
            rfx = rkx + L2 * c2_r
            rfy = rky + L2 * s2_r

            # 4 torso corners: fb, rb, ft, rt
            c_fbx = x + thx * ct + thy * st
            c_fby = y + thx * st - thy * ct
            c_rbx = x - thx * ct + thy * st
            c_rby = y - thx * st - thy * ct
            c_ftx = x + thx * ct - thy * st
            c_fty = y + thx * st + thy * ct
            c_rtx = x - thx * ct - thy * st
            c_rty = y - thx * st + thy * ct

            # Contact point table: (pid, px, py, r, h_idx, k_idx, r1x, r1y, r2x, r2y)
            pts = (
                (0, ffx, ffy, foot_r, 0, 1, ffx - fhx, ffy - fhy, ffx - fkx, ffy - fky),
                (1, rfx, rfy, foot_r, 2, 3, rfx - rhx, rfy - rhy, rfx - rkx, rfy - rky),
                (2, fkx, fky, knee_r, 0, -1, fkx - fhx, fky - fhy, 0.0, 0.0),
                (3, rkx, rky, knee_r, 2, -1, rkx - rhx, rky - rhy, 0.0, 0.0),
                (4, c_fbx, c_fby, corner_r, -1, -1, 0.0, 0.0, 0.0, 0.0),
                (5, c_rbx, c_rby, corner_r, -1, -1, 0.0, 0.0, 0.0, 0.0),
                (6, c_ftx, c_fty, corner_r, -1, -1, 0.0, 0.0, 0.0, 0.0),
                (7, c_rtx, c_rty, corner_r, -1, -1, 0.0, 0.0, 0.0, 0.0),
            )

            # 4. Collect active contacts as flat lists for fast iteration
            # Contact layout: [pid, h_idx, k_idx, nx, ny, tx, ty, jn_th, jt_th, jn_h, jt_h, jn_k, jt_k, wn, wt, bias_rest, mu, jn, jt]
            contacts: list[list[float]] = []

            for pid, px, py, rad, h_idx, k_idx, r1x, r1y, r2x, r2y in pts:
                dx = px - x
                dy = py - y

                # 4a. Floor contact (y = 0)
                if py - rad < 0.0:
                    pen = rad - py
                    if global_ice:
                        mu = mu_ice
                    else:
                        ci = int(floor((px - min_x) / cell_size))
                        mu = mu_ice if (0 <= ci < num_cells and ice_cells[ci] != 0) else mu_std
                    nx = 0.0
                    ny = 1.0
                    tx = 1.0
                    ty = 0.0
                    jn_th = dx
                    jt_th = -dy
                    if h_idx >= 0:
                        jn_h = r1x
                        jt_h = -r1y
                    else:
                        jn_h = 0.0
                        jt_h = 0.0
                    if k_idx >= 0:
                        jn_k = r2x
                        jt_k = -r2y
                    else:
                        jn_k = 0.0
                        jt_k = 0.0

                    wn = inv_m + jn_th * jn_th * inv_It
                    wt = inv_m + jt_th * jt_th * inv_It
                    vn0 = vy + jn_th * omega
                    if h_idx == 0:
                        wn += jn_h * jn_h * inv_Ih
                        wt += jt_h * jt_h * inv_Ih
                        vn0 += jn_h * qd0
                    elif h_idx == 2:
                        wn += jn_h * jn_h * inv_Ih
                        wt += jt_h * jt_h * inv_Ih
                        vn0 += jn_h * qd2
                    if k_idx == 1:
                        wn += jn_k * jn_k * inv_Ik
                        wt += jt_k * jt_k * inv_Ik
                        vn0 += jn_k * qd1
                    elif k_idx == 3:
                        wn += jn_k * jn_k * inv_Ik
                        wt += jt_k * jt_k * inv_Ik
                        vn0 += jn_k * qd3

                    pen_eff = pen - slop
                    if pen_eff > 0.0:
                        bias = baumgarte_inv_h * pen_eff
                        if bias > max_bias:
                            bias = max_bias
                    else:
                        bias = 0.0
                    rest_v = -rest * vn0 if vn0 < -rest_thresh else 0.0
                    contacts.append([
                        pid, h_idx, k_idx, nx, ny, tx, ty,
                        jn_th, jt_th, jn_h, jt_h, jn_k, jt_k,
                        wn, wt, bias + rest_v, mu, 0.0, 0.0,
                    ])

                # 4b. Left/Right world boundary walls
                if px - rad < min_x or px + rad > max_x:
                    if px - rad < min_x:
                        nx = 1.0
                        ny = 0.0
                        pen = rad - (px - min_x)
                    else:
                        nx = -1.0
                        ny = 0.0
                        pen = rad - (max_x - px)
                    tx = ny
                    ty = -nx
                    jn_th = -dy * nx + dx * ny
                    jt_th = -dy * tx + dx * ty
                    jn_h = (-r1y * nx + r1x * ny) if h_idx >= 0 else 0.0
                    jt_h = (-r1y * tx + r1x * ty) if h_idx >= 0 else 0.0
                    jn_k = (-r2y * nx + r2x * ny) if k_idx >= 0 else 0.0
                    jt_k = (-r2y * tx + r2x * ty) if k_idx >= 0 else 0.0

                    wn = inv_m + jn_th * jn_th * inv_It
                    wt = inv_m + jt_th * jt_th * inv_It
                    vn0 = nx * vx + ny * vy + jn_th * omega
                    if h_idx == 0:
                        wn += jn_h * jn_h * inv_Ih
                        wt += jt_h * jt_h * inv_Ih
                        vn0 += jn_h * qd0
                    elif h_idx == 2:
                        wn += jn_h * jn_h * inv_Ih
                        wt += jt_h * jt_h * inv_Ih
                        vn0 += jn_h * qd2
                    if k_idx == 1:
                        wn += jn_k * jn_k * inv_Ik
                        wt += jt_k * jt_k * inv_Ik
                        vn0 += jn_k * qd1
                    elif k_idx == 3:
                        wn += jn_k * jn_k * inv_Ik
                        wt += jt_k * jt_k * inv_Ik
                        vn0 += jn_k * qd3

                    pen_eff = pen - slop
                    if pen_eff > 0.0:
                        bias = baumgarte_inv_h * pen_eff
                        if bias > max_bias:
                            bias = max_bias
                    else:
                        bias = 0.0
                    rest_v = -rest * vn0 if vn0 < -rest_thresh else 0.0
                    contacts.append([
                        pid, h_idx, k_idx, nx, ny, tx, ty,
                        jn_th, jt_th, jn_h, jt_h, jn_k, jt_k,
                        wn, wt, bias + rest_v, 0.2, 0.0, 0.0,
                    ])

                # 4c. Obstacle AABB blocks
                rad2 = rad * rad
                for ob in obstacles:
                    bx = ob.x
                    by = ob.y
                    bx2 = bx + ob.w
                    by2 = by + ob.h
                    if px + rad <= bx or px - rad >= bx2 or py + rad <= by or py - rad >= by2:
                        continue
                    cx = _clamp(px, bx, bx2)
                    cy = _clamp(py, by, by2)
                    odx = px - cx
                    ody = py - cy
                    dist2 = odx * odx + ody * ody
                    if dist2 >= rad2:
                        continue
                    if dist2 > 1e-12:
                        dist = sqrt(dist2)
                        nx = odx / dist
                        ny = ody / dist
                        pen = rad - dist
                    else:
                        dt_face = by2 - py
                        dl_face = px - bx
                        dr_face = bx2 - px
                        db_face = py - by
                        # Deterministic tie-break: top, left, right, bottom
                        dmin = dt_face
                        nx, ny, pen = 0.0, 1.0, dt_face + rad
                        if dl_face < dmin:
                            dmin = dl_face
                            nx, ny, pen = -1.0, 0.0, dl_face + rad
                        if dr_face < dmin:
                            dmin = dr_face
                            nx, ny, pen = 1.0, 0.0, dr_face + rad
                        if db_face < dmin:
                            nx, ny, pen = 0.0, -1.0, db_face + rad

                    tx = ny
                    ty = -nx
                    jn_th = -dy * nx + dx * ny
                    jt_th = -dy * tx + dx * ty
                    jn_h = (-r1y * nx + r1x * ny) if h_idx >= 0 else 0.0
                    jt_h = (-r1y * tx + r1x * ty) if h_idx >= 0 else 0.0
                    jn_k = (-r2y * nx + r2x * ny) if k_idx >= 0 else 0.0
                    jt_k = (-r2y * tx + r2x * ty) if k_idx >= 0 else 0.0

                    wn = inv_m + jn_th * jn_th * inv_It
                    wt = inv_m + jt_th * jt_th * inv_It
                    vn0 = nx * vx + ny * vy + jn_th * omega
                    if h_idx == 0:
                        wn += jn_h * jn_h * inv_Ih
                        wt += jt_h * jt_h * inv_Ih
                        vn0 += jn_h * qd0
                    elif h_idx == 2:
                        wn += jn_h * jn_h * inv_Ih
                        wt += jt_h * jt_h * inv_Ih
                        vn0 += jn_h * qd2
                    if k_idx == 1:
                        wn += jn_k * jn_k * inv_Ik
                        wt += jt_k * jt_k * inv_Ik
                        vn0 += jn_k * qd1
                    elif k_idx == 3:
                        wn += jn_k * jn_k * inv_Ik
                        wt += jt_k * jt_k * inv_Ik
                        vn0 += jn_k * qd3

                    pen_eff = pen - slop
                    if pen_eff > 0.0:
                        bias = baumgarte_inv_h * pen_eff
                        if bias > max_bias:
                            bias = max_bias
                    else:
                        bias = 0.0
                    rest_v = -rest * vn0 if vn0 < -rest_thresh else 0.0
                    contacts.append([
                        pid, h_idx, k_idx, nx, ny, tx, ty,
                        jn_th, jt_th, jn_h, jt_h, jn_k, jt_k,
                        wn, wt, bias + rest_v, mu_obs, 0.0, 0.0,
                    ])

            # 5. Sequential Impulse Solver
            if contacts:
                for _ in range(solver_iters):
                    for c in contacts:
                        h_idx = c[1]
                        k_idx = c[2]
                        nx = c[3]
                        ny = c[4]
                        tx = c[5]
                        ty = c[6]
                        jn_th = c[7]
                        jt_th = c[8]
                        jn_h = c[9]
                        jt_h = c[10]
                        jn_k = c[11]
                        jt_k = c[12]

                        # Normal impulse
                        vn = nx * vx + ny * vy + jn_th * omega
                        if h_idx == 0:
                            vn += jn_h * qd0
                        elif h_idx == 2:
                            vn += jn_h * qd2
                        if k_idx == 1:
                            vn += jn_k * qd1
                        elif k_idx == 3:
                            vn += jn_k * qd3

                        djn = (-vn + c[15]) / c[13]
                        old_jn = c[17]
                        new_jn = old_jn + djn
                        if new_jn < 0.0:
                            new_jn = 0.0
                        c[17] = new_jn
                        imp_n = new_jn - old_jn

                        vx += inv_m * nx * imp_n
                        vy += inv_m * ny * imp_n
                        omega += inv_It * jn_th * imp_n
                        if h_idx == 0:
                            qd0 += inv_Ih * jn_h * imp_n
                        elif h_idx == 2:
                            qd2 += inv_Ih * jn_h * imp_n
                        if k_idx == 1:
                            qd1 += inv_Ik * jn_k * imp_n
                        elif k_idx == 3:
                            qd3 += inv_Ik * jn_k * imp_n

                        # Tangent (Coulomb friction) impulse
                        vt = tx * vx + ty * vy + jt_th * omega
                        if h_idx == 0:
                            vt += jt_h * qd0
                        elif h_idx == 2:
                            vt += jt_h * qd2
                        if k_idx == 1:
                            vt += jt_k * qd1
                        elif k_idx == 3:
                            vt += jt_k * qd3

                        djt = -vt / c[14]
                        max_jt = c[16] * new_jn
                        old_jt = c[18]
                        new_jt = _clamp(old_jt + djt, -max_jt, max_jt)
                        c[18] = new_jt
                        imp_t = new_jt - old_jt

                        vx += inv_m * tx * imp_t
                        vy += inv_m * ty * imp_t
                        omega += inv_It * jt_th * imp_t
                        if h_idx == 0:
                            qd0 += inv_Ih * jt_h * imp_t
                        elif h_idx == 2:
                            qd2 += inv_Ih * jt_h * imp_t
                        if k_idx == 1:
                            qd1 += inv_Ik * jt_k * imp_t
                        elif k_idx == 3:
                            qd3 += inv_Ik * jt_k * imp_t

            # Measure foot contacts & tangential slip on final substep
            if sub == self.substeps - 1:
                front_contact = 0.0
                rear_contact = 0.0
                front_slip = 0.0
                rear_slip = 0.0
                for c in contacts:
                    pid = c[0]
                    if pid == 0 and c[17] > 0.0:
                        vt = c[5] * vx + c[6] * vy + c[8] * omega + c[10] * qd0 + c[12] * qd1
                        front_contact = 1.0
                        if abs(vt) > abs(front_slip):
                            front_slip = vt
                    elif pid == 1 and c[17] > 0.0:
                        vt = c[5] * vx + c[6] * vy + c[8] * omega + c[10] * qd2 + c[12] * qd3
                        rear_contact = 1.0
                        if abs(vt) > abs(rear_slip):
                            rear_slip = vt

            # 6. Semi-Implicit Position Integration + Joint Limit Clamping
            x += h * vx
            y += h * vy
            theta += h * omega
            q0 += h * qd0
            q1 += h * qd1
            q2 += h * qd2
            q3 += h * qd3

            if q0 < q_min0:
                q0 = q_min0
                if qd0 < 0.0:
                    qd0 = 0.0
            elif q0 > q_max0:
                q0 = q_max0
                if qd0 > 0.0:
                    qd0 = 0.0

            if q1 < q_min1:
                q1 = q_min1
                if qd1 < 0.0:
                    qd1 = 0.0
            elif q1 > q_max1:
                q1 = q_max1
                if qd1 > 0.0:
                    qd1 = 0.0

            if q2 < q_min2:
                q2 = q_min2
                if qd2 < 0.0:
                    qd2 = 0.0
            elif q2 > q_max2:
                q2 = q_max2
                if qd2 > 0.0:
                    qd2 = 0.0

            if q3 < q_min3:
                q3 = q_min3
                if qd3 < 0.0:
                    qd3 = 0.0
            elif q3 > q_max3:
                q3 = q_max3
                if qd3 > 0.0:
                    qd3 = 0.0

            # Visual gear core spins with forward travel + mechanical cadence
            gear_angle += h * (2.4 * vx + 0.35 * (abs(qd0) + abs(qd2)))

        # Wrap theta cleanly to (-pi, pi]
        while theta > math.pi:
            theta -= TWO_PI
        while theta <= -math.pi:
            theta += TWO_PI

        # Compute MPU6050-compatible proper acceleration in body frame (g-units)
        ax_w = (vx - vx_prev) / self.dt
        ay_w = (vy - vy_prev) / self.dt + g_eff
        st_end, ct_end = sincos(theta)
        inv_g0 = 1.0 / self.gravity
        self.imu_ax = _clamp((ax_w * ct_end + ay_w * st_end) * inv_g0, -6.0, 6.0)
        self.imu_ay = _clamp((-ax_w * st_end + ay_w * ct_end) * inv_g0, -6.0, 6.0)

        # Write back state
        self.x = x
        self.y = y
        self.theta = theta
        self.q0, self.q1, self.q2, self.q3 = q0, q1, q2, q3
        self.vx, self.vy, self.omega = vx, vy, omega
        self.qd0, self.qd1, self.qd2, self.qd3 = qd0, qd1, qd2, qd3
        self.gear_angle = gear_angle
        self.front_contact = front_contact
        self.rear_contact = rear_contact
        self.front_slip = front_slip
        self.rear_slip = rear_slip
        self.step_count += 1

        # Check food / waypoint collection
        ate_food = False
        f_dx = self.food_x - x
        f_dy = self.food_y - y
        if f_dx * f_dx + f_dy * f_dy <= self.food_radius * self.food_radius:
            self.food_eaten += 1
            ate_food = True
            self._respawn_food()

        # Simple shaping reward (forward progress in obstacle_course, food progress in food_chase)
        dx_step = x - x_prev
        if self.mode == "obstacle_course":
            reward = dx_step - 0.002 * abs(theta) + (1.0 if ate_food else 0.0)
        else:
            reward = (1.5 if ate_food else 0.0) - 0.002 * abs(theta)

        done = False
        obs = self.get_obs()
        info = {
            "step": self.step_count,
            "x": x,
            "y": y,
            "theta": theta,
            "vx": vx,
            "ate_food": ate_food,
            "food_eaten": self.food_eaten,
            "front_contact": front_contact,
            "rear_contact": rear_contact,
            "front_slip": front_slip,
            "rear_slip": rear_slip,
            "shock_triggered": shock_triggered,
            "mutation": self.mutation.name,
        }
        return obs, reward, done, info

    def _surface_height_at(self, wx: float) -> float:
        h_max = 0.0
        for ob in self.obstacles:
            if ob.x <= wx <= ob.x + ob.w:
                top = ob.y + ob.h
                if top > h_max:
                    h_max = top
        return h_max

    def get_obs_list(self) -> list[float]:
        """Return the 28-dim observation as a plain Python float list (zero hidden mutation leaks)."""
        qc0, qc1, qc2, qc3 = self.q_center
        qh0, qh1, qh2, qh3 = self.q_half
        x = self.x
        s_th, c_th = det_sincos(self.theta)
        obs = [
            self.y,
            self.vx,
            self.vy,
            s_th,
            c_th,
            self.omega,
            self.imu_ax,
            self.imu_ay,
            (self.q0 - qc0) / qh0,
            (self.q1 - qc1) / qh1,
            (self.q2 - qc2) / qh2,
            (self.q3 - qc3) / qh3,
            self.qd0 * 0.1,
            self.qd1 * 0.1,
            self.qd2 * 0.1,
            self.qd3 * 0.1,
            self.front_contact,
            self.rear_contact,
            _clamp(self.front_slip, -5.0, 5.0) * 0.2,
            _clamp(self.rear_slip, -5.0, 5.0) * 0.2,
            _clamp((self.food_x - x) * 0.2, -1.0, 1.0),
            _clamp((self.food_y - self.y) / 3.0, -1.0, 1.0),
        ]
        for off in self.scan_offsets:
            obs.append(_clamp(self._surface_height_at(x + off) * 0.5, 0.0, 1.0))
        return obs

    def get_obs(self) -> np.ndarray:
        """Return the 28-dim observation as a float64 NumPy array."""
        return np.array(self.get_obs_list(), dtype=np.float64)

    def get_state_vector(self) -> list[float]:
        """Return the 14 generalized physics state coordinates [x,y,th,q0..3, vx,vy,om,qd0..3]."""
        return [
            self.x, self.y, self.theta,
            self.q0, self.q1, self.q2, self.q3,
            self.vx, self.vy, self.omega,
            self.qd0, self.qd1, self.qd2, self.qd3,
        ]

    def get_kinematics(self) -> dict[str, tuple[float, float]]:
        """Compute world coordinates of hips, knees, and feet (for rendering/debugging)."""
        st, ct = det_sincos(self.theta)
        fhx = self.x + self.hip_fx * ct - self.hip_fy * st
        fhy = self.y + self.hip_fx * st + self.hip_fy * ct
        rhx = self.x + self.hip_rx * ct - self.hip_ry * st
        rhy = self.y + self.hip_rx * st + self.hip_ry * ct

        a1_f = self.theta - HALF_PI + self.q0
        a2_f = a1_f + self.q1
        a1_r = self.theta - HALF_PI + self.q2
        a2_r = a1_r + self.q3

        s1_f, c1_f = det_sincos(a1_f)
        s2_f, c2_f = det_sincos(a2_f)
        s1_r, c1_r = det_sincos(a1_r)
        s2_r, c2_r = det_sincos(a2_r)

        fkx = fhx + self.L1 * c1_f
        fky = fhy + self.L1 * s1_f
        ffx = fkx + self.L2 * c2_f
        ffy = fky + self.L2 * s2_f

        rkx = rhx + self.L1 * c1_r
        rky = rhy + self.L1 * s1_r
        rfx = rkx + self.L2 * c2_r
        rfy = rky + self.L2 * s2_r

        return {
            "torso": (self.x, self.y),
            "front_hip": (fhx, fhy),
            "front_knee": (fkx, fky),
            "front_foot": (ffx, ffy),
            "rear_hip": (rhx, rhy),
            "rear_knee": (rkx, rky),
            "rear_foot": (rfx, rfy),
        }
