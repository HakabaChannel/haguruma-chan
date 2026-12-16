"""Unit tests, INV-7 non-leakage audit, and Python <-> Headless Chrome JS parity tests for M5 (`phys_world_v0.2`).

Verification command:
    /home/owner/.venvs/haguruma/bin/python -m unittest discover -s tests -p "test_phys_*.py" -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from haguruma.phys_env import (  # noqa: E402
    CPGController,
    MUTATION_NAMES,
    MutationSchedule,
    PhysWorld,
    ShockEvent,
    compose_mutations,
    load_spec,
    make_mutation,
)
from haguruma.phys_env.world import det_atan2, det_sincos  # noqa: E402
from bench_phys_env import (  # noqa: E402
    SANDBOX_HTML,
    default_parity_scenarios,
    find_chrome_binary,
    run_chrome_parity,
    run_python_scenario,
    _make_chrome_temp_dir,
    _path_to_file_url,
)


class TestSpecAndSchemaContract(unittest.TestCase):
    """Single-source-of-truth spec contract and HTML embedded spec consistency."""

    def test_spec_schema_version_and_dimensions(self) -> None:
        spec = load_spec(reload=True)
        self.assertEqual(spec["schema_version"], "phys_world_v0.2")
        self.assertEqual(spec["obs_spec"]["dim"], 28)
        self.assertEqual(len(spec["obs_spec"]["channels"]), 28)
        self.assertEqual(spec["obs_spec"]["action_dim"], 4)
        self.assertEqual(len(spec["joints"]["names"]), 4)
        self.assertEqual(
            tuple(spec["joints"]["names"]),
            ("front_hip", "front_knee", "rear_hip", "rear_knee"),
        )
        for name in MUTATION_NAMES:
            self.assertIn(name, spec["mutations"])

    def test_html_embedded_spec_matches_spec_json_exactly(self) -> None:
        spec = load_spec(reload=True)
        html_text = SANDBOX_HTML.read_text(encoding="utf-8")
        m = re.search(
            r'<script id="phys-world-spec" type="application/json">(.*?)</script>',
            html_text,
            re.S,
        )
        self.assertIsNotNone(m, "Embedded phys-world-spec JSON script tag missing in HTML")
        embedded = json.loads(m.group(1))
        self.assertEqual(embedded, spec)

    def test_deterministic_trig_accuracy(self) -> None:
        for i in range(-500, 501):
            x = i * 0.037
            s, c = det_sincos(x)
            self.assertLess(abs(s - math.sin(x)), 1e-14)
            self.assertLess(abs(c - math.cos(x)), 1e-14)
            a = det_atan2(s, c)
            self.assertLess(abs(a - math.atan2(s, c)), 1e-14)
        self.assertEqual(det_atan2(0.0, 0.0), 0.0)
        self.assertAlmostEqual(det_atan2(1.0, 0.0), math.pi / 2, places=14)
        self.assertAlmostEqual(det_atan2(-1.0, 0.0), -math.pi / 2, places=14)


class TestBodyKinematicsAndJointSafety(unittest.TestCase):
    """4-DOF generalized-coordinate crawler invariants: zero link stretch, strict joint limits."""

    def test_zero_joint_dislocation_and_strict_limits_under_extreme_actions(self) -> None:
        w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42)
        extreme_actions = [
            (10.0, -10.0, -10.0, 10.0),
            (-10.0, 10.0, 10.0, -10.0),
            (1.0, 1.0, 1.0, 1.0),
            (-1.0, -1.0, -1.0, -1.0),
        ]
        for step in range(200):
            act = extreme_actions[(step // 10) % len(extreme_actions)]
            obs, _, _, _ = w.step(act)
            self.assertEqual(obs.shape, (28,))
            self.assertTrue(np.all(np.isfinite(obs)), f"Non-finite obs at step {step}")

            # Verify strict joint angle limits
            qs = (w.q0, w.q1, w.q2, w.q3)
            for j in range(4):
                self.assertGreaterEqual(qs[j], w.q_min[j] - 1e-12)
                self.assertLessEqual(qs[j], w.q_max[j] + 1e-12)

            # Verify rigid link lengths L1, L2 have ZERO stretch/dislocation
            kin = w.get_kinematics()
            f_thigh = math.hypot(
                kin["front_knee"][0] - kin["front_hip"][0],
                kin["front_knee"][1] - kin["front_hip"][1],
            )
            f_shin = math.hypot(
                kin["front_foot"][0] - kin["front_knee"][0],
                kin["front_foot"][1] - kin["front_knee"][1],
            )
            r_thigh = math.hypot(
                kin["rear_knee"][0] - kin["rear_hip"][0],
                kin["rear_knee"][1] - kin["rear_hip"][1],
            )
            r_shin = math.hypot(
                kin["rear_foot"][0] - kin["rear_knee"][0],
                kin["rear_foot"][1] - kin["rear_knee"][1],
            )
            self.assertAlmostEqual(f_thigh, w.L1, places=12)
            self.assertAlmostEqual(f_shin, w.L2, places=12)
            self.assertAlmostEqual(r_thigh, w.L1, places=12)
            self.assertAlmostEqual(r_shin, w.L2, places=12)

    def test_world_bounds_and_invalid_inputs(self) -> None:
        w = PhysWorld(mode="food_chase", mutation="standard", seed=1)
        w.set_food(999.0, -5.0)
        self.assertLessEqual(w.food_x, w.max_x)
        self.assertGreaterEqual(w.food_y, 0.30)

        with self.assertRaises(ValueError):
            PhysWorld(mode="invalid_mode")
        with self.assertRaises(ValueError):
            make_mutation("unknown_mutation_xyz")
        with self.assertRaises(ValueError):
            make_mutation("limb_weakened", weakened_limb="middle")
        with self.assertRaises(ValueError):
            MutationSchedule([ShockEvent(step=-1, mutation=make_mutation("ice_floor"))])
        with self.assertRaises(ValueError):
            w.step([float("nan"), 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            w.step([float("inf"), 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            w.step([0.0, 0.0])
        with self.assertRaises(ValueError):
            w.add_obstacle(0.0, 0.0, -0.5, 0.2)
        with self.assertRaises(ValueError):
            w.add_obstacle(0.0, 0.0, 0.5, 0.0)
        with self.assertRaises(ValueError):
            w.add_obstacle(float("nan"), 0.0, 0.5, 0.2)
        with self.assertRaises(ValueError):
            w.set_food(float("nan"), 1.0)
        with self.assertRaises(ValueError):
            w.set_food(1.0, float("inf"))
        with self.assertRaises(ValueError):
            w.paint_ice(float("nan"), True, 0)
        with self.assertRaises(ValueError):
            w.paint_ice(1.0, True, -1)
        # Ensure failed calls did not poison food coordinates or observations
        self.assertTrue(np.all(np.isfinite(w.get_obs())))

    def test_deep_wall_overlap_stability_and_extreme_theta_wrap(self) -> None:
        # 1. Dropping a tall wall block directly overlapping the torso corner must not launch violently
        w = PhysWorld(mode="food_chase", mutation="standard", seed=42)
        cpg = CPGController()
        w.add_obstacle(w.x + 0.10, w.y - 0.30, 0.70, 0.50)
        max_speed = 0.0
        max_y = 0.0
        for s in range(120):
            obs, _, _, _ = w.step(cpg.act(w.get_obs(), s))
            self.assertTrue(np.all(np.isfinite(obs)))
            max_speed = max(max_speed, math.hypot(w.vx, w.vy))
            max_y = max(max_y, w.y)
        self.assertLess(max_speed, 6.0, f"Deep wall overlap caused railgun launch: {max_speed:.2f} m/s")
        self.assertLess(max_y, 2.0, f"Deep wall overlap launched crawler too high: {max_y:.2f} m")

        # 2. Extreme angular velocity still wraps theta strictly into (-pi, pi]
        w_spin = PhysWorld(mode="food_chase", mutation="standard", seed=42)
        w_spin.omega = 1000.0
        w_spin.step((0.0, 0.0, 0.0, 0.0))
        self.assertGreater(w_spin.theta, -math.pi)
        self.assertLessEqual(w_spin.theta, math.pi)


class TestMutationsCompositionAndNonLeakage(unittest.TestCase):
    """All 6 mutations, A+B compounds, mid-episode shocks, and INV-7 hidden-parameter honesty."""

    def test_six_mutations_and_compound_composition(self) -> None:
        std = make_mutation("standard")
        self.assertEqual(std.gravity_scale, 1.0)
        self.assertFalse(std.global_ice)
        self.assertEqual(std.front_torque_scale, 1.0)
        self.assertEqual(std.rear_torque_scale, 1.0)
        self.assertFalse(std.actuator_swap)

        ice = make_mutation("ice_floor")
        self.assertTrue(ice.global_ice)

        low_g = make_mutation("low_gravity")
        self.assertAlmostEqual(low_g.gravity_scale, 0.45)

        heavy_g = make_mutation("heavy_gravity")
        self.assertAlmostEqual(heavy_g.gravity_scale, 1.85)

        weak_f = make_mutation("limb_weakened", weakened_limb="front")
        self.assertAlmostEqual(weak_f.front_torque_scale, 0.25)
        self.assertAlmostEqual(weak_f.rear_torque_scale, 1.0)

        weak_r = make_mutation("limb_weakened", weakened_limb="rear")
        self.assertAlmostEqual(weak_r.front_torque_scale, 1.0)
        self.assertAlmostEqual(weak_r.rear_torque_scale, 0.25)

        swap = make_mutation("actuator_swap")
        self.assertTrue(swap.actuator_swap)

        # Compound A+B via string and via compose_mutations
        comp1 = make_mutation("ice_floor+limb_weakened")
        comp2 = compose_mutations(ice, weak_f)
        self.assertEqual(comp1, comp2)
        self.assertTrue(comp1.global_ice)
        self.assertAlmostEqual(comp1.front_torque_scale, 0.25)
        self.assertAlmostEqual(comp1.gravity_scale, 1.0)

        comp3 = compose_mutations("heavy_gravity", "actuator_swap", "limb_weakened_rear")
        self.assertAlmostEqual(comp3.gravity_scale, 1.85)
        self.assertTrue(comp3.actuator_swap)
        self.assertAlmostEqual(comp3.rear_torque_scale, 0.25)
        self.assertAlmostEqual(comp3.front_torque_scale, 1.0)

        # Empty composition defaults to standard
        self.assertEqual(compose_mutations(), std)
        self.assertEqual(make_mutation(""), std)

        # Edge compositions: XOR cancellation & boolean deduplication & multiplicative gravities
        swap_cancel = make_mutation("actuator_swap+actuator_swap")
        self.assertFalse(swap_cancel.actuator_swap)
        self.assertEqual(swap_cancel.name, "standard")
        self.assertEqual(swap_cancel.components, ("standard",))

        ice_dup = make_mutation("ice_floor+ice_floor")
        self.assertTrue(ice_dup.global_ice)
        self.assertEqual(ice_dup.name, "ice_floor")
        self.assertEqual(ice_dup.components, ("ice_floor",))

        grav_mix = make_mutation("low_gravity+heavy_gravity")
        self.assertAlmostEqual(grav_mix.gravity_scale, 0.45 * 1.85)
        self.assertEqual(grav_mix.name, "low_gravity+heavy_gravity")

    def test_inv7_zero_hidden_mutation_leakage_at_reset(self) -> None:
        """Initial observation at t=0 MUST be bit-identical regardless of hidden mutations or painted ice."""
        base_obs = PhysWorld(mode="obstacle_course", mutation="standard", seed=42).get_obs()
        variants = [
            "ice_floor",
            "low_gravity",
            "heavy_gravity",
            "limb_weakened",
            "limb_weakened_rear",
            "actuator_swap",
            "ice_floor+limb_weakened",
            "heavy_gravity+actuator_swap",
        ]
        for mut in variants:
            w = PhysWorld(mode="obstacle_course", mutation=mut, seed=42)
            w.paint_ice(0.0, True, radius_cells=4)
            obs = w.get_obs()
            np.testing.assert_array_equal(
                obs,
                base_obs,
                err_msg=f"Hidden mutation {mut!r} leaked into initial observation!",
            )

    def test_mid_episode_shock_schedule_triggers_at_exact_step(self) -> None:
        sched = MutationSchedule.from_pairs([
            (100, "ice_floor"),
            (200, "ice_floor+limb_weakened"),
        ])
        w = PhysWorld(mode="food_chase", mutation="standard", schedule=sched, seed=42)
        cpg = CPGController()
        obs = w.get_obs()
        triggered: list[tuple[int, str]] = []
        for s in range(250):
            obs, _, _, info = w.step(cpg.act(obs, s))
            if info["shock_triggered"] is not None:
                triggered.append((s, info["shock_triggered"]))
        self.assertEqual(triggered, [(100, "ice_floor"), (200, "ice_floor+limb_weakened")])
        self.assertEqual(w.mutation.name, "ice_floor+limb_weakened")

    def test_physical_behavioral_contrasts_and_interventions(self) -> None:
        cpg = CPGController()

        # 1. Standard walks upright and eats food in both modes
        w_course = PhysWorld(mode="obstacle_course", mutation="standard", seed=42)
        obs = w_course.get_obs()
        std_slip = 0.0
        max_th = 0.0
        for s in range(1200):
            obs, _, _, info = w_course.step(cpg.act(obs, s))
            std_slip += abs(info["front_slip"]) + abs(info["rear_slip"])
            max_th = max(max_th, abs(w_course.theta))
        self.assertGreater(w_course.x, 4.0)
        self.assertGreaterEqual(w_course.food_eaten, 1)
        self.assertLess(max_th, 0.5)

        w_food = PhysWorld(mode="food_chase", mutation="standard", seed=42)
        obs = w_food.get_obs()
        for s in range(1500):
            obs, _, _, _ = w_food.step(cpg.act(obs, s))
        self.assertGreaterEqual(w_food.food_eaten, 1)

        # 2. Ice floor causes dramatically higher slip and stalls forward progress
        w_ice = PhysWorld(mode="obstacle_course", mutation="ice_floor", seed=42)
        obs = w_ice.get_obs()
        ice_slip = 0.0
        for s in range(1200):
            obs, _, _, info = w_ice.step(cpg.act(obs, s))
            ice_slip += abs(info["front_slip"]) + abs(info["rear_slip"])
        self.assertGreater(ice_slip, std_slip * 3.0)
        self.assertLess(w_ice.x, w_course.x - 3.0)

        # 3. Heavy gravity slows forward distance significantly vs standard
        w_heavy = PhysWorld(mode="obstacle_course", mutation="heavy_gravity", seed=42)
        obs = w_heavy.get_obs()
        for s in range(1200):
            obs, _, _, _ = w_heavy.step(cpg.act(obs, s))
        self.assertLess(w_heavy.x, w_course.x - 1.0)

        # 4. Actuator swap drives creature backward
        w_swap = PhysWorld(mode="obstacle_course", mutation="actuator_swap", seed=42)
        obs = w_swap.get_obs()
        for s in range(600):
            obs, _, _, _ = w_swap.step(cpg.act(obs, s))
        self.assertLess(w_swap.x, -1.0)

        # 5. Wall placement updates terrain scan and physically blocks forward motion
        w_wall = PhysWorld(mode="food_chase", mutation="standard", seed=42)
        obs_clear = w_wall.get_obs()
        self.assertEqual(float(obs_clear[25]), 0.0)  # scan at +1.0m
        w_wall.add_obstacle(0.8, 0.0, 0.6, 1.2)
        obs_blocked = w_wall.get_obs()
        self.assertGreater(float(obs_blocked[25]), 0.5)  # sees tall wall at +1.0m
        obs = obs_blocked
        for s in range(400):
            obs, _, _, _ = w_wall.step(cpg.act(obs, s))
        self.assertLess(w_wall.x, 0.85, "Tall wall failed to block crawler!")
        self.assertTrue(w_wall.remove_obstacle_at(1.0, 0.5))
        self.assertEqual(len(w_wall.obstacles), 0)

        # 6. Local ice paint & clear_ice
        w_local = PhysWorld(mode="food_chase", mutation="standard", seed=42)
        self.assertAlmostEqual(w_local._cell_friction(1.2), w_local.mu_standard)
        w_local.paint_ice(1.2, True, radius_cells=1)
        self.assertAlmostEqual(w_local._cell_friction(1.2), w_local.mu_ice)
        self.assertAlmostEqual(w_local._cell_friction(4.5), w_local.mu_standard)
        w_local.clear_ice()
        self.assertAlmostEqual(w_local._cell_friction(1.2), w_local.mu_standard)

    def test_exact_determinism_and_seed_variation(self) -> None:
        cpg = CPGController()
        w1 = PhysWorld(mode="food_chase", mutation="standard", seed=99)
        w2 = PhysWorld(mode="food_chase", mutation="standard", seed=99)
        o1, o2 = w1.get_obs(), w2.get_obs()
        for s in range(500):
            o1, _, _, _ = w1.step(cpg.act(o1, s))
            o2, _, _, _ = w2.step(cpg.act(o2, s))
        self.assertEqual(w1.get_state_vector(), w2.get_state_vector())
        np.testing.assert_array_equal(o1, o2)

        # Different seeds produce different food respawn positions once food is eaten
        w_s1 = PhysWorld(mode="food_chase", mutation="standard", seed=1)
        w_s2 = PhysWorld(mode="food_chase", mutation="standard", seed=2)
        w_s1._respawn_food()
        w_s2._respawn_food()
        self.assertNotEqual((w_s1.food_x, w_s1.food_y), (w_s2.food_x, w_s2.food_y))


class TestPerformanceAndBrowserCrossVerification(unittest.TestCase):
    """Throughput >= 1,000 steps/s, Headless Chrome render + JS error zero, and 1,000-step Python<->JS parity < 1e-5."""

    def test_python_throughput_exceeds_1000_steps_per_sec(self) -> None:
        cpg = CPGController()
        w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42)
        obs = w.get_obs()
        n_steps = 2000
        t0 = time.perf_counter()
        for s in range(n_steps):
            obs, _, _, _ = w.step(cpg.act(obs, s))
        elapsed = time.perf_counter() - t0
        sps = n_steps / elapsed
        self.assertGreaterEqual(
            sps,
            1000.0,
            f"Python physics speed {sps:.1f} steps/s fell below 1,000 steps/s requirement",
        )

    def test_headless_chrome_normal_render_and_zero_js_errors(self) -> None:
        chrome = find_chrome_binary()
        self.assertIsNotNone(chrome, "Chrome binary is required for real browser verification")
        tmp_dir, is_wsl_win = _make_chrome_temp_dir(chrome)  # type: ignore[arg-type]
        try:
            tmp_html = tmp_dir / "m5_render_check.html"
            shutil.copyfile(SANDBOX_HTML, tmp_html)
            url = _path_to_file_url(tmp_html, is_wsl_win)
            proc = subprocess.run(
                [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--dump-dom", url],  # type: ignore[list-item]
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
            m_err = re.search(r'data-js-errors="(\d+)"', proc.stdout)
            m_frames = re.search(r'data-canvas-frames="(\d+)"', proc.stdout)
            self.assertIsNotNone(m_err, "data-js-errors attribute missing")
            self.assertIsNotNone(m_frames, "data-canvas-frames attribute missing")
            self.assertEqual(int(m_err.group(1)), 0, f"Browser JS errors detected: {proc.stdout[-500:]}")
            self.assertGreaterEqual(int(m_frames.group(1)), 1, "Canvas did not render any frames")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_python_vs_browser_js_1000_step_parity_under_1e5(self) -> None:
        chrome = find_chrome_binary()
        self.assertIsNotNone(chrome, "Chrome binary is required for Python <-> JS parity verification")
        scenarios = default_parity_scenarios()
        py_map = {sc["name"]: run_python_scenario(sc) for sc in scenarios}
        js_run = run_chrome_parity(scenarios, chrome)  # type: ignore[arg-type]

        self.assertEqual(js_run["js_errors"], 0, f"JS errors: {js_run['js_error_list']}")
        self.assertEqual(js_run["parity_done"], "1")
        self.assertEqual(js_run["data"]["schema_version"], "phys_world_v0.2")
        self.assertEqual(len(js_run["data"]["results"]), len(scenarios))

        for jres in js_run["data"]["results"]:
            name = jres["name"]
            pres = py_map[name]
            s_diff = max(abs(a - b) for a, b in zip(pres["state"], jres["state"]))
            o_diff = max(abs(a - b) for a, b in zip(pres["obs"], jres["obs"]))
            f_diff = max(abs(pres["food_x"] - jres["food_x"]), abs(pres["food_y"] - jres["food_y"]))
            self.assertLess(s_diff, 1e-5, f"{name}: state diff {s_diff:.3e} >= 1e-5")
            self.assertLess(o_diff, 1e-5, f"{name}: obs diff {o_diff:.3e} >= 1e-5")
            self.assertLess(f_diff, 1e-5, f"{name}: food diff {f_diff:.3e} >= 1e-5")
            self.assertEqual(pres["food_eaten"], jres["food_eaten"], f"{name}: food_eaten mismatch")
            self.assertEqual(pres["mutation"], jres["mutation"], f"{name}: mutation mismatch")

        # Ensure the food-eat scenario actually tested deterministic respawn (>0 food eaten)
        self.assertGreaterEqual(py_map["std_food_1500_eat"]["food_eaten"], 1)

    def test_headless_chrome_interactive_pointer_and_ui_controls(self) -> None:
        """Exercise real mouse pointer events, sidebar controls, and JS API edge cases in Headless Chrome."""
        chrome = find_chrome_binary()
        self.assertIsNotNone(chrome, "Chrome binary is required for interactive UI verification")
        html_text = SANDBOX_HTML.read_text(encoding="utf-8")
        probe_script = r"""
<script>
window.addEventListener("load", () => {
  const checks = [];
  function check(name, cond, detail) {
    checks.push({ name: name, ok: Boolean(cond), detail: detail === undefined ? "" : String(detail) });
  }
  try {
    const canvas = document.getElementById("simCanvas");
    const rect = canvas.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.40;
    const cy = rect.top + rect.height * 0.77;

    // 1. Fast ice drag across multiple cells (must not throw setPointerCapture NotFoundError)
    canvas.dispatchEvent(new PointerEvent("pointerdown", { clientX: cx, clientY: cy, button: 0, buttons: 1, pointerId: 1, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointermove", { clientX: cx + 240, clientY: cy, button: -1, buttons: 1, pointerId: 1, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointerup", { clientX: cx + 240, clientY: cy, button: 0, buttons: 0, pointerId: 1, bubbles: true }));

    // 2. Wall placement & right-click removal
    document.querySelector('[data-tool="wall"]').click();
    canvas.dispatchEvent(new PointerEvent("pointerdown", { clientX: cx + 80, clientY: cy - 30, button: 0, buttons: 1, pointerId: 2, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointerup", { clientX: cx + 80, clientY: cy - 30, button: 0, buttons: 0, pointerId: 2, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointerdown", { clientX: cx + 80, clientY: cy - 30, button: 2, buttons: 2, pointerId: 2, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointerup", { clientX: cx + 80, clientY: cy - 30, button: 2, buttons: 0, pointerId: 2, bubbles: true }));

    // 3. Food drag
    document.querySelector('[data-tool="food"]').click();
    canvas.dispatchEvent(new PointerEvent("pointerdown", { clientX: cx + 180, clientY: cy - 90, button: 0, buttons: 1, pointerId: 3, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointermove", { clientX: cx + 210, clientY: cy - 95, button: -1, buttons: 1, pointerId: 3, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointerup", { clientX: cx + 210, clientY: cy - 95, button: 0, buttons: 0, pointerId: 3, bubbles: true }));

    // 4. Pause + single step + mode switch updates HUD immediately
    document.getElementById("btnPlayPause").click();
    const s0 = Number(document.getElementById("hudStep").textContent);
    document.getElementById("btnSingleStep").click();
    const s1 = Number(document.getElementById("hudStep").textContent);
    check("single_step_advances", s1 === s0 + 1, s0 + "->" + s1);
    document.getElementById("btnModeFood").click();
    check("mode_switch_updates_hud_paused", document.getElementById("hudStep").textContent === "0", document.getElementById("hudStep").textContent);

    // 5. Changing selWeakLimb when chkWeak is unchecked does NOT log a spurious shock
    const logBefore = document.getElementById("shockLog").textContent;
    const selWeak = document.getElementById("selWeakLimb");
    selWeak.value = "rear";
    selWeak.dispatchEvent(new Event("change"));
    check("selWeakLimb_quiet_when_unchecked", document.getElementById("shockLog").textContent === logBefore, document.getElementById("shockLog").textContent);

    // 6. Compound 4-way A+B toggles + Clear Ice disables global ice too
    document.getElementById("selGravity").value = "heavy_gravity";
    document.getElementById("selGravity").dispatchEvent(new Event("change"));
    document.getElementById("chkIce").checked = true;
    document.getElementById("chkIce").dispatchEvent(new Event("change"));
    document.getElementById("chkWeak").checked = true;
    document.getElementById("chkWeak").dispatchEvent(new Event("change"));
    document.getElementById("chkSwap").checked = true;
    document.getElementById("chkSwap").dispatchEvent(new Event("change"));
    check("compound_4way_pill", document.getElementById("activeMutPill").textContent.includes("heavy_gravity+ice_floor+limb_weakened_rear+actuator_swap"), document.getElementById("activeMutPill").textContent);

    document.getElementById("btnClearIce").click();
    check("clear_ice_unchecks_global_ice", !document.getElementById("chkIce").checked && !document.getElementById("activeMutPill").textContent.includes("ice_floor"), document.getElementById("activeMutPill").textContent);

    // 7. Mid-shock button log matches actual pill mutation name (including rear limb)
    document.getElementById("btnMidShock").click();
    document.getElementById("btnMidShock").click();
    const pillMut = document.getElementById("activeMutPill").textContent.replace("MUTATION: ", "");
    check("mid_shock_log_matches_pill", document.getElementById("shockLog").textContent.includes(pillMut), pillMut + " vs " + document.getElementById("shockLog").textContent);

    // 8. Manual slider auto-switches mode & reset updates HUD while paused
    const sl0 = document.getElementById("sl0");
    sl0.value = "0.60";
    sl0.dispatchEvent(new Event("input"));
    check("slider_switches_manual", document.getElementById("btnCtrlManual").classList.contains("active"));
    document.getElementById("btnSingleStep").click();
    document.getElementById("btnReset").click();
    check("reset_updates_hud_paused", document.getElementById("hudStep").textContent === "0", document.getElementById("hudStep").textContent);

    // 9. JS API parity edge cases
    const api = window.HagurumaPhys;
    const sc = api.makeMutation("actuator_swap+actuator_swap");
    check("js_swap_cancel", sc.name === "standard" && sc.actuator_swap === false, JSON.stringify(sc));
    const ic = api.makeMutation("ice_floor+ice_floor");
    check("js_ice_dedup", ic.name === "ice_floor" && ic.global_ice === true, JSON.stringify(ic));
    let invalidLimbThrew = false;
    try { api.makeMutation("limb_weakened", "middle"); } catch (_) { invalidLimbThrew = true; }
    check("js_invalid_limb_throws", invalidLimbThrew);
    const tw = new api.PhysWorld({ mode: "food_chase", seed: 1 });
    let nanThrew = false;
    try { tw.step([NaN, 0, 0, 0]); } catch (_) { nanThrew = true; }
    check("js_nan_action_throws_cleanly", nanThrew && Number.isFinite(tw.x));
    let nanFoodThrew = false;
    try { tw.setFood(NaN, 1.0); } catch (_) { nanFoodThrew = true; }
    check("js_nan_food_throws_cleanly", nanFoodThrew && Number.isFinite(tw.food_x));
    let negIceThrew = false;
    try { tw.paintIce(1.0, true, -1); } catch (_) { negIceThrew = true; }
    check("js_neg_ice_radius_throws", negIceThrew);
    let badModeThrew = false;
    try { new api.PhysWorld({ mode: "invalid_mode" }); } catch (_) { badModeThrew = true; }
    check("js_invalid_mode_throws", badModeThrew);
    tw.reset({ schedule: [{ step: 0, mutation: "ice_floor" }] });
    check("js_reset_schedule_applied", tw.mutation.name === "ice_floor", tw.mutation.name);

    check("zero_js_errors", document.body.getAttribute("data-js-errors") === "0", document.getElementById("js-errors").textContent);
  } catch (e) {
    check("no_probe_exception", false, String(e));
  }
  const pre = document.createElement("pre");
  pre.id = "interactive-probe-out";
  pre.textContent = JSON.stringify(checks);
  document.body.appendChild(pre);
});
</script>
"""
        injected = html_text.replace("</body>", probe_script + "\n</body>")
        tmp_dir, is_wsl_win = _make_chrome_temp_dir(chrome)  # type: ignore[arg-type]
        try:
            tmp_html = tmp_dir / "m5_interactive_probe.html"
            tmp_html.write_text(injected, encoding="utf-8")
            url = _path_to_file_url(tmp_html, is_wsl_win)
            proc = subprocess.run(
                [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--dump-dom", url],  # type: ignore[list-item]
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
            m = re.search(r'<pre id="interactive-probe-out"[^>]*>(.*?)</pre>', proc.stdout, re.S)
            self.assertIsNotNone(m, "Interactive probe did not emit output")
            checks = json.loads(m.group(1))
            self.assertGreaterEqual(len(checks), 10)
            for item in checks:
                self.assertTrue(item["ok"], f"Interactive check failed: {item['name']} ({item['detail']})")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
