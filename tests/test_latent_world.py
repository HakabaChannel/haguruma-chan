"""Unit tests, INV-7 zero-leakage & Dual-Gate checks, and Python <-> Headless Chrome JS parity tests for M6.

Verification command:
    /home/owner/.venvs/haguruma/bin/python -m unittest discover -s tests -p "test_latent_world.py" -v
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from bench_phys_env import (  # noqa: E402
    _make_chrome_temp_dir,
    _path_to_file_url,
    find_chrome_binary,
)
from eval_world_surprise import eval_shock_type, eval_standard_episode  # noqa: E402
from haguruma.models.latent_world import (  # noqa: E402
    LATENT_WORLD_SCHEMA_VERSION,
    POSE_DIM,
    RAW_OBS_DIM,
    WORLD_OBS_DIM,
    LatentWorldConfig,
    LatentWorldModel,
    WorldSurpriseTracker,
    compute_vicreg_jepa_loss,
    effective_rank,
    export_browser_weights_dict,
    export_onnx,
    extract_pose_10_np,
    extract_pose_10_torch,
    extract_world_obs_26_np,
    extract_world_obs_26_torch,
    load_checkpoint,
)
from haguruma.phys_env import CPGController, PhysWorld, load_spec  # noqa: E402
from train_latent_world import collect_canonical_heldout_hashes, collect_standard_episodes  # noqa: E402

CKPT_PT = REPO_ROOT / "out" / "checkpoints" / "latent_world_seed42.pt"
WEIGHTS_JSON = REPO_ROOT / "out" / "checkpoints" / "latent_world_seed42_weights.json"
SUMMARY_JSON = REPO_ROOT / "out" / "checkpoints" / "latent_world_seed42_summary.json"
VIEWER_HTML = REPO_ROOT / "docs" / "demos" / "M6_dream_overlay_viewer.html"


class TestLatentWorldCoreUnit(unittest.TestCase):
    """Pure PyTorch architectural invariants, causal tracking, VICReg loss, and ONNX guard."""

    def setUp(self) -> None:
        torch.manual_seed(7)
        self.cfg = LatentWorldConfig()
        self.model = LatentWorldModel(self.cfg)
        self.model.eval()

    def test_goal_agnostic_obs_20_22_invariance(self) -> None:
        rng = np.random.default_rng(11)
        obs0_a = rng.normal(0.0, 0.5, size=(4, RAW_OBS_DIM)).astype(np.float32)
        obs1_a = rng.normal(0.0, 0.5, size=(4, RAW_OBS_DIM)).astype(np.float32)
        obs0_b = obs0_a.copy()
        obs1_b = obs1_a.copy()
        # Mutate obs[20:22] (rel_food_x, rel_food_y) drastically
        obs0_b[:, 20:22] = np.array([[99.0, -50.0], [-12.0, 44.0], [0.0, 0.0], [5.5, -3.3]], dtype=np.float32)
        obs1_b[:, 20:22] = np.array([[-88.0, 21.0], [77.0, -66.0], [3.14, 2.71], [-0.5, 9.9]], dtype=np.float32)

        np.testing.assert_array_equal(extract_world_obs_26_np(obs1_a), extract_world_obs_26_np(obs1_b))
        self.assertEqual(extract_world_obs_26_np(obs1_a).shape, (4, WORLD_OBS_DIM))
        self.assertEqual(extract_pose_10_np(obs1_a).shape, (4, POSE_DIM))

        with torch.no_grad():
            t0a, t1a = torch.from_numpy(obs0_a), torch.from_numpy(obs1_a)
            t0b, t1b = torch.from_numpy(obs0_b), torch.from_numpy(obs1_b)
            self.assertTrue(torch.equal(extract_world_obs_26_torch(t1a), extract_world_obs_26_torch(t1b)))
            self.assertTrue(torch.equal(extract_pose_10_torch(t1a), extract_pose_10_torch(t1b)))
            self.assertEqual(float((self.model.encode(t1a, t0a) - self.model.encode(t1b, t0b)).abs().max()), 0.0)
            self.assertEqual(
                float((self.model.encode_target(t1a, t0a) - self.model.encode_target(t1b, t0b)).abs().max()),
                0.0,
            )

        # Tracker parity under food-goal perturbation
        tr_a = WorldSurpriseTracker(self.model, horizon=6)
        tr_b = WorldSurpriseTracker(self.model, horizon=6)
        tr_a.reset(obs0_a[0], x0=1.0)
        tr_b.reset(obs0_b[0], x0=1.0)
        act = np.array([0.2, -0.4, 0.6, -0.1], dtype=np.float32)
        sa = tr_a.observe_transition(act, obs1_a[0], x_now=1.02)
        sb = tr_b.observe_transition(act, obs1_b[0], x_now=1.02)
        self.assertEqual(sa, sb)

    def test_encode_obs_prev_none_and_invalid_shape_rejected(self) -> None:
        obs = torch.zeros(3, RAW_OBS_DIM, dtype=torch.float32)
        z_none = self.model.encode(obs, obs_prev=None)
        z_same = self.model.encode(obs, obs_prev=obs)
        self.assertEqual(z_none.shape, (3, self.cfg.latent_dim))
        self.assertTrue(torch.equal(z_none, z_same))
        with self.assertRaises(ValueError):
            self.model.encode(torch.zeros(3, 27, dtype=torch.float32))
        with self.assertRaises(ValueError):
            extract_world_obs_26_np(np.zeros(27, dtype=np.float32))

    def test_detached_pose_decoder_zero_grad_isolation(self) -> None:
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        obs0 = torch.randn(6, RAW_OBS_DIM)
        obs1 = torch.randn(6, RAW_OBS_DIM)
        act = torch.tanh(torch.randn(6, 4))
        z0 = self.model.encode(obs1, obs0)
        zp = self.model.predict_next(z0, act)
        pose_pred = self.model.decode_pose_detached(zp)
        loss = (pose_pred ** 2).mean()
        loss.backward()

        pose_grads = [p.grad for p in self.model.pose_decoder.parameters() if p.grad is not None]
        self.assertGreater(len(pose_grads), 0)
        self.assertGreater(sum(float(g.abs().sum().item()) for g in pose_grads), 0.0)

        for name, p in list(self.model.encoder.named_parameters()) + list(self.model.predictor.named_parameters()):
            if p.grad is not None:
                self.assertEqual(float(p.grad.abs().max().item()), 0.0, msg=f"Leak grad into {name}")

    def test_vicreg_loss_penalizes_collapse_and_updates_ema(self) -> None:
        self.model.train()
        obs_seq = torch.randn(16, self.cfg.rollout_horizon + 2, RAW_OBS_DIM)
        act_seq = torch.tanh(torch.randn(16, self.cfg.rollout_horizon + 1, 4))
        loss, metrics = compute_vicreg_jepa_loss(self.model, obs_seq, act_seq)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)
        for key in ("mse_1", "mse_roll", "log_1", "var_loss", "cov_loss", "sl_loss", "effective_rank"):
            self.assertIn(key, metrics)
            self.assertTrue(np.isfinite(metrics[key]))

        # Zero input variance collapses activations -> high var_loss (~1.608)
        const_obs = torch.ones(16, self.cfg.rollout_horizon + 2, RAW_OBS_DIM) * 0.5
        const_act = torch.zeros(16, self.cfg.rollout_horizon + 1, 4)
        _, metrics_col = compute_vicreg_jepa_loss(self.model, const_obs, const_act)
        self.assertGreater(metrics_col["var_loss"], 1.5)
        self.assertGreater(metrics_col["var_loss"], metrics["var_loss"])

        # EMA update moves target toward online weights cleanly
        w_before = next(self.model.target_encoder.parameters()).clone()
        with torch.no_grad():
            for p in self.model.encoder.parameters():
                p.add_(0.25)
        self.model.update_ema(decay=0.5)
        w_after = next(self.model.target_encoder.parameters())
        self.assertGreater(float((w_after - w_before).abs().max().item()), 0.05)

    def test_tracker_causality_and_reset_clears_ring_buffer(self) -> None:
        spec = load_spec()
        w = PhysWorld(mode="food_chase", mutation="standard", seed=42, spec=spec)
        cpg = CPGController(spec=spec)
        tracker = WorldSurpriseTracker(self.model, horizon=8)

        obs0 = np.asarray(w.get_obs(), dtype=np.float32)
        tracker.reset(obs0, x0=w.x)
        self.assertIsNone(tracker.retrospective_predicted_now())

        seq_scores: list[dict[str, float]] = []
        obs = obs0
        for s in range(12):
            act = cpg.act(obs, s)
            obs_next, _, _, _ = w.step(act)
            obs_next_f = np.asarray(obs_next, dtype=np.float32)
            seq_scores.append(tracker.observe_transition(act, obs_next_f, x_now=w.x))
            obs = obs_next_f

        # Before step 3 (index 2: buffer has >=3 prior entries), z_3 must remain 0.0
        self.assertEqual(seq_scores[0]["s_3"], 0.0)
        self.assertEqual(seq_scores[1]["s_3"], 0.0)
        self.assertGreater(seq_scores[2]["s_3"], 0.0)

        dream = tracker.retrospective_predicted_now(horizon=8)
        self.assertIsNotNone(dream)
        assert dream is not None
        self.assertEqual(dream["horizon_used"], 8)
        self.assertEqual(dream["pose"].shape, (POSE_DIM,))

        # Re-running the exact same sequence after reset() must produce identical scores
        w2 = PhysWorld(mode="food_chase", mutation="standard", seed=42, spec=spec)
        cpg2 = CPGController(spec=spec)
        obs2 = np.asarray(w2.get_obs(), dtype=np.float32)
        tracker.reset(obs2, x0=w2.x)
        self.assertIsNone(tracker.retrospective_predicted_now())
        for t in range(12):
            act = cpg2.act(obs2, t)
            obs_next, _, _, _ = w2.step(act)
            obs_next_f = np.asarray(obs_next, dtype=np.float32)
            res = tracker.observe_transition(act, obs_next_f, x_now=w2.x)
            self.assertEqual(res, seq_scores[t])
            obs2 = obs_next_f

    def test_guarded_onnx_export_behavior(self) -> None:
        with tempfile.TemporaryDirectory(prefix="haguruma_onnx_") as tmp:
            out_onnx = Path(tmp) / "world.onnx"
            status = export_onnx(self.model, out_onnx, strict=False)
            self.assertIsInstance(status, dict)
            self.assertIn("exported", status)
            if not status["onnx_installed"]:
                self.assertFalse(status["exported"])
                self.assertIn("reason", status)
                with self.assertRaises(RuntimeError):
                    export_onnx(self.model, out_onnx, strict=True)
            else:
                self.assertTrue(status["exported"])
                self.assertTrue(out_onnx.exists())


class TestTrainedCheckpointAndINV7Gates(unittest.TestCase):
    """Verify trained M6 checkpoint: zero leakage, non-collapse, and INV-7 Dual Gate."""

    @classmethod
    def setUpClass(cls) -> None:
        if not CKPT_PT.exists():
            raise unittest.SkipTest(f"Missing trained checkpoint {CKPT_PT}")
        cls.model, cls.ckpt_meta = load_checkpoint(CKPT_PT)
        cls.model.eval()
        cls.spec = load_spec()

    def test_checkpoint_schema_and_viewer_weights_contract(self) -> None:
        self.assertEqual(self.model.config.latent_dim, 16)
        self.assertEqual(int(self.model.calibrated.item()), 1)
        self.assertEqual(tuple(self.model.obs_mean.shape), (WORLD_OBS_DIM,))
        self.assertEqual(tuple(self.model.obs_std.shape), (WORLD_OBS_DIM,))
        self.assertTrue(torch.isfinite(self.model.r1_whiten).all())
        self.assertTrue(torch.isfinite(self.model.r3_whiten).all())

        # Viewer HTML must embed matching schema_version weights with zero external CDN fetches
        html_text = VIEWER_HTML.read_text(encoding="utf-8")
        self.assertNotRegex(html_text, r'<(script|link)[^>]+https?://')
        m = re.search(r'<script id="latent-world-weights" type="application/json">(.*?)</script>', html_text, re.S)
        self.assertIsNotNone(m, "Embedded #latent-world-weights script tag missing in M6 viewer HTML")
        assert m is not None
        embedded = json.loads(m.group(1))
        self.assertEqual(embedded["schema_version"], LATENT_WORLD_SCHEMA_VERSION)
        if WEIGHTS_JSON.exists():
            on_disk = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
            self.assertEqual(embedded, on_disk)
        else:
            fresh = export_browser_weights_dict(self.model)
            self.assertEqual(embedded["config"], fresh["config"])

    def test_zero_leakage_audit_against_canonical_heldout(self) -> None:
        heldout_hashes = collect_canonical_heldout_hashes(self.spec, steps=1500)
        self.assertGreater(len(heldout_hashes), 2500)

        # Audit recorded summary metadata
        if SUMMARY_JSON.exists():
            summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
            audit = summary["zero_leakage_audit"]
            self.assertEqual(audit["train_overlap"], 0)
            self.assertEqual(audit["calib_overlap"], 0)

        # Direct fresh procedural sample check against canonical held-out hashes
        proc_eps = collect_standard_episodes(
            num_episodes=12, steps_per_episode=60, seed=42, spec=self.spec, policy_mix="diverse"
        )
        from haguruma.models.latent_world import transition_hash

        overlap = 0
        for ep in proc_eps:
            obs, act = ep["obs"], ep["actions"]
            for t in range(len(act)):
                if transition_hash(obs[t], act[t], obs[t + 1]) in heldout_hashes:
                    overlap += 1
        self.assertEqual(overlap, 0)

    def test_non_collapse_and_dual_gate_inv7(self) -> None:
        res_course = eval_standard_episode(self.model, "obstacle_course", self.spec, steps=1500, horizon=8)
        res_food = eval_standard_episode(self.model, "food_chase", self.spec, steps=1500, horizon=8)

        # Criterion 1: Non-collapsed effective rank >= 50% of latent_dim
        self.assertGreaterEqual(res_course["effective_rank"], 0.5 * self.model.config.latent_dim)
        self.assertGreaterEqual(res_food["effective_rank"], 0.5 * self.model.config.latent_dim)
        if SUMMARY_JSON.exists():
            summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
            self.assertGreater(summary["collapse_check"]["calib_z_std_min"], 0.02)
            self.assertGreater(summary["collapse_check"]["calib_z_std_mean"], 0.4)

        # Dual Gate A: Held-out standard FPR < 2%
        self.assertLess(res_course["fpr_3sigma"] * 100.0, 2.0)
        self.assertLess(res_food["fpr_3sigma"] * 100.0, 2.0)

        # Criterion 2 & Dual Gate B: Mid-episode shocks spike >= 3 sigma within <= 3 steps
        phases = [180, 192, 204, 216, 228, 420, 620, 780, 920, 1080]
        low_g = eval_shock_type(self.model, "low_gravity", phases, self.spec)
        heavy_g = eval_shock_type(self.model, "heavy_gravity", phases, self.spec)
        swap = eval_shock_type(self.model, "actuator_swap", phases, self.spec)
        add_ob = eval_shock_type(self.model, "add_obstacle", phases, self.spec)
        ice = eval_shock_type(self.model, "ice_floor", phases, self.spec)
        weak_f = eval_shock_type(self.model, "limb_weakened", phases, self.spec)

        self.assertGreaterEqual(low_g["all_phase_3step_rate"], 0.80)
        self.assertGreaterEqual(heavy_g["all_phase_3step_rate"], 0.80)
        self.assertGreaterEqual(swap["all_phase_3step_rate"], 0.80)
        self.assertGreaterEqual(add_ob["all_phase_3step_rate"], 0.80)
        self.assertGreaterEqual(ice["engaged_3step_rate"], 0.50)
        self.assertGreaterEqual(weak_f["loaded_3step_rate"], 0.50)

    def test_tracker_numpy_fast_path_matches_torch_and_respects_weight_updates(self) -> None:
        w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=self.spec)
        cpg = CPGController(self.spec)
        tr_fast = WorldSurpriseTracker(self.model, horizon=8)
        tr_ref = WorldSurpriseTracker(self.model, horizon=8)

        obs0 = np.asarray(w.get_obs(), dtype=np.float32)
        tr_fast.reset(obs0, x0=w.x)
        # Force pure-PyTorch fallback on tr_ref by disabling numpy cache temporarily
        tr_ref._sync_np_cache = lambda: None  # type: ignore[method-assign]
        tr_ref.reset(obs0, x0=w.x)

        obs = obs0
        max_surp_diff = 0.0
        max_pose_diff = 0.0
        for s in range(40):
            act = cpg.act(obs, s)
            obs_next, _, _, _ = w.step(act)
            obs_next_f = np.asarray(obs_next, dtype=np.float32)
            sf = tr_fast.observe_transition(act, obs_next_f, x_now=w.x)
            sr = tr_ref.observe_transition(act, obs_next_f, x_now=w.x)
            df = tr_fast.retrospective_predicted_now(horizon=8, dt=w.dt)
            dr = tr_ref.retrospective_predicted_now(horizon=8, dt=w.dt)
            for k in ("s_1", "s_3", "z_1", "z_3", "z_score"):
                max_surp_diff = max(max_surp_diff, abs(sf[k] - sr[k]))
            if df is not None and dr is not None:
                max_pose_diff = max(max_pose_diff, float(np.max(np.abs(df["pose"] - dr["pose"]))))
            obs = obs_next_f

        self.assertLess(max_surp_diff, 1e-4)
        self.assertLess(max_pose_diff, 1e-4)

        # Mutating a model buffer must invalidate tr_fast's cached NumPy copy automatically
        sig_before = tr_fast._np_cache_sig
        with torch.no_grad():
            self.model.s1_base_mean.add_(1.0)
        try:
            cache_after = tr_fast._sync_np_cache()
            self.assertIsNotNone(cache_after)
            assert cache_after is not None
            self.assertNotEqual(tr_fast._np_cache_sig, sig_before)
            self.assertAlmostEqual(cache_after["s1_m"], float(self.model.s1_base_mean.item()), places=5)
        finally:
            with torch.no_grad():
                self.model.s1_base_mean.sub_(1.0)
            tr_fast._sync_np_cache()


class TestHeadlessChromeBrowserParityAndUI(unittest.TestCase):
    """Real Headless Chrome checks: 0 JS errors, live frames, and Python <-> JS < 1e-4 parity."""

    def test_chrome_live_smoke_and_inference_parity(self) -> None:
        chrome = find_chrome_binary()
        if not chrome:
            self.skipTest("Google Chrome binary not found for Headless Chrome verification")
        if not CKPT_PT.exists():
            self.skipTest(f"Missing trained checkpoint {CKPT_PT}")

        model, _ = load_checkpoint(CKPT_PT)
        model.eval()
        rng = np.random.default_rng(2026)
        obs_prev = rng.normal(0.0, 0.5, size=RAW_OBS_DIM).astype(np.float32)
        obs_curr = rng.normal(0.0, 0.5, size=RAW_OBS_DIM).astype(np.float32)
        action = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        z_in = rng.normal(0.0, 0.5, size=model.config.latent_dim).astype(np.float32)
        r1 = rng.normal(0.0, 0.25, size=model.config.latent_dim).astype(np.float32)
        r3 = rng.normal(0.0, 0.25, size=model.config.latent_dim).astype(np.float32)

        with torch.no_grad():
            z_enc_py = model.encode(torch.from_numpy(obs_curr[None, :]), torch.from_numpy(obs_prev[None, :])).squeeze(0).numpy()
            z_pred_py = model.predict_next(torch.from_numpy(z_in[None, :]), torch.from_numpy(action[None, :])).squeeze(0).numpy()
            pose_pred_py = model.decode_pose_detached(torch.from_numpy(z_in[None, :])).squeeze(0).numpy()
            surp_py = model.compute_residual_surprise(torch.from_numpy(r1[None, :]), torch.from_numpy(r3[None, :]))

        payload = {
            "obs_curr": obs_curr.tolist(),
            "obs_prev": obs_prev.tolist(),
            "z_in": z_in.tolist(),
            "action": action.tolist(),
            "r1": r1.tolist(),
            "r3": r3.tolist(),
        }
        b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        is_wsl_win = chrome.startswith("/mnt/") and chrome.endswith(".exe")
        base_url = _path_to_file_url(VIEWER_HTML, is_wsl_win)

        # 1. Live viewer smoke render
        res_smoke = subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=1200", "--dump-dom", base_url],
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(res_smoke.returncode, 0, msg=res_smoke.stderr[-400:])
        m_err = re.search(r'data-js-errors="(\d+)"', res_smoke.stdout)
        m_frames = re.search(r'data-canvas-frames="(\d+)"', res_smoke.stdout)
        self.assertIsNotNone(m_err)
        self.assertEqual(int(m_err.group(1)), 0)  # type: ignore[union-attr]
        self.assertIsNotNone(m_frames)
        self.assertGreaterEqual(int(m_frames.group(1)), 1)  # type: ignore[union-attr]

        # 2. Inference parity check (< 1e-4 across all exported outputs)
        res_par = subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--virtual-time-budget=800",
                "--dump-dom",
                f"{base_url}#latent_parity={b64}",
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(res_par.returncode, 0, msg=res_par.stderr[-400:])
        m_done = re.search(r'data-parity-done="([^"]+)"', res_par.stdout)
        m_perr = re.search(r'data-js-errors="(\d+)"', res_par.stdout)
        m_out = re.search(r'<pre id="parity-output"[^>]*>(.*?)</pre>', res_par.stdout, re.S)
        self.assertEqual(m_done and m_done.group(1), "1")
        self.assertEqual(m_perr and int(m_perr.group(1)), 0)
        self.assertIsNotNone(m_out)
        assert m_out is not None
        js_out = json.loads(m_out.group(1))
        self.assertEqual(js_out["schema_version"], LATENT_WORLD_SCHEMA_VERSION)
        self.assertLess(float(np.max(np.abs(z_enc_py - np.array(js_out["z_enc"], dtype=np.float64)))), 1e-4)
        self.assertLess(float(np.max(np.abs(z_pred_py - np.array(js_out["z_pred"], dtype=np.float64)))), 1e-4)
        self.assertLess(float(np.max(np.abs(pose_pred_py - np.array(js_out["pose_pred"], dtype=np.float64)))), 1e-4)
        for k in ("s_1", "s_3", "z_1", "z_3", "z_score"):
            self.assertLess(abs(float(surp_py[k].item()) - float(js_out["surprise"][k])), 1e-4, msg=f"key={k}")

    def test_chrome_interactive_dream_overlay_ui_and_episode_parity(self) -> None:
        chrome = find_chrome_binary()
        if not chrome:
            self.skipTest("Google Chrome binary not found for interactive UI verification")
        if not CKPT_PT.exists():
            self.skipTest(f"Missing trained checkpoint {CKPT_PT}")

        model, _ = load_checkpoint(CKPT_PT)
        model.eval()
        spec = load_spec()

        # Python 25-step episode with mid-episode low_gravity shock at step 18
        w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=spec)
        cpg = CPGController(spec)
        tr = WorldSurpriseTracker(model, horizon=8)
        obs = np.asarray(w.get_obs(), dtype=np.float32)
        tr.reset(obs, x0=w.x)
        py_episode = []
        for s in range(25):
            if s == 18:
                w.set_mutation("low_gravity")
            act = cpg.act(obs, s)
            obs_next, _, _, _ = w.step(act)
            obs_next_f = np.asarray(obs_next, dtype=np.float32)
            surp = tr.observe_transition(act, obs_next_f, x_now=w.x)
            retro = tr.retrospective_predicted_now(horizon=8, dt=w.dt)
            py_episode.append({
                "surp": surp,
                "pose": retro["pose"].tolist() if retro is not None else None,
            })
            obs = obs_next_f

        py_json = json.dumps(py_episode)
        html_text = VIEWER_HTML.read_text(encoding="utf-8")
        probe_script = f"""
<script>
window.addEventListener("load", () => {{
  const checks = [];
  function check(name, cond, detail) {{
    checks.push({{ name: name, ok: Boolean(cond), detail: detail === undefined ? "" : String(detail) }});
  }}
  try {{
    const pyEp = {py_json};
    const phys = window.HagurumaPhys;
    const lw = window.HagurumaLatentWorld;

    // 1. Verify runParitySuite executes cleanly (catches TDZ ReferenceError regressions)
    const pSuite = phys.runParitySuite([{{ name: "smoke10", mode: "obstacle_course", steps: 10 }}]);
    check("run_parity_suite_ok", pSuite && pSuite.schema_version === "phys_world_v0.2" && pSuite.results.length === 1);

    // 2. Verify kinematicsFromPose matches PhysWorld.getKinematics() exactly (catches NaN / undefined L1/hip_dx bugs)
    const wTest = new phys.PhysWorld({{ mode: "obstacle_course", seed: 42 }});
    const cpgTest = new phys.CPGController(phys.SPEC);
    let oTest = wTest.getObs();
    for (let s = 0; s < 15; s++) oTest = wTest.step(cpgTest.act(oTest, s)).obs;
    const truePose = [oTest[0], oTest[1], oTest[2], oTest[3], oTest[4], oTest[5], oTest[8], oTest[9], oTest[10], oTest[11]];
    const kWorld = wTest.getKinematics();
    const kPose = lw.kinematicsFromPose(wTest.x, truePose);
    const fkPts = [
      ["front.hip", kWorld.front_hip, kPose.front.hip],
      ["front.knee", kWorld.front_knee, kPose.front.knee],
      ["front.foot", kWorld.front_foot, kPose.front.foot],
      ["rear.hip", kWorld.rear_hip, kPose.rear.hip],
      ["rear.knee", kWorld.rear_knee, kPose.rear.knee],
      ["rear.foot", kWorld.rear_foot, kPose.rear.foot]
    ];
    let maxFkDiff = 0.0;
    let allFinite = Number.isFinite(kPose.x) && Number.isFinite(kPose.y) && Number.isFinite(kPose.theta);
    for (const [label, a, b] of fkPts) {{
      if (!Number.isFinite(b[0]) || !Number.isFinite(b[1])) allFinite = false;
      maxFkDiff = Math.max(maxFkDiff, Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
    }}
    check("ghost_kinematics_finite_and_exact", allFinite && maxFkDiff < 1e-12, "maxDiff=" + maxFkDiff);

    // 3. Multi-step 25-step episode parity (WorldSurpriseTrackerJS vs Python WorldSurpriseTracker)
    const wEp = new phys.PhysWorld({{ mode: "obstacle_course", mutation: "standard", seed: 42 }});
    const cpgEp = new phys.CPGController(phys.SPEC);
    const trEp = new lw.tracker.constructor(lw.model, 8);
    let obsEp = wEp.getObs();
    trEp.reset(obsEp, wEp.x);
    let maxEpSurpDiff = 0.0;
    let maxEpPoseDiff = 0.0;
    let postShockMaxZ = 0.0;
    for (let s = 0; s < 25; s++) {{
      if (s === 18) wEp.setMutation("low_gravity");
      const act = cpgEp.act(obsEp, s);
      const res = wEp.step(act);
      const surp = trEp.observeTransition(act, res.obs, wEp.x);
      const retro = trEp.retrospectivePredictedNow(8, wEp.dt);
      const pyRow = pyEp[s];
      for (const k of ["s_1", "s_3", "z_1", "z_3", "z_score"]) {{
        maxEpSurpDiff = Math.max(maxEpSurpDiff, Math.abs(surp[k] - pyRow.surp[k]));
      }}
      if (retro && pyRow.pose) {{
        for (let j = 0; j < 10; j++) {{
          maxEpPoseDiff = Math.max(maxEpPoseDiff, Math.abs(retro.pose[j] - pyRow.pose[j]));
        }}
      }}
      if (s >= 18 && s <= 20) postShockMaxZ = Math.max(postShockMaxZ, surp.z_score);
      obsEp = res.obs;
    }}
    check("js_episode_tracker_parity", maxEpSurpDiff < 1e-4 && maxEpPoseDiff < 1e-4, "surp=" + maxEpSurpDiff + ", pose=" + maxEpPoseDiff);
    check("js_episode_low_gravity_3step_spike", postShockMaxZ >= 3.0, "postShockMaxZ=" + postShockMaxZ);

    // 4. Interactive Canvas Pointer Tools & UI Controls
    const canvas = document.getElementById("simCanvas");
    const rect = canvas.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.40;
    const cy = rect.top + rect.height * 0.77;

    canvas.dispatchEvent(new PointerEvent("pointerdown", {{ clientX: cx, clientY: cy, button: 0, buttons: 1, pointerId: 1, bubbles: true }}));
    canvas.dispatchEvent(new PointerEvent("pointermove", {{ clientX: cx + 180, clientY: cy, button: -1, buttons: 1, pointerId: 1, bubbles: true }}));
    canvas.dispatchEvent(new PointerEvent("pointerup", {{ clientX: cx + 180, clientY: cy, button: 0, buttons: 0, pointerId: 1, bubbles: true }}));

    document.querySelector('[data-tool="wall"]').click();
    canvas.dispatchEvent(new PointerEvent("pointerdown", {{ clientX: cx + 70, clientY: cy - 30, button: 0, buttons: 1, pointerId: 2, bubbles: true }}));
    canvas.dispatchEvent(new PointerEvent("pointerup", {{ clientX: cx + 70, clientY: cy - 30, button: 0, buttons: 0, pointerId: 2, bubbles: true }}));
    canvas.dispatchEvent(new PointerEvent("pointerdown", {{ clientX: cx + 70, clientY: cy - 30, button: 2, buttons: 2, pointerId: 2, bubbles: true }}));
    canvas.dispatchEvent(new PointerEvent("pointerup", {{ clientX: cx + 70, clientY: cy - 30, button: 2, buttons: 0, pointerId: 2, bubbles: true }}));

    // Pause, reset, step 10 times, scrub horizon slider while paused, toggle ghost modes
    document.getElementById("btnPlayPause").click();
    document.getElementById("btnReset").click();
    check("reset_clears_tracker_and_hud", document.getElementById("hudStep").textContent === "0" && lw.tracker.buf.length === 1);

    for (let i = 0; i < 10; i++) document.getElementById("btnSingleStep").click();
    check("single_step_10", document.getElementById("hudStep").textContent === "10", document.getElementById("hudStep").textContent);

    const slH = document.getElementById("slHorizon");
    slH.value = "3";
    slH.dispatchEvent(new Event("input"));
    check("horizon_slider_updates_paused_label", document.getElementById("svHorizon").textContent === "3 st");
    check("horizon_slider_updates_tracker", lw.tracker.horizon === 3 && lw.tracker.retrospectivePredictedNow(3).horizonUsed === 3);

    document.querySelector('[data-ghost="both"]').click();
    document.querySelector('[data-ghost="future"]').click();
    document.querySelector('[data-ghost="predicted_now"]').click();

    // Trigger low_gravity shock in live UI and confirm HUD spike within 3 steps
    document.querySelector('[data-preset="low_gravity"]').click();
    let uiSpike = false;
    for (let i = 0; i < 3; i++) {{
      document.getElementById("btnSingleStep").click();
      if (document.getElementById("surprisePill").textContent.includes("SPIKE!")) uiSpike = true;
    }}
    check("ui_shock_triggers_red_spike", uiSpike, document.getElementById("surprisePill").textContent);

    // Rescue & mode switch cleanly reset tracker
    document.getElementById("btnRescue").click();
    check("rescue_resets_tracker_buf", lw.tracker.buf.length === 1);
    document.getElementById("btnModeFood").click();
    check("mode_switch_resets_hud_and_tracker", document.getElementById("hudStep").textContent === "0" && lw.tracker.buf.length === 1);

    check("zero_js_errors", document.body.getAttribute("data-js-errors") === "0", document.getElementById("js-errors").textContent);
  }} catch (e) {{
    check("no_probe_exception", false, String(e));
  }}
  const pre = document.createElement("pre");
  pre.id = "interactive-probe-out";
  pre.textContent = JSON.stringify(checks);
  document.body.appendChild(pre);
}});
</script>
"""
        injected = html_text.replace("</body>", probe_script + "\n</body>")
        tmp_dir, is_wsl_win = _make_chrome_temp_dir(chrome)
        try:
            tmp_html = tmp_dir / "m6_interactive_probe.html"
            tmp_html.write_text(injected, encoding="utf-8")
            url = _path_to_file_url(tmp_html, is_wsl_win)
            proc = subprocess.run(
                [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--dump-dom", url],
                capture_output=True,
                text=True,
                timeout=45,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
            m = re.search(r'<pre id="interactive-probe-out"[^>]*>(.*?)</pre>', proc.stdout, re.S)
            self.assertIsNotNone(m, "Interactive M6 probe did not emit output")
            assert m is not None
            checks = json.loads(m.group(1))
            self.assertGreaterEqual(len(checks), 10)
            for item in checks:
                self.assertTrue(item["ok"], f"Interactive M6 check failed: {item['name']} ({item['detail']})")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
