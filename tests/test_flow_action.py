"""Tests for M7 SyncCTM x 4-step Flow/Diffusion Action Head & Browser Denoising Fan."""

from __future__ import annotations

import base64
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from haguruma.models.embodied_ctm import (  # noqa: E402
    EMBODIED_CTM_SCHEMA_VERSION,
    EMBODIED_INPUT_DIM,
    EmbodiedPolicy,
    EmbodiedSyncCTM,
    EmbodiedSyncCTMConfig,
    MSEEmbodiedPolicy,
    build_embodied_input_68_np,
    compute_embodied_ctm_flow_loss,
    export_onnx as export_embodied_onnx,
    extract_z_ctx_np,
    latent_gradient_refine,
    load_checkpoint as load_embodied_checkpoint,
    score_chunks_with_world_model,
)
from haguruma.models.flow_action_head import (  # noqa: E402
    ACTION_DIM,
    ACTION_HORIZON,
    CHUNK_DIM,
    FlowActionConfig,
    FlowActionHead,
    export_flow_head_onnx,
    fourier_time_features,
)
from haguruma.models.latent_world import (  # noqa: E402
    WorldSurpriseTracker,
    load_checkpoint as load_world_checkpoint,
)
from haguruma.phys_env.world import CPGController, PhysWorld, load_spec  # noqa: E402
from scripts.bench_phys_env import (  # noqa: E402
    _make_chrome_temp_dir,
    _path_to_file_url,
    find_chrome_binary,
)
from scripts.eval_embodied_policy import (  # noqa: E402
    bench_cpu_latency_and_onnx,
    eval_fork_mode_fidelity_and_entropy,
    eval_inv2_heldout,
    run_fork_episode,
)

WM_CKPT_PT = ROOT / "out" / "checkpoints" / "latent_world_seed42.pt"
EP_CKPT_PT = ROOT / "out" / "checkpoints" / "embodied_policy_seed42.pt"
EP_WEIGHTS_JSON = ROOT / "out" / "checkpoints" / "embodied_policy_seed42_weights.json"
EP_SUMMARY_JSON = ROOT / "out" / "checkpoints" / "embodied_policy_seed42_summary.json"
EP_ONNX_PATH = ROOT / "out" / "checkpoints" / "embodied_policy_seed42.onnx"
DEMO_HTML = ROOT / "docs" / "demos" / "M7_diffusion_action_live.html"


class TestM7Unit(unittest.TestCase):
    """Fast unit tests for FlowActionHead, EmbodiedSyncCTM, M6 MPC, and ONNX export."""

    def test_flow_action_head_shapes_and_4step_stages(self) -> None:
        torch.manual_seed(0)
        head = FlowActionHead(FlowActionConfig(d_cond=48, hidden_dim=96, n_flow_steps=4))
        head.eval()

        tf0 = fourier_time_features(torch.tensor([[0.0]]))
        tf1 = fourier_time_features(torch.tensor([[1.0]]))
        self.assertEqual(tf0.shape, (1, 4))
        self.assertGreater(float((tf0 - tf1).abs().max().item()), 1.0)

        cond = torch.randn(48)
        noise = torch.randn(6, CHUNK_DIM)
        chunks, stages = head.sample(cond, num_samples=6, noise=noise, return_stages=True)
        self.assertEqual(chunks.shape, (6, ACTION_HORIZON, ACTION_DIM))
        self.assertEqual(stages.shape, (6, 5, ACTION_HORIZON, ACTION_DIM))
        self.assertTrue(torch.isfinite(chunks).all())
        self.assertTrue(torch.isfinite(stages).all())
        self.assertLessEqual(float(chunks.abs().max().item()), 1.0 + 1e-6)
        self.assertTrue(torch.allclose(chunks, stages[:, -1], atol=1e-6))

        with self.assertRaises(ValueError):
            head.sample(cond, num_samples=4, noise=torch.randn(6, CHUNK_DIM))
        with self.assertRaises(ValueError):
            head.sample(cond, num_samples=6, noise=torch.randn(2, 6, CHUNK_DIM))

    def test_embodied_ctm_68dim_and_m8_delta_w_hook(self) -> None:
        torch.manual_seed(1)
        ctm = EmbodiedSyncCTM(EmbodiedSyncCTMConfig())
        ctm.eval()

        with self.assertRaises(ValueError):
            ctm(torch.randn(28))

        x68 = torch.randn(2, EMBODIED_INPUT_DIM)
        out_none = ctm(x68, max_ticks=6, delta_w=None, return_aux=True)
        out_default = ctm(x68, max_ticks=6, return_aux=True)
        self.assertTrue(torch.allclose(out_none["cond"], out_default["cond"], atol=1e-6))
        self.assertEqual(out_none["s_mat"].shape, (2, 8, 8))
        self.assertEqual(out_none["certainties"].shape, (2, 6))

        # Non-zero M8 low-rank (A, B) DeltaWHook must perturb CTM output cleanly
        delta_w = (torch.randn(48, 4) * 0.25, torch.randn(4, 48) * 0.25)
        out_dw = ctm(x68, max_ticks=6, delta_w=delta_w, return_aux=True)
        self.assertGreater(float((out_dw["cond"] - out_none["cond"]).abs().max().item()), 1e-4)

    def test_shared_x0_tflow_ctm_loss_and_grad_flow(self) -> None:
        torch.manual_seed(2)
        policy = EmbodiedPolicy()
        policy.train()
        x68 = torch.randn(8, EMBODIED_INPUT_DIM)
        tgt = torch.tanh(torch.randn(8, ACTION_HORIZON, ACTION_DIM))

        loss, stats = compute_embodied_ctm_flow_loss(policy.ctm, policy.flow_head, x68, tgt, max_ticks=4)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(stats["loss_per_tick"]), 4)
        loss.backward()

        ctm_grad_sum = sum(
            float(p.grad.abs().sum().item())
            for p in policy.ctm.parameters()
            if p.grad is not None
        )
        flow_grad_sum = sum(
            float(p.grad.abs().sum().item())
            for p in policy.flow_head.parameters()
            if p.grad is not None
        )
        self.assertGreater(ctm_grad_sum, 0.0)
        self.assertGreater(flow_grad_sum, 0.0)

    def test_latent_gradient_refine_backprops_through_m6(self) -> None:
        if not WM_CKPT_PT.exists():
            self.skipTest(f"Missing M6 checkpoint {WM_CKPT_PT}")
        wm, _ = load_world_checkpoint(WM_CKPT_PT)
        wm.eval()

        w = PhysWorld(mode="food_chase", mutation="standard", seed=42, spec=load_spec())
        w.clear_obstacles()
        w.add_obstacle(0.50, 0.0, 0.25, 0.28)
        w.set_food(w.x + 1.2, 0.85)
        obs = np.asarray(w.get_obs(), dtype=np.float32)

        tr = WorldSurpriseTracker(wm, horizon=8)
        z_t = tr.push_initial(obs, x0=w.x)
        init_chunk = torch.zeros((ACTION_HORIZON, ACTION_DIM), dtype=torch.float32)

        req_before = [p.requires_grad for p in wm.parameters()]
        refined, info = latent_gradient_refine(wm, z_t, init_chunk, obs, n_steps=6, lr=0.14)
        req_after = [p.requires_grad for p in wm.parameters()]

        self.assertEqual(refined.shape, (ACTION_HORIZON, ACTION_DIM))
        self.assertTrue(torch.isfinite(refined).all())
        self.assertGreater(info["first_grad_norm"], 1e-4)
        self.assertGreater(info["cost_drop"], 0.0)
        self.assertEqual(req_before, req_after)

    def test_guarded_onnx_export_and_ort_parity(self) -> None:
        policy = EmbodiedPolicy()
        policy.eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            with mock.patch("importlib.util.find_spec", return_value=None):
                st_ep = export_embodied_onnx(policy, tmp / "guarded.onnx", strict=False)
                self.assertFalse(st_ep["exported"])
                with self.assertRaises(RuntimeError):
                    export_embodied_onnx(policy, tmp / "guarded_strict.onnx", strict=True)
                st_fh = export_flow_head_onnx(policy.flow_head, tmp / "fh_guarded.onnx", strict=False)
                self.assertFalse(st_fh["exported"])

            import onnx  # noqa: WPS433
            import onnxruntime as ort  # noqa: WPS433

            ep_onnx = tmp / "embodied_policy.onnx"
            fh_onnx = tmp / "flow_head.onnx"
            res_ep = export_embodied_onnx(policy, ep_onnx, num_samples=6, strict=True)
            res_fh = export_flow_head_onnx(policy.flow_head, fh_onnx, strict=True)
            self.assertTrue(res_ep["exported"] and ep_onnx.exists())
            self.assertTrue(res_fh["exported"] and fh_onnx.exists())

            onnx.checker.check_model(str(ep_onnx))
            onnx.checker.check_model(str(fh_onnx))

            x68 = torch.randn(1, EMBODIED_INPUT_DIM, dtype=torch.float32)
            noise = torch.randn(1, 6, CHUNK_DIM, dtype=torch.float32)
            with torch.no_grad():
                aux = policy.ctm(x68, max_ticks=8, adaptive_halt=False, return_aux=True)
                pt_chunks = policy.flow_head.sample(aux["cond"], num_samples=6, noise=noise)
                pt_certs = aux["certainties"]

            sess = ort.InferenceSession(str(ep_onnx), providers=["CPUExecutionProvider"])
            ort_chunks, ort_certs, _ = sess.run(
                None,
                {"x68": x68.numpy(), "noise": noise.numpy()},
            )
            self.assertLess(float(np.max(np.abs(pt_chunks.numpy() - ort_chunks))), 1e-4)
            self.assertLess(float(np.max(np.abs(pt_certs.numpy() - ort_certs))), 1e-4)

    def test_numpy_fast_path_matches_pytorch(self) -> None:
        if not (WM_CKPT_PT.exists() and EP_CKPT_PT.exists()):
            self.skipTest("Missing trained M6/M7 checkpoints")
        wm, _ = load_world_checkpoint(WM_CKPT_PT)
        policy, _, _ = load_embodied_checkpoint(EP_CKPT_PT)
        wm.eval()
        policy.eval()

        w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=load_spec())
        tr = WorldSurpriseTracker(wm, horizon=8)
        obs0 = np.asarray(w.get_obs(), dtype=np.float32)
        tr.push_initial(obs0, x0=w.x)
        cpg = CPGController(load_spec())
        act_prev = cpg.act(obs0, 0)
        obs2, _, _, _ = w.step(act_prev)
        obs = np.asarray(obs2, dtype=np.float32)
        with torch.no_grad():
            z_prev = torch.as_tensor(tr._buf[-1]["z"], dtype=torch.float32)
            z_pred1 = wm.predict_next(z_prev, torch.from_numpy(np.asarray(act_prev, dtype=np.float32)))
            z_tgt = wm.encode_target(torch.from_numpy(obs), torch.from_numpy(obs0))
            r1 = z_tgt - z_pred1
        surp = tr.observe_transition(act_prev, obs, x_now=w.x)
        z_t = torch.as_tensor(tr._buf[-1]["z"], dtype=torch.float32)

        rng = np.random.default_rng(7)
        noise = torch.from_numpy(rng.standard_normal((1, 6, CHUNK_DIM)).astype(np.float32))

        fast_res = policy.act_with_mpc(
            wm, z_t, r1, surp, obs, act_prev,
            num_samples=6, adaptive_halt=True, noise=noise, return_stages=True, use_np_fast=True,
        )
        pt_res = policy.act_with_mpc(
            wm, z_t, r1, surp, obs, act_prev,
            num_samples=6, adaptive_halt=True, noise=noise, return_stages=True, use_np_fast=False,
        )

        self.assertEqual(fast_res["halt_ticks"], pt_res["halt_ticks"])
        self.assertEqual(fast_res["best_idx"], pt_res["best_idx"])
        self.assertLess(abs(fast_res["certainty"] - pt_res["certainty"]), 1e-4)
        self.assertLess(float(np.max(np.abs(fast_res["chunk"].numpy() - pt_res["chunk"].numpy()))), 1e-4)
        self.assertLess(float(np.max(np.abs(fast_res["stages"].numpy() - pt_res["stages"].numpy()))), 1e-4)
        self.assertLess(float(np.max(np.abs(fast_res["costs"].numpy() - pt_res["costs"].numpy()))), 1e-4)

        # return_stages=False consistency
        fast_ns = policy.act_with_mpc(
            wm, z_t, r1, surp, obs, act_prev,
            num_samples=6, adaptive_halt=True, noise=noise, return_stages=False, use_np_fast=True,
        )
        pt_ns = policy.act_with_mpc(
            wm, z_t, r1, surp, obs, act_prev,
            num_samples=6, adaptive_halt=True, noise=noise, return_stages=False, use_np_fast=False,
        )
        self.assertIsNone(fast_ns["stages"])
        self.assertIsNone(pt_ns["stages"])

        # Cache invalidation on non-anchor FlowHead tensor mutation and CTM config change
        pol_mut, _, _ = load_embodied_checkpoint(EP_CKPT_PT)
        pol_mut.eval()
        _ = pol_mut.act_with_mpc(wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise, use_np_fast=True)
        with torch.no_grad():
            pol_mut.flow_head.film1.weight.add_(0.75)
        pol_mut.ctm.config = EmbodiedSyncCTMConfig(
            **{**pol_mut.ctm.config.to_dict(), "default_certainty_threshold": 0.40}
        )
        mut_np = pol_mut.act_with_mpc(wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise, use_np_fast=True)
        mut_pt = pol_mut.act_with_mpc(wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise, use_np_fast=False)
        self.assertEqual(mut_np["halt_ticks"], mut_pt["halt_ticks"])
        self.assertLess(float(np.max(np.abs(mut_np["chunk"].numpy() - mut_pt["chunk"].numpy()))), 1e-4)


class TestM7CheckpointAndGates(unittest.TestCase):
    """Quantitative INV-2 and INV-7 verification on the trained M7 checkpoint."""

    @classmethod
    def setUpClass(cls) -> None:
        if not (WM_CKPT_PT.exists() and EP_CKPT_PT.exists()):
            raise unittest.SkipTest("Missing trained M6 or M7 checkpoint")
        cls.spec = load_spec()
        cls.wm, _ = load_world_checkpoint(WM_CKPT_PT)
        cls.flow_pol, cls.mse_pol, cls.ckpt = load_embodied_checkpoint(EP_CKPT_PT)
        cls.wm.eval()
        cls.flow_pol.eval()
        if cls.mse_pol is not None:
            cls.mse_pol.eval()

    def test_zero_leakage_and_param_budget(self) -> None:
        self.assertIsNotNone(self.mse_pol)
        flow_params = sum(p.numel() for p in self.flow_pol.parameters())
        self.assertLess(flow_params, 120_000)
        if EP_SUMMARY_JSON.exists():
            summary = json.loads(EP_SUMMARY_JSON.read_text(encoding="utf-8"))
            self.assertEqual(summary["dataset"]["zero_leakage_overlap"], 0)

    def test_strict_2x2_ablation_and_multimodal_fork_gates(self) -> None:
        assert self.mse_pol is not None
        modes = ["MSE", "MSE+MPC", "Flow(K=1)", "Flow+MPC(K=6)"]
        rates: dict[str, float] = {}
        for m in modes:
            succ = 0
            for i in range(20):
                r = run_fork_episode(
                    variant=m,
                    ep_idx=i,
                    flow_policy=self.flow_pol,
                    mse_policy=self.mse_pol,
                    wm=self.wm,
                    spec=self.spec,
                    seed=200 + i,
                )
                if r["escaped"]:
                    succ += 1
            rates[m] = succ / 20.0

        self.assertGreaterEqual(rates["Flow+MPC(K=6)"], 0.80, msg=f"rates={rates}")
        self.assertGreater(rates["Flow+MPC(K=6)"], rates["Flow(K=1)"], msg=f"rates={rates}")
        self.assertGreater(rates["Flow+MPC(K=6)"], rates["MSE"], msg=f"rates={rates}")
        self.assertGreater(rates["Flow+MPC(K=6)"], rates["MSE+MPC"], msg=f"rates={rates}")

        mm = eval_fork_mode_fidelity_and_entropy(self.flow_pol, self.mse_pol, self.wm, self.spec, num_trials=20)
        self.assertGreaterEqual(mm["flow_entropy_bits"], 0.65)
        self.assertLess(mm["flow_mean_min_of_k"], mm["mse_mean_min_of_k"])

    def test_inv2_adaptive_tick_stretch_and_fixed_tick_scaling(self) -> None:
        inv2 = eval_inv2_heldout(self.flow_pol, self.wm, self.spec)
        self.assertGreater(inv2["t_hard_mean"], inv2["t_calm_mean"])
        self.assertGreaterEqual(inv2["stretch_ratio"], 1.15)
        self.assertLess(inv2["fixed_tick_flow_mse"]["8"], inv2["fixed_tick_flow_mse"]["1"])

    def test_cpu_latency_under_2ms(self) -> None:
        bench = bench_cpu_latency_and_onnx(self.flow_pol, self.wm, self.spec, EP_ONNX_PATH, iters=60)
        self.assertLess(bench["mean_step_ms"], 2.0)
        self.assertTrue(bench["onnx_parity"]["onnxruntime_installed"])
        self.assertLess(bench["onnx_parity"]["chunks_max_abs_diff"], 1e-4)
        self.assertLess(bench["onnx_parity"]["certs_max_abs_diff"], 1e-4)


class TestM7BrowserLiveDemo(unittest.TestCase):
    """Verify 60FPS browser demo M7_diffusion_action_live.html in real Headless Chrome."""

    def test_html_zero_cdn_and_embedded_weights_match(self) -> None:
        self.assertTrue(DEMO_HTML.exists(), f"Missing {DEMO_HTML}")
        text = DEMO_HTML.read_text(encoding="utf-8")
        self.assertNotIn("http://", text)
        self.assertNotIn("https://", text)
        self.assertNotIn("__SPEC_JSON__", text)
        self.assertNotIn("__LW_JSON__", text)
        self.assertNotIn("__EP_JSON__", text)
        self.assertNotIn("__M6_CORE_JS__", text)

        m = re.search(
            r'<script type="application/json" id="embodied-policy-weights">\s*(.*?)\s*</script>',
            text,
            re.S,
        )
        self.assertIsNotNone(m)
        assert m is not None
        embedded = json.loads(m.group(1))
        self.assertEqual(embedded["schema_version"], EMBODIED_CTM_SCHEMA_VERSION)
        if EP_WEIGHTS_JSON.exists():
            on_disk = json.loads(EP_WEIGHTS_JSON.read_text(encoding="utf-8"))
            self.assertEqual(embedded["ctm"]["config"], on_disk["ctm"]["config"])
            self.assertEqual(embedded["flow_head"]["config"], on_disk["flow_head"]["config"])

    def test_chrome_m7_parity_suite(self) -> None:
        chrome = find_chrome_binary()
        if not chrome:
            self.skipTest("Google Chrome binary not found")
        if not (WM_CKPT_PT.exists() and EP_CKPT_PT.exists()):
            self.skipTest("Missing trained M6/M7 checkpoint")

        spec = load_spec()
        wm, _ = load_world_checkpoint(WM_CKPT_PT)
        flow_pol, mse_pol, _ = load_embodied_checkpoint(EP_CKPT_PT)
        assert mse_pol is not None
        wm.eval()
        flow_pol.eval()
        mse_pol.eval()

        w = PhysWorld(mode="food_chase", mutation="standard", seed=42, spec=spec)
        w.clear_obstacles()
        w.add_obstacle(0.55, 0.0, 0.25, 0.30)
        w.set_food(w.x, 0.78)
        tr = WorldSurpriseTracker(wm, horizon=8)
        obs0 = np.asarray(w.get_obs(), dtype=np.float32)
        tr.push_initial(obs0, x0=w.x)
        cpg = CPGController(spec)
        act_prev = cpg.act(obs0, 12)
        obs_next, _, _, _ = w.step(act_prev)
        obs_f = np.asarray(obs_next, dtype=np.float32)
        with torch.no_grad():
            z_prev = torch.as_tensor(tr._buf[-1]["z"], dtype=torch.float32)
            z_pred1 = wm.predict_next(z_prev, torch.from_numpy(np.asarray(act_prev, dtype=np.float32)))
            z_tgt = wm.encode_target(torch.from_numpy(obs_f), torch.from_numpy(obs0))
            r1 = z_tgt - z_pred1
        surp = tr.observe_transition(act_prev, obs_f, x_now=w.x)
        z_t = torch.as_tensor(tr._buf[-1]["z"], dtype=torch.float32)

        z_ctx = extract_z_ctx_np(z_t.numpy(), r1.numpy(), surp)
        x68_np = build_embodied_input_68_np(obs_f, act_prev, z_ctx)

        rng = np.random.default_rng(123)
        noise_np = rng.standard_normal((6, CHUNK_DIM)).astype(np.float32)

        with torch.no_grad():
            x68_t = torch.from_numpy(x68_np)
            aux_f = flow_pol.ctm(x68_t, adaptive_halt=True, return_aux=True)
            chunks_t, stages_t = flow_pol.flow_head.sample(
                aux_f["cond"], num_samples=6, noise=torch.from_numpy(noise_np), return_stages=True
            )
            mpc_py = score_chunks_with_world_model(
                wm, z_t, chunks_t, obs_f, z_score=float(surp["z_score"])
            )
            aux_m = mse_pol.ctm(x68_t, adaptive_halt=True, return_aux=True)
            mse_chunk_t = mse_pol.mse_head(aux_m["cond"])

        payload = {
            "z_t": z_t.numpy().round(7).tolist(),
            "r1": r1.numpy().round(7).tolist(),
            "obs": obs_f.round(7).tolist(),
            "action_prev": np.asarray(act_prev, dtype=np.float32).round(7).tolist(),
            "surp": {k: float(v) for k, v in surp.items()},
            "noise": noise_np.round(7).tolist(),
            "temperature": 1.0,
        }
        b64 = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")

        tmp_dir, is_wsl_win = _make_chrome_temp_dir(chrome)
        try:
            tmp_html = tmp_dir / "m7_parity.html"
            shutil.copyfile(DEMO_HTML, tmp_html)
            url = _path_to_file_url(tmp_html, is_wsl_win) + "#m7_parity=" + b64
            cmd = [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--allow-file-access-from-files",
                "--virtual-time-budget=2500",
                "--dump-dom",
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            self.assertEqual(res.returncode, 0, msg=res.stderr[-400:])

            m_done = re.search(r'data-parity-done="([^"]+)"', res.stdout)
            m_err = re.search(r'data-js-errors="(\d+)"', res.stdout)
            m_out = re.search(r'<div id="parity-output"[^>]*>(.*?)</div>', res.stdout, re.S)
            self.assertEqual(m_done and m_done.group(1), "1")
            self.assertEqual(m_err and int(m_err.group(1)), 0)
            self.assertIsNotNone(m_out)
            assert m_out is not None
            js = json.loads(m_out.group(1))

            self.assertLess(float(np.max(np.abs(x68_np - np.array(js["x68"], dtype=np.float64)))), 1e-4)
            self.assertEqual(int(js["flow_ctm"]["halt_ticks"]), int(aux_f["halt_ticks"].item()))
            self.assertLess(abs(float(js["flow_ctm"]["certainty"]) - float(aux_f["final_certainty"].item())), 1e-4)
            self.assertLess(
                float(np.max(np.abs(aux_f["cond"].numpy() - np.array(js["flow_ctm"]["cond"], dtype=np.float64)))),
                1e-4,
            )
            self.assertLess(
                float(np.max(np.abs(aux_f["s_mat"].numpy().ravel() - np.array(js["flow_ctm"]["s_mat"], dtype=np.float64)))),
                1e-4,
            )
            self.assertLess(
                float(np.max(np.abs(chunks_t.numpy() - np.array(js["chunks"], dtype=np.float64)))),
                1e-4,
            )
            self.assertLess(
                float(np.max(np.abs(stages_t.numpy() - np.array(js["stages"], dtype=np.float64)))),
                1e-4,
            )
            self.assertEqual(int(js["mpc"]["best_idx"]), int(mpc_py["best_idx"]))
            self.assertLess(
                float(np.max(np.abs(mpc_py["costs"].numpy() - np.array(js["mpc"]["costs"], dtype=np.float64)))),
                1e-4,
            )
            self.assertLess(
                float(np.max(np.abs(mse_chunk_t.numpy() - np.array(js["mse"]["chunk"], dtype=np.float64)))),
                1e-4,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_chrome_interactive_denoising_fan_and_interventions(self) -> None:
        chrome = find_chrome_binary()
        if not chrome:
            self.skipTest("Google Chrome binary not found")

        html_text = DEMO_HTML.read_text(encoding="utf-8")
        probe = """
<script>
window.addEventListener("load", () => {
  const checks = [];
  function check(name, cond, detail) {
    checks.push({ name: name, ok: Boolean(cond), detail: detail === undefined ? "" : String(detail) });
  }
  try {
    const m7 = window.HagurumaM7;
    check("api_present", Boolean(m7 && m7.world && m7.flowHead && m7.flowCTM));
    const snap0 = m7.getSnapshot();
    check("initial_fan_5_stages", snap0.fanStagesCount === 5, "stages=" + snap0.fanStagesCount);

    for (let i = 0; i < 6; i++) m7.stepOnce();
    const snapCalm = m7.getSnapshot();
    check("calm_steps_advance", snapCalm.stepCount >= 6, "step=" + snapCalm.stepCount);

    m7.placeWallAt(snapCalm.x + 0.50, 0.25, 0.30);
    m7.paintIceAt(snapCalm.x, 0.60);
    m7.applyPreset("ice_floor+limb_weakened");
    let maxZ = 0.0;
    let maxT = 0;
    for (let i = 0; i < 6; i++) {
      m7.stepOnce();
      const s = m7.getSnapshot();
      if (s.surpriseZ > maxZ) maxZ = s.surpriseZ;
      if (s.haltTicks > maxT) maxT = s.haltTicks;
    }
    check("intervention_wall_ice_surprise_or_stretch", maxZ >= 2.0 || maxT >= 4, "maxZ=" + maxZ + ", maxT=" + maxT);

    m7.setStageMode("fork");
    m7.setController("mse");
    m7.stepOnce();
    const snapMse = m7.getSnapshot();
    check("mse_mode_active", snapMse.ctrlMode === "mse" && snapMse.stageMode === "fork");

    m7.setController("flow_mpc");
    m7.stepOnce();
    const snapFlow = m7.getSnapshot();
    check("flow_mpc_restored", snapFlow.ctrlMode === "flow_mpc" && snapFlow.fanStagesCount === 5);

    // Verify fork mode with exec_horizon=4 escapes both front-wall (left) and rear-wall (right) on standard physics
    m7.applyPreset("standard");
    m7.setStageMode("fork");
    let escapedLeft = false;
    for (let i = 0; i < 300; i++) {
      m7.stepOnce();
      if (m7.world.x <= -0.55 && Math.abs(m7.world.theta) < 0.85) { escapedLeft = true; break; }
    }
    check("fork_front_wall_escapes_left", escapedLeft, "x=" + m7.world.x.toFixed(3));

    document.getElementById("btnForkFlip").click();
    let escapedRight = false;
    for (let i = 0; i < 300; i++) {
      m7.stepOnce();
      if (m7.world.x >= 0.55 && Math.abs(m7.world.theta) < 0.85) { escapedRight = true; break; }
    }
    check("fork_rear_wall_escapes_right", escapedRight, "x=" + m7.world.x.toFixed(3));

    // Verify btnFrontWall immediately registers on obs[22:28] terrain scan without blind spot
    m7.setStageMode("course");
    document.getElementById("btnFrontWall").click();
    const scanAfterWall = m7.world.getObs().slice(22, 28).map(v => v * 2.0);
    check("front_wall_immediately_scanned", Math.max(...scanAfterWall) >= 0.25, "scan=" + JSON.stringify(scanAfterWall));

    const canvas = document.getElementById("simCanvas");
    const rect = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new MouseEvent("mousedown", {
      clientX: rect.left + rect.width * 0.55,
      clientY: rect.top + rect.height * 0.72,
      button: 0,
      bubbles: true
    }));
    window.dispatchEvent(new MouseEvent("mouseup", { button: 0, bubbles: true }));
    check("canvas_mouse_intervention_ok", Number(document.body.getAttribute("data-canvas-frames")) >= 1);
  } catch (err) {
    check("probe_exception", false, String(err));
  }
  const el = document.getElementById("parity-output");
  el.textContent = JSON.stringify(checks);
  document.body.setAttribute("data-probe-done", "1");
});
</script>
"""
        injected = html_text.replace("</body>", probe + "\n</body>")
        tmp_dir, is_wsl_win = _make_chrome_temp_dir(chrome)
        try:
            tmp_html = tmp_dir / "m7_probe.html"
            tmp_html.write_text(injected, encoding="utf-8")
            url = _path_to_file_url(tmp_html, is_wsl_win)
            cmd = [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--allow-file-access-from-files",
                "--virtual-time-budget=2500",
                "--dump-dom",
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            self.assertEqual(res.returncode, 0, msg=res.stderr[-400:])
            m_err = re.search(r'data-js-errors="(\d+)"', res.stdout)
            m_frames = re.search(r'data-canvas-frames="(\d+)"', res.stdout)
            m_done = re.search(r'data-probe-done="([^"]+)"', res.stdout)
            m_out = re.search(r'<div id="parity-output"[^>]*>(.*?)</div>', res.stdout, re.S)
            self.assertEqual(m_err and int(m_err.group(1)), 0)
            self.assertGreaterEqual(m_frames and int(m_frames.group(1)) or 0, 1)
            self.assertEqual(m_done and m_done.group(1), "1")
            assert m_out is not None
            checks = json.loads(m_out.group(1))
            for ch in checks:
                self.assertTrue(ch["ok"], msg=f"UI check failed: {ch}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
