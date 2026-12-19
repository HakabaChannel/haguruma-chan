"""M8 Unit, Invariant & Property-Based Tests (T-M8-01 / A1-A6 / INV-4 / INV-7).

Requirement-to-Test Traceability Matrix:
- R1 (A1): `test_a1_delta_w_flow_propagation_and_np_torch_parity`
- R2 (A2): `test_a2_40bit_packet_pbt_roundtrip_and_crc4_rejection`
- R3 (A3): `test_a3_non_commutative_order_flag_tick_gate_and_export_parity`
- R4 (A4): `test_a4_reaff_inv4_smc_zero_leakage_and_dual_branch_probe`
- R5 (A5): `test_a5_glr_gauge_invariance_pbt_and_bimodal_diffusion`
- R6 (A6): `test_a6_episode_telemetry_schema_and_jsonl_persistence`
- R7 (INV-4): `test_inv4_frozen_sha256_and_sleep_reset_exact_zero`
- R8 (StreetPass): `test_streetpass_breeding_valid_child_packet_and_gen_increment`
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from haguruma.agent.embodied_adapt import (  # noqa: E402
    OnlineAwakeAdapter,
    PACKET_K_GEARS,
    PACKET_MAX_ACTIVE,
    PhysicsExafference,
    PhysicsSMCObserver,
    SafeMicroProbeGate,
    TOTAL_TERNARY_STATES,
    decode_m_star_26bit,
    encode_m_star_26bit,
    pack_gear_packet_v1,
    unpack_gear_packet_v1,
)
from haguruma.agent.embodied_sleep import (  # noqa: E402
    EmbodiedSleepTrainer,
    EpisodeTelemetryLogger,
    compose_gear_codes,
    make_code_from_slot,
)
from haguruma.models.embodied_ctm import (  # noqa: E402
    EmbodiedPolicy,
    EmbodiedSyncCTMConfig,
)
from haguruma.models.flow_action_head import FlowActionConfig  # noqa: E402
from haguruma.models.latent_gear_diffusion import (  # noqa: E402
    ContextEncoder,
    GearDiffusionConfig,
    LatentGearDiffusion,
    MSEGearSmith,
    SparseTernaryGearBank,
    TwoPhaseTickGate,
)
from haguruma.models.latent_world import (  # noqa: E402
    LatentWorldConfig,
    LatentWorldModel,
    REAFF_CHANNELS,
    ReafferenceDecoder,
)
from haguruma.phys_env.world import PhysWorld, load_spec  # noqa: E402


def _model_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(module.state_dict().keys()):
        t = module.state_dict()[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(t.tobytes())
    return h.hexdigest()


class TestM8EmbodiedSleepAndGears(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(42)
        np.random.seed(42)
        cls.spec = load_spec()
        cls.wm = LatentWorldModel(LatentWorldConfig())
        cls.wm.eval()
        cls.policy = EmbodiedPolicy(EmbodiedSyncCTMConfig(), FlowActionConfig())
        cls.policy.eval()

    # ------------------------------------------------------------------
    # R1 / A1: Flow delta_w propagation + PyTorch <-> NumPy exact parity
    # ------------------------------------------------------------------
    def test_a1_delta_w_flow_propagation_and_np_torch_parity(self) -> None:
        bank = SparseTernaryGearBank(GearDiffusionConfig())
        bank.eval()
        code = make_code_from_slot((2, 7, 34, 41), (1, -1, 1, 1))
        adapter = OnlineAwakeAdapter()
        adapter.A_fc1.fill(0.05)
        adapter.B_fc1.fill(0.04)
        adapter.A_flow.fill(0.05)
        adapter.B_flow.fill(0.04)
        dw = bank.build_delta_w_from_code(
            code,
            order_flag=0,
            gain_bit=1,
            fast_pairs=adapter.export_fast_pairs_torch(),
        )

        obs = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=self.spec).get_obs().astype(np.float32)
        z_t = torch.zeros(16, dtype=torch.float32)
        r1 = torch.zeros(16, dtype=torch.float32)
        surp = {"s_1": 0.2, "s_3": 0.2, "z_1": 0.1, "z_3": 0.1, "z_score": 0.1}
        act_prev = np.zeros(4, dtype=np.float32)
        gen = torch.Generator().manual_seed(123)
        noise = torch.randn((1, 4, 32), generator=gen, dtype=torch.float32)

        with torch.no_grad():
            res_np = self.policy.act_with_mpc(
                self.wm, z_t, r1, surp, obs, act_prev,
                num_samples=4, noise=noise.clone(), delta_w=dw,
                use_mpc=True, use_np_fast=True, return_stages=False,
            )
            res_pt = self.policy.act_with_mpc(
                self.wm, z_t, r1, surp, obs, act_prev,
                num_samples=4, noise=noise.clone(), delta_w=dw,
                use_mpc=True, use_np_fast=False, return_stages=False,
            )
            res_base = self.policy.act_with_mpc(
                self.wm, z_t, r1, surp, obs, act_prev,
                num_samples=4, noise=noise.clone(), delta_w=None,
                use_mpc=True, use_np_fast=True, return_stages=False,
            )

        diff_np_pt = float((res_np["chunk"] - res_pt["chunk"]).abs().max().item())
        self.assertLess(diff_np_pt, 1e-4, f"NumPy vs PyTorch delta_w parity drift: {diff_np_pt}")

        # Verify Flow-only delta_w (zero_core=True) still changes output -> Flow propagation active!
        dw_flow_only = bank.build_delta_w_from_code(code, order_flag=0, gain_bit=1, zero_core=True)
        with torch.no_grad():
            res_fl = self.policy.act_with_mpc(
                self.wm, z_t, r1, surp, obs, act_prev,
                num_samples=4, noise=noise.clone(), delta_w=dw_flow_only,
                use_mpc=True, use_np_fast=True, return_stages=False,
            )
        flow_effect = float((res_fl["chunk"] - res_base["chunk"]).abs().max().item())
        self.assertGreater(flow_effect, 1e-4, "FlowActionHead did not receive delta_w!")

    # ------------------------------------------------------------------
    # R2 / A2: 40-bit Genetic Packet PBT round-trip + CRC-4 rejection
    # ------------------------------------------------------------------
    def test_a2_40bit_packet_pbt_roundtrip_and_crc4_rejection(self) -> None:
        self.assertEqual(TOTAL_TERNARY_STATES, 10_507_521)
        self.assertLess(TOTAL_TERNARY_STATES, 1 << 24)

        rng = np.random.default_rng(2026)
        for _ in range(200):
            k = int(rng.integers(0, PACKET_MAX_ACTIVE + 1))
            code = np.zeros(PACKET_K_GEARS, dtype=np.int8)
            if k > 0:
                idxs = rng.choice(PACKET_K_GEARS, size=k, replace=False)
                sgns = rng.choice([-1, 1], size=k)
                code[idxs] = sgns
            ord_f = int(rng.integers(0, 2))
            g_b = int(rng.integers(0, 2))
            orig = int(rng.integers(0, 64))
            gen_v = int(rng.integers(0, 16))

            packed = pack_gear_packet_v1(code, order_flag=ord_f, gain_bit=g_b, origin_mutation=orig, generation=gen_v)
            pkt = packed["packet"]
            self.assertTrue(pkt.startswith("H2A-"))
            self.assertEqual(len(pkt), 13)  # H2A-XXXX-XXXX

            unpacked = unpack_gear_packet_v1(pkt)
            np.testing.assert_array_equal(unpacked["code"], code)
            self.assertEqual(unpacked["order_flag"], ord_f)
            self.assertEqual(unpacked["gain_bit"], g_b)
            self.assertEqual(unpacked["origin_id"], orig)
            self.assertEqual(unpacked["generation"], gen_v)
            self.assertEqual(unpacked["m_star_26bit"], encode_m_star_26bit(code, order_flag=ord_f, gain_bit=g_b))

            dec26 = decode_m_star_26bit(unpacked["m_star_26bit"])
            np.testing.assert_array_equal(dec26["code"], code)

        # Single-character corruption must fail CRC-4
        sample_pkt = pack_gear_packet_v1(make_code_from_slot((2, 34), (1, -1)), origin_mutation="ice_floor", generation=3)["packet"]
        last_ch = sample_pkt[-1]
        bad_ch = "0" if last_ch != "0" else "1"
        with self.assertRaises(ValueError):
            unpack_gear_packet_v1(sample_pkt[:-1] + bad_ch)

        # k > 4 must raise ValueError
        bad_code = np.zeros(PACKET_K_GEARS, dtype=np.int8)
        bad_code[:5] = 1
        with self.assertRaises(ValueError):
            pack_gear_packet_v1(bad_code)

    # ------------------------------------------------------------------
    # R3 / A3: Non-commutative order_flag, <150p gate, export clamp parity
    # ------------------------------------------------------------------
    def test_a3_non_commutative_order_flag_tick_gate_and_export_parity(self) -> None:
        gate = TwoPhaseTickGate()
        self.assertLess(gate.count_parameters(), 150)

        bank = SparseTernaryGearBank(GearDiffusionConfig())
        # Explicitly test alpha_core > 1.5 to guard against export_weights_dict clamp mismatch!
        with torch.no_grad():
            bank.log_alpha_core.fill_(math.log(2.2))
        exported = bank.export_weights_dict()
        self.assertAlmostEqual(exported["alpha_core"], 2.2, places=3)

        # Non-commutative routing: order_flag=0 vs order_flag=1 must differ when Group 0 & Group 1 active
        code = make_code_from_slot((2, 7, 34, 41), (1, 1, 1, -1))
        dw0 = bank.build_delta_w_from_code(code, order_flag=0, gain_bit=1)
        dw1 = bank.build_delta_w_from_code(code, order_flag=1, gain_bit=1)

        obs = PhysWorld(mode="obstacle_course", mutation="standard", seed=7, spec=self.spec).get_obs().astype(np.float32)
        z_t = torch.zeros(16, dtype=torch.float32)
        r1 = torch.zeros(16, dtype=torch.float32)
        surp = {"s_1": 0.1, "s_3": 0.1, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}
        act_prev = np.zeros(4, dtype=np.float32)
        noise = torch.randn((1, 2, 32), generator=torch.Generator().manual_seed(77), dtype=torch.float32)

        with torch.no_grad():
            r0 = self.policy.act_with_mpc(self.wm, z_t, r1, surp, obs, act_prev, num_samples=2, noise=noise.clone(), delta_w=dw0, use_mpc=False)
            r1_out = self.policy.act_with_mpc(self.wm, z_t, r1, surp, obs, act_prev, num_samples=2, noise=noise.clone(), delta_w=dw1, use_mpc=False)
        self.assertGreater(float((r0["chunk"] - r1_out["chunk"]).abs().max().item()), 1e-4)

    # ------------------------------------------------------------------
    # R4 / A4: Reafference INV-4, SMC zero-leakage, Dual-branch Probe
    # ------------------------------------------------------------------
    def test_a4_reaff_inv4_smc_zero_leakage_and_dual_branch_probe(self) -> None:
        # 1. REAFF_CHANNELS must strictly exclude binary contacts [16:18], food [20:22], terrain [22:28]
        for forbidden in (16, 17, 20, 21, 22, 23, 24, 25, 26, 27):
            self.assertNotIn(forbidden, REAFF_CHANNELS)
        self.assertEqual(len(REAFF_CHANNELS), 18)

        # 2. Attaching ReafferenceDecoder must not alter M6 state_dict or SHA-256 (INV-4)
        sha_before = _model_sha256(self.wm)
        keys_before = set(self.wm.state_dict().keys())
        dec = ReafferenceDecoder()
        self.wm.attach_reaff_decoder(dec)
        self.assertEqual(_model_sha256(self.wm), sha_before)
        self.assertEqual(set(self.wm.state_dict().keys()), keys_before)

        # PyTorch vs NumPy exafference parity
        z_pred = torch.randn(16)
        obs = torch.randn(28)
        e_pt = dec.compute_exafference(z_pred, obs)["e_exaff"].detach().numpy()
        e_np = dec.exafference_np(z_pred.numpy(), obs.numpy())
        np.testing.assert_allclose(e_np, e_pt, atol=1e-5)
        self.wm.attach_reaff_decoder(None)

        # 3. SMC zero-leakage: identical airborne obs sequence -> bit-identical SMC outputs
        smc_a = PhysicsSMCObserver(self.spec)
        smc_b = PhysicsSMCObserver(self.spec)
        w_std = PhysWorld(mode="obstacle_course", mutation="standard", seed=11, spec=self.spec)
        w_ice = PhysWorld(mode="obstacle_course", mutation="ice_floor", seed=11, spec=self.spec)
        obs0_s = w_std.get_obs().astype(np.float32)
        obs0_i = w_ice.get_obs().astype(np.float32)
        np.testing.assert_array_equal(obs0_s, obs0_i)
        smc_a.reset(obs0_s)
        smc_b.reset(obs0_i)
        act0 = np.zeros(4, dtype=np.float32)
        out_a = smc_a.observe(act0, obs0_s)
        out_b = smc_b.observe(act0, obs0_i)
        np.testing.assert_array_equal(out_a["smc_vec"], out_b["smc_vec"])

        # 4. SafeMicroProbeGate: both airborne dipole AND touchdown micro-shear cancel to zero net impulse
        gate = SafeMicroProbeGate(self.spec)
        obs_air = np.zeros(28, dtype=np.float32)
        obs_air[16] = 0.0  # airborne
        act_in = np.zeros(4, dtype=np.float32)
        a1, fired1 = gate.maybe_probe(obs_air, act_in, certainty=0.70)
        self.assertTrue(fired1, "Airborne probe should fire when clear and low torque")
        a2, fired2 = gate.maybe_probe(obs_air, act_in, certainty=0.70)
        self.assertTrue(fired2, "Airborne probe cancel step should fire immediately")
        np.testing.assert_allclose(a1[:2] + a2[:2], np.zeros(2), atol=1e-6)

        # Touchdown rising-edge tangential micro-shear branch
        gate.reset()
        obs_td = np.zeros(28, dtype=np.float32)
        obs_td[16] = 1.0  # rising edge 0 -> 1
        t1, tf1 = gate.maybe_probe(obs_td, act_in, certainty=0.65)
        self.assertTrue(tf1, "Touchdown rising-edge micro-shear probe should fire when certainty < 0.78")
        t2, tf2 = gate.maybe_probe(obs_td, act_in, certainty=0.65)
        self.assertTrue(tf2, "Touchdown probe cancel step should fire immediately")
        np.testing.assert_allclose(t1[:2] + t2[:2], np.zeros(2), atol=1e-6)

    # ------------------------------------------------------------------
    # R5 / A5: GL(r) gauge invariance PBT & Bimodal Diffusion vs MSE
    # ------------------------------------------------------------------
    def test_a5_glr_gauge_invariance_pbt_and_bimodal_diffusion(self) -> None:
        bank = SparseTernaryGearBank(GearDiffusionConfig())
        rng = np.random.default_rng(999)
        A1 = rng.normal(0.0, 0.3, (48, 2)).astype(np.float64)
        B1 = rng.normal(0.0, 0.3, (2, 48)).astype(np.float64)
        A2 = rng.normal(0.0, 0.3, (48, 2)).astype(np.float64)
        B2 = rng.normal(0.0, 0.3, (2, 48)).astype(np.float64)
        Af = rng.normal(0.0, 0.3, (80, 2)).astype(np.float64)
        Bf = rng.normal(0.0, 0.3, (2, 80)).astype(np.float64)
        base_proj = bank.project_w_fast_ab((A1, B1), (A2, B2), (Af, Bf))

        for _ in range(20):
            Q = rng.normal(0.0, 1.0, (2, 2))
            while abs(np.linalg.det(Q)) < 0.25:
                Q = rng.normal(0.0, 1.0, (2, 2))
            Q_inv = np.linalg.inv(Q)
            rot_proj = bank.project_w_fast_ab(
                (A1 @ Q, Q_inv @ B1),
                (A2 @ Q, Q_inv @ B2),
                (Af @ Q, Q_inv @ Bf),
            )
            max_diff = float(np.max(np.abs(base_proj - rot_proj)))
            self.assertLess(max_diff, 1e-4, f"GL(r) gauge invariance broken: {max_diff}")

        # Bimodal synthesis test: Diffusion vs MSE under identical context -> +m / -m
        cfg = GearDiffusionConfig()
        diff_m = LatentGearDiffusion(cfg)
        mse_m = MSEGearSmith(cfg)
        ctx = torch.ones((64, cfg.ctx_dim), dtype=torch.float32) * 0.5
        c_pos = torch.from_numpy(make_code_from_slot((52, 53), (1, 1)).astype(np.float32))
        c_neg = torch.from_numpy(make_code_from_slot((52, 53), (-1, -1)).astype(np.float32))
        y_code = torch.stack([c_pos if i % 2 == 0 else c_neg for i in range(64)], dim=0)
        y_ord = torch.zeros(64)
        y_gain = torch.ones(64)

        opt_d = torch.optim.AdamW(diff_m.parameters(), lr=8e-3)
        opt_m = torch.optim.AdamW(mse_m.parameters(), lr=8e-3)
        gen = torch.Generator().manual_seed(42)
        for _ in range(120):
            ld, _ = diff_m.compute_loss(ctx, y_code, y_ord, y_gain, generator=gen)
            opt_d.zero_grad(); ld.backward(); opt_d.step()
            lm, _ = mse_m.compute_loss(ctx, y_code, y_ord, y_gain)
            opt_m.zero_grad(); lm.backward(); opt_m.step()

        diff_m.eval()
        mse_m.eval()
        ctx_np = np.ones(cfg.ctx_dim, dtype=np.float32) * 0.5
        d_out = diff_m.sample_np(ctx_np, num_samples=16, noise_np=rng.normal(0.0, 1.0, (16, 64)).astype(np.float32))
        m_out = mse_m.sample_np(ctx_np, num_samples=1)
        # MSE averages +1 and -1 -> collapses to ~0 on slots (52, 53)
        self.assertLess(float(np.abs(m_out["continuous"][0, 52])), 0.25)
        # Diffusion generates nonzero magnitudes on (52, 53)
        self.assertGreater(float(np.mean(np.abs(d_out["continuous"][:, 52]))), 0.35)

    # ------------------------------------------------------------------
    # R6 / A6: Episode Telemetry Logger Schema & JSONL Persistence
    # ------------------------------------------------------------------
    def test_a6_episode_telemetry_schema_and_jsonl_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_file = pathlib.Path(td) / "m8_telemetry.jsonl"
            logger = EpisodeTelemetryLogger(log_path=log_file)
            code = make_code_from_slot((2, 34), (1, 1))
            pkt = pack_gear_packet_v1(code, origin_mutation="ice_floor", generation=1)
            rec = logger.record_episode(
                episode_id=0,
                mutation="ice_floor",
                smc_summary={"g_obs": 9.81, "mu_obs": 0.08, "alpha_f": 1.0, "alpha_r": 1.0, "rho_swap": 0.0},
                exaff_summary={"exaff_z_mean": 1.2, "exaff_z_peak": 4.8},
                m_star_26bit=pkt["m_star_26bit"],
                packet=pkt["packet"],
                early_late_ratios=[0.6, 0.4],
                sync_entropies=[1.1, 1.3],
                flow_fan_variances=[0.25, 0.35],
            )
            self.assertEqual(rec.active_26bit_m_star, pkt["m_star_26bit"])
            self.assertIn("sync_entropy", rec.interoceptive_telemetry)
            self.assertIn("flow_fan_variance", rec.interoceptive_telemetry)
            lines = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            parsed = json.loads(lines[0])
            self.assertEqual(parsed["packet"], pkt["packet"])
            self.assertAlmostEqual(parsed["early_late_tick_ratio"], 0.5, places=5)

    # ------------------------------------------------------------------
    # R7 / INV-4: Frozen SHA-256 invariance & sleep_reset exact zero
    # ------------------------------------------------------------------
    def test_inv4_frozen_sha256_and_sleep_reset_exact_zero(self) -> None:
        wm_sha0 = _model_sha256(self.wm)
        pol_sha0 = _model_sha256(self.policy)
        adapter = OnlineAwakeAdapter()
        obs0 = np.zeros(28, dtype=np.float32)
        obs1 = obs0.copy()
        obs1[1] = 0.5
        obs1[0] = 0.65
        obs1[4] = 1.0
        adapter.update_surprise(4.5, 4.0)
        for _ in range(12):
            a_b = np.zeros(4, dtype=np.float32)
            a_e = adapter.modulate_action(a_b)
            adapter.observe_outcome(obs0, obs1, a_b, a_e)
        self.assertGreaterEqual(adapter.fast_norm(), 0.0)
        adapter.sleep_reset()
        self.assertEqual(adapter.fast_norm(), 0.0)
        self.assertFalse(adapter.state.active)
        self.assertEqual(_model_sha256(self.wm), wm_sha0)
        self.assertEqual(_model_sha256(self.policy), pol_sha0)

    # ------------------------------------------------------------------
    # R8: StreetPass Breeding produces valid packet & obeys strict promotion
    # ------------------------------------------------------------------
    def test_streetpass_breeding_valid_child_packet_and_gen_increment(self) -> None:
        trainer = EmbodiedSleepTrainer(self.wm, self.policy, spec=self.spec, seed=42)
        p_a = pack_gear_packet_v1(make_code_from_slot((2, 7), (1, 1)), origin_mutation="limb_weakened", generation=2)["packet"]
        p_b = pack_gear_packet_v1(make_code_from_slot((36, 45), (1, -1)), origin_mutation="ice_floor", generation=4)["packet"]
        res = trainer.audition_streetpass_breeding(p_a, p_b, eval_mutation="ice_floor", seed=42, steps=40)
        child_pkt = res["child"]["packet"]
        unpacked = unpack_gear_packet_v1(child_pkt)
        self.assertLessEqual(int(np.count_nonzero(unpacked["code"])), PACKET_MAX_ACTIVE)
        self.assertIn("adopted_child", res)
        self.assertIn("selected_source", res)
        self.assertIn("best_child_candidate", res)
        if res["adopted_child"]:
            self.assertEqual(res["selected_source"], "child")
            self.assertEqual(unpacked["generation"], 5)
        else:
            expected_gen = 4 if res["selected_source"] == "guest" else 2
            self.assertEqual(unpacked["generation"], expected_gen)

    # ------------------------------------------------------------------
    # P2-R3a: Elite preservation when child candidates do not beat parents
    # ------------------------------------------------------------------
    def test_streetpass_breeding_elite_preservation_when_child_underperforms(self) -> None:
        from unittest.mock import patch

        trainer = EmbodiedSleepTrainer(self.wm, self.policy, spec=self.spec, seed=42)
        code_a = make_code_from_slot((2, 7), (1, 1))
        code_b = make_code_from_slot((36, 45), (1, -1))
        p_a = pack_gear_packet_v1(code_a, order_flag=0, gain_bit=1, origin_mutation="limb_weakened", generation=2)["packet"]
        p_b = pack_gear_packet_v1(code_b, order_flag=1, gain_bit=0, origin_mutation="ice_floor", generation=4)["packet"]

        # Scores: parent=0.20, guest=1.35 (elite), all children <= 1.35 (including exact tie 1.35)
        mock_scores = [0.20, 1.35, 0.50, 1.35, -0.10, 0.80]
        call_idx = {"i": 0}

        def fake_eval(*args, **kwargs):
            s = mock_scores[call_idx["i"]]
            call_idx["i"] += 1
            return {"x": s, "upright_rate": 1.0, "tipped": False, "score": s, "peak_surprise": 1.0}

        with patch("haguruma.agent.embodied_sleep.evaluate_m8_closed_loop", side_effect=fake_eval):
            res = trainer.audition_streetpass_breeding(p_a, p_b, eval_mutation="ice_floor+limb_weakened", seed=42, steps=20)

        self.assertFalse(res["adopted_child"])
        self.assertEqual(res["selected_source"], "guest")
        self.assertEqual(res["child"]["generation"], 4)
        self.assertEqual(res["child"]["packet"], p_b)
        self.assertAlmostEqual(res["child"]["score"], 1.35, places=4)
        self.assertAlmostEqual(res["best_child_candidate"]["score"], 1.35, places=4)
        unpacked = unpack_gear_packet_v1(res["child"]["packet"])
        np.testing.assert_array_equal(unpacked["code"], code_b)
        self.assertEqual(unpacked["order_flag"], 1)
        self.assertEqual(unpacked["gain_bit"], 0)
        self.assertEqual(unpacked["generation"], 4)

    # ------------------------------------------------------------------
    # P2-R3b: Strict child adoption & generation promotion when child beats both
    # ------------------------------------------------------------------
    def test_streetpass_breeding_adopts_child_and_promotes_generation_when_strictly_better(self) -> None:
        from unittest.mock import patch

        trainer = EmbodiedSleepTrainer(self.wm, self.policy, spec=self.spec, seed=42)
        code_a = make_code_from_slot((2, 7), (1, 1))
        code_b = make_code_from_slot((36, 45), (1, -1))
        p_a = pack_gear_packet_v1(code_a, order_flag=0, gain_bit=1, origin_mutation="limb_weakened", generation=2)["packet"]
        p_b = pack_gear_packet_v1(code_b, order_flag=0, gain_bit=1, origin_mutation="ice_floor", generation=4)["packet"]

        # Scores: parent=0.20, guest=1.35, crossover=1.80 (strictly > 1.35), diff_muts lower
        mock_scores = [0.20, 1.35, 1.80, 0.90, 1.10, 0.40]
        call_idx = {"i": 0}

        def fake_eval(*args, **kwargs):
            s = mock_scores[call_idx["i"]]
            call_idx["i"] += 1
            return {"x": s, "upright_rate": 1.0, "tipped": False, "score": s, "peak_surprise": 1.0}

        with patch("haguruma.agent.embodied_sleep.evaluate_m8_closed_loop", side_effect=fake_eval):
            res = trainer.audition_streetpass_breeding(p_a, p_b, eval_mutation="ice_floor+limb_weakened", seed=42, steps=20)

        self.assertTrue(res["adopted_child"])
        self.assertEqual(res["selected_source"], "child")
        self.assertEqual(res["child"]["generation"], 5)
        self.assertEqual(res["child"]["label"], "crossover")
        self.assertAlmostEqual(res["child"]["score"], 1.80, places=4)
        self.assertTrue(res["improved_over_parent"])
        unpacked = unpack_gear_packet_v1(res["child"]["packet"])
        self.assertEqual(unpacked["generation"], 5)
        np.testing.assert_array_equal(unpacked["code"], compose_gear_codes(code_a, code_b))


if __name__ == "__main__":
    unittest.main()
