"""P2-R2 Diagnostic Audit: Quantitative root-cause analysis of M8 StreetPass breeding
on `ice_floor+limb_weakened` using the frozen checkpoint `out/checkpoints/embodied_m8_seed42.pt`.

Strictly READ-ONLY on all checkpoints (verifies SHA-256 immutability before and after).
Writes structured ablation & diagnosis JSON to `out/M8_breeding_audit.json`.

Usage:
    python scripts/audit_m8_breeding.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from haguruma.agent.embodied_adapt import unpack_gear_packet_v1  # noqa: E402
from haguruma.agent.embodied_sleep import (  # noqa: E402
    EmbodiedSleepTrainer,
    compose_gear_codes,
    evaluate_m8_closed_loop,
)
from haguruma.models.embodied_ctm import load_checkpoint as load_embodied_checkpoint  # noqa: E402
from haguruma.models.latent_world import load_checkpoint as load_world_checkpoint  # noqa: E402
from haguruma.phys_env import load_spec  # noqa: E402


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _active_slots(code: np.ndarray) -> list[dict[str, int]]:
    arr = np.asarray(code, dtype=np.int8).reshape(64)
    return [{"idx": int(i), "sign": int(arr[i]), "group": 0 if i < 32 else 1} for i in np.flatnonzero(arr != 0)]


def _eval_variant(
    trainer: EmbodiedSleepTrainer,
    label: str,
    code: np.ndarray | None,
    *,
    order_flag: int = 0,
    gain_bit: int = 1,
    eval_mutation: str = "ice_floor+limb_weakened",
    seed: int = 42,
    steps: int = 180,
) -> dict[str, Any]:
    dw = None if code is None else trainer.gear_bank.build_delta_w_from_code(
        code, order_flag=order_flag, gain_bit=gain_bit
    )
    ev = evaluate_m8_closed_loop(
        trainer.policy,
        trainer.wm,
        eval_mutation,
        spec=trainer.spec,
        delta_w=dw,
        steps=steps,
        seed=seed,
        use_mpc=True,
    )
    return {
        "label": label,
        "active_gears": [] if code is None else _active_slots(code),
        "order_flag": int(order_flag),
        "gain_bit": int(gain_bit),
        "x": round(float(ev["x"]), 4),
        "upright_rate": round(float(ev["upright_rate"]), 4),
        "tipped": bool(ev["tipped"]),
        "score": round(float(ev["score"]), 4),
        "peak_surprise": round(float(ev["peak_surprise"]), 4),
    }


def main() -> None:
    ckpt_dir = REPO_ROOT / "out" / "checkpoints"
    m8_ckpt = ckpt_dir / "embodied_m8_seed42.pt"
    wm_ckpt = ckpt_dir / "latent_world_seed42.pt"
    pol_ckpt = ckpt_dir / "embodied_policy_seed42.pt"
    out_path = REPO_ROOT / "out" / "M8_breeding_audit.json"

    m8_sha_before = _file_sha256(m8_ckpt)
    spec = load_spec()
    wm, _ = load_world_checkpoint(wm_ckpt)
    wm.eval()
    policy, _mse, _meta = load_embodied_checkpoint(pol_ckpt)
    policy.eval()

    trainer = EmbodiedSleepTrainer(wm, policy, spec=spec, seed=42)
    trainer.load_m8_state_dict(m8_ckpt)

    eval_mutation = "ice_floor+limb_weakened"
    seed = 42
    steps = 180

    # Locate ice_floor and limb_weakened presets from the loaded M8 checkpoint
    by_origin = {p["origin_name"]: p for p in trainer.preset_travelers}
    parent_preset = by_origin["ice_floor"]
    guest_preset = by_origin["limb_weakened"]
    pa = unpack_gear_packet_v1(parent_preset["packet"])
    pb = unpack_gear_packet_v1(guest_preset["packet"])

    c_parent = pa["code"].astype(np.int8)
    c_guest = pb["code"].astype(np.int8)
    c_cross = compose_gear_codes(c_parent, c_guest)

    # 1. Collision & k<=4 truncation analysis
    raw_sum = c_parent.astype(np.int16) + c_guest.astype(np.int16)
    nz_parent = set(int(i) for i in np.flatnonzero(c_parent != 0))
    nz_guest = set(int(i) for i in np.flatnonzero(c_guest != 0))
    nz_union = nz_parent | nz_guest
    nz_cross = set(int(i) for i in np.flatnonzero(c_cross != 0))
    cancelled_slots = sorted(i for i in (nz_parent & nz_guest) if raw_sum[i] == 0)
    overlapping_same_sign = sorted(i for i in (nz_parent & nz_guest) if raw_sum[i] != 0)
    truncated_slots = sorted(i for i in nz_union if i not in nz_cross and i not in cancelled_slots)

    collision_analysis = {
        "parent_active_gears": _active_slots(c_parent),
        "guest_active_gears": _active_slots(c_guest),
        "crossover_active_gears": _active_slots(c_cross),
        "parent_k": len(nz_parent),
        "guest_k": len(nz_guest),
        "union_k": len(nz_union),
        "crossover_k": len(nz_cross),
        "cancelled_slots": cancelled_slots,
        "overlapping_same_sign_slots": overlapping_same_sign,
        "truncated_by_k4_cap_slots": truncated_slots,
        "has_group_collision_or_truncation": bool(cancelled_slots or truncated_slots),
    }

    # 2. Full strict-audition run (with P2-R1 elite preservation)
    strict_audition = trainer.audition_streetpass_breeding(
        parent_preset["packet"],
        guest_preset["packet"],
        eval_mutation=eval_mutation,
        seed=seed,
        steps=steps,
    )

    # 3. Ablation matrix: no_gear, parent, guest, crossover x (order_flag in {0,1}) x (gain_bit in {0,1}),
    #    plus diffusion mutation candidates with gain/order ablations
    ablations: list[dict[str, Any]] = [
        _eval_variant(trainer, "no_gear", None, eval_mutation=eval_mutation, seed=seed, steps=steps),
        _eval_variant(
            trainer,
            "parent_ice_floor",
            c_parent,
            order_flag=pa["order_flag"],
            gain_bit=pa["gain_bit"],
            eval_mutation=eval_mutation,
            seed=seed,
            steps=steps,
        ),
        _eval_variant(
            trainer,
            "guest_limb_weakened",
            c_guest,
            order_flag=pb["order_flag"],
            gain_bit=pb["gain_bit"],
            eval_mutation=eval_mutation,
            seed=seed,
            steps=steps,
        ),
    ]

    crossover_grid: dict[str, dict[str, Any]] = {}
    for ord_f in (0, 1):
        for g_b in (0, 1):
            key = f"crossover_ord{ord_f}_gain{g_b}"
            res = _eval_variant(
                trainer,
                key,
                c_cross,
                order_flag=ord_f,
                gain_bit=g_b,
                eval_mutation=eval_mutation,
                seed=seed,
                steps=steps,
            )
            ablations.append(res)
            crossover_grid[key] = res

    # Reconstruct exact diffusion candidates from audition_streetpass_breeding (same rng seed)
    rng = np.random.default_rng(seed)
    ctx_in = np.zeros(trainer.cfg.ctx_in_dim, dtype=np.float32)
    ctx_in[9:] = c_cross.astype(np.float32)
    ctx_np = trainer.ctx_encoder.encode_np(ctx_in)
    diff_res = trainer.gear_diffusion.sample_np(
        ctx_np, num_samples=3, noise_np=rng.normal(0.0, 1.0, (3, 64)).astype(np.float32)
    )
    diff_candidates: list[dict[str, Any]] = []
    for i, dc in enumerate(diff_res["codes"]):
        comp = compose_gear_codes(c_cross, dc)
        # Check which parent/guest slots were dropped by composing c_cross + dc under k<=4
        comp_nz = set(int(j) for j in np.flatnonzero(comp != 0))
        dropped_from_cross = sorted(j for j in nz_cross if j not in comp_nz)
        ev_def = _eval_variant(
            trainer,
            f"diff_mut_{i}_default",
            comp,
            order_flag=int(diff_res["order_flag"]),
            gain_bit=int(diff_res["gain_bit"]),
            eval_mutation=eval_mutation,
            seed=seed,
            steps=steps,
        )
        ev_g0 = _eval_variant(
            trainer,
            f"diff_mut_{i}_gain0",
            comp,
            order_flag=int(diff_res["order_flag"]),
            gain_bit=0,
            eval_mutation=eval_mutation,
            seed=seed,
            steps=steps,
        )
        ev_flip_ord = _eval_variant(
            trainer,
            f"diff_mut_{i}_ord{1 - int(diff_res['order_flag'])}",
            comp,
            order_flag=1 - int(diff_res["order_flag"]),
            gain_bit=int(diff_res["gain_bit"]),
            eval_mutation=eval_mutation,
            seed=seed,
            steps=steps,
        )
        diff_candidates.append(
            {
                "index": i,
                "raw_diff_active_gears": _active_slots(dc),
                "composed_active_gears": _active_slots(comp),
                "dropped_from_crossover_slots": dropped_from_cross,
                "default": ev_def,
                "gain0": ev_g0,
                "flipped_order": ev_flip_ord,
            }
        )

    # Quantitative factor deltas on crossover
    gain_delta_ord0 = round(crossover_grid["crossover_ord0_gain0"]["score"] - crossover_grid["crossover_ord0_gain1"]["score"], 4)
    gain_delta_ord1 = round(crossover_grid["crossover_ord1_gain0"]["score"] - crossover_grid["crossover_ord1_gain1"]["score"], 4)
    order_delta_g1 = round(crossover_grid["crossover_ord1_gain1"]["score"] - crossover_grid["crossover_ord0_gain1"]["score"], 4)
    order_delta_g0 = round(crossover_grid["crossover_ord1_gain0"]["score"] - crossover_grid["crossover_ord0_gain0"]["score"], 4)

    elite_score = max(strict_audition["parent"]["score"], strict_audition["guest"]["score"])
    best_cross = max(crossover_grid.values(), key=lambda r: r["score"])
    causes: list[str] = []
    if collision_analysis["has_group_collision_or_truncation"] or any(d["dropped_from_crossover_slots"] for d in diff_candidates):
        causes.append("k<=4_slot_truncation_or_collision")
    if max(gain_delta_ord0, gain_delta_ord1) > 0.15:
        causes.append("excessive_gain_bit_1")
    if max(abs(order_delta_g1), abs(order_delta_g0)) > 0.15:
        causes.append("non_commutative_order_flag_sensitivity")
    if best_cross["score"] < elite_score:
        causes.append("destructive_gear_interference_on_composite_mutation")

    m8_sha_after = _file_sha256(m8_ckpt)
    assert m8_sha_before == m8_sha_after, "FATAL: M8 checkpoint SHA-256 changed!"

    report = {
        "schema_version": "m8_breeding_audit_v1",
        "checkpoint": str(m8_ckpt.relative_to(REPO_ROOT)).replace("\\", "/"),
        "checkpoint_sha256": m8_sha_after,
        "checkpoint_immutable": m8_sha_before == m8_sha_after,
        "eval_mutation": eval_mutation,
        "seed": seed,
        "steps": steps,
        "parent_preset": parent_preset,
        "guest_preset": guest_preset,
        "strict_audition_result": strict_audition,
        "collision_and_truncation_analysis": collision_analysis,
        "ablations": ablations,
        "crossover_grid": crossover_grid,
        "diffusion_candidates": diff_candidates,
        "factor_deltas": {
            "gain0_minus_gain1_at_ord0": gain_delta_ord0,
            "gain0_minus_gain1_at_ord1": gain_delta_ord1,
            "ord1_minus_ord0_at_gain1": order_delta_g1,
            "ord1_minus_ord0_at_gain0": order_delta_g0,
            "elite_parent_score": elite_score,
            "best_crossover_variant": best_cross["label"],
            "best_crossover_score": best_cross["score"],
        },
        "root_cause_summary": {
            "identified_factors": causes,
            "elite_preservation_prevented_regression": not strict_audition["adopted_child"],
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M8 Breeding Audit] Wrote {out_path} (checkpoint SHA-256 unchanged: {m8_sha_after[:16]}...)")
    print(f"  Parent ({parent_preset['origin_name']}): score={strict_audition['parent']['score']}")
    print(f"  Guest  ({guest_preset['origin_name']}): score={strict_audition['guest']['score']}")
    print(f"  Best child candidate: score={strict_audition['best_child_candidate']['score']} ({strict_audition['best_child_candidate']['label']})")
    print(f"  Adopted child: {strict_audition['adopted_child']} | selected_source={strict_audition['selected_source']} | gen={strict_audition['child']['generation']}")
    print(f"  Crossover grid: " + ", ".join(f"{k}={v['score']}" for k, v in crossover_grid.items()))
    print(f"  Identified factors: {causes}")


if __name__ == "__main__":
    main()
