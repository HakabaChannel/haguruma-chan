"""Depth generalization evaluator, collapse curve & M1 latent-walk GIF visualizer (T-M0-02 -> T-M1-01).

Verification commands:
    T-M0-02: python scripts/eval_depth.py --model baseline
    T-M1-01: python scripts/eval_depth.py --model recurrent --ticks 4,8,16,24
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Protocol, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import torch

from haguruma.env.executor import CompiledTask, GearLangExecutor
from haguruma.env.gearlang import (
    L_OUT,
    MAX_SEQ_LEN,
    PAD_ID,
    SCHEMA_VERSION,
    TOKENIZER,
    TRAIN_MAX_SEQ_LEN,
    TaskType,
    VOCAB_SHA256,
    VOCAB_SIZE,
    parse_tokens,
)
from haguruma.env.generator import (
    GeneratedSample,
    GeneratorTaskType,
    TRAIN_DEPTHS,
    generate_dataset,
)
from haguruma.models.baseline_onepass import (
    BaselineOnePassModel,
    build_stretched_positions,
)
from haguruma.models.recurrent_core import RecurrentCoreModel


EVAL_BENCHMARK_SEED = 20261212
DEFAULT_DEPTHS: tuple[int, ...] = tuple(range(3, 17))
DOMAINS: tuple[GeneratorTaskType, ...] = (
    "code_grid_stack",
    "logic_chain",
    "logic_reductio",
)
CHANCE_LEVELS: dict[str, float] = {
    "code_grid_stack": 1.0 / (8 * 8 * 4 * 16),  # 1/4096 = 0.000244140625
    "logic_chain": 0.5,
    "logic_reductio": 0.5,
}
ERROR_CODES: tuple[str, ...] = (
    "OK",
    "WRONG_STATE",
    "WALL_COLLISION",
    "LOGIC_CONTRADICTION",
    "SYNTAX_ERR",
)

DOMAIN_COLORS: dict[str, str] = {
    "code_grid_stack": "#0072B2",
    "logic_chain": "#D55E00",
    "logic_reductio": "#009E73",
}
DOMAIN_LABELS: dict[str, str] = {
    "code_grid_stack": "code_grid_stack (4-slot)",
    "logic_chain": "logic_chain (2-class)",
    "logic_reductio": "logic_reductio (2-class)",
}


class DepthEvalAdapter(Protocol):
    """Unified interface enabling eval_depth.py to score M0 baseline & M1 recurrent."""

    model_name: str
    supports_executor_feedback: bool

    def metadata(self) -> dict[str, Any]: ...

    def predict_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ticks: list[int],
        position_ids: torch.Tensor | None = None,
    ) -> dict[int, torch.Tensor]: ...


class BaselineOnePassAdapter:
    """Adapter wrapping BaselineOnePassModel (fixed T=1)."""

    model_name = "baseline"
    supports_executor_feedback = False

    def __init__(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Baseline checkpoint not found at {checkpoint_path}. "
                "Run `python scripts/train_baseline.py --seed 42` first."
            )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        ckpt_vocab = payload.get("vocab_sha256")
        if ckpt_vocab is not None and ckpt_vocab != VOCAB_SHA256:
            raise ValueError(
                f"Vocabulary SHA-256 mismatch: ckpt={ckpt_vocab[:12]} vs env={VOCAB_SHA256[:12]}"
            )
        self.checkpoint_path = checkpoint_path
        self.payload = payload
        self.model = BaselineOnePassModel.from_checkpoint(payload, map_location="cpu")
        self.model.eval()

    def metadata(self) -> dict[str, Any]:
        cfg = self.model.config
        return {
            "name": self.model_name,
            "model_type": cfg.model_type,
            "checkpoint_path": str(self.checkpoint_path),
            "param_count": self.model.count_parameters(),
            "param_breakdown": self.model.parameter_breakdown(),
            "pos_encoding": f"rope(base={cfg.rope_base},clause_jitter={cfg.pos_jitter_prob})",
            "max_train_len": TRAIN_MAX_SEQ_LEN,
            "train_depths": list(TRAIN_DEPTHS),
            "seed": self.payload.get("train_config", {}).get("seed"),
        }

    @torch.inference_mode()
    def predict_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ticks: list[int],
        position_ids: torch.Tensor | None = None,
    ) -> dict[int, torch.Tensor]:
        if ticks != [1]:
            raise ValueError(f"Baseline 1-pass model only supports ticks=[1], got {ticks}")
        logits = self.model(input_ids, attention_mask, position_ids=position_ids)
        return {1: logits}


class RecurrentCoreAdapter:
    """Adapter wrapping M1 RecurrentCoreModel (variable thinking ticks T=1..N)."""

    model_name = "recurrent"
    supports_executor_feedback = False

    def __init__(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Recurrent checkpoint not found at {checkpoint_path}. "
                "Run `python scripts/train_recurrent.py --seed 42` first."
            )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        ckpt_vocab = payload.get("vocab_sha256")
        if ckpt_vocab is not None and ckpt_vocab != VOCAB_SHA256:
            raise ValueError(
                f"Vocabulary SHA-256 mismatch: ckpt={ckpt_vocab[:12]} vs env={VOCAB_SHA256[:12]}"
            )
        self.checkpoint_path = checkpoint_path
        self.payload = payload
        self.model = RecurrentCoreModel.from_checkpoint(payload, map_location="cpu")
        self.model.eval()

    def metadata(self) -> dict[str, Any]:
        cfg = self.model.config
        train_cfg = self.payload.get("train_config", {})
        return {
            "name": self.model_name,
            "model_type": cfg.model_type,
            "checkpoint_path": str(self.checkpoint_path),
            "param_count": self.model.count_parameters(),
            "param_breakdown": self.model.parameter_breakdown(),
            "pos_encoding": f"rope(base={cfg.rope_base},clause_jitter={cfg.pos_jitter_prob})",
            "max_train_len": TRAIN_MAX_SEQ_LEN,
            "train_depths": list(TRAIN_DEPTHS),
            "train_t_range": [train_cfg.get("t_min"), train_cfg.get("t_max")],
            "bptt_steps": train_cfg.get("bptt_steps"),
            "seed": train_cfg.get("seed"),
        }

    @torch.inference_mode()
    def predict_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ticks: list[int],
        position_ids: torch.Tensor | None = None,
    ) -> dict[int, torch.Tensor]:
        if not ticks or min(ticks) < 1:
            raise ValueError(f"RecurrentCoreModel requires ticks >= 1, got {ticks}")
        max_t = max(ticks)
        out = self.model(
            input_ids,
            attention_mask,
            n_ticks=max_t,
            position_ids=position_ids,
            capture_ticks=ticks,
            return_aux=True,
            collect_trajectory=False,
        )
        return {int(t): out.aux["logits_by_tick"][int(t)] for t in ticks}

    @torch.inference_mode()
    def extract_latent_walk(
        self,
        items: Sequence["EvalItem"],
        *,
        n_ticks: int,
        executor: GearLangExecutor,
        batch_size: int = 64,
    ) -> dict[str, Any]:
        """Extract continuous latent trajectories (N, T, D), norms, deltas, and observer correctness."""
        trajs: list[np.ndarray] = []
        norms: list[np.ndarray] = []
        deltas: list[np.ndarray] = []
        gates: list[np.ndarray] = []
        ok_matrix: list[list[bool]] = []
        slot_acc_matrix: list[list[float]] = []
        target_conf: list[list[float]] = []

        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            input_ids, mask = _collate_eval_items(chunk)
            out = self.model(input_ids, mask, n_ticks=n_ticks, return_aux=True)
            h_traj = out.aux["h_trajectory"]  # (B, T, D)
            probed_logits = self.model.probe_trajectory_logits(h_traj)  # (B, T, L_OUT, V)
            probs = torch.softmax(probed_logits, dim=-1)
            preds = probed_logits.argmax(dim=-1)  # (B, T, L_OUT)

            trajs.append(h_traj.cpu().numpy())
            norms.append(out.aux["h_norms"].cpu().numpy())
            deltas.append(out.aux["step_deltas"].cpu().numpy())
            gates.append(out.aux["gate_means"].cpu().numpy())

            for i, it in enumerate(chunk):
                active_slots = [s_i for s_i, f in enumerate(it.target_mask) if f]
                row_ok: list[bool] = []
                row_slot: list[float] = []
                row_conf: list[float] = []
                for t_idx in range(n_ticks):
                    pred_ids = preds[i, t_idx].tolist()
                    row_ok.append(bool(executor.evaluate(it.compiled, pred_ids)["ok"]))
                    slot_hits = sum(1 for s_i in active_slots if int(pred_ids[s_i]) == int(it.target_ids[s_i]))
                    row_slot.append(slot_hits / max(1, len(active_slots)))
                    slot_ps = [float(probs[i, t_idx, s_i, it.target_ids[s_i]].item()) for s_i in active_slots]
                    row_conf.append(float(np.mean(slot_ps)) if slot_ps else 0.0)
                ok_matrix.append(row_ok)
                slot_acc_matrix.append(row_slot)
                target_conf.append(row_conf)

        return {
            "h_trajectory": np.concatenate(trajs, axis=0),  # (N, T, D)
            "h_norms": np.concatenate(norms, axis=0),  # (N, T)
            "step_deltas": np.concatenate(deltas, axis=0),  # (N, T)
            "gate_means": np.concatenate(gates, axis=0),  # (N, T)
            "ok_by_tick": np.asarray(ok_matrix, dtype=bool),  # (N, T)
            "slot_acc_by_tick": np.asarray(slot_acc_matrix, dtype=np.float32),  # (N, T)
            "target_conf_by_tick": np.asarray(target_conf, dtype=np.float32),  # (N, T)
            "depths": np.asarray([it.depth for it in items], dtype=int),
            "domains": [it.domain for it in items],
            "target_slot0": np.asarray([int(it.target_ids[0]) for it in items], dtype=int),
        }


MODEL_REGISTRY: dict[str, Callable[[Path], DepthEvalAdapter]] = {
    "baseline": BaselineOnePassAdapter,
    "recurrent": RecurrentCoreAdapter,
}


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def chance_adjusted_skill(acc: float, chance: float) -> float:
    return (acc - chance) / max(1e-12, 1.0 - chance)


class EvalItem:
    """Lightweight benchmark item paired with its compiled GearLang oracle."""

    __slots__ = (
        "sample_id",
        "domain",
        "depth",
        "prompt_ids",
        "prompt_len",
        "target_ids",
        "target_mask",
        "canonical_hash",
        "compiled",
    )

    def __init__(
        self,
        *,
        sample_id: str,
        domain: GeneratorTaskType,
        depth: int,
        prompt_ids: tuple[int, ...],
        target_ids: tuple[int, int, int, int],
        target_mask: tuple[bool, bool, bool, bool],
        canonical_hash: str,
        compiled: CompiledTask,
    ) -> None:
        self.sample_id = sample_id
        self.domain = domain
        self.depth = depth
        self.prompt_ids = prompt_ids
        self.prompt_len = len(prompt_ids)
        self.target_ids = target_ids
        self.target_mask = target_mask
        self.canonical_hash = canonical_hash
        self.compiled = compiled


def _eval_item_from_generated(s: GeneratedSample) -> EvalItem:
    return EvalItem(
        sample_id=s.sample_id,
        domain=s.gen_task_type,
        depth=int(s.encoded.true_depth),
        prompt_ids=tuple(int(x) for x in s.encoded.prompt_ids),
        target_ids=tuple(int(x) for x in s.encoded.target_ids),  # type: ignore[arg-type]
        target_mask=tuple(bool(x) for x in s.encoded.target_mask),  # type: ignore[arg-type]
        canonical_hash=s.encoded.canonical_hash,
        compiled=s.compiled,
    )


def build_or_load_benchmark(
    benchmark_path: Path,
    *,
    depths: Sequence[int],
    n_per_cell: int,
    seed: int,
    executor: GearLangExecutor,
) -> tuple[list[EvalItem], str]:
    """Load frozen JSONL benchmark if matching; otherwise generate and freeze it."""
    expected_total = len(depths) * len(DOMAINS) * n_per_cell

    if benchmark_path.exists():
        raw_bytes = benchmark_path.read_bytes()
        lines = [ln for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        if len(lines) == expected_total:
            items: list[EvalItem] = []
            valid_match = True
            for ln in lines:
                rec = json.loads(ln)
                if rec.get("schema_version") != SCHEMA_VERSION:
                    valid_match = False
                    break
                ep = parse_tokens(rec["prompt_text"], require_answer=False)
                compiled = executor.compile_task(ep, record_trace=False)
                items.append(
                    EvalItem(
                        sample_id=rec["sample_id"],
                        domain=rec["domain"],
                        depth=int(rec["depth"]),
                        prompt_ids=tuple(int(x) for x in rec["prompt_ids"]),
                        target_ids=tuple(int(x) for x in rec["target_ids"]),  # type: ignore[arg-type]
                        target_mask=tuple(bool(x) for x in rec["target_mask"]),  # type: ignore[arg-type]
                        canonical_hash=rec["canonical_hash"],
                        compiled=compiled,
                    )
                )
            if valid_match:
                return items, hashlib.sha256(raw_bytes).hexdigest()

    gen_order_domains: tuple[GeneratorTaskType, ...] = (
        "logic_chain",
        "logic_reductio",
        "code_grid_stack",
    )
    items = []
    seen: set[str] = set()
    serialized_lines: list[str] = []

    for d in depths:
        split_name = "test_id" if d in TRAIN_DEPTHS else "test_ood_depth"
        for domain in gen_order_domains:
            batch = generate_dataset(
                split=split_name,
                task_types=(domain,),
                depths=(d,),
                num_samples=n_per_cell,
                base_seed=seed,
                exclude_hashes=seen,
            )
            for s in batch:
                seen.add(s.encoded.canonical_hash)
                items.append(_eval_item_from_generated(s))
                serialized_lines.append(
                    json.dumps(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "sample_id": s.sample_id,
                            "domain": s.gen_task_type,
                            "depth": int(s.encoded.true_depth),
                            "prompt_text": s.prompt_text,
                            "prompt_ids": list(s.encoded.prompt_ids),
                            "target_ids": list(s.encoded.target_ids),
                            "target_mask": list(s.encoded.target_mask),
                            "canonical_hash": s.encoded.canonical_hash,
                        }
                    )
                )

    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    blob = ("\n".join(serialized_lines) + "\n").encode("utf-8")
    benchmark_path.write_bytes(blob)
    return items, hashlib.sha256(blob).hexdigest()


def _build_slot_masks() -> dict[TaskType, torch.Tensor]:
    masks: dict[TaskType, torch.Tensor] = {}
    for tt in (TaskType.LOGIC, TaskType.CODE):
        m = torch.full((L_OUT, VOCAB_SIZE), float("-inf"))
        for slot_i, valid_ids in enumerate(TOKENIZER.slot_valid_ids(tt)):
            for vid in valid_ids:
                m[slot_i, vid] = 0.0
        masks[tt] = m
    return masks


def _collate_eval_items(items: Sequence[EvalItem]) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(items)
    max_len = max(it.prompt_len for it in items)
    padded_len = min(MAX_SEQ_LEN, ((max_len + 7) // 8) * 8)
    if padded_len < max_len:
        padded_len = ((max_len + 7) // 8) * 8
    input_ids = torch.full((bsz, padded_len), PAD_ID, dtype=torch.long)
    mask = torch.zeros((bsz, padded_len), dtype=torch.bool)
    for i, it in enumerate(items):
        input_ids[i, : it.prompt_len] = torch.tensor(it.prompt_ids, dtype=torch.long)
        mask[i, : it.prompt_len] = True
    return input_ids, mask


def run_batched_predictions(
    adapter: DepthEvalAdapter,
    items: Sequence[EvalItem],
    *,
    ticks: list[int],
    batch_size: int,
    stretch_to_pos: int | None = None,
) -> dict[int, tuple[list[list[int]], list[list[int]]]]:
    """Run batched inference and return {tick: (raw_preds, constrained_preds)}."""
    slot_masks = _build_slot_masks()
    out_raw: dict[int, list[list[int]]] = {t: [] for t in ticks}
    out_con: dict[int, list[list[int]]] = {t: [] for t in ticks}

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        input_ids, mask = _collate_eval_items(chunk)
        pos_ids = (
            build_stretched_positions(input_ids, mask, target_max_pos=stretch_to_pos)
            if stretch_to_pos is not None
            else None
        )
        logits_by_tick = adapter.predict_logits(input_ids, mask, ticks, position_ids=pos_ids)

        for t in ticks:
            logits = logits_by_tick[t]
            out_raw[t].extend(logits.argmax(dim=-1).tolist())
            for i, it in enumerate(chunk):
                tt = TaskType.CODE if it.domain == "code_grid_stack" else TaskType.LOGIC
                m_logits = logits[i] + slot_masks[tt]
                out_con[t].append(m_logits.argmax(dim=-1).tolist())

    return {t: (out_raw[t], out_con[t]) for t in ticks}


def score_cell(
    items: Sequence[EvalItem],
    raw_preds: Sequence[Sequence[int]],
    con_preds: Sequence[Sequence[int]],
    executor: GearLangExecutor,
    *,
    domain: str,
    max_train_len: int = TRAIN_MAX_SEQ_LEN,
) -> dict[str, Any]:
    """Score one (domain, depth) cell strictly with GearLangExecutor.evaluate()."""
    n = len(items)
    chance = CHANCE_LEVELS[domain]

    def _agg(preds: Sequence[Sequence[int]], record_slots: bool) -> dict[str, Any]:
        err_counts = {k: 0 for k in ERROR_CODES}
        surprises: list[float] = []
        slot_hits = [0, 0, 0, 0]
        matched_slots_sum = 0
        ok_flags: list[bool] = []

        for it, pred in zip(items, preds):
            res = executor.evaluate(it.compiled, list(pred))
            is_ok = bool(res["ok"])
            ok_flags.append(is_ok)
            code = "OK" if is_ok else (res["error_code"] or "WRONG_STATE")
            err_counts[code] = err_counts.get(code, 0) + 1
            surprises.append(float(res["surprise"]))
            if record_slots:
                m_cnt = 0
                for s_idx in range(L_OUT):
                    if int(pred[s_idx]) == int(it.target_ids[s_idx]):
                        slot_hits[s_idx] += 1
                        m_cnt += 1
                matched_slots_sum += m_cnt

        k_ok = err_counts["OK"]
        acc = k_ok / max(1, n)
        ci_lo, ci_hi = wilson_ci95(k_ok, n)
        out: dict[str, Any] = {
            "acc": acc,
            "ci95": [ci_lo, ci_hi],
            "skill": chance_adjusted_skill(acc, chance),
            "mean_surprise": float(np.mean(surprises)) if surprises else 0.0,
            "p95_surprise": float(np.percentile(surprises, 95)) if surprises else 0.0,
            "error_counts": err_counts,
            "_ok_flags": ok_flags,
        }
        if record_slots and domain == "code_grid_stack":
            out["slot_acc"] = {
                "x": slot_hits[0] / max(1, n),
                "y": slot_hits[1] / max(1, n),
                "dir": slot_hits[2] / max(1, n),
                "r0": slot_hits[3] / max(1, n),
                "mean_slot_acc": matched_slots_sum / max(1, 4 * n),
                "mean_matched_slots": matched_slots_sum / max(1, n),
            }
        return out

    raw_s = _agg(raw_preds, record_slots=True)
    con_s = _agg(con_preds, record_slots=False)

    le_idx = [i for i, it in enumerate(items) if it.prompt_len <= max_train_len]
    gt_idx = [i for i, it in enumerate(items) if it.prompt_len > max_train_len]

    raw_ok = raw_s.pop("_ok_flags")
    con_ok = con_s.pop("_ok_flags")

    def _bucket(idxs: list[int]) -> dict[str, Any]:
        if not idxs:
            return {"n": 0, "raw_acc": None, "constrained_acc": None}
        r_acc = sum(raw_ok[i] for i in idxs) / len(idxs)
        c_acc = sum(con_ok[i] for i in idxs) / len(idxs)
        return {"n": len(idxs), "raw_acc": r_acc, "constrained_acc": c_acc}

    lens = [it.prompt_len for it in items]

    return {
        "n": n,
        "prompt_len_min": min(lens) if lens else 0,
        "prompt_len_max": max(lens) if lens else 0,
        "prompt_len_mean": float(np.mean(lens)) if lens else 0.0,
        "within_train_len_ratio": len(le_idx) / max(1, n),
        "raw": raw_s,
        "constrained": con_s,
        "syntax_penalty": con_s["acc"] - raw_s["acc"],
        "by_len_bucket": {
            "le_64": _bucket(le_idx),
            "gt_64": _bucket(gt_idx),
        },
    }


def evaluate_audit_gates(
    primary_run: dict[str, Any],
    *,
    adapter: DepthEvalAdapter,
    id_items: Sequence[EvalItem],
    train_sanity_items: Sequence[EvalItem],
    executor: GearLangExecutor,
    batch_size: int,
    skip_stretch_probe: bool,
) -> dict[str, Any]:
    """Compute the 3 scientific validity audit gates (Trap A / B / C)."""
    bdd = primary_run["by_domain_depth"]
    primary_tick = int(primary_run["ticks"])

    # Trap A: ID Mastery (depth 3..5)
    id_domain_acc: dict[str, float] = {}
    d5_domain_acc: dict[str, float] = {}
    max_id_syn_err = 0.0
    for dom in DOMAINS:
        id_domain_acc[dom] = float(np.mean([bdd[dom][str(d)]["raw"]["acc"] for d in TRAIN_DEPTHS]))
        d5_domain_acc[dom] = float(bdd[dom]["5"]["raw"]["acc"])
        for d in TRAIN_DEPTHS:
            c = bdd[dom][str(d)]
            syn_r = c["raw"]["error_counts"]["SYNTAX_ERR"] / max(1, c["n"])
            max_id_syn_err = max(max_id_syn_err, syn_r)

    d5_macro = float(np.mean(list(d5_domain_acc.values())))

    train_sanity_acc: dict[str, float] = {}
    if train_sanity_items:
        preds_ts = run_batched_predictions(
            adapter, train_sanity_items, ticks=[primary_tick], batch_size=batch_size
        )[primary_tick][0]
        by_dom_ok: dict[str, list[bool]] = {d: [] for d in DOMAINS}
        for it, pred in zip(train_sanity_items, preds_ts):
            by_dom_ok[it.domain].append(bool(executor.evaluate(it.compiled, pred)["ok"]))
        for dom in DOMAINS:
            if by_dom_ok[dom]:
                train_sanity_acc[dom] = float(np.mean(by_dom_ok[dom]))

    code_id_strong = id_domain_acc["code_grid_stack"] >= 0.45 and max_id_syn_err < 0.01
    logic_id_strong = (
        id_domain_acc["logic_chain"] >= 0.90
        and id_domain_acc["logic_reductio"] >= 0.90
        and id_domain_acc["code_grid_stack"] >= 0.30
        and d5_macro >= 0.70
        and max_id_syn_err < 0.01
    )
    all_id_strong = (
        id_domain_acc["code_grid_stack"] >= 0.80
        and id_domain_acc["logic_chain"] >= 0.90
        and id_domain_acc["logic_reductio"] >= 0.85
        and d5_macro >= 0.75
        and max_id_syn_err < 0.01
    )
    trap_a_status = (
        "PASS"
        if all_id_strong
        else ("PASS_LOGIC_AND_CODE_PARITY" if logic_id_strong else ("PARTIAL_CODE_OK" if code_id_strong else "WARN"))
    )

    # Trap B: Length-OOD Isolation
    gs_id_acc = id_domain_acc["code_grid_stack"]
    gs_d14 = bdd["code_grid_stack"]["14"]
    gs_in_len_ood_drop = gs_id_acc - gs_d14["raw"]["acc"]

    len_gaps: list[float] = []
    for dom in ("logic_chain", "logic_reductio"):
        for d in (6, 7, 8):
            bk = bdd[dom][str(d)]["by_len_bucket"]
            if bk["le_64"]["n"] >= 10 and bk["gt_64"]["n"] >= 10:
                len_gaps.append(abs(bk["le_64"]["raw_acc"] - bk["gt_64"]["raw_acc"]))
    boundary_len_gap = float(max(len_gaps)) if len_gaps else None

    stretch_delta: float | None = None
    stretch_by_domain: dict[str, dict[str, float]] = {}
    if not skip_stretch_probe and id_items:
        probe_items: list[EvalItem] = []
        counts: dict[str, int] = {d: 0 for d in DOMAINS}
        for it in id_items:
            if counts[it.domain] < 100:
                probe_items.append(it)
                counts[it.domain] += 1

        base_preds = run_batched_predictions(
            adapter, probe_items, ticks=[primary_tick], batch_size=batch_size, stretch_to_pos=None
        )[primary_tick][0]
        stretch_preds = run_batched_predictions(
            adapter, probe_items, ticks=[primary_tick], batch_size=batch_size, stretch_to_pos=108
        )[primary_tick][0]

        base_hits: dict[str, list[bool]] = {d: [] for d in DOMAINS}
        stretch_hits: dict[str, list[bool]] = {d: [] for d in DOMAINS}
        for it, bp, sp in zip(probe_items, base_preds, stretch_preds):
            base_hits[it.domain].append(bool(executor.evaluate(it.compiled, bp)["ok"]))
            stretch_hits[it.domain].append(bool(executor.evaluate(it.compiled, sp)["ok"]))
        for dom in DOMAINS:
            b_acc = float(np.mean(base_hits[dom]))
            s_acc = float(np.mean(stretch_hits[dom]))
            stretch_by_domain[dom] = {"base_acc": b_acc, "stretched_acc": s_acc, "delta": s_acc - b_acc}
        stretch_delta = float(
            np.mean([v["stretched_acc"] for v in stretch_by_domain.values()])
            - np.mean([v["base_acc"] for v in stretch_by_domain.values()])
        )

    code_stretch_delta = (
        stretch_by_domain["code_grid_stack"]["delta"]
        if "code_grid_stack" in stretch_by_domain
        else None
    )
    logic_near_chance = (
        id_domain_acc["logic_chain"] < 0.65 and id_domain_acc["logic_reductio"] < 0.65
    )
    stretch_ok = (
        stretch_delta is None
        or abs(stretch_delta) <= 0.08
        or (logic_near_chance and code_stretch_delta is not None and abs(code_stretch_delta) <= 0.05)
    )
    trap_b_pass = (
        gs_d14["within_train_len_ratio"] >= 0.95
        and (gs_in_len_ood_drop >= 0.30 or adapter.model_name != "baseline")
        and stretch_ok
    )

    # Trap C: Reasoning vs Syntax Collapse (OOD depth 8..15)
    ood_depths = [str(d) for d in range(8, 16) if str(d) in bdd["code_grid_stack"]]
    max_ood_syn_rate = 0.0
    syn_penalties: list[float] = []
    ood_fail_total = 0
    ood_reasoning_fail = 0
    for dom in DOMAINS:
        for ds in ood_depths:
            cell = bdd[dom][ds]
            ec = cell["raw"]["error_counts"]
            syn_r = ec["SYNTAX_ERR"] / max(1, cell["n"])
            max_ood_syn_rate = max(max_ood_syn_rate, syn_r)
            syn_penalties.append(float(cell["syntax_penalty"]))
            fails = cell["n"] - ec["OK"]
            ood_fail_total += fails
            ood_reasoning_fail += ec["WRONG_STATE"] + ec["WALL_COLLISION"] + ec["LOGIC_CONTRADICTION"]

    reasoning_fail_share = ood_reasoning_fail / max(1, ood_fail_total)
    mean_syn_penalty = float(np.mean(syn_penalties)) if syn_penalties else 0.0
    trap_c_pass = (ood_fail_total == 0 or reasoning_fail_share >= 0.80) and mean_syn_penalty <= 0.10

    return {
        "trap_a_id_mastery": {
            "status": trap_a_status,
            "id_domain_acc": id_domain_acc,
            "d5_domain_acc": d5_domain_acc,
            "d5_macro_acc": d5_macro,
            "max_id_syntax_err_rate": max_id_syn_err,
            "train_sanity_acc": train_sanity_acc,
        },
        "trap_b_length_isolation": {
            "status": "PASS" if trap_b_pass else "WARN",
            "grid_stack_d14_within_len64_ratio": gs_d14["within_train_len_ratio"],
            "grid_stack_in_len_ood_drop": gs_in_len_ood_drop,
            "logic_boundary_len_gap": boundary_len_gap,
            "stretch_probe_pos108_macro_delta": stretch_delta,
            "stretch_probe_by_domain": stretch_by_domain,
        },
        "trap_c_reasoning_vs_syntax": {
            "status": "PASS" if trap_c_pass else "WARN",
            "ood_d8_15_reasoning_fail_share": reasoning_fail_share,
            "ood_d8_15_max_syntax_err_rate": max_ood_syn_rate,
            "ood_d8_15_mean_syntax_penalty": mean_syn_penalty,
        },
    }


def render_depth_report(
    primary_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
    out_path: Path,
) -> None:
    """Render 2x2 publication-grade PNG using DejaVu Sans (zero CJK tofu)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    runs = primary_metrics["runs"]
    depths = primary_metrics["protocol"]["depths"]
    depths_arr = np.array(depths, dtype=int)
    model_meta = primary_metrics["model"]
    gates = primary_metrics["audit_gates"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(runs) > 1:
        _render_multitick_overlay(primary_metrics, baseline_metrics, out_path)
        return

    run = runs[0]
    bdd = run["by_domain_depth"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), dpi=150)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    a_st = gates["trap_a_id_mastery"]["status"]
    b_st = gates["trap_b_length_isolation"]["status"]
    c_st = gates["trap_c_reasoning_vs_syntax"]["status"]
    n_cell = primary_metrics["protocol"]["n_per_cell"]
    total_q = len(depths) * len(DOMAINS) * n_cell
    params_m = model_meta["param_count"] / 1e6

    fig.suptitle(
        "Haguruma-chan M0 | 1-Pass Tiny Baseline: Depth Collapse Curve (Spatial Limit)",
        fontsize=14.5,
        fontweight="bold",
        y=0.975,
    )
    badge_line = (
        f"Params: {params_m:.3f}M | Eval: n={n_cell}/cell ({total_q:,} total, Executor-Verified) | "
        f"Audit: [ID: {a_st}] [Len-OOD Isolated: {b_st}] [Reasoning Collapse: {c_st}]"
    )
    all_green = a_st == "PASS" and b_st == "PASS" and c_st == "PASS"
    code_green = a_st in ("PASS", "PARTIAL_CODE_OK") and b_st == "PASS" and c_st == "PASS"
    badge_color = "#1B5E20" if all_green else ("#E65100" if code_green else "#B71C1C")
    badge_bg = "#E8F5E9" if all_green else ("#FFF3E0" if code_green else "#FFEBEE")
    fig.text(
        0.5,
        0.935,
        badge_line,
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=badge_color,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_bg, edgecolor=badge_color, linewidth=1.0),
    )

    def _decorate_train_boundary(ax: plt.Axes) -> None:
        ax.axvspan(2.5, 5.5, color="#E8F5E9", alpha=0.65, zorder=0)
        ax.axvline(5.5, color="#263238", linestyle="--", linewidth=1.3, zorder=2)
        ax.set_xlim(2.6, 16.4)
        ax.set_xticks(depths)

    # Panel A: Exact Match Accuracy + Code Slot Accuracy vs Reasoning Depth
    _decorate_train_boundary(ax_a)
    for dom in DOMAINS:
        raw_acc = np.array([bdd[dom][str(d)]["raw"]["acc"] * 100.0 for d in depths])
        ci_lo = np.array([bdd[dom][str(d)]["raw"]["ci95"][0] * 100.0 for d in depths])
        ci_hi = np.array([bdd[dom][str(d)]["raw"]["ci95"][1] * 100.0 for d in depths])
        con_acc = np.array([bdd[dom][str(d)]["constrained"]["acc"] * 100.0 for d in depths])
        col = DOMAIN_COLORS[dom]

        ax_a.fill_between(depths_arr, ci_lo, ci_hi, color=col, alpha=0.14, zorder=2)
        ax_a.plot(
            depths_arr,
            raw_acc,
            color=col,
            marker="o",
            markersize=4.5,
            linewidth=2.2,
            label=f"{DOMAIN_LABELS[dom]} (EM)",
            zorder=4,
        )
        ax_a.plot(
            depths_arr,
            con_acc,
            color=col,
            linestyle="--",
            linewidth=1.1,
            alpha=0.8,
            zorder=3,
        )

    gs_slot = np.array([bdd["code_grid_stack"][str(d)]["raw"]["slot_acc"]["mean_slot_acc"] * 100.0 for d in depths])
    ax_a.plot(
        depths_arr,
        gs_slot,
        color="#0072B2",
        linestyle=":",
        marker="x",
        markersize=4.0,
        linewidth=1.6,
        alpha=0.85,
        label="code_grid_stack (per-slot acc)",
        zorder=3,
    )

    ax_a.axhline(50.0, color="#607D8B", linestyle=":", linewidth=1.3, zorder=1)
    ax_a.text(6.0, 56.5, "Logic Chance (50%)", ha="left", va="bottom", fontsize=7.9, color="#455A64")
    ax_a.text(16.25, 2.0, "Grid-Stack EM Chance (0.024%)", ha="right", va="bottom", fontsize=7.8, color="#455A64")
    ax_a.text(4.0, 102.8, "ID Train\n(d=3-5)", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#1B5E20")
    ax_a.text(11.0, 102.8, "OOD Depth Extrapolation (d=6-16)", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#37474F")
    ax_a.set_title("A. Exact Match & Slot Accuracy vs. Depth (Solid=Raw, Dashed=Constrained)", fontsize=10.3, fontweight="bold")
    ax_a.set_xlabel("Reasoning / Execution Depth (steps)")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.set_ylim(-3, 106)
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), fontsize=7.7, framealpha=0.92)

    # Panel B: Chance-Adjusted Skill + Prompt Length Isolation (Trap B)
    _decorate_train_boundary(ax_b)
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.grid(False)

    for dom in DOMAINS:
        skill = np.array([bdd[dom][str(d)]["constrained"]["skill"] for d in depths])
        max_len = np.array([bdd[dom][str(d)]["prompt_len_max"] for d in depths])
        col = DOMAIN_COLORS[dom]
        ax_b.plot(
            depths_arr,
            skill,
            color=col,
            marker="s",
            markersize=4.0,
            linewidth=2.0,
            label=f"{dom} skill",
            zorder=4,
        )
        ax_b2.plot(
            depths_arr,
            max_len,
            color=col,
            linestyle=":",
            linewidth=1.3,
            alpha=0.55,
            zorder=2,
        )

    ax_b.axhline(0.0, color="#455A64", linestyle=":", linewidth=1.2)
    ax_b2.axhline(TRAIN_MAX_SEQ_LEN, color="#C62828", linestyle="-.", linewidth=1.2, alpha=0.8)
    ax_b2.text(
        6.0,
        TRAIN_MAX_SEQ_LEN + 2.5,
        f"Train Max Len = {TRAIN_MAX_SEQ_LEN}",
        ha="left",
        va="bottom",
        fontsize=8.0,
        color="#C62828",
        fontweight="bold",
    )

    stretch_d = gates["trap_b_length_isolation"]["stretch_probe_pos108_macro_delta"]
    gs_stretch = gates["trap_b_length_isolation"]["stretch_probe_by_domain"].get("code_grid_stack", {}).get("delta")
    probe_lines = ["code_grid_stack d=6-14: prompt_len <= 64"]
    if stretch_d is not None:
        probe_lines.append(f"Stretch Probe (pos->108) Macro dAcc: {stretch_d * 100:+.1f}pt")
    if gs_stretch is not None:
        probe_lines.append(f"Stretch Probe (pos->108) Code dAcc: {gs_stretch * 100:+.1f}pt")
    ax_b.text(
        0.98,
        0.96,
        "\n".join(probe_lines),
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF8E1", edgecolor="#F9A825", alpha=0.92),
    )
    ax_b.set_title("B. Chance-Adjusted Skill (Left) vs. Max Prompt Len (Right, Dotted)", fontsize=10.3, fontweight="bold")
    ax_b.set_xlabel("Reasoning / Execution Depth (steps)")
    ax_b.set_ylabel("Chance-Adjusted Skill  (Acc - p_c) / (1 - p_c)")
    ax_b.set_ylim(-0.12, 1.08)
    ax_b2.set_ylabel("Max Prompt Length (tokens)", color="#546E7A")
    ax_b2.set_ylim(0, 152)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.33), fontsize=7.8, framealpha=0.92)

    # Panel C: Failure Mode Breakdown (100% Stacked Area, Raw Predictions)
    _decorate_train_boundary(ax_c)
    stack_colors = {
        "OK": "#A5D6A7",
        "WRONG_STATE": "#42A5F5",
        "WALL_COLLISION": "#AB47BC",
        "LOGIC_CONTRADICTION": "#FFA726",
        "SYNTAX_ERR": "#E53935",
    }
    shares: dict[str, list[float]] = {k: [] for k in ERROR_CODES}
    for d in depths:
        ds = str(d)
        tot = sum(bdd[dom][ds]["n"] for dom in DOMAINS)
        for code in ERROR_CODES:
            cnt = sum(bdd[dom][ds]["raw"]["error_counts"].get(code, 0) for dom in DOMAINS)
            shares[code].append(100.0 * cnt / max(1, tot))

    ax_c.stackplot(
        depths_arr,
        [shares[k] for k in ERROR_CODES],
        labels=list(ERROR_CODES),
        colors=[stack_colors[k] for k in ERROR_CODES],
        alpha=0.88,
        zorder=2,
    )
    ax_c.axvline(5.5, color="#263238", linestyle="--", linewidth=1.3, zorder=5)
    ax_c.set_title("C. Failure Mode Share by Depth (All Domains, Raw Decoding)", fontsize=10.3, fontweight="bold")
    ax_c.set_xlabel("Reasoning / Execution Depth (steps)")
    ax_c.set_ylabel("Share of Samples (%)")
    ax_c.set_ylim(0, 100)
    ax_c.legend(
        handles=[Patch(facecolor=stack_colors[k], label=k) for k in ERROR_CODES],
        loc="upper right",
        fontsize=7.6,
        framealpha=0.92,
    )

    # Panel D: Mean Executor Surprise Trajectory
    _decorate_train_boundary(ax_d)
    for dom in DOMAINS:
        mean_surp = np.array([bdd[dom][str(d)]["raw"]["mean_surprise"] for d in depths])
        col = DOMAIN_COLORS[dom]
        ax_d.plot(
            depths_arr,
            mean_surp,
            color=col,
            marker="^",
            markersize=4.5,
            linewidth=2.2,
            label=DOMAIN_LABELS[dom],
            zorder=4,
        )
    macro_surp = np.array([run["macro_by_depth"][str(d)]["mean_surprise"] for d in depths])
    ax_d.plot(
        depths_arr,
        macro_surp,
        color="#263238",
        linestyle="--",
        linewidth=1.6,
        label="Macro Mean Surprise",
        zorder=5,
    )
    ax_d.set_title("D. Deterministic Executor Surprise vs. Depth (M3 Signal Baseline)", fontsize=10.3, fontweight="bold")
    ax_d.set_xlabel("Reasoning / Execution Depth (steps)")
    ax_d.set_ylabel("Mean Executor Surprise  [0.0 = OK, 1.0 = Severe]")
    ax_d.set_ylim(-0.03, 1.03)
    ax_d.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _render_multitick_overlay(
    primary_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
    out_path: Path,
) -> None:
    """Multi-tick vs M0 baseline overlay renderer (M1 static summary PNG)."""
    depths = primary_metrics["protocol"]["depths"]
    depths_arr = np.array(depths, dtype=int)
    runs = primary_metrics["runs"]
    base_bdd = baseline_metrics["runs"][0]["by_domain_depth"] if baseline_metrics else None

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=150)
    tick_cmap = plt.get_cmap("viridis")

    for idx, dom in enumerate(DOMAINS):
        ax = axes[idx // 2, idx % 2]
        ax.axvspan(2.5, 5.5, color="#E8F5E9", alpha=0.6)
        ax.axvline(5.5, color="#263238", linestyle="--", linewidth=1.2)
        if base_bdd is not None:
            b_acc = [base_bdd[dom][str(d)]["raw"]["acc"] * 100.0 for d in depths]
            ax.plot(depths_arr, b_acc, color="#616161", linestyle="--", linewidth=2.0, label="M0 Baseline (1-pass)")
        for r_i, run in enumerate(runs):
            c = tick_cmap(0.2 + 0.75 * r_i / max(1, len(runs) - 1))
            y = [run["by_domain_depth"][dom][str(d)]["raw"]["acc"] * 100.0 for d in depths]
            ax.plot(depths_arr, y, color=c, marker="o", markersize=3.8, linewidth=2.0, label=f"T={run['ticks']}")
        if dom in ("logic_chain", "logic_reductio"):
            ax.axhline(50.0, color="#90A4AE", linestyle=":", linewidth=1.1, zorder=1)
        ax.set_title(DOMAIN_LABELS[dom], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Depth")
        ax.set_ylabel("Exact Match (%)")
        ax.set_ylim(-3, 105)
        ax.set_xticks(depths)
        ax.legend(fontsize=7.8, framealpha=0.90)

    ax4 = axes[1, 1]
    ax4.axhline(0.0, color="#455A64", linestyle=":")
    ax4.axvline(5.5, color="#263238", linestyle="--", linewidth=1.2)
    max_run = runs[-1]
    for dom in DOMAINS:
        if base_bdd is not None:
            gain = [
                (max_run["by_domain_depth"][dom][str(d)]["raw"]["acc"] - base_bdd[dom][str(d)]["raw"]["acc"]) * 100.0
                for d in depths
            ]
            ax4.plot(depths_arr, gain, color=DOMAIN_COLORS[dom], marker="o", linewidth=2.0, label=dom)
        else:
            gain = [
                (max_run["by_domain_depth"][dom][str(d)]["raw"]["acc"] - runs[0]["by_domain_depth"][dom][str(d)]["raw"]["acc"]) * 100.0
                for d in depths
            ]
            ax4.plot(depths_arr, gain, color=DOMAIN_COLORS[dom], marker="o", linewidth=2.0, label=f"{dom} (T{max_run['ticks']}-T{runs[0]['ticks']})")
    title_ref = "M0 Baseline" if base_bdd is not None else f"T={runs[0]['ticks']}"
    ax4.set_title(f"Gain vs. {title_ref} at T={max_run['ticks']} (pp)", fontsize=10.5, fontweight="bold")
    ax4.set_xlabel("Depth")
    ax4.set_ylabel("Accuracy Gain (percentage points)")
    ax4.set_xticks(depths)
    ax4.legend(fontsize=8.0)

    params_m = primary_metrics["model"]["param_count"] / 1e6
    gates = primary_metrics.get("audit_gates", {})
    a_st = gates.get("trap_a_id_mastery", {}).get("status", "N/A")
    b_st = gates.get("trap_b_length_isolation", {}).get("status", "N/A")
    c_st = gates.get("trap_c_reasoning_vs_syntax", {}).get("status", "N/A")
    fig.suptitle(
        f"Haguruma-chan M1 | Recurrent Core ({params_m:.3f}M <= M0 0.478M) Multi-Tick Depth Generalization",
        fontsize=13.8,
        fontweight="bold",
        y=0.978,
    )
    fig.text(
        0.5,
        0.942,
        f"Audit Gates: [ID Mastery: {a_st}]  [Len-OOD Isolated: {b_st}]  [Reasoning vs Syntax: {c_st}]  (OOD d=6-16 pure depth on logic; code d>=6 has unseen REPEAT)",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#1B5E20" if (b_st == "PASS" and c_st == "PASS") else "#E65100",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F5E9" if (b_st == "PASS" and c_st == "PASS") else "#FFF3E0", edgecolor="#2E7D32" if (b_st == "PASS" and c_st == "PASS") else "#E65100", linewidth=0.9),
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _select_probe_items(
    grouped: dict[tuple[str, int], list[EvalItem]],
    *,
    per_group: int = 8,
) -> list[EvalItem]:
    """Select balanced ID (d=3,5) and OOD (d=8,12) items across domains for M1 latent-walk GIF."""
    probe_depths = (3, 5, 8, 12)
    selected: list[EvalItem] = []
    for dom in DOMAINS:
        for d in probe_depths:
            bucket = grouped.get((dom, d), [])
            selected.extend(bucket[:per_group])
    return selected


def _project_pca_2d(h_traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy SVD 2D PCA projection of (N, T, D) latent trajectories."""
    n_samples, n_ticks, d_model = h_traj.shape
    flat = h_traj.reshape(n_samples * n_ticks, d_model).astype(np.float64)
    mean = flat.mean(axis=0, keepdims=True)
    centered = flat - mean
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2]  # (2, D)
    proj = (centered @ basis.T).reshape(n_samples, n_ticks, 2)
    var = s_vals**2
    var_ratio = var[:2] / max(float(var.sum()), 1e-12)
    return proj.astype(np.float32), var_ratio.astype(np.float32)


def render_m1_latent_walk_gif(
    primary_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
    walk_data: dict[str, Any],
    out_gif_path: Path,
) -> None:
    """Render the T-M1-01 visual proof GIF: rightward depth extension + 2D latent walk to answer valley."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
        }
    )

    out_gif_path.parent.mkdir(parents=True, exist_ok=True)

    runs = primary_metrics["runs"]
    depths = primary_metrics["protocol"]["depths"]
    depths_arr = np.array(depths, dtype=int)
    base_bdd = baseline_metrics["runs"][0]["by_domain_depth"] if baseline_metrics else None
    params_m = primary_metrics["model"]["param_count"] / 1e6

    probe_domains = walk_data["domains"]  # list[str]
    # Auto-select the domain with strongest OOD tick progression (T_max - T_min on d=6..16)
    # so 2D PCA & Panel C1 cleanly visualize continuous latent walk into the Answer Valley.
    best_walk_dom = "logic_chain"
    best_ood_score = -1e9
    if len(runs) >= 2:
        r_lo, r_hi = runs[0]["by_domain_depth"], runs[-1]["by_domain_depth"]
        ood_ds = [str(d) for d in depths if d >= 6]
        for cand_dom in ("logic_chain", "logic_reductio", "code_grid_stack"):
            if sum(1 for d_nm in probe_domains if d_nm == cand_dom) < 4:
                continue
            hi_mean = float(np.mean([r_hi[cand_dom][ds]["raw"]["acc"] for ds in ood_ds]))
            lo_mean = float(np.mean([r_lo[cand_dom][ds]["raw"]["acc"] for ds in ood_ds]))
            score = (hi_mean - lo_mean) + 0.5 * (hi_mean - CHANCE_LEVELS[cand_dom])
            if score > best_ood_score:
                best_ood_score = score
                best_walk_dom = cand_dom
    dom_indices = [i for i, dom in enumerate(probe_domains) if dom == best_walk_dom]
    if len(dom_indices) >= 4:
        sel = np.asarray(dom_indices, dtype=int)
    else:
        sel = np.arange(len(probe_domains), dtype=int)
        best_walk_dom = "all_domains" 

    h_traj = walk_data["h_trajectory"][sel]  # (M, T, D)
    h_norms = walk_data["h_norms"][sel]  # (M, T)
    step_deltas = walk_data["step_deltas"][sel]  # (M, T)
    ok_by_tick = walk_data["ok_by_tick"][sel]  # (M, T)
    slot_by_tick = walk_data.get("slot_acc_by_tick", ok_by_tick.astype(np.float32))[sel]  # (M, T)
    conf_by_tick = walk_data["target_conf_by_tick"][sel]  # (M, T)
    probe_depths = walk_data["depths"][sel]  # (M,)
    n_samples, n_ticks, _ = h_traj.shape

    proj_2d, var_ratio = _project_pca_2d(h_traj)  # (M, T, 2)

    id_traj_idx = [i for i in range(n_samples) if probe_depths[i] <= 5][:5]
    ood_traj_idx = [i for i in range(n_samples) if probe_depths[i] >= 8][:5]
    shown_indices = id_traj_idx + ood_traj_idx

    # Build smooth 2D "Answer Valley" background field using kernel-smoothed target confidence
    all_pts = proj_2d.reshape(-1, 2)
    x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    x_pad = max(0.5, 0.14 * (x_max - x_min))
    y_pad = max(0.5, 0.14 * (y_max - y_min))
    gx = np.linspace(x_min - x_pad, x_max + x_pad, 48)
    gy = np.linspace(y_min - y_pad, y_max + y_pad, 48)
    grid_x, grid_y = np.meshgrid(gx, gy)

    pts_flat = proj_2d.reshape(-1, 2)
    conf_flat = conf_by_tick.reshape(-1)
    sigma = max(0.35, 0.18 * math.hypot(x_max - x_min, y_max - y_min))
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    dx = grid_x[:, :, None] - pts_flat[None, None, :, 0]
    dy = grid_y[:, :, None] - pts_flat[None, None, :, 1]
    weights = np.exp(-(dx * dx + dy * dy) * inv_2s2)
    # Energy landscape: low energy (deep valley) = high probability of correct answer
    conf_field = (weights * conf_flat[None, None, :]).sum(axis=-1) / (weights.sum(axis=-1) + 1e-8)
    energy_field = 1.0 - conf_field

    # Estimate answer valley center(s) from converged correct final states
    # (for 2-class logic domains, show both symmetric T/F attractor basins!)
    final_ok_mask = ok_by_tick[:, -1]
    valley_centers: list[np.ndarray] = []
    if best_walk_dom in ("logic_chain", "logic_reductio") and "target_slot0" in walk_data:
        slot0_sel = walk_data["target_slot0"][sel]
        for cls_id in sorted({int(v) for v in slot0_sel.tolist()}):
            cmask = final_ok_mask & (slot0_sel == cls_id)
            if bool(cmask.any()):
                valley_centers.append(proj_2d[cmask, -1, :].mean(axis=0))
    if not valley_centers:
        if bool(final_ok_mask.any()):
            valley_centers.append(proj_2d[final_ok_mask, -1, :].mean(axis=0))
        else:
            best_i = int(np.argmax(conf_by_tick[:, -1]))
            valley_centers.append(proj_2d[best_i, -1, :])

    id_mask = probe_depths <= 5
    ood_mask = probe_depths >= 6
    tick_axis = np.arange(1, n_ticks + 1)

    mean_delta_id = step_deltas[id_mask].mean(axis=0) if bool(id_mask.any()) else step_deltas.mean(axis=0)
    mean_delta_ood = step_deltas[ood_mask].mean(axis=0) if bool(ood_mask.any()) else step_deltas.mean(axis=0)
    mean_norm_all = h_norms.mean(axis=0)
    max_norm_all = h_norms.max(axis=0)
    probe_acc_id = (ok_by_tick[id_mask].mean(axis=0) * 100.0) if bool(id_mask.any()) else np.zeros(n_ticks)
    probe_acc_ood = (ok_by_tick[ood_mask].mean(axis=0) * 100.0) if bool(ood_mask.any()) else np.zeros(n_ticks)
    probe_slot_id = (slot_by_tick[id_mask].mean(axis=0) * 100.0) if bool(id_mask.any()) else np.zeros(n_ticks)
    probe_slot_ood = (slot_by_tick[ood_mask].mean(axis=0) * 100.0) if bool(ood_mask.any()) else np.zeros(n_ticks)

    run_ticks = [int(r["ticks"]) for r in runs]
    tick_cmap = plt.get_cmap("viridis")

    frames: list[Image.Image] = []
    durations_ms: list[int] = []

    for t in range(1, n_ticks + 1):
        fig = plt.figure(figsize=(14.0, 6.2), dpi=105)
        gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 0.90], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.38)
        ax_depth = fig.add_subplot(gs[:, 0])
        ax_pca = fig.add_subplot(gs[:, 1])
        ax_acc_t = fig.add_subplot(gs[0, 2])
        ax_dyn = fig.add_subplot(gs[1, 2])

        fig.suptitle(
            f"Haguruma-chan M1 | Recurrent Core ({params_m:.3f}M) — Thinking Tick T = {t:02d} / {n_ticks:02d}",
            fontsize=13.0,
            fontweight="bold",
            y=0.975,
        )

        # Panel A: Full-benchmark Depth Generalization Curve (Logic Mean: 0% unseen tokens across d=3..16, vs M0)
        ax_depth.axvspan(2.5, 5.5, color="#E8F5E9", alpha=0.65, zorder=0)
        ax_depth.axvline(5.5, color="#263238", linestyle="--", linewidth=1.2, zorder=2)
        ax_depth.axhline(50.0, color="#90A4AE", linestyle=":", linewidth=1.1, zorder=1)
        if base_bdd is not None:
            b_em = [
                0.5 * (base_bdd["logic_chain"][str(d)]["raw"]["acc"] + base_bdd["logic_reductio"][str(d)]["raw"]["acc"]) * 100.0
                for d in depths
            ]
            ax_depth.plot(
                depths_arr,
                b_em,
                color="#757575",
                linestyle="--",
                linewidth=2.0,
                label="M0 1-Pass Baseline (Logic)",
                zorder=3,
            )
        else:
            b_em = [50.0 for _ in depths]

        unlocked_runs = [r for r in runs if int(r["ticks"]) <= t]
        for r_i, run in enumerate(unlocked_runs):
            idx_full = run_ticks.index(int(run["ticks"]))
            col = tick_cmap(0.15 + 0.78 * idx_full / max(1, len(runs) - 1))
            y_em = [
                0.5 * (run["by_domain_depth"]["logic_chain"][str(d)]["raw"]["acc"] + run["by_domain_depth"]["logic_reductio"][str(d)]["raw"]["acc"]) * 100.0
                for d in depths
            ]
            is_latest = r_i == len(unlocked_runs) - 1
            ax_depth.plot(
                depths_arr,
                y_em,
                color=col,
                marker="o",
                markersize=4.8 if is_latest else 3.2,
                linewidth=2.6 if is_latest else 1.5,
                alpha=1.0 if is_latest else 0.55,
                label=f"M1 T={run['ticks']} (Logic Mean)",
                zorder=5 if is_latest else 4,
            )
            if is_latest:
                b_em_arr = np.asarray(b_em, dtype=float)
                y_em_arr = np.asarray(y_em, dtype=float)
                ax_depth.fill_between(
                    depths_arr,
                    b_em_arr,
                    np.maximum(b_em_arr, y_em_arr),
                    color=col,
                    alpha=0.14,
                    zorder=2,
                )

        if not unlocked_runs:
            ax_depth.text(
                0.5,
                0.55,
                f"Warming up latent core...\nFirst benchmark lock at T={run_ticks[0]}",
                transform=ax_depth.transAxes,
                ha="center",
                va="center",
                fontsize=9.2,
                color="#37474F",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECEFF1", edgecolor="#90A4AE"),
            )
        else:
            latest_bdd = unlocked_runs[-1]["by_domain_depth"]
            lc_id = float(np.mean([latest_bdd["logic_chain"][str(d)]["raw"]["acc"] for d in TRAIN_DEPTHS])) * 100.0
            lr_id = float(np.mean([latest_bdd["logic_reductio"][str(d)]["raw"]["acc"] for d in TRAIN_DEPTHS])) * 100.0
            cg_id = float(np.mean([latest_bdd["code_grid_stack"][str(d)]["raw"]["acc"] for d in TRAIN_DEPTHS])) * 100.0
            ax_depth.text(
                0.02,
                0.04,
                f"ID(d=3-5) @ T={unlocked_runs[-1]['ticks']}: Chain {lc_id:.0f}% | Reductio {lr_id:.0f}% | Code {cg_id:.0f}%",
                transform=ax_depth.transAxes,
                ha="left",
                va="bottom",
                fontsize=7.2,
                color="#263238",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#B0BEC5", alpha=0.90),
            )

        ax_depth.text(4.0, 111.5, "ID Train (d=3-5)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#1B5E20")
        ax_depth.text(11.0, 111.5, "OOD Depth (d=6-16)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#37474F")
        ax_depth.set_title("A. Depth Curve Stretching Rightward with T", fontsize=10.0, fontweight="bold")
        ax_depth.set_xlabel("Reasoning Depth (steps)")
        ax_depth.set_ylabel("Logic Mean Exact Match (%)")
        ax_depth.set_xlim(2.6, 16.4)
        ax_depth.set_ylim(-3, 114)
        ax_depth.set_yticks([0, 20, 40, 60, 80, 100])
        ax_depth.set_xticks(depths)
        if ax_depth.get_legend_handles_labels()[0]:
            ax_depth.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), fontsize=7.3, framealpha=0.90)

        # Panel B: 2D PCA Latent Walk toward the Answer Valley
        ax_pca.contourf(grid_x, grid_y, energy_field, levels=14, cmap="YlGnBu_r", alpha=0.45, zorder=0)
        ax_pca.contour(grid_x, grid_y, energy_field, levels=7, colors="#455A64", linewidths=0.5, alpha=0.4, zorder=1)
        ax_pca.scatter(
            [vc[0] for vc in valley_centers],
            [vc[1] for vc in valley_centers],
            marker="*",
            s=220,
            color="#FFD600",
            edgecolor="#263238",
            linewidth=1.1,
            zorder=8,
            label="Answer Basins (T/F)" if len(valley_centers) == 2 else "Answer Valley",
        )

        id_labeled = False
        ood_labeled = False
        for s_idx in shown_indices:
            is_id = probe_depths[s_idx] <= 5
            col = "#0072B2" if is_id else "#D55E00"
            lbl = None
            if is_id and not id_labeled:
                lbl = "ID walk (d=3-5)"
                id_labeled = True
            elif (not is_id) and not ood_labeled:
                lbl = "OOD walk (d=8-12)"
                ood_labeled = True

            seg = proj_2d[s_idx, :t, :]  # (t, 2)
            ax_pca.plot(seg[:, 0], seg[:, 1], color=col, linewidth=1.7, alpha=0.82, label=lbl, zorder=4)
            ax_pca.scatter([seg[0, 0]], [seg[0, 1]], color=col, marker="s", s=22, alpha=0.6, zorder=5)
            is_ok_now = bool(ok_by_tick[s_idx, t - 1])
            ax_pca.scatter(
                [seg[-1, 0]],
                [seg[-1, 1]],
                color="#2E7D32" if is_ok_now else col,
                edgecolor="#FFFFFF",
                linewidth=0.9,
                marker="o" if is_ok_now else "D",
                s=58 if is_ok_now else 46,
                zorder=7,
            )

        ax_pca.set_title(
            f"B. Latent Walk ({best_walk_dom}, PCA {var_ratio[0]*100:.0f}%+{var_ratio[1]*100:.0f}%)",
            fontsize=9.6,
            fontweight="bold",
        )
        ax_pca.set_xlabel("Latent PC1")
        ax_pca.set_ylabel("Latent PC2")
        ax_pca.set_xlim(x_min - x_pad, x_max + x_pad)
        ax_pca.set_ylim(y_min - y_pad, y_max + y_pad)
        ax_pca.legend(loc="upper right", fontsize=7.4, framealpha=0.90)

        # Panel C (Top): Tick-by-Tick Observer Probe Accuracy (ID vs OOD)
        ax_acc_t.plot(tick_axis[:t], probe_acc_id[:t], color="#0072B2", marker="o", markersize=3.0, linewidth=2.0, label="ID EM (d=3-5)")
        ax_acc_t.plot(tick_axis[:t], probe_acc_ood[:t], color="#D55E00", marker="s", markersize=3.0, linewidth=2.0, label="OOD EM (d=8-12)")
        if best_walk_dom == "code_grid_stack":
            ax_acc_t.plot(tick_axis[:t], probe_slot_id[:t], color="#0072B2", linestyle="--", linewidth=1.3, alpha=0.75, label="ID slot")
            ax_acc_t.plot(tick_axis[:t], probe_slot_ood[:t], color="#D55E00", linestyle="--", linewidth=1.3, alpha=0.75, label="OOD slot")
        else:
            ax_acc_t.axhline(50.0, color="#90A4AE", linestyle=":", linewidth=1.0)
        ax_acc_t.axvline(t, color="#263238", linestyle=":", linewidth=1.0)
        ax_acc_t.set_title(f"C1. {best_walk_dom} Acc vs. Tick", fontsize=9.1, fontweight="bold")
        ax_acc_t.set_xlim(1, n_ticks)
        ax_acc_t.set_ylim(-3, 105)
        ax_acc_t.set_ylabel("Accuracy (%)")
        ax_acc_t.legend(loc="upper left", fontsize=6.6, ncol=2, framealpha=0.90)

        # Panel C (Bottom): RISK-01 Stability (Step Velocity ||dh|| & Norm ||h||)
        ax_dyn.plot(tick_axis[:t], mean_delta_id[:t], color="#0072B2", linewidth=1.8, label="||dh|| ID")
        ax_dyn.plot(tick_axis[:t], mean_delta_ood[:t], color="#D55E00", linewidth=1.8, label="||dh|| OOD")
        ax_dyn2 = ax_dyn.twinx()
        ax_dyn2.spines["top"].set_visible(False)
        ax_dyn2.grid(False)
        ax_dyn2.plot(tick_axis[:t], mean_norm_all[:t], color="#455A64", linestyle="--", linewidth=1.4, label="mean ||h||")
        ax_dyn.set_title("C2. Contraction ||dh|| & Norm ||h|| (RISK-01)", fontsize=9.4, fontweight="bold")
        ax_dyn.set_xlabel("Thinking Tick t")
        ax_dyn.set_ylabel("Step Velocity ||dh||")
        ax_dyn2.set_ylabel("||h||", color="#455A64")
        ax_dyn.set_xlim(1, n_ticks)
        ax_dyn.set_ylim(0.0, max(0.5, float(max(mean_delta_id.max(), mean_delta_ood.max())) * 1.15))
        ax_dyn2.set_ylim(0.0, max(2.0, float(max_norm_all.max()) * 1.15))
        ax_dyn.legend(loc="upper right", fontsize=7.0, framealpha=0.88)

        fig.subplots_adjust(left=0.055, right=0.955, top=0.89, bottom=0.10)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=105)
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("P", palette=Image.ADAPTIVE)
        frames.append(img)
        durations_ms.append(1600 if t == n_ticks else (550 if t in run_ticks else 260))

    frames[0].save(
        out_gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )


def _resolve_default_checkpoint(model_name: str, out_dir: Path) -> Path:
    ckpt_dir = out_dir / "checkpoints"
    ptr = ckpt_dir / f"{model_name}_latest.json"
    if ptr.exists():
        try:
            p = Path(json.loads(ptr.read_text(encoding="utf-8"))["checkpoint_path"])
            if p.exists():
                return p
        except Exception:
            pass
    seed42 = ckpt_dir / f"{model_name}_seed42.pt"
    if seed42.exists():
        return seed42
    return ckpt_dir / f"{model_name}_latest.pt"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate depth generalization (depth 3..16) and render collapse curve / M1 GIF."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_REGISTRY.keys()),
        help="Registered model architecture to evaluate.",
    )
    parser.add_argument(
        "--ticks",
        type=str,
        default=None,
        help="Comma-separated thinking ticks (baseline='1', recurrent='4,8,16,24').",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit checkpoint path.")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "out", help="Output root directory.")
    parser.add_argument("--benchmark", type=Path, default=None, help="Frozen benchmark JSONL path.")
    parser.add_argument("--train-hashes", type=Path, default=None, help="Train hashes JSON path.")
    parser.add_argument("--n-per-cell", type=int, default=200, help="Samples per (domain, depth) cell.")
    parser.add_argument("--batch-size", type=int, default=128, help="Inference batch size.")
    parser.add_argument("--seed", type=int, default=EVAL_BENCHMARK_SEED, help="Benchmark seed.")
    parser.add_argument("--compare-json", type=Path, default=None, help="Optional baseline metrics JSON.")
    parser.add_argument("--out-metrics", type=Path, default=None, help="Metrics JSON output path.")
    parser.add_argument("--out-plot", type=Path, default=None, help="Plot PNG output path.")
    parser.add_argument("--out-gif", type=Path, default=None, help="M1 latent-walk GIF output path.")
    parser.add_argument("--skip-gif", action="store_true", help="Skip generating M1 latent-walk GIF.")
    parser.add_argument("--skip-stretch-probe", action="store_true", help="Skip Trap-B Stretch Probe.")
    parser.add_argument("--allow-overlap", action="store_true", help="Allow train/eval hash overlap.")
    parser.add_argument("--num-threads", type=int, default=None, help="Explicit CPU thread count (default: auto-tuned).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if args.num_threads is not None:
        torch.set_num_threads(max(1, args.num_threads))
    else:
        max_cpus = max(1, os.cpu_count() or 1)
        candidates = [t for t in (1, 2, 4, 6) if t <= max_cpus] or [1]
        if len(candidates) > 1:
            from haguruma.models.recurrent_core import RecurrentCoreConfig
            probe = RecurrentCoreModel(RecurrentCoreConfig(pos_jitter_prob=0.0)).eval()
            xd = torch.randint(1, VOCAB_SIZE, (32, 48))
            md = torch.ones((32, 48), dtype=torch.bool)
            timings: dict[int, float] = {}
            with torch.inference_mode():
                for nt in candidates:
                    torch.set_num_threads(nt)
                    _ = probe(xd, md, n_ticks=6, return_aux=False, collect_trajectory=False)
                    runs = []
                    for _ in range(3):
                        t0 = time.perf_counter()
                        _ = probe(xd, md, n_ticks=6, return_aux=False, collect_trajectory=False)
                        runs.append((time.perf_counter() - t0) * 1000.0)
                    timings[nt] = float(np.median(runs))
            best_nt = min(timings, key=lambda k: timings[k])
            torch.set_num_threads(best_nt)
            tlog = ", ".join(f"{k}t={v:.1f}ms" for k, v in sorted(timings.items()))
            print(f"[CPU AutoTune] {tlog} -> selected num_threads={best_nt}", flush=True)
        else:
            torch.set_num_threads(candidates[0])

    if args.ticks is None:
        ticks = [1] if args.model == "baseline" else [4, 8, 16, 24]
    else:
        ticks = sorted({int(x.strip()) for x in args.ticks.split(",") if x.strip()})

    ckpt_path = args.checkpoint or _resolve_default_checkpoint(args.model, out_dir)
    benchmark_path = args.benchmark or (out_dir / "M0_eval_depth_benchmark.jsonl")
    if args.train_hashes is not None:
        train_hashes_path = args.train_hashes
    elif args.model == "recurrent" and (out_dir / "M1_train_hashes.json").exists():
        train_hashes_path = out_dir / "M1_train_hashes.json"
    else:
        train_hashes_path = out_dir / "M0_train_hashes.json"

    if args.out_metrics is not None:
        out_metrics = args.out_metrics
    elif args.model == "baseline":
        out_metrics = out_dir / "M0_baseline_depth_metrics.json"
    else:
        out_metrics = out_dir / f"M1_{args.model}_depth_metrics.json"

    if args.out_plot is not None:
        out_plot = args.out_plot
    elif args.model == "baseline":
        out_plot = out_dir / "M0_baseline_collapse_curve.png"
    else:
        out_plot = out_dir / f"M1_{args.model}_depth_curve.png"

    out_gif = args.out_gif or (out_dir / "M1_latent_walk_and_depth_generalization.gif")

    adapter = MODEL_REGISTRY[args.model](ckpt_path)
    executor = GearLangExecutor()
    meta = adapter.metadata()

    t0 = time.monotonic()
    items, bench_sha = build_or_load_benchmark(
        benchmark_path,
        depths=DEFAULT_DEPTHS,
        n_per_cell=args.n_per_cell,
        seed=args.seed,
        executor=executor,
    )
    t_bench = time.monotonic() - t0

    train_hashes_sha: str | None = None
    overlap_count: int | None = None
    train_sanity_items: list[EvalItem] = []

    if train_hashes_path.exists():
        th_data = json.loads(train_hashes_path.read_text(encoding="utf-8"))
        train_hashes_sha = th_data.get("train_hashes_sha256")
        train_hash_set = set(th_data.get("hashes", []))
        eval_hash_set = {it.canonical_hash for it in items}
        overlap_count = len(train_hash_set & eval_hash_set)
        if overlap_count > 0 and not args.allow_overlap:
            raise RuntimeError(
                f"Zero-leak audit FAILED: {overlap_count} benchmark samples overlap with train!"
            )
        for rec in th_data.get("train_sanity", []):
            ep = parse_tokens(rec["prompt_text"], require_answer=False)
            compiled = executor.compile_task(ep, record_trace=False)
            train_sanity_items.append(
                EvalItem(
                    sample_id=rec["sample_id"],
                    domain=rec["gen_task_type"],
                    depth=int(rec["depth"]),
                    prompt_ids=tuple(int(x) for x in rec["prompt_ids"]),
                    target_ids=tuple(int(x) for x in rec["target_ids"]),  # type: ignore[arg-type]
                    target_mask=tuple(bool(x) for x in rec["target_mask"]),  # type: ignore[arg-type]
                    canonical_hash=rec["canonical_hash"],
                    compiled=compiled,
                )
            )

    print(
        f"[EvalDepth] model={args.model} | ticks={ticks} | params={meta['param_count']:,} | "
        f"items={len(items)} (loaded in {t_bench:.2f}s) | overlap={overlap_count}"
    )

    grouped: dict[tuple[str, int], list[EvalItem]] = {}
    for it in items:
        grouped.setdefault((it.domain, it.depth), []).append(it)

    t_inf0 = time.monotonic()
    cell_preds: dict[tuple[str, int], dict[int, tuple[list[list[int]], list[list[int]]]]] = {}
    for dom in DOMAINS:
        for d in DEFAULT_DEPTHS:
            cell_items = grouped[(dom, d)]
            cell_preds[(dom, d)] = run_batched_predictions(
                adapter, cell_items, ticks=ticks, batch_size=args.batch_size
            )
    inf_elapsed = time.monotonic() - t_inf0

    runs_out: list[dict[str, Any]] = []
    for t in ticks:
        by_domain_depth: dict[str, dict[str, Any]] = {dom: {} for dom in DOMAINS}
        macro_by_depth: dict[str, dict[str, float]] = {}

        for dom in DOMAINS:
            for d in DEFAULT_DEPTHS:
                cell_items = grouped[(dom, d)]
                raw_p, con_p = cell_preds[(dom, d)][t]
                by_domain_depth[dom][str(d)] = score_cell(
                    cell_items,
                    raw_p,
                    con_p,
                    executor,
                    domain=dom,
                    max_train_len=meta["max_train_len"],
                )

        for d in DEFAULT_DEPTHS:
            ds = str(d)
            macro_by_depth[ds] = {
                "raw_acc": float(np.mean([by_domain_depth[dom][ds]["raw"]["acc"] for dom in DOMAINS])),
                "constrained_acc": float(
                    np.mean([by_domain_depth[dom][ds]["constrained"]["acc"] for dom in DOMAINS])
                ),
                "raw_skill": float(
                    np.mean([by_domain_depth[dom][ds]["raw"]["skill"] for dom in DOMAINS])
                ),
                "mean_surprise": float(
                    np.mean([by_domain_depth[dom][ds]["raw"]["mean_surprise"] for dom in DOMAINS])
                ),
            }

        runs_out.append(
            {
                "ticks": t,
                "elapsed_sec": inf_elapsed / max(1, len(ticks)),
                "by_domain_depth": by_domain_depth,
                "macro_by_depth": macro_by_depth,
            }
        )

    id_items = [it for it in items if it.depth in TRAIN_DEPTHS]
    nominal_t = int(getattr(getattr(adapter, "model", None), "config", None).default_ticks) if hasattr(getattr(adapter, "model", None), "config") and hasattr(adapter.model.config, "default_ticks") else int(runs_out[-1]["ticks"])
    audit_run = next((r for r in runs_out if int(r["ticks"]) == nominal_t), runs_out[-1])
    audit_gates = evaluate_audit_gates(
        audit_run,
        adapter=adapter,
        id_items=id_items,
        train_sanity_items=train_sanity_items,
        executor=executor,
        batch_size=args.batch_size,
        skip_stretch_probe=args.skip_stretch_probe,
    )

    metrics_payload = {
        "schema_version": "1.0",
        "gearlang_schema": SCHEMA_VERSION,
        "vocab_sha256": VOCAB_SHA256,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": meta,
        "protocol": {
            "benchmark_path": str(benchmark_path),
            "benchmark_sha256": bench_sha,
            "train_hashes_sha256": train_hashes_sha,
            "train_eval_overlap_count": overlap_count,
            "depths": list(DEFAULT_DEPTHS),
            "domains": list(DOMAINS),
            "n_per_cell": args.n_per_cell,
            "chance_levels": CHANCE_LEVELS,
        },
        "audit_gates": audit_gates,
        "runs": runs_out,
    }
    out_metrics.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    compare_metrics: dict[str, Any] | None = None
    compare_path = args.compare_json
    if compare_path is None and args.model != "baseline":
        cand = out_dir / "M0_baseline_depth_metrics.json"
        if cand.exists():
            compare_path = cand
    if compare_path is not None and compare_path.exists():
        compare_metrics = json.loads(compare_path.read_text(encoding="utf-8"))

    render_depth_report(metrics_payload, compare_metrics, out_plot)

    gif_saved: Path | None = None
    if isinstance(adapter, RecurrentCoreAdapter) and not args.skip_gif:
        probe_items = _select_probe_items(grouped, per_group=min(8, args.n_per_cell))
        walk_data = adapter.extract_latent_walk(
            probe_items,
            n_ticks=max(ticks),
            executor=executor,
            batch_size=min(64, args.batch_size),
        )
        render_m1_latent_walk_gif(metrics_payload, compare_metrics, walk_data, out_gif)
        gif_saved = out_gif

    print(f"\n[Summary @ T={runs_out[-1]['ticks']}] (total inference={inf_elapsed:.2f}s)")
    print("Depth | GridStack EM (slot) | LogicChain | LogicReductio | MacroSkill | MeanSurp")
    print("-" * 86)
    bdd = runs_out[-1]["by_domain_depth"]
    mbd = runs_out[-1]["macro_by_depth"]
    for d in DEFAULT_DEPTHS:
        ds = str(d)
        tag = "ID " if d in TRAIN_DEPTHS else "OOD"
        gs_r = bdd["code_grid_stack"][ds]["raw"]["acc"] * 100.0
        gs_s = bdd["code_grid_stack"][ds]["raw"]["slot_acc"]["mean_slot_acc"] * 100.0
        lc_r = bdd["logic_chain"][ds]["raw"]["acc"] * 100.0
        lr_r = bdd["logic_reductio"][ds]["raw"]["acc"] * 100.0
        ms = mbd[ds]["raw_skill"]
        su = mbd[ds]["mean_surprise"]
        print(
            f"d={d:2d} ({tag}) | {gs_r:6.1f}% ({gs_s:5.1f}%)   | "
            f"{lc_r:9.1f}% | {lr_r:12.1f}% | {ms:10.3f} | {su:8.3f}"
        )

    if len(runs_out) > 1:
        print("\n[Multi-Tick Depth Extrapolation Comparison (All Domains)]")
        print("  Tick | Chain ID/6-12/13-16  | Reductio ID/6-12/13-16 | Code ID(slot)/6-12  | Logic OOD(6-16)")
        print("  " + "-" * 94)
        for run in runs_out:
            t_val = run["ticks"]
            rb = run["by_domain_depth"]
            def _m(dom: str, ds: Sequence[int]) -> float:
                return float(np.mean([rb[dom][str(d)]["raw"]["acc"] for d in ds])) * 100.0
            lc_id, lc_612, lc_1316 = _m("logic_chain", TRAIN_DEPTHS), _m("logic_chain", range(6, 13)), _m("logic_chain", range(13, 17))
            lr_id, lr_612, lr_1316 = _m("logic_reductio", TRAIN_DEPTHS), _m("logic_reductio", range(6, 13)), _m("logic_reductio", range(13, 17))
            cg_id, cg_612 = _m("code_grid_stack", TRAIN_DEPTHS), _m("code_grid_stack", range(6, 13))
            cg_id_slot = float(np.mean([rb["code_grid_stack"][str(d)]["raw"]["slot_acc"]["mean_slot_acc"] for d in TRAIN_DEPTHS])) * 100.0
            logic_ood = 0.5 * (_m("logic_chain", range(6, 17)) + _m("logic_reductio", range(6, 17)))
            print(
                f"  T={t_val:2d} | {lc_id:5.1f}/{lc_612:5.1f}/{lc_1316:5.1f}%   "
                f"| {lr_id:5.1f}/{lr_612:5.1f}/{lr_1316:5.1f}%     "
                f"| {cg_id:5.1f}%({cg_id_slot:4.1f})/{cg_612:4.1f}%  | {logic_ood:6.1f}%"
            )

    print(
        f"\n[Audit] TrapA={audit_gates['trap_a_id_mastery']['status']} | "
        f"TrapB={audit_gates['trap_b_length_isolation']['status']} | "
        f"TrapC={audit_gates['trap_c_reasoning_vs_syntax']['status']}"
    )
    print(f"[Saved] metrics={out_metrics}")
    print(f"[Saved] plot={out_plot}")
    if gif_saved is not None:
        print(f"[Saved] gif={gif_saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())