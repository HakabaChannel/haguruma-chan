"""M4 Sleep Consolidation & Awake-Forge Lifecycle (T-M4-01).

Orchestrates the Day/Night evolutionary loop without modifying a single line of
existing M2/M3 modules (``sync_ctm.py``, ``fast_weights.py``, ``think_loop.py``):

  - ``CompositeGearAdapter(DualFastWeightAdapter)``:
    Subclass of M3 ``DualFastWeightAdapter`` that holds a read-only ``ForgedGear``
    from ``GearSmith`` and layers trainable awake ``W_fast`` additively on top.
    ``ThinkLoopAgent``'s optimizer touches ONLY ``W_fast`` while ``forged_gear``
    and the frozen ``SyncCTMModel`` remain untouched (INV-4).

  - ``infer_with_forged_adaptive(...)``:
    Runs tick-by-tick ``SyncCTMModel.step()`` applying BOTH ``core`` and ``readout``
    adapters before computing effective certainty ``C_eff(t)``, ensuring identical
    adaptive-halting criteria (``tau``, ``min_halt_ticks``, ``halt_patience``)
    across Day 1 (untrained GearSmith) and Day 2-3 (sleep-consolidated GearSmith).

  - ``AwakeForgeAgent``:
    Collects rule-blind probe observations via the deterministic reality wall
    (INV-3), invokes ``GearSmith.forge()`` in one forward pass (<1ms on CPU),
    attaches the ``ForgedGear``, solves unseen episodes with surprise-gated
    residual ``W_fast`` fallback, and packages M3-compatible ``ConsolidationRecord``
    + ``SleepExperience`` logs.

  - ``SleepCycle``:
    Consumes verified ``ConsolidationRecord`` + priority reversal replay samples
    (IDEA-02) to distill ``GearSmith`` (``ContextEncoder`` + ``GearRouter`` +
    ``GearBank``) via a three-term hybrid sleep objective:
      1. Weight-space distillation (MSE + cosine alignment to converged ``ΔW``)
      2. Functional multi-tick replay distillation through frozen ``SyncCTMModel``
         (including early-tick certainty shaping to reduce thinking ticks)
      3. Standard-world zero-gear anchor + sparse code regularization (INV-4)
    Finishes every night by calling ``sleep_reset()`` to clear awake ``W_fast``
    back to exact zero and verifying base-core SHA-256 invariance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
import time
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from haguruma.agent.think_loop import (
    AttemptTrace,
    ConsolidationRecord,
    EpisodeOutcome,
    FeedbackMode,
    GateDecision,
    ThinkLoopAgent,
    ThinkLoopConfig,
    _WorkingMemoryItem,
    _pad_prompt_batch,
    _slot_accuracy,
)
from haguruma.env.executor import CompiledTask, ExecutionResult, GearLangExecutor
from haguruma.env.gearlang import (
    L_OUT,
    PAD_ID,
    RuleConfig,
    STANDARD_RULES,
    TOKENIZER,
    TaskType,
)
from haguruma.env.generator import GeneratedSample
from haguruma.models.fast_weights import (
    DualFastWeightAdapter,
    DualFastWeightsConfig,
    freeze_model_parameters,
    model_weights_sha256,
)
from haguruma.models.gear_smith import (
    CodeMode,
    ForgedGear,
    GearSmith,
    ProbeObservation,
    build_probe_observation,
    exact_low_rank_frobenius_norm,
    stack_probe_observations,
)
from haguruma.models.sync_ctm import SyncCTMModel, compute_certainty


# ---------------------------------------------------------------------------
# Additive Composite Adapter (ForgedGear + Awake W_fast, Zero M3 Mutation)
# ---------------------------------------------------------------------------


class CompositeGearAdapter(DualFastWeightAdapter):
    """M4 additive adapter composing a frozen ``ForgedGear`` with awake ``W_fast``.

    Inherits ``DualFastWeightAdapter`` so existing ``ThinkLoopAgent`` recognizes it
    natively and updates ONLY ``self.core`` and ``self.readout`` (``W_fast``), while
    ``self._forged_gear`` stays fixed as the one-shot Hypernetwork prior.
    """

    def __init__(self, config: DualFastWeightsConfig | None = None) -> None:
        super().__init__(config=config)
        self._forged_gear: ForgedGear | None = None

    @property
    def forged_gear(self) -> ForgedGear | None:
        return self._forged_gear

    def set_forged_gear(self, gear: ForgedGear | None) -> None:
        """Attach a detached ``ForgedGear`` prior (does not touch ``W_fast``)."""
        self._forged_gear = gear.detach() if gear is not None else None

    def clear_forged_gear(self) -> None:
        """Detach any currently mounted ``ForgedGear``."""
        self._forged_gear = None

    def core_hook(
        self,
        attention_mask: torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        fast_hook = super().core_hook(attention_mask)
        if self._forged_gear is None:
            return fast_hook
        forged_hook = self._forged_gear.core_hook(attention_mask)

        def _combined_hook(u: torch.Tensor) -> torch.Tensor:
            return forged_hook(u) + fast_hook(u)

        return _combined_hook

    def apply_readout(self, h_out: torch.Tensor) -> torch.Tensor:
        out = super().apply_readout(h_out)
        if self._forged_gear is not None:
            out = out + self._forged_gear.apply_readout_delta(h_out)
        return out

    def w_fast_only_norm(self) -> float:
        """Return Frobenius norm of awake ``W_fast`` alone (excluding forged gear)."""
        return super().norm_value()

    def forged_norm(self) -> float:
        if self._forged_gear is None:
            return 0.0
        return float(self._forged_gear.norms.get("total_norm", 0.0))

    def total_effective_pairs(
        self,
        *,
        detach: bool = True,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Return exact lossless low-rank pairs for ``ΔW_total = ΔW_forged + W_fast``.

        Uses exact low-rank concatenation ``([A_forged, A_fast], [B_forged; B_fast])``
        so ``A_tot @ B_tot == A_forged @ B_forged + A_fast @ B_fast`` with zero error.
        """
        fast_pairs = super().as_low_rank_pairs(detach=detach)
        if self._forged_gear is None:
            return fast_pairs
        forged_pairs = self._forged_gear.as_low_rank_pairs(detach=True)
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key in ("core", "readout"):
            af, bf = forged_pairs[key]
            aw, bw = fast_pairs[key]
            af = af.to(device=aw.device, dtype=aw.dtype)
            bf = bf.to(device=bw.device, dtype=bw.dtype)
            a_cat = torch.cat([af, aw], dim=1)  # (D, K + r)
            b_cat = torch.cat([bf, bw], dim=0)  # (K + r, D)
            out[key] = (a_cat, b_cat)
        return out

    def as_low_rank_pairs(
        self,
        *,
        detach: bool = True,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Export combined ``ΔW_forged + W_fast`` for M4 sleep distillation."""
        return self.total_effective_pairs(detach=detach)

    def total_effective_norm(self) -> float:
        with torch.no_grad():
            pairs = self.total_effective_pairs(detach=True)
            cn = float(exact_low_rank_frobenius_norm(*pairs["core"]).item())
            rn = float(exact_low_rank_frobenius_norm(*pairs["readout"]).item())
            return math.sqrt(cn * cn + rn * rn)


# ---------------------------------------------------------------------------
# Fair Adaptive-Halting Inference (Reflects Both Core & Readout ΔW)
# ---------------------------------------------------------------------------


def infer_with_forged_adaptive(
    model: SyncCTMModel,
    prompt_ids: Sequence[int],
    *,
    adapter: DualFastWeightAdapter | ForgedGear | None = None,
    max_ticks: int = 16,
    certainty_threshold: float | None = None,
    min_halt_ticks: int | None = None,
    halt_patience: int | None = None,
    device: torch.device | str = "cpu",
    gold_ids: Sequence[int] | None = None,
    target_mask: Sequence[bool] | None = None,
    collect_trace: bool = False,
) -> dict[str, Any]:
    """Run tick-by-tick adaptive inference where BOTH core and readout ΔW drive halting.

    Uses the exact same halting rule (``certainty >= tau``, ``patience`` consecutive
    stable argmax predictions, ``tick >= min_halt_ticks``, fallback to highest
    certainty tick) for both unadapted and forged runs so thinking-tick comparisons
    across Day 1 -> Day 3 are strictly fair.
    """
    dev = torch.device(device)
    inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
    msk = torch.ones_like(inp, dtype=torch.bool)

    tau = float(
        model.config.default_certainty_threshold
        if certainty_threshold is None
        else certainty_threshold
    )
    min_t = max(
        1,
        int(
            model.config.default_min_halt_ticks
            if min_halt_ticks is None
            else min_halt_ticks
        ),
    )
    patience = max(
        1,
        int(
            model.config.default_halt_patience
            if halt_patience is None
            else halt_patience
        ),
    )
    ticks = max(1, int(max_ticks))

    core_hook = adapter.core_hook(msk) if adapter is not None else None
    active_slots = (
        [i for i, flag in enumerate(target_mask) if flag]
        if target_mask is not None
        else [0]
    )
    if not active_slots:
        active_slots = [0]

    t0 = time.perf_counter()
    with torch.no_grad():
        x_emb, z_task, mask, pos_ids, geom = model._encode_prelude_with_geometry(
            inp, attention_mask=msk
        )
        cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d = geom
        h = model.init_latent(x_emb, mask)
        step_cache = model.core.build_step_cache(
            x_emb, cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d
        )
        bsz, seq_len, _ = h.shape
        batch_idx = torch.arange(bsz, device=dev)
        last_idx = (mask.long().sum(dim=1) - 1).clamp(min=0)
        ans_one_hot = torch.zeros((bsz, seq_len, 1), device=dev, dtype=h.dtype)
        ans_one_hot[batch_idx, last_idx, 0] = 1.0

        history = model.nlm.init_history(bsz, dev, h.dtype)
        alpha, beta = model.synchrony.init_state(bsz, dev, h.dtype)
        gamma = model.synchrony.decay_factors(h.dtype)
        ctrl_state: tuple[torch.Tensor, torch.Tensor] | None = None

        tick_certs: list[float] = []
        tick_tprobs: list[float] = []

        halted = False
        halt_tick = ticks
        stable_streak = 0
        prev_pred: tuple[int, ...] | None = None
        best_cert = -1.0
        best_logits: torch.Tensor | None = None
        best_h_out: torch.Tensor | None = None
        selected_logits: torch.Tensor | None = None
        selected_h_out: torch.Tensor | None = None
        sync_mat_last: torch.Tensor | None = None

        for tick in range(1, ticks + 1):
            step_out = model.step(
                h,
                x_emb,
                z_task,
                history,
                alpha,
                beta,
                ctrl_state,
                tick,
                delta_w=core_hook,
                attention_mask=mask,
                position_ids=pos_ids,
                _step_cache=step_cache,
                _gamma=gamma,
                _batch_idx=batch_idx,
                _last_idx=last_idx,
                _ans_one_hot=ans_one_hot,
                _inv_mask_3d=inv_mask_3d,
            )
            h = step_out["h"]
            history = step_out["history"]
            alpha = step_out["alpha"]
            beta = step_out["beta"]
            ctrl_state = (step_out["ctrl_global"], step_out["ctrl_ans"])
            sync_mat_last = step_out["s_mat"][0].detach().cpu()

            h_out_base = step_out["h_out"]
            if adapter is not None:
                h_out_eff = adapter.apply_readout(h_out_base)
                logits_eff = model.coda(h_out_eff)
            else:
                h_out_eff = h_out_base
                logits_eff = step_out["logits"]

            cert_val = float(
                compute_certainty(logits_eff, pad_id=model.config.pad_id)[0].item()
            )
            cur_pred = tuple(int(v) for v in logits_eff[0].argmax(dim=-1).tolist())

            if collect_trace:
                tick_certs.append(round(cert_val, 5))
                if gold_ids is not None:
                    probs = F.softmax(logits_eff[0], dim=-1)
                    p_joint = 1.0
                    for s_idx in active_slots:
                        p_joint *= float(probs[s_idx, int(gold_ids[s_idx])].item())
                    tick_tprobs.append(round(p_joint, 5))

            if cert_val > best_cert:
                best_cert = cert_val
                best_logits = logits_eff[0].clone()
                best_h_out = h_out_base[0].clone()

            same_pred = True if prev_pred is None else (cur_pred == prev_pred)
            prev_pred = cur_pred

            if cert_val >= tau:
                stable_streak = (stable_streak + 1) if same_pred else 1
            else:
                stable_streak = 0

            if tick >= min_t and stable_streak >= patience:
                halted = True
                halt_tick = tick
                selected_logits = logits_eff[0].clone()
                selected_h_out = h_out_base[0].clone()
                break

        final_logits = (
            selected_logits if (halted and selected_logits is not None) else best_logits
        )
        final_h_out = (
            selected_h_out if (halted and selected_h_out is not None) else best_h_out
        )
        assert final_logits is not None and final_h_out is not None
        final_cert = float(
            compute_certainty(final_logits.unsqueeze(0), pad_id=model.config.pad_id)[0].item()
        )
        pred_ids = tuple(int(v) for v in final_logits.argmax(dim=-1).tolist())

    infer_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pred_ids": pred_ids,
        "halt_tick": halt_tick,
        "certainty": final_cert,
        "z_task": z_task[0].detach().cpu(),
        "h_base": final_h_out.detach().cpu(),
        "logits": final_logits.detach().cpu(),
        "sync_mat_last": sync_mat_last,
        "infer_ms": infer_ms,
        "tick_certainties": tick_certs if collect_trace else None,
        "tick_target_probs": (
            tick_tprobs if (collect_trace and gold_ids is not None) else None
        ),
    }


# ---------------------------------------------------------------------------
# Sleep Replay Data Structures & Experience Buffer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplaySample:
    """Verified episode trajectory retained for functional sleep replay (IDEA-02)."""

    sample_id: str
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, int, int, int]
    target_mask: tuple[bool, bool, bool, bool]
    task_type: TaskType
    surprise: float
    is_priority: bool  # True when episode failed Attempt 1 then recovered via W_fast


@dataclass
class SleepExperience:
    """Complete awake session package handed to ``SleepCycle`` for consolidation."""

    consolidation: ConsolidationRecord
    probe_features: torch.Tensor  # (M, probe_dim) on CPU
    replay_samples: list[ReplaySample]
    task_family: str  # e.g. "logic_chain", "logic_reductio", "code_grid_stack"
    is_standard_anchor: bool = False
    day_recorded: int = 1
    priority_weight: float = 1.0

    @property
    def experience_key(self) -> tuple[str, str, str]:
        return (
            self.consolidation.rule_fingerprint,
            self.task_family,
            self.consolidation.feedback_mode,
        )


@dataclass
class AwakeSessionOutcome:
    """Detailed outcome of an awake session with one-shot forging + W_fast fallback."""

    session_tag: str
    day_idx: int
    task_family: str
    rule_name: str
    rule_fingerprint: str
    feedback_mode: FeedbackMode
    n_probe: int
    n_eval: int
    forge_ms: float
    code_mode: str
    forged_gear_norms: dict[str, float]
    forged_gear_codes: list[float]
    first_try_acc: float
    first_try_slot_acc: float
    retry_final_acc: float
    final_slot_acc: float
    mean_first_try_halt_ticks: float
    mean_total_ticks: float
    total_w_fast_updates: int
    syntax_err_rate: float
    first_try_sequence: str
    final_sequence: str
    episodes: list[EpisodeOutcome]
    consolidation: ConsolidationRecord
    experience: SleepExperience
    forged_gear: ForgedGear | None = None
    hero_trace: dict[str, Any] | None = None
    forged_core_codes: list[float] | None = None
    w_fast_gate_skips: int = 0
    w_fast_gate_attenuated: int = 0
    mean_gate_shield: float = 0.0
    gate_trace: list[dict[str, Any]] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "session_tag": self.session_tag,
            "day_idx": self.day_idx,
            "task_family": self.task_family,
            "rule_name": self.rule_name,
            "rule_fingerprint": self.rule_fingerprint,
            "feedback_mode": self.feedback_mode,
            "n_probe": self.n_probe,
            "n_eval": self.n_eval,
            "forge_ms": round(self.forge_ms, 3),
            "code_mode": self.code_mode,
            "forged_gear_norms": dict(self.forged_gear_norms),
            "forged_gear_codes": list(self.forged_gear_codes),
            "forged_core_codes": (
                list(self.forged_core_codes) if self.forged_core_codes is not None else None
            ),
            "first_try_acc": round(self.first_try_acc, 4),
            "first_try_slot_acc": round(self.first_try_slot_acc, 4),
            "retry_final_acc": round(self.retry_final_acc, 4),
            "final_slot_acc": round(self.final_slot_acc, 4),
            "mean_first_try_halt_ticks": round(self.mean_first_try_halt_ticks, 3),
            "mean_total_ticks": round(self.mean_total_ticks, 3),
            "total_w_fast_updates": int(self.total_w_fast_updates),
            "w_fast_gate_skips": int(self.w_fast_gate_skips),
            "w_fast_gate_attenuated": int(self.w_fast_gate_attenuated),
            "mean_gate_shield": round(self.mean_gate_shield, 4),
            "gate_trace": list(self.gate_trace) if self.gate_trace is not None else None,
            "syntax_err_rate": round(self.syntax_err_rate, 4),
            "first_try_sequence": self.first_try_sequence,
            "final_sequence": self.final_sequence,
            "consolidation_meta": self.consolidation.to_metadata_dict(),
        }


class SleepMemoryBuffer:
    """Stores verified awake ``SleepExperience`` entries across days without forgetting."""

    def __init__(self, max_replay_per_key: int = 24) -> None:
        self.max_replay_per_key = max(1, int(max_replay_per_key))
        self._by_key: dict[tuple[str, str, str], SleepExperience] = {}

    def add_experience(self, exp: SleepExperience) -> None:
        key = exp.experience_key
        if key not in self._by_key:
            self._by_key[key] = exp
            return

        prev = self._by_key[key]
        # Merge probe pools (keep diverse probes from both days) & priority replay samples
        merged_probes = torch.cat([prev.probe_features, exp.probe_features], dim=0)
        if merged_probes.size(0) > 12:
            merged_probes = merged_probes[-12:]

        seen_ids: set[str] = set()
        merged_replay: list[ReplaySample] = []
        # Priority reversal samples first (IDEA-02), then newest successful trajectories
        for item in sorted(
            [*exp.replay_samples, *prev.replay_samples],
            key=lambda r: (int(r.is_priority), r.surprise),
            reverse=True,
        ):
            if item.sample_id not in seen_ids:
                seen_ids.add(item.sample_id)
                merged_replay.append(item)
            if len(merged_replay) >= self.max_replay_per_key:
                break

        # Keep the higher-quality ConsolidationRecord teacher ΔW
        prev_score = prev.consolidation.first_try_acc_late + 0.5 * prev.consolidation.retry_final_acc
        new_score = exp.consolidation.first_try_acc_late + 0.5 * exp.consolidation.retry_final_acc
        best_cons = exp.consolidation if new_score >= prev_score else prev.consolidation

        self._by_key[key] = SleepExperience(
            consolidation=best_cons,
            probe_features=merged_probes,
            replay_samples=merged_replay,
            task_family=exp.task_family,
            is_standard_anchor=exp.is_standard_anchor or prev.is_standard_anchor,
            day_recorded=max(prev.day_recorded, exp.day_recorded),
            priority_weight=max(prev.priority_weight, exp.priority_weight),
        )

    def all_experiences(self) -> list[SleepExperience]:
        return list(self._by_key.values())

    def mutation_experiences(self) -> list[SleepExperience]:
        return [e for e in self._by_key.values() if not e.is_standard_anchor]

    def standard_anchors(self) -> list[SleepExperience]:
        return [e for e in self._by_key.values() if e.is_standard_anchor]

    def __len__(self) -> int:
        return len(self._by_key)


# ---------------------------------------------------------------------------
# Awake Forge + Residual W_fast Agent
# ---------------------------------------------------------------------------


class AwakeForgeAgent:
    """Awake-phase agent combining ``GearSmith`` one-shot forging with M3 ``ThinkLoopAgent``."""

    def __init__(
        self,
        model: SyncCTMModel,
        gear_smith: GearSmith,
        *,
        adapter: CompositeGearAdapter | None = None,
        think_config: ThinkLoopConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        freeze_model_parameters(self.model)

        self.gear_smith = gear_smith.to(self.device)
        self.think_config = think_config or ThinkLoopConfig()
        if adapter is None:
            fw_cfg = DualFastWeightsConfig(
                d_model=self.model.config.d_model,
                core_max_norm=self.gear_smith.config.core_max_norm,
                readout_max_norm=self.gear_smith.config.readout_max_norm,
                ans_only_core=self.gear_smith.config.ans_only_core,
            )
            self.adapter = CompositeGearAdapter(fw_cfg).to(self.device)
        else:
            self.adapter = adapter.to(self.device)

        # Reuse M3 ThinkLoopAgent verbatim for surprise-gated W_fast updates (no M3 edits)
        self.think_agent = ThinkLoopAgent(
            self.model,
            self.adapter,
            self.think_config,
            device=self.device,
        )

    def sleep_reset(self, seed: int | None = None) -> None:
        """Reset awake W_fast, detach forged gear, and clear short-term working memory."""
        self.adapter.clear_forged_gear()
        self.think_agent.sleep_reset(seed=seed)

    def collect_probes(
        self,
        probe_samples: Sequence[GeneratedSample],
        executor: GearLangExecutor,
        *,
        rules: RuleConfig,
        feedback_mode: FeedbackMode | None = None,
    ) -> list[ProbeObservation]:
        """Collect rule-blind ``ProbeObservation`` entries using base model + reality wall."""
        mode = self.think_config.feedback_mode if feedback_mode is None else feedback_mode
        probes: list[ProbeObservation] = []
        for sample in probe_samples:
            enc = sample.encoded
            compiled: CompiledTask = (
                sample.compiled
                if sample.compiled.rules == rules
                else executor.compile_task(sample.episode, rules=rules, record_trace=True)
            )
            base_inf = infer_with_forged_adaptive(
                self.model,
                enc.prompt_ids,
                adapter=None,
                max_ticks=self.think_config.infer_max_ticks,
                certainty_threshold=self.think_config.certainty_threshold,
                device=self.device,
                collect_trace=False,
            )
            ev: ExecutionResult = executor.evaluate(
                compiled,
                list(base_inf["pred_ids"]),
                mode="final_state",
                rules=rules,
            )
            obs_targets = enc.target_ids if mode == "observation" else None
            probes.append(
                build_probe_observation(
                    z_task=base_inf["z_task"],
                    h_base=base_inf["h_base"],
                    base_logits=base_inf["logits"],
                    task_type=enc.task_type,
                    target_mask=enc.target_mask,
                    ok=bool(ev["ok"]),
                    surprise=float(ev["surprise"]),
                    certainty=float(base_inf["certainty"]),
                    halt_tick=int(base_inf["halt_tick"]),
                    error_code=ev["error_code"],
                    max_ticks=self.think_config.infer_max_ticks,
                    observed_target_ids=obs_targets,
                    vocab_size=self.gear_smith.config.vocab_size,
                )
            )
        return probes

    def run_session(
        self,
        samples: Sequence[GeneratedSample],
        executor: GearLangExecutor,
        *,
        rules: RuleConfig = STANDARD_RULES,
        session_tag: str = "session",
        day_idx: int = 1,
        n_probe: int = 2,
        is_standard_anchor: bool = False,
        use_forging: bool = True,
        enable_w_fast: bool = True,
        code_mode: CodeMode | None = None,
        record_hero_trace: bool = False,
    ) -> AwakeSessionOutcome:
        """Run one awake environment session: probe -> forge -> solve unseen stream."""
        if len(samples) <= n_probe:
            raise ValueError(
                f"Need more samples ({len(samples)}) than n_probe ({n_probe})"
            )

        self.sleep_reset()
        probe_samples = list(samples[:n_probe])
        eval_samples = list(samples[n_probe:])
        task_family = samples[0].gen_task_type

        # 1. Rule-blind probe observations from base model + deterministic reality wall
        probes = self.collect_probes(
            probe_samples,
            executor,
            rules=rules,
            feedback_mode=self.think_config.feedback_mode,
        )
        probe_tensor = stack_probe_observations(probes, device=self.device)  # (1, M, F)

        # 2. One-shot Hypernetwork gear forging (<1ms on CPU)
        forged: ForgedGear | None = None
        forge_ms = 0.0
        eff_mode: str = (
            self.gear_smith.config.code_mode if code_mode is None else code_mode
        )
        if use_forging:
            self.gear_smith.eval()
            t0 = time.perf_counter()
            with torch.no_grad():
                forged = self.gear_smith.forge_from_probes(
                    probe_tensor,
                    code_mode=code_mode,
                    squeeze_single=True,
                    metadata={"session_tag": session_tag, "day_idx": day_idx},
                )
            forge_ms = (time.perf_counter() - t0) * 1000.0
            self.adapter.set_forged_gear(forged)
            eff_mode = forged.code_mode

        # 3. Solve unseen evaluation episodes with forged gear + surprise-gated W_fast fallback
        episodes: list[EpisodeOutcome] = []
        replay_samples: list[ReplaySample] = []
        first_halt_ticks: list[int] = []
        total_ticks_list: list[int] = []
        syn_err_attempts = 0
        total_attempts = 0
        total_w_fast_updates = 0
        hero_trace: dict[str, Any] | None = None
        forged_ro_norm = float(forged.norms.get("readout_norm", 0.0)) if forged is not None else 0.0
        forged_core_norm = float(forged.norms.get("core_norm", 0.0)) if forged is not None else 0.0
        forge_ro_ref = float(self.gear_smith.config.readout_max_norm)
        forge_core_ref = float(self.gear_smith.config.core_max_norm)
        gate_skips = 0
        gate_attenuated = 0
        shield_sum = 0.0
        shield_cnt = 0
        gate_trace: list[dict[str, Any]] = []

        max_att = self.think_config.max_retries if enable_w_fast else 1

        for idx, sample in enumerate(eval_samples):
            enc = sample.encoded
            compiled: CompiledTask = (
                sample.compiled
                if sample.compiled.rules == rules
                else executor.compile_task(sample.episode, rules=rules, record_trace=True)
            )
            gold_ids = enc.target_ids
            target_mask = enc.target_mask
            prompt_ids = enc.prompt_ids

            wm_item = _WorkingMemoryItem(
                sample_id=sample.sample_id,
                prompt_ids=prompt_ids,
                task_type=enc.task_type,
                target_mask=target_mask,
                surprise=0.0,
                certainty=0.0,
                observed_target_ids=None,
                rejected_preds=set(),
                last_error_code=None,
            )

            attempts: list[AttemptTrace] = []
            solved_attempt: int | None = None
            peak_surprise = 0.0
            ep_updates = 0
            ep_ticks_sum = 0
            want_trace = record_hero_trace and (idx == 0)
            ep_gate_decision: GateDecision | None = None

            for att_idx in range(1, max_att + 1):
                norm_before = self.adapter.w_fast_only_norm()
                inf = infer_with_forged_adaptive(
                    self.model,
                    prompt_ids,
                    adapter=self.adapter,
                    max_ticks=self.think_config.infer_max_ticks,
                    certainty_threshold=self.think_config.certainty_threshold,
                    device=self.device,
                    gold_ids=gold_ids,
                    target_mask=target_mask,
                    collect_trace=want_trace,
                )
                pred_ids: tuple[int, ...] = inf["pred_ids"]
                pred_tokens = tuple(TOKENIZER.decode(pred_ids, strip_pad=False))
                halt_tick = int(inf["halt_tick"])
                ep_ticks_sum += halt_tick
                if att_idx == 1:
                    first_halt_ticks.append(halt_tick)
                    self.think_agent._z_task_acc.append(inf["z_task"])
                    if inf["sync_mat_last"] is not None:
                        self.think_agent._sync_acc.append(inf["sync_mat_last"])

                ev = executor.evaluate(
                    compiled,
                    list(pred_ids),
                    mode="final_state",
                    rules=rules,
                )
                ok = bool(ev["ok"])
                surprise = float(ev["surprise"])
                err_code = ev["error_code"]
                step_failed = ev["step_failed"]
                s_acc = _slot_accuracy(pred_ids, gold_ids, target_mask)
                peak_surprise = max(peak_surprise, surprise)
                total_attempts += 1
                if err_code == "SYNTAX_ERR":
                    syn_err_attempts += 1

                upd_steps = 0
                loss_before: float | None = None
                loss_after: float | None = None
                upd_ms = 0.0

                is_error_spike = (not ok) and (surprise > 0.0)
                if att_idx == 1:
                    ep_gate_decision = self.think_agent.evaluate_and_record_gate(
                        quality_score=(1.0 if ok else 0.0),
                        is_error_spike=is_error_spike,
                        certainty=float(inf["certainty"]),
                        forged_ro_norm=forged_ro_norm,
                        forged_core_norm=forged_core_norm,
                        forge_ro_norm_ref=forge_ro_ref,
                        forge_core_norm_ref=forge_core_ref,
                    )
                    if is_error_spike and enable_w_fast and self.think_config.noise_gate.enabled:
                        shield_sum += float(ep_gate_decision.shield)
                        shield_cnt += 1
                        if ep_gate_decision.skip:
                            gate_skips += 1
                        elif ep_gate_decision.reason == "attenuated":
                            gate_attenuated += 1
                        gate_trace.append(
                            {
                                "episode": idx,
                                "surprise": round(surprise, 4),
                                "certainty": round(float(inf["certainty"]), 4),
                                "skip": bool(ep_gate_decision.skip),
                                "shield": round(float(ep_gate_decision.shield), 4),
                                "m_forge": round(float(ep_gate_decision.forge_maturity), 4),
                                "r_fit": round(float(ep_gate_decision.fit_confidence), 4),
                                "lr_scale": round(float(ep_gate_decision.lr_scale), 4),
                                "steps": int(ep_gate_decision.steps),
                                "reason": ep_gate_decision.reason,
                            }
                        )

                gate_skipped_this_attempt = False
                if is_error_spike and enable_w_fast:
                    if ep_gate_decision is not None and ep_gate_decision.skip:
                        gate_skipped_this_attempt = True
                    else:
                        wm_item.surprise = max(wm_item.surprise, surprise)
                        wm_item.certainty = float(inf["certainty"])
                        wm_item.rejected_preds.add(pred_ids)
                        wm_item.last_error_code = err_code
                        if self.think_config.feedback_mode == "observation":
                            wm_item.observed_target_ids = gold_ids
                        self.think_agent._upsert_working_memory(wm_item)

                        upd_steps, loss_before, loss_after, upd_ms = (
                            self.think_agent._update_fast_weights(
                                wm_item,
                                surprise=surprise,
                                certainty=float(inf["certainty"]),
                                gate_decision=ep_gate_decision,
                            )
                        )
                        ep_updates += upd_steps
                        total_w_fast_updates += upd_steps

                norm_after = self.adapter.w_fast_only_norm()
                attempts.append(
                    AttemptTrace(
                        attempt_idx=att_idx,
                        pred_ids=pred_ids,
                        pred_tokens=pred_tokens,
                        certainty=float(inf["certainty"]),
                        halt_tick=halt_tick,
                        ok=ok,
                        error_code=err_code,
                        step_failed=step_failed,
                        surprise=surprise,
                        w_fast_norm_before=norm_before,
                        w_fast_norm_after=norm_after,
                        core_norm_after=self.adapter.core_norm(),
                        readout_norm_after=self.adapter.readout_norm(),
                        update_steps_run=upd_steps,
                        update_loss_before=loss_before,
                        update_loss_after=loss_after,
                        infer_ms=float(inf["infer_ms"]),
                        update_ms=upd_ms,
                        slot_accuracy=s_acc,
                        tick_certainties=inf["tick_certainties"],
                        tick_target_probs=inf["tick_target_probs"],
                    )
                )
                if ok:
                    solved_attempt = att_idx
                    break
                if gate_skipped_this_attempt:
                    break

            total_ticks_list.append(ep_ticks_sum)
            first_ok = attempts[0].ok
            final_ok = attempts[-1].ok
            is_priority = (not first_ok) and final_ok and peak_surprise > 0.0
            if is_priority:
                self.think_agent._priority_events.append((peak_surprise, sample.sample_id))

            if want_trace:
                hero_trace = {
                    "sample_id": sample.sample_id,
                    "depth": enc.true_depth,
                    "first_try_ok": first_ok,
                    "final_ok": final_ok,
                    "first_halt_tick": attempts[0].halt_tick,
                    "total_ticks": ep_ticks_sum,
                    "attempts": [
                        {
                            "attempt_idx": a.attempt_idx,
                            "ok": a.ok,
                            "halt_tick": a.halt_tick,
                            "certainty": round(a.certainty, 4),
                            "surprise": round(a.surprise, 4),
                            "update_steps": a.update_steps_run,
                            "tick_certainties": a.tick_certainties or [],
                            "tick_target_probs": a.tick_target_probs or [],
                        }
                        for a in attempts
                    ],
                }

            # Store verified solved trajectories for functional sleep replay
            if final_ok:
                # Target observed only from verified successful final prediction (zero oracle leak)
                verified_target = attempts[-1].pred_ids
                assert len(verified_target) == L_OUT
                replay_samples.append(
                    ReplaySample(
                        sample_id=sample.sample_id,
                        prompt_ids=prompt_ids,
                        target_ids=(
                            verified_target[0],
                            verified_target[1],
                            verified_target[2],
                            verified_target[3],
                        ),
                        target_mask=target_mask,
                        task_type=enc.task_type,
                        surprise=peak_surprise,
                        is_priority=is_priority,
                    )
                )

            episodes.append(
                EpisodeOutcome(
                    sample_id=sample.sample_id,
                    task_type=enc.task_type.value,
                    gen_task_type=sample.gen_task_type,
                    depth=enc.true_depth,
                    rule_variant=rules.name,
                    first_try_ok=first_ok,
                    final_ok=final_ok,
                    solved_attempt=solved_attempt,
                    first_try_slot_acc=attempts[0].slot_accuracy,
                    final_slot_acc=attempts[-1].slot_accuracy,
                    peak_surprise=peak_surprise,
                    total_update_steps=ep_updates,
                    attempts=attempts,
                )
            )

        # Also include verified probe outcomes in replay if solved or observed
        if self.think_config.feedback_mode == "observation":
            for ps in probe_samples:
                enc = ps.encoded
                replay_samples.append(
                    ReplaySample(
                        sample_id=ps.sample_id,
                        prompt_ids=enc.prompt_ids,
                        target_ids=enc.target_ids,
                        target_mask=enc.target_mask,
                        task_type=enc.task_type,
                        surprise=0.85 if not is_standard_anchor else 0.0,
                        is_priority=not is_standard_anchor,
                    )
                )

        # Export M3-compatible ConsolidationRecord (contains combined ΔW_forged + W_fast)
        consolidation = self.think_agent.export_consolidation_record(
            session_tag=session_tag,
            rules=rules,
            episodes=episodes,
        )

        # Build SleepExperience with IDEA-02 priority weighting
        priority_weight = 1.0 + float(consolidation.peak_surprise) + max(
            0.0, float(consolidation.adaptation_gain)
        )
        exp = SleepExperience(
            consolidation=consolidation,
            probe_features=probe_tensor[0].detach().cpu(),  # (M, F)
            replay_samples=replay_samples,
            task_family=task_family,
            is_standard_anchor=is_standard_anchor,
            day_recorded=day_idx,
            priority_weight=priority_weight,
        )

        n_ep = max(1, len(episodes))
        first_acc = sum(1 for e in episodes if e.first_try_ok) / float(n_ep)
        first_slot = sum(e.first_try_slot_acc for e in episodes) / float(n_ep)
        retry_acc = sum(1 for e in episodes if e.final_ok) / float(n_ep)
        final_slot = sum(e.final_slot_acc for e in episodes) / float(n_ep)

        return AwakeSessionOutcome(
            session_tag=session_tag,
            day_idx=day_idx,
            task_family=task_family,
            rule_name=rules.name,
            rule_fingerprint=rules.fingerprint(),
            feedback_mode=self.think_config.feedback_mode,
            n_probe=len(probe_samples),
            n_eval=len(eval_samples),
            forge_ms=forge_ms,
            code_mode=eff_mode,
            forged_gear_norms=(
                dict(forged.norms)
                if forged is not None
                else {
                    "core_norm": 0.0,
                    "readout_norm": 0.0,
                    "total_norm": 0.0,
                    "within_bounds": True,
                }
            ),
            forged_gear_codes=(
                forged.codes_list(0)
                if forged is not None
                else [0.0] * self.gear_smith.config.n_gears
            ),
            first_try_acc=first_acc,
            first_try_slot_acc=first_slot,
            retry_final_acc=retry_acc,
            final_slot_acc=final_slot,
            mean_first_try_halt_ticks=sum(first_halt_ticks) / float(max(1, len(first_halt_ticks))),
            mean_total_ticks=sum(total_ticks_list) / float(max(1, len(total_ticks_list))),
            total_w_fast_updates=total_w_fast_updates,
            syntax_err_rate=syn_err_attempts / float(max(1, total_attempts)),
            first_try_sequence="".join("O" if e.first_try_ok else "." for e in episodes),
            final_sequence="".join("O" if e.final_ok else "." for e in episodes),
            episodes=episodes,
            consolidation=consolidation,
            experience=exp,
            forged_gear=forged,
            hero_trace=hero_trace,
            forged_core_codes=(
                forged.core_codes_list(0) if forged is not None else None
            ),
            w_fast_gate_skips=gate_skips,
            w_fast_gate_attenuated=gate_attenuated,
            mean_gate_shield=(shield_sum / float(shield_cnt)) if shield_cnt > 0 else 0.0,
            gate_trace=gate_trace if gate_trace else None,
        )


# ---------------------------------------------------------------------------
# Sleep Phase Consolidation Engine (Distilling GearSmith + Resetting W_fast)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SleepConfig:
    """Hyperparameters for night-time GearSmith sleep consolidation."""

    steps: int = 80
    lr: float = 3.5e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    dw_loss_weight: float = 0.55
    dw_cosine_weight: float = 0.25
    func_loss_weight: float = 1.8
    early_tick_weight: float = 0.90
    early_cert_weight: float = 1.5
    early_cert_target: float = 0.955
    standard_anchor_weight: float = 2.0
    code_l1_weight: float = 0.012
    func_ticks: int = 8
    early_ticks: tuple[int, ...] = (2, 3, 4, 5)
    batch_replay_k: int = 6
    inactive_slot_weight: float = 0.25
    min_retry_acc_to_consolidate: float = 0.65
    layered_core_curriculum: bool = False
    code_core_only_prob: float = 0.50
    code_core_only_weight: float = 1.25
    code_func_weight_mult: float = 1.40
    code_core_dw_weight_mult: float = 3.0
    code_gen_quality_floor: float = 0.72
    code_readout_l2_weight: float = 1.50
    code_readout_dw_scale: float = 0.05
    logic_core_l2_weight: float = 0.80
    seed: int = 42

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if self.lr <= 0.0:
            raise ValueError("lr must be > 0")
        if self.func_ticks < 2:
            raise ValueError("func_ticks must be >= 2")
        if self.batch_replay_k < 1:
            raise ValueError("batch_replay_k must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SleepReport:
    """Structured telemetry emitted after each night's sleep consolidation."""

    night_idx: int
    steps_run: int
    elapsed_sec: float
    n_experiences_used: int
    n_mutation_rules: int
    n_standard_anchors: int
    loss_start: float
    loss_end: float
    dw_loss_end: float
    func_loss_end: float
    anchor_loss_end: float
    loss_curve: list[float]
    base_sha256_unchanged: bool
    w_fast_reset_norm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _teacher_matrix(pair: tuple[torch.Tensor, torch.Tensor], device: torch.device) -> torch.Tensor:
    a_m, b_m = pair
    return (a_m.detach().float().to(device) @ b_m.detach().float().to(device))


def _matrix_distill_loss(
    w_pred: torch.Tensor,
    w_target: torch.Tensor,
    *,
    cosine_weight: float = 0.25,
) -> torch.Tensor:
    """Rotation-invariant ΔW distillation loss on effective matrix space (MSE + cosine)."""
    mse = F.mse_loss(w_pred, w_target)
    t_norm = torch.linalg.norm(w_target, ord="fro")
    if float(t_norm.item()) < 1e-6:
        return mse
    p_flat = w_pred.reshape(-1)
    t_flat = w_target.reshape(-1)
    cos = F.cosine_similarity(p_flat.unsqueeze(0), t_flat.unsqueeze(0), eps=1e-8).squeeze(0)
    return mse + cosine_weight * (1.0 - cos)


def _functional_multitick_replay_loss(
    model: SyncCTMModel,
    forged_gear: ForgedGear,
    replay_batch: Sequence[ReplaySample],
    *,
    func_ticks: int,
    early_ticks: Sequence[int],
    early_tick_weight: float,
    early_cert_weight: float = 1.5,
    early_cert_target: float = 0.955,
    inactive_slot_weight: float,
    device: torch.device,
) -> torch.Tensor:
    """Propagate gradients through frozen SyncCTM into ``forged_gear`` across multiple ticks.

    Supervising BOTH the final tick ``T`` and early ticks (e.g. ``t=2, 3, 4``) trains
    ``GearSmith`` to forge gears that align the latent trajectory early, shortening
    adaptive-halting ticks on subsequent days while keeping base core weights frozen.
    """
    ids, mask = _pad_prompt_batch([r.prompt_ids for r in replay_batch], device=device)
    targets = torch.tensor([r.target_ids for r in replay_batch], dtype=torch.long, device=device)
    slot_w = torch.tensor(
        [
            [1.0 if flag else inactive_slot_weight for flag in r.target_mask]
            for r in replay_batch
        ],
        dtype=torch.float32,
        device=device,
    )
    sample_w = torch.tensor(
        [1.5 if r.is_priority else 1.0 for r in replay_batch],
        dtype=torch.float32,
        device=device,
    )
    sample_w = sample_w / sample_w.mean().clamp(min=1e-6)

    x_emb, z_task, mask_eff, pos_ids, geom = model._encode_prelude_with_geometry(
        ids, attention_mask=mask
    )
    cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d = geom
    h = model.init_latent(x_emb, mask_eff)
    step_cache = model.core.build_step_cache(
        x_emb, cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d
    )
    bsz, seq_len, _ = h.shape
    batch_idx = torch.arange(bsz, device=device)
    last_idx = (mask_eff.long().sum(dim=1) - 1).clamp(min=0)
    ans_one_hot = torch.zeros((bsz, seq_len, 1), device=device, dtype=h.dtype)
    ans_one_hot[batch_idx, last_idx, 0] = 1.0

    history = model.nlm.init_history(bsz, device, h.dtype)
    alpha, beta = model.synchrony.init_state(bsz, device, h.dtype)
    gamma = model.synchrony.decay_factors(h.dtype)
    ctrl_state: tuple[torch.Tensor, torch.Tensor] | None = None
    core_hook = forged_gear.core_hook(mask_eff)

    early_set = {int(t) for t in early_ticks if 1 <= int(t) < func_ticks}
    early_losses: list[torch.Tensor] = []
    early_cert_losses: list[torch.Tensor] = []
    final_loss: torch.Tensor | None = None
    final_cert_loss: torch.Tensor | None = None

    def _ce_and_cert_for_h_out(h_out_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_eff = forged_gear.apply_readout(h_out_t)
        logits_t = model.coda(h_eff)  # (B, L_OUT, V)
        ce = F.cross_entropy(
            logits_t.reshape(-1, logits_t.size(-1)),
            targets.reshape(-1),
            reduction="none",
        ).reshape(bsz, L_OUT)
        per_sample = (ce * slot_w).sum(dim=1) / slot_w.sum(dim=1).clamp(min=1e-6)
        ce_loss = (per_sample * sample_w).mean()

        # Correctness-gated differentiable certainty margin: once a tick predicts the
        # right token, sharpen certainty past tau=0.92 so adaptive halting fires earlier
        # without ever rewarding confident errors on deep OOD problems.
        cert_t = compute_certainty(logits_t, pad_id=model.config.pad_id)  # (B,)
        p_correct = torch.exp(-per_sample.detach()).clamp(0.15, 1.0)
        cert_margin = F.relu(float(early_cert_target) - cert_t)
        cert_loss = (cert_margin * p_correct * sample_w).mean()
        return ce_loss, cert_loss

    for tick in range(1, func_ticks + 1):
        step_out = model.step(
            h,
            x_emb,
            z_task,
            history,
            alpha,
            beta,
            ctrl_state,
            tick,
            delta_w=core_hook,
            attention_mask=mask_eff,
            position_ids=pos_ids,
            _step_cache=step_cache,
            _gamma=gamma,
            _batch_idx=batch_idx,
            _last_idx=last_idx,
            _ans_one_hot=ans_one_hot,
            _inv_mask_3d=inv_mask_3d,
        )
        h = step_out["h"]
        history = step_out["history"]
        alpha = step_out["alpha"]
        beta = step_out["beta"]
        ctrl_state = (step_out["ctrl_global"], step_out["ctrl_ans"])

        if tick in early_set:
            e_ce, e_cert = _ce_and_cert_for_h_out(step_out["h_out"])
            early_losses.append(e_ce)
            early_cert_losses.append(e_cert)
        if tick == func_ticks:
            final_loss, final_cert_loss = _ce_and_cert_for_h_out(step_out["h_out"])

    assert final_loss is not None and final_cert_loss is not None
    total = final_loss + 0.35 * float(early_cert_weight) * final_cert_loss
    if early_losses and early_tick_weight > 0.0:
        total = total + float(early_tick_weight) * torch.stack(early_losses).mean()
    if early_cert_losses and early_cert_weight > 0.0:
        total = total + float(early_cert_weight) * torch.stack(early_cert_losses).mean()
    return total


class SleepCycle:
    """Sleep-phase consolidation engine updating ``GearSmith`` from awake trajectories."""

    def __init__(
        self,
        model: SyncCTMModel,
        gear_smith: GearSmith,
        config: SleepConfig | None = None,
        *,
        buffer: SleepMemoryBuffer | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        freeze_model_parameters(self.model)
        self.gear_smith = gear_smith.to(self.device)
        self.config = config or SleepConfig()
        self.buffer = buffer if buffer is not None else SleepMemoryBuffer()
        self._rng = random.Random(self.config.seed)

    def record_experience(self, exp: SleepExperience) -> bool:
        """Accept verified awake experiences (quality-gated per INV-4)."""
        if exp.is_standard_anchor:
            self.buffer.add_experience(exp)
            return True
        cons = exp.consolidation
        if (
            cons.retry_final_acc < self.config.min_retry_acc_to_consolidate
            and cons.first_try_acc_late < self.config.min_retry_acc_to_consolidate
        ):
            return False
        self.buffer.add_experience(exp)
        return True

    def record_consolidation_record(
        self,
        record: ConsolidationRecord,
        probe_features: torch.Tensor,
        *,
        replay_samples: Sequence[ReplaySample] = (),
        task_family: str = "logic_chain",
        is_standard_anchor: bool = False,
        day_recorded: int = 1,
    ) -> bool:
        """Direct entry point accepting an M3 ``ConsolidationRecord`` verbatim."""
        feats = probe_features.detach().float().cpu()
        if feats.ndim == 1:
            feats = feats.unsqueeze(0)
        p_weight = 1.0 + float(record.peak_surprise) + max(0.0, float(record.adaptation_gain))
        exp = SleepExperience(
            consolidation=record,
            probe_features=feats,
            replay_samples=list(replay_samples),
            task_family=task_family,
            is_standard_anchor=is_standard_anchor,
            day_recorded=day_recorded,
            priority_weight=p_weight,
        )
        return self.record_experience(exp)

    def _sample_probe_subset(self, probe_features: torch.Tensor) -> torch.Tensor:
        """Subsample 1..M probes so GearSmith generalizes to single-probe & multi-probe contexts."""
        m = int(probe_features.size(0))
        if m <= 1:
            return probe_features.unsqueeze(0).to(self.device)
        # Alternate between 1-probe, 2-probe, and full pool
        k = self._rng.choice([1, min(2, m), m])
        idx = self._rng.sample(range(m), k)
        return probe_features[idx].unsqueeze(0).to(self.device)

    def consolidate(
        self,
        night_idx: int = 1,
        *,
        agent: AwakeForgeAgent | ThinkLoopAgent | None = None,
        steps: int | None = None,
        early_ticks: Sequence[int] | None = None,
        early_tick_weight: float | None = None,
        early_cert_weight: float | None = None,
        dw_loss_weight: float | None = None,
    ) -> SleepReport:
        """Run one sleep consolidation phase updating ONLY ``GearSmith`` then resetting ``W_fast``."""
        t0 = time.perf_counter()
        sha_before = model_weights_sha256(self.model)
        freeze_model_parameters(self.model)

        mutations = self.buffer.mutation_experiences()
        anchors = self.buffer.standard_anchors()
        n_steps = self.config.steps if steps is None else int(steps)
        eff_early_ticks = self.config.early_ticks if early_ticks is None else tuple(early_ticks)
        eff_early_w = (
            self.config.early_tick_weight
            if early_tick_weight is None
            else float(early_tick_weight)
        )
        eff_cert_w = (
            self.config.early_cert_weight
            if early_cert_weight is None
            else float(early_cert_weight)
        )
        eff_dw_w = (
            self.config.dw_loss_weight
            if dw_loss_weight is None
            else float(dw_loss_weight)
        )

        if not mutations and not anchors:
            w_reset_norm = 0.0
            if agent is not None:
                agent.sleep_reset()
                if isinstance(agent, AwakeForgeAgent):
                    w_reset_norm = agent.adapter.w_fast_only_norm()
                else:
                    w_reset_norm = agent.adapter.norm_value()
            return SleepReport(
                night_idx=night_idx,
                steps_run=0,
                elapsed_sec=round(time.perf_counter() - t0, 3),
                n_experiences_used=0,
                n_mutation_rules=0,
                n_standard_anchors=0,
                loss_start=0.0,
                loss_end=0.0,
                dw_loss_end=0.0,
                func_loss_end=0.0,
                anchor_loss_end=0.0,
                loss_curve=[],
                base_sha256_unchanged=(model_weights_sha256(self.model) == sha_before),
                w_fast_reset_norm=w_reset_norm,
            )

        # Precompute RISK-02 feasible teacher ΔW target matrices on device
        core_cap = float(self.gear_smith.config.core_max_norm)
        read_cap = float(self.gear_smith.config.readout_max_norm)
        teacher_targets: list[tuple[torch.Tensor, torch.Tensor]] = []
        for exp in mutations:
            pairs = exp.consolidation.delta_w_pairs
            w_core_t = _teacher_matrix(pairs["core"], self.device)
            w_read_t = (
                _teacher_matrix(pairs["readout"], self.device)
                if "readout" in pairs
                else torch.zeros_like(w_core_t)
            )
            c_norm = float(torch.linalg.norm(w_core_t, ord="fro").item())
            if c_norm > core_cap:
                w_core_t = w_core_t * (core_cap / c_norm)
            r_norm = float(torch.linalg.norm(w_read_t, ord="fro").item())
            if r_norm > read_cap:
                w_read_t = w_read_t * (read_cap / r_norm)
            teacher_targets.append((w_core_t, w_read_t))

        # Warm-start learning rate across nights so Night 2+ refines rather than destabilizes
        eff_lr = self.config.lr / math.sqrt(float(max(1, night_idx)))
        self.gear_smith.train()
        optimizer = torch.optim.AdamW(
            self.gear_smith.parameters(),
            lr=eff_lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, n_steps), eta_min=eff_lr * 0.12
        )

        loss_curve: list[float] = []
        last_dw = 0.0
        last_func = 0.0
        last_anchor = 0.0

        for _ in range(n_steps):
            optimizer.zero_grad(set_to_none=True)

            dw_terms: list[torch.Tensor] = []
            func_terms: list[torch.Tensor] = []
            code_l1_terms: list[torch.Tensor] = []

            for exp, (w_core_t, w_read_t) in zip(mutations, teacher_targets):
                p_sub = self._sample_probe_subset(exp.probe_features)
                forged = self.gear_smith.forge_from_probes(
                    p_sub,
                    squeeze_single=True,
                )
                w_core_p, w_read_p = forged.effective_matrices()

                l_dw_core = _matrix_distill_loss(
                    w_core_p, w_core_t, cosine_weight=self.config.dw_cosine_weight
                )
                l_dw_read = _matrix_distill_loss(
                    w_read_p, w_read_t, cosine_weight=self.config.dw_cosine_weight
                )
                is_code_exp = exp.task_family.startswith("code_")
                # Weight by observed teacher generalization quality so noisy per-episode domains
                # still get an orthogonal gear slot without destabilizing Logic rule distillation.
                # Under IDEA-06 layered_core_curriculum, verified Code trajectories (high retry_final_acc)
                # receive a functional replay floor + core-only auxiliary branch so gradients reach
                # the recurrent core ΔW instead of collapsing to readout-only shortcuts.
                gen_quality = max(0.18, float(exp.consolidation.first_try_acc_late))
                if (
                    self.config.layered_core_curriculum
                    and is_code_exp
                    and float(exp.consolidation.retry_final_acc) >= self.config.min_retry_acc_to_consolidate
                ):
                    func_quality = max(gen_quality, float(self.config.code_gen_quality_floor))
                    core_dw_mult = 2.0 * float(self.config.code_core_dw_weight_mult)
                else:
                    func_quality = gen_quality
                    core_dw_mult = 2.0

                # Scale core term by norm ratio so small core ΔW is not drowned by readout ΔW
                read_dw_mult = (
                    float(self.config.code_readout_dw_scale)
                    if (self.config.layered_core_curriculum and is_code_exp)
                    else 1.0
                )
                dw_term = exp.priority_weight * gen_quality * (
                    core_dw_mult * l_dw_core + read_dw_mult * l_dw_read
                )
                if self.config.layered_core_curriculum:
                    if is_code_exp and self.config.code_readout_l2_weight > 0.0:
                        dw_term = dw_term + float(self.config.code_readout_l2_weight) * (
                            w_read_p.pow(2).sum() + 0.5 * forged.gear_codes.pow(2).mean()
                        )
                    elif (not is_code_exp) and self.config.logic_core_l2_weight > 0.0:
                        core_reg = w_core_p.pow(2).sum()
                        if forged.core_codes is not None:
                            core_reg = core_reg + 0.5 * forged.core_codes.pow(2).mean()
                        dw_term = dw_term + float(self.config.logic_core_l2_weight) * core_reg
                dw_terms.append(dw_term)
                code_l1_terms.append(forged.gear_codes.abs().mean())
                if forged.core_codes is not None:
                    code_l1_terms.append(forged.core_codes.abs().mean())

                if self.config.func_loss_weight > 0.0 and exp.replay_samples:
                    k_rep = min(self.config.batch_replay_k, len(exp.replay_samples))
                    # Prioritize IDEA-02 high-surprise reversals + uniform coverage
                    prio_pool = [r for r in exp.replay_samples if r.is_priority]
                    chosen: list[ReplaySample] = []
                    if prio_pool:
                        k_p = min(len(prio_pool), max(1, (k_rep + 1) // 2))
                        chosen.extend(self._rng.sample(prio_pool, k_p))
                    rem = k_rep - len(chosen)
                    if rem > 0:
                        rem_pool = [r for r in exp.replay_samples if r not in chosen]
                        if rem_pool:
                            chosen.extend(self._rng.sample(rem_pool, min(rem, len(rem_pool))))
                    if chosen:
                        if self.config.layered_core_curriculum and is_code_exp:
                            # Code programs require multi-step spatial/state tracing; avoid forcing
                            # premature tick-2/3 certainty halting and route primary gradient into
                            # the recurrent core ΔW (forged.without_readout()) so readout cannot
                            # memorize per-episode coordinates.
                            code_early_ticks = tuple(
                                t for t in (self.config.func_ticks - 2, self.config.func_ticks - 1) if t >= 2
                            )
                            l_func_core = _functional_multitick_replay_loss(
                                self.model,
                                forged.without_readout(),
                                chosen,
                                func_ticks=self.config.func_ticks,
                                early_ticks=code_early_ticks,
                                early_tick_weight=0.30,
                                early_cert_weight=0.0,
                                early_cert_target=self.config.early_cert_target,
                                inactive_slot_weight=self.config.inactive_slot_weight,
                                device=self.device,
                            )
                            func_terms.append(
                                func_quality * float(self.config.code_core_only_weight) * l_func_core
                            )
                            if self._rng.random() < float(self.config.code_core_only_prob):
                                l_func_full = _functional_multitick_replay_loss(
                                    self.model,
                                    forged,
                                    chosen,
                                    func_ticks=self.config.func_ticks,
                                    early_ticks=code_early_ticks,
                                    early_tick_weight=0.30,
                                    early_cert_weight=0.0,
                                    early_cert_target=self.config.early_cert_target,
                                    inactive_slot_weight=self.config.inactive_slot_weight,
                                    device=self.device,
                                )
                                func_terms.append(
                                    func_quality * float(self.config.code_func_weight_mult) * l_func_full
                                )
                        else:
                            l_func = _functional_multitick_replay_loss(
                                self.model,
                                forged,
                                chosen,
                                func_ticks=self.config.func_ticks,
                                early_ticks=eff_early_ticks,
                                early_tick_weight=eff_early_w,
                                early_cert_weight=eff_cert_w,
                                early_cert_target=self.config.early_cert_target,
                                inactive_slot_weight=self.config.inactive_slot_weight,
                                device=self.device,
                            )
                            func_terms.append(func_quality * l_func)

            anchor_terms: list[torch.Tensor] = []
            for anc in anchors:
                p_sub = self._sample_probe_subset(anc.probe_features)
                # Defense-in-depth: regularize the UNGATED router output toward zero on standard
                # anchors as well, complementing the structural zero-surprise safety gate.
                z_ctx_a = self.gear_smith.encode_context(p_sub)
                forged_a = self.gear_smith.forge(
                    z_ctx_a,
                    surprise_gate=None,
                    squeeze_single=True,
                )
                w_core_a, w_read_a = forged_a.effective_matrices()
                # Standard world must emit ~0 ΔW and ~0 gear codes (INV-4 protection)
                anchor_loss_i = (
                    w_core_a.pow(2).mean()
                    + w_read_a.pow(2).mean()
                    + 0.25 * forged_a.gear_codes.pow(2).mean()
                )
                if forged_a.core_codes is not None:
                    anchor_loss_i = anchor_loss_i + 0.25 * forged_a.core_codes.pow(2).mean()
                anchor_terms.append(anchor_loss_i)

            loss_dw = (
                torch.stack(dw_terms).mean()
                if dw_terms
                else torch.zeros((), device=self.device)
            )
            loss_func = (
                torch.stack(func_terms).mean()
                if func_terms
                else torch.zeros((), device=self.device)
            )
            loss_anchor = (
                torch.stack(anchor_terms).mean()
                if anchor_terms
                else torch.zeros((), device=self.device)
            )
            loss_l1 = (
                torch.stack(code_l1_terms).mean()
                if code_l1_terms
                else torch.zeros((), device=self.device)
            )

            total_loss = (
                eff_dw_w * loss_dw
                + self.config.func_loss_weight * loss_func
                + self.config.standard_anchor_weight * loss_anchor
                + self.config.code_l1_weight * loss_l1
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.gear_smith.parameters(),
                max_norm=self.config.grad_clip_norm,
            )
            optimizer.step()
            scheduler.step()

            loss_val = float(total_loss.detach().item())
            loss_curve.append(round(loss_val, 5))
            last_dw = float(loss_dw.detach().item())
            last_func = float(loss_func.detach().item())
            last_anchor = float(loss_anchor.detach().item())

        self.gear_smith.eval()

        # Reset awake W_fast to exact zero at end of sleep (INV-4 two-stage plasticity)
        w_reset_norm = 0.0
        if agent is not None:
            agent.sleep_reset()
            if isinstance(agent, AwakeForgeAgent):
                w_reset_norm = agent.adapter.w_fast_only_norm()
            else:
                w_reset_norm = agent.adapter.norm_value()

        sha_after = model_weights_sha256(self.model)
        return SleepReport(
            night_idx=night_idx,
            steps_run=n_steps,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            n_experiences_used=len(mutations) + len(anchors),
            n_mutation_rules=len(mutations),
            n_standard_anchors=len(anchors),
            loss_start=loss_curve[0] if loss_curve else 0.0,
            loss_end=loss_curve[-1] if loss_curve else 0.0,
            dw_loss_end=round(last_dw, 5),
            func_loss_end=round(last_func, 5),
            anchor_loss_end=round(last_anchor, 5),
            loss_curve=loss_curve,
            base_sha256_unchanged=(sha_before == sha_after),
            w_fast_reset_norm=round(w_reset_norm, 8),
        )
