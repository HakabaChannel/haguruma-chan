"""M3 Online Surprise-Gated ThinkLoop Agent (T-M3-01).

Connects three Stage 1 organs without mutating the frozen SyncCTM core (INV-3, INV-4):
  1. Frozen ``SyncCTMModel`` (adaptive-halting continuous latent thinker)
  2. ``GearLangExecutor`` (deterministic reality wall returning exact surprise)
  3. ``DualFastWeightAdapter`` (thin parallel W_fast updated ONLY when surprise > 0)

Supports two strictly separated feedback regimes to guarantee zero hidden label leakage:
  - ``"surprise_only"``: Uses ONLY ``(ok, error_code, surprise)`` from the reality wall.
    Never inspects gold tokens; applies bounded-gradient counterfactual repulsion +
    valid-candidate redistribution so Logic mutations adapt from contradiction signals alone.
  - ``"observation"``: After a prediction fails on episode q_k, observes the actual
    environment outcome y_obs^(k) and updates W_fast via surprise-gated prediction error.
    True cross-problem adaptation is measured on UNSEEN subsequent episodes q_{k+1}
    BEFORE observation (first-try zero-retry accuracy).

Also emits ``ConsolidationRecord`` snapshots for seamless M4 GearSmith / SleepCycle
distillation (including IDEA-02 peak-surprise prioritization metadata).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import time
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from haguruma.env.executor import CompiledTask, ExecutionResult, GearLangExecutor
from haguruma.env.gearlang import (
    L_OUT,
    PAD_ID,
    RuleConfig,
    STANDARD_RULES,
    TOKENIZER,
    TOKEN_TO_ID,
    TaskType,
)
from haguruma.env.generator import GeneratedSample
from haguruma.models.fast_weights import (
    DualFastWeightAdapter,
    DualFastWeightsConfig,
    FastWeightAdapter,
    freeze_model_parameters,
)
from haguruma.models.sync_ctm import SyncCTMModel, compute_certainty

FeedbackMode = Literal["surprise_only", "observation"]

_T_ID = TOKEN_TO_ID["T"]
_F_ID = TOKEN_TO_ID["F"]
_CONTRA_ID = TOKEN_TO_ID["CONTRA"]
_UNK_ID = TOKEN_TO_ID["UNK"]


@dataclass(frozen=True)
class NoiseGateConfig:
    """IDEA-07 adaptive sensory noise gate for W_fast firing & LR attenuation."""

    enabled: bool = False  # Default False preserves 100% M3 standalone compatibility
    forge_ro_norm_ref: float = 2.0
    forge_core_norm_ref: float = 0.55
    ema_alpha: float = 0.30
    acc_low: float = 0.45
    acc_high: float = 0.80
    steady_warmup_episodes: int = 4
    steady_acc_threshold: float = 0.80
    skip_shield_threshold: float = 0.75
    streak_shield_factors: tuple[float, float, float] = (1.0, 0.35, 0.0)
    lr_attenuation: float = 0.70
    step_attenuation: float = 0.65
    anchor_reg_boost: float = 4.0
    decay_penalty: float = 0.04

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FastWeightGateState:
    """Per-session running state for IDEA-07 sensory noise gate."""

    seen_episodes: int = 0
    ema_acc: float = 0.50
    ema_certainty: float = 0.50
    error_streak: int = 0
    skipped_updates: int = 0
    attenuated_updates: int = 0


@dataclass(frozen=True)
class GateDecision:
    """Per-episode W_fast gating & attenuation decision."""

    skip: bool
    shield: float
    forge_maturity: float
    fit_confidence: float
    lr_scale: float
    steps: int
    anchor_reg_scale: float
    decay_delta: float
    reason: str


@dataclass(frozen=True)
class ThinkLoopConfig:
    """Hyperparameters for online surprise-triggered Fast Weights adaptation."""

    feedback_mode: FeedbackMode = "observation"
    max_retries: int = 3
    infer_max_ticks: int = 16
    certainty_threshold: float | None = None
    update_ticks: int = 8
    update_steps_per_surprise: int = 6
    core_lr: float = 0.012
    readout_lr: float = 0.06
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    anchor_reg: float = 1e-2
    core_aux_loss_weight: float = 0.15
    inactive_slot_weight: float = 0.25
    repulsion_damp: float = 0.95
    working_memory_size: int = 12
    replay_batch_size: int = 8
    decay_on_surprise: float = 0.99
    min_surprise_gate: float = 0.35
    enable_adaptation: bool = True
    noise_gate: NoiseGateConfig = field(default_factory=NoiseGateConfig)
    core_first_warmup_steps: int = 0
    core_first_readout_lr_mult: float = 0.25

    def __post_init__(self) -> None:
        if self.feedback_mode not in ("surprise_only", "observation"):
            raise ValueError(f"Unsupported feedback_mode: {self.feedback_mode!r}")
        if self.max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        if self.infer_max_ticks < 1 or self.update_ticks < 1:
            raise ValueError("infer_max_ticks and update_ticks must be >= 1")
        if self.update_steps_per_surprise < 1:
            raise ValueError("update_steps_per_surprise must be >= 1")
        if self.core_lr <= 0.0 or self.readout_lr <= 0.0:
            raise ValueError("core_lr and readout_lr must be > 0")
        if not (0.0 <= self.core_aux_loss_weight <= 1.0):
            raise ValueError("core_aux_loss_weight must lie in [0, 1]")
        if not (0.0 < self.repulsion_damp < 1.0):
            raise ValueError("repulsion_damp must lie in (0, 1)")
        if self.working_memory_size < 1 or self.replay_batch_size < 1:
            raise ValueError("working_memory_size and replay_batch_size must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AttemptTrace:
    """Single attempt record inside an episode (inference + reality-wall evaluation)."""

    attempt_idx: int  # 1-indexed
    pred_ids: tuple[int, ...]
    pred_tokens: tuple[str, ...]
    certainty: float
    halt_tick: int
    ok: bool
    error_code: str | None
    step_failed: int | None
    surprise: float
    w_fast_norm_before: float
    w_fast_norm_after: float
    core_norm_after: float
    readout_norm_after: float
    update_steps_run: int
    update_loss_before: float | None
    update_loss_after: float | None
    infer_ms: float
    update_ms: float
    slot_accuracy: float
    nlm_trajectory: list[list[float]] | None = None
    h_out_trajectory: list[list[float]] | None = None
    tick_certainties: list[float] | None = None
    tick_target_probs: list[float] | None = None


@dataclass
class EpisodeOutcome:
    """Result of running ThinkLoopAgent on one GearLang episode."""

    sample_id: str
    task_type: str
    gen_task_type: str
    depth: int
    rule_variant: str
    first_try_ok: bool
    final_ok: bool
    solved_attempt: int | None  # 1..max_retries or None
    first_try_slot_acc: float
    final_slot_acc: float
    peak_surprise: float
    total_update_steps: int
    attempts: list[AttemptTrace]


@dataclass
class ConsolidationRecord:
    """M4-ready sleep-distillation record exported after an online adaptation session."""

    session_tag: str
    rule_name: str
    rule_fingerprint: str
    feedback_mode: FeedbackMode
    n_episodes: int
    first_try_acc_early: float
    first_try_acc_late: float
    adaptation_gain: float
    retry_final_acc: float
    peak_surprise: float
    w_fast_norm: float
    core_norm: float
    readout_norm: float
    z_task_summary: torch.Tensor  # (D,) mean task embedding of adapted episodes
    sync_summary: torch.Tensor | None  # (G, G) mean final synchrony matrix if recorded
    delta_w_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]  # {"core": (A,B), "readout": (A,B)}
    priority_sample_ids: tuple[str, ...]  # IDEA-02: highest-surprise reversal trajectories

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize JSON-safe summary (tensors omitted for lightweight metrics logs)."""
        return {
            "session_tag": self.session_tag,
            "rule_name": self.rule_name,
            "rule_fingerprint": self.rule_fingerprint,
            "feedback_mode": self.feedback_mode,
            "n_episodes": self.n_episodes,
            "first_try_acc_early": round(self.first_try_acc_early, 4),
            "first_try_acc_late": round(self.first_try_acc_late, 4),
            "adaptation_gain": round(self.adaptation_gain, 4),
            "retry_final_acc": round(self.retry_final_acc, 4),
            "peak_surprise": round(self.peak_surprise, 4),
            "w_fast_norm": round(self.w_fast_norm, 6),
            "core_norm": round(self.core_norm, 6),
            "readout_norm": round(self.readout_norm, 6),
            "delta_w_shapes": {
                k: [list(v[0].shape), list(v[1].shape)]
                for k, v in self.delta_w_pairs.items()
            },
            "priority_sample_ids": list(self.priority_sample_ids),
        }


@dataclass
class StreamOutcome:
    """Aggregated result over a sequence of unseen episodes under one rule environment."""

    rule_name: str
    feedback_mode: FeedbackMode
    episodes: list[EpisodeOutcome]
    consolidation: ConsolidationRecord


@dataclass
class _WorkingMemoryItem:
    """Short-term within-session surprise experience entry cleared on sleep_reset()."""

    sample_id: str
    prompt_ids: tuple[int, ...]
    task_type: TaskType
    target_mask: tuple[bool, bool, bool, bool]
    surprise: float
    certainty: float
    observed_target_ids: tuple[int, int, int, int] | None
    rejected_preds: set[tuple[int, ...]]
    last_error_code: str | None


def _slot_accuracy(
    pred_ids: Sequence[int],
    gold_ids: Sequence[int],
    target_mask: Sequence[bool],
) -> float:
    active_total = 0
    active_hit = 0
    for p, g, active in zip(pred_ids, gold_ids, target_mask):
        if active:
            active_total += 1
            if int(p) == int(g):
                active_hit += 1
    if active_total == 0:
        return 0.0
    return active_hit / float(active_total)


def _pad_prompt_batch(
    prompt_list: Sequence[tuple[int, ...]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(p) for p in prompt_list)
    bsz = len(prompt_list)
    ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    for idx, seq in enumerate(prompt_list):
        ln = len(seq)
        ids[idx, :ln] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[idx, :ln] = True
    return ids, mask


class ThinkLoopAgent:
    """Online surprise-gated inference & Fast Weights adaptation loop (INV-3, INV-4)."""

    def __init__(
        self,
        model: SyncCTMModel,
        adapter: DualFastWeightAdapter | FastWeightAdapter | None = None,
        config: ThinkLoopConfig | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        freeze_model_parameters(self.model)

        self.config = config or ThinkLoopConfig()
        if adapter is None:
            fw_cfg = DualFastWeightsConfig(d_model=self.model.config.d_model)
            self.adapter: DualFastWeightAdapter | FastWeightAdapter = DualFastWeightAdapter(
                fw_cfg
            ).to(self.device)
        else:
            if adapter.d_model != self.model.config.d_model:
                raise ValueError(
                    f"FastWeight adapter d_model ({adapter.d_model}) != model d_model ({self.model.config.d_model})"
                )
            self.adapter = adapter.to(self.device)

        self._is_dual = isinstance(self.adapter, DualFastWeightAdapter)
        self._working_memory: deque[_WorkingMemoryItem] = deque(
            maxlen=self.config.working_memory_size
        )
        self._z_task_acc: list[torch.Tensor] = []
        self._sync_acc: list[torch.Tensor] = []
        self._priority_events: list[tuple[float, str]] = []
        self.gate_state = FastWeightGateState()

    def sleep_reset(self, seed: int | None = None) -> None:
        """Clear W_fast and short-term working memory (INV-4 two-stage plasticity)."""
        self.adapter.reset(seed=seed)
        self._working_memory.clear()
        self._z_task_acc.clear()
        self._sync_acc.clear()
        self._priority_events.clear()
        self.reset_gate_state()

    def _core_hook(self, attention_mask: torch.Tensor | None = None):
        if not self.config.enable_adaptation:
            return None
        if self._is_dual:
            assert isinstance(self.adapter, DualFastWeightAdapter)
            return self.adapter.core_hook(attention_mask)
        assert isinstance(self.adapter, FastWeightAdapter)
        return self.adapter.make_ans_hook(attention_mask)

    def _apply_readout(self, h_out: torch.Tensor) -> torch.Tensor:
        if self.config.enable_adaptation and self._is_dual:
            assert isinstance(self.adapter, DualFastWeightAdapter)
            return self.adapter.apply_readout(h_out)
        return h_out

    def _component_norms(self) -> tuple[float, float, float]:
        if self._is_dual:
            assert isinstance(self.adapter, DualFastWeightAdapter)
            return (
                self.adapter.norm_value(),
                self.adapter.core_norm(),
                self.adapter.readout_norm(),
            )
        n = self.adapter.norm_value()
        return n, n, 0.0

    def _infer_with_full_trace(
        self,
        inp: torch.Tensor,
        msk: torch.Tensor,
        *,
        gold_ids: tuple[int, ...] | None = None,
        target_mask: tuple[bool, ...] | None = None,
    ) -> dict[str, Any]:
        """Step through SyncCTM ticks to capture exact tick-by-tick h_out_eff & NLM traces."""
        ticks = int(self.config.infer_max_ticks)
        tau = float(
            self.model.config.default_certainty_threshold
            if self.config.certainty_threshold is None
            else self.config.certainty_threshold
        )
        min_t = max(1, int(self.model.config.default_min_halt_ticks))
        patience = max(1, int(self.model.config.default_halt_patience))
        hook = self._core_hook(msk)

        t0 = time.perf_counter()
        with torch.no_grad():
            x_emb, z_task, mask, pos_ids, geom = self.model._encode_prelude_with_geometry(
                inp, attention_mask=msk
            )
            cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d = geom
            h = self.model.init_latent(x_emb, mask)
            step_cache = self.model.core.build_step_cache(
                x_emb, cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d
            )
            bsz, seq_len, _ = h.shape
            batch_idx = torch.arange(bsz, device=h.device)
            last_idx = (mask.long().sum(dim=1) - 1).clamp(min=0)
            ans_one_hot = torch.zeros((bsz, seq_len, 1), device=h.device, dtype=h.dtype)
            ans_one_hot[batch_idx, last_idx, 0] = 1.0

            history = self.model.nlm.init_history(bsz, h.device, h.dtype)
            alpha, beta = self.model.synchrony.init_state(bsz, h.device, h.dtype)
            gamma = self.model.synchrony.decay_factors(h.dtype)
            ctrl_state: tuple[torch.Tensor, torch.Tensor] | None = None

            nlm_traj: list[list[float]] = []
            h_out_traj: list[list[float]] = []
            tick_certs: list[float] = []
            tick_tprobs: list[float] = []
            sync_mat_last: torch.Tensor | None = None

            active_slots = (
                [i for i, flag in enumerate(target_mask) if flag]
                if target_mask is not None
                else [0]
            )
            if not active_slots:
                active_slots = [0]

            halted = False
            halt_tick = ticks
            stable_streak = 0
            prev_pred: tuple[int, ...] | None = None
            best_cert = -1.0
            best_logits: torch.Tensor | None = None
            selected_logits: torch.Tensor | None = None

            for tick in range(1, ticks + 1):
                step_out = self.model.step(
                    h,
                    x_emb,
                    z_task,
                    history,
                    alpha,
                    beta,
                    ctrl_state,
                    tick,
                    delta_w=hook,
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

                h_out_eff = self._apply_readout(step_out["h_out"])
                logits_eff = (
                    self.model.coda(h_out_eff)
                    if (self.config.enable_adaptation and self._is_dual)
                    else step_out["logits"]
                )
                cert_val = float(
                    compute_certainty(logits_eff, pad_id=self.model.config.pad_id)[0].item()
                )
                cur_pred = tuple(int(v) for v in logits_eff[0].argmax(dim=-1).tolist())

                nlm_traj.append(step_out["z_t"][0].detach().cpu().tolist())
                h_out_traj.append(h_out_eff[0].detach().cpu().tolist())
                tick_certs.append(round(cert_val, 5))

                if gold_ids is not None:
                    probs = F.softmax(logits_eff[0], dim=-1)
                    p_joint = 1.0
                    for s_idx in active_slots:
                        p_joint *= float(probs[s_idx, gold_ids[s_idx]].item())
                    tick_tprobs.append(round(p_joint, 5))

                if cert_val > best_cert:
                    best_cert = cert_val
                    best_logits = logits_eff[0].clone()

                # Mirror SyncCTM adaptive halting criterion on the base logits for exact parity
                base_cert = float(step_out["certainty"][0].item())
                base_pred = tuple(int(v) for v in step_out["logits"][0].argmax(dim=-1).tolist())
                same_pred = True if prev_pred is None else (base_pred == prev_pred)
                prev_pred = base_pred

                if base_cert >= tau:
                    stable_streak = (stable_streak + 1) if same_pred else 1
                else:
                    stable_streak = 0

                if tick >= min_t and stable_streak >= patience:
                    halted = True
                    halt_tick = tick
                    selected_logits = logits_eff[0].clone()
                    break

            final_logits = selected_logits if (halted and selected_logits is not None) else best_logits
            assert final_logits is not None
            final_cert = float(
                compute_certainty(final_logits.unsqueeze(0), pad_id=self.model.config.pad_id)[0].item()
            )
            pred_ids = tuple(int(v) for v in final_logits.argmax(dim=-1).tolist())
        infer_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "pred_ids": pred_ids,
            "halt_tick": halt_tick,
            "certainty": final_cert,
            "z_task": z_task[0].detach().cpu(),
            "sync_mat_last": sync_mat_last,
            "infer_ms": infer_ms,
            "nlm_trajectory": nlm_traj,
            "h_out_trajectory": h_out_traj,
            "tick_certainties": tick_certs,
            "tick_target_probs": tick_tprobs if gold_ids is not None else None,
        }

    def _infer_once(
        self,
        prompt_ids: tuple[int, ...],
        *,
        collect_trajectory: bool = False,
        gold_ids: tuple[int, ...] | None = None,
        target_mask: tuple[bool, ...] | None = None,
    ) -> dict[str, Any]:
        """Run one fast adaptive-halting forward pass with frozen core + current W_fast."""
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        msk = torch.ones_like(inp, dtype=torch.bool)
        if collect_trajectory:
            return self._infer_with_full_trace(
                inp, msk, gold_ids=gold_ids, target_mask=target_mask
            )

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(
                inp,
                msk,
                max_ticks=self.config.infer_max_ticks,
                delta_w=self._core_hook(msk),
                adaptive_halt=True,
                certainty_threshold=self.config.certainty_threshold,
                return_aux=True,
                collect_brainwave=False,
            )
            if self.config.enable_adaptation and self._is_dual:
                h_eff = self._apply_readout(out.h_final)
                logits_b = self.model.coda(h_eff)
                cert_val = float(
                    compute_certainty(logits_b, pad_id=self.model.config.pad_id)[0].item()
                )
                logits = logits_b[0]
            else:
                logits = out.logits[0]
                certs = out.aux["certainties"][0]
                halt_t = int(out.aux["halt_ticks"][0].item())
                cert_val = float(certs[min(halt_t - 1, certs.numel() - 1)].item())
        infer_ms = (time.perf_counter() - t0) * 1000.0

        pred_ids = tuple(int(v) for v in logits.argmax(dim=-1).tolist())
        halt_tick = int(out.aux["halt_ticks"][0].item())

        return {
            "pred_ids": pred_ids,
            "halt_tick": halt_tick,
            "certainty": cert_val,
            "z_task": out.z_task[0].detach().cpu(),
            "sync_mat_last": None,
            "infer_ms": infer_ms,
            "nlm_trajectory": None,
            "h_out_trajectory": None,
            "tick_certainties": None,
            "tick_target_probs": None,
        }

    def _compute_item_loss(
        self,
        logits_item: torch.Tensor,
        item: _WorkingMemoryItem,
    ) -> torch.Tensor:
        """Compute per-sample loss for either observation or pure surprise_only mode."""
        device = logits_item.device
        dtype = logits_item.dtype

        if self.config.feedback_mode == "observation":
            assert item.observed_target_ids is not None
            target = torch.tensor(item.observed_target_ids, dtype=torch.long, device=device)
            ce = F.cross_entropy(logits_item, target, reduction="none")  # (L_OUT,)
            slot_w = torch.tensor(
                [1.0 if flag else self.config.inactive_slot_weight for flag in item.target_mask],
                dtype=dtype,
                device=device,
            )
            return (ce * slot_w).sum() / slot_w.sum().clamp(min=1e-6)

        # Pure surprise_only regime: NEVER reads gold tokens.
        probs = F.softmax(logits_item, dim=-1)  # (L_OUT, V)
        log_probs = F.log_softmax(logits_item, dim=-1)
        damp = float(self.config.repulsion_damp)

        if item.task_type == TaskType.LOGIC:
            p0 = probs[0]
            rejected_slot0 = {pred[0] for pred in item.rejected_preds}
            repel_terms: list[torch.Tensor] = []
            for bad_id in rejected_slot0:
                # Damped repulsion bounds gradient ratio so new surprises do not erase older ones
                repel_terms.append(-torch.log((1.0 - damp * p0[bad_id]).clamp(min=1e-4)))
            repel_loss = (
                torch.stack(repel_terms).mean()
                if repel_terms
                else torch.zeros((), device=device, dtype=dtype)
            )

            if item.last_error_code == "LOGIC_CONTRADICTION" and rejected_slot0.issubset(
                {_T_ID, _F_ID}
            ):
                candidate_pool = [_T_ID, _F_ID]
            else:
                candidate_pool = [_T_ID, _F_ID, _CONTRA_ID, _UNK_ID]

            remain = [vid for vid in candidate_pool if vid not in rejected_slot0]
            if not remain:
                remain = [
                    vid for vid in (_T_ID, _F_ID, _CONTRA_ID, _UNK_ID) if vid not in rejected_slot0
                ]
            if remain:
                remain_loss = -torch.log(p0[remain].sum().clamp(min=1e-6))
            else:
                remain_loss = torch.zeros((), device=device, dtype=dtype)

            # Keep inactive slots 1..3 pinned to [PAD] so SYNTAX_ERR remains 0%
            pad_ce = -log_probs[1:, PAD_ID].mean()
            return 0.50 * repel_loss + 0.50 * remain_loss + self.config.inactive_slot_weight * pad_ce

        # Code task in surprise_only mode: repel rejected 4-tuples & preserve slot validity
        valid_sets = TOKENIZER.slot_valid_ids(TaskType.CODE)
        repel_losses: list[torch.Tensor] = []
        for bad_pred in item.rejected_preds:
            slot_ps = torch.stack([probs[s, bad_pred[s]] for s in range(L_OUT)])
            p_joint = slot_ps.prod().clamp(max=1.0 - 1e-5)
            repel_losses.append(-torch.log((1.0 - damp * p_joint).clamp(min=1e-4)))
            repel_losses.append(0.15 * (-torch.log((1.0 - damp * slot_ps).clamp(min=1e-4))).mean())
        repel_loss = (
            torch.stack(repel_losses).mean()
            if repel_losses
            else torch.zeros((), device=device, dtype=dtype)
        )

        valid_mass_losses: list[torch.Tensor] = []
        for s in range(L_OUT):
            valid_idx = sorted(valid_sets[s])
            valid_mass_losses.append(-torch.log(probs[s, valid_idx].sum().clamp(min=1e-6)))
        syntax_guard = torch.stack(valid_mass_losses).mean()
        return repel_loss + 0.50 * syntax_guard

    def reset_gate_state(self) -> None:
        """Reset IDEA-07 per-session sensory noise gate state."""
        self.gate_state = FastWeightGateState()

    def evaluate_and_record_gate(
        self,
        *,
        quality_score: float,
        is_error_spike: bool,
        certainty: float,
        forged_ro_norm: float = 0.0,
        forged_core_norm: float = 0.0,
        forge_ro_norm_ref: float | None = None,
        forge_core_norm_ref: float | None = None,
    ) -> GateDecision:
        """Evaluate IDEA-07 adaptive W_fast gate using forged norm, EMA fit, and streak."""
        cfg = self.config.noise_gate
        st = self.gate_state
        base_steps = int(self.config.update_steps_per_surprise)

        if not cfg.enabled:
            return GateDecision(False, 0.0, 0.0, 0.0, 1.0, base_steps, 1.0, 0.0, "disabled")

        if is_error_spike:
            st.error_streak += 1
        else:
            st.error_streak = 0

        ro_ref = cfg.forge_ro_norm_ref if forge_ro_norm_ref is None else float(forge_ro_norm_ref)
        core_ref = (
            cfg.forge_core_norm_ref if forge_core_norm_ref is None else float(forge_core_norm_ref)
        )
        m_forge = min(
            1.0,
            max(
                0.0,
                max(
                    float(forged_ro_norm) / max(ro_ref, 1e-6),
                    float(forged_core_norm) / max(core_ref, 1e-6),
                ),
            ),
        )
        r_fit = min(
            1.0,
            max(0.0, (st.ema_acc - cfg.acc_low) / max(cfg.acc_high - cfg.acc_low, 1e-6)),
        )

        if not is_error_spike:
            decision = GateDecision(True, 0.0, m_forge, r_fit, 1.0, 0, 1.0, 0.0, "no_spike")
        else:
            idx = min(st.error_streak - 1, len(cfg.streak_shield_factors) - 1)
            h = float(cfg.streak_shield_factors[idx])
            p_forge = m_forge * r_fit * h
            p_steady = (
                1.0
                if (
                    st.seen_episodes >= cfg.steady_warmup_episodes
                    and st.ema_acc >= cfg.steady_acc_threshold
                    and st.error_streak == 1
                )
                else 0.0
            )
            shield = max(p_forge, p_steady)

            if shield >= cfg.skip_shield_threshold:
                st.skipped_updates += 1
                reason = "skip_forge_noise" if p_forge >= p_steady else "skip_steady_noise"
                decision = GateDecision(True, shield, m_forge, r_fit, 0.0, 0, 1.0, 0.0, reason)
            else:
                if shield > 0.05:
                    st.attenuated_updates += 1
                lr_scale = max(0.25, 1.0 - cfg.lr_attenuation * shield)
                steps = max(1, int(round(base_steps * (1.0 - cfg.step_attenuation * shield))))
                anchor_scale = 1.0 + cfg.anchor_reg_boost * shield
                decay_delta = cfg.decay_penalty * shield
                reason = "attenuated" if shield > 0.05 else "full_fire"
                decision = GateDecision(
                    False,
                    shield,
                    m_forge,
                    r_fit,
                    lr_scale,
                    steps,
                    anchor_scale,
                    decay_delta,
                    reason,
                )

        st.seen_episodes += 1
        st.ema_acc = (1.0 - cfg.ema_alpha) * st.ema_acc + cfg.ema_alpha * float(quality_score)
        st.ema_certainty = (1.0 - cfg.ema_alpha) * st.ema_certainty + cfg.ema_alpha * float(
            certainty
        )
        return decision

    def _update_fast_weights(
        self,
        trigger_item: _WorkingMemoryItem,
        *,
        surprise: float,
        certainty: float,
        gate_decision: GateDecision | None = None,
    ) -> tuple[int, float, float, float]:
        """Run bounded, surprise-gated Fast Weights gradient steps (base core frozen)."""
        if gate_decision is not None and gate_decision.skip:
            return 0, 0.0, 0.0, 0.0
        t0 = time.perf_counter()
        shield = float(gate_decision.shield) if gate_decision is not None else 0.0
        lr_scale = float(gate_decision.lr_scale) if gate_decision is not None else 1.0
        n_steps = (
            int(gate_decision.steps)
            if gate_decision is not None
            else int(self.config.update_steps_per_surprise)
        )
        anchor_reg_eff = self.config.anchor_reg * (
            float(gate_decision.anchor_reg_scale) if gate_decision is not None else 1.0
        )
        decay_eff = max(
            0.90,
            self.config.decay_on_surprise
            - (float(gate_decision.decay_delta) if gate_decision is not None else 0.0),
        )
        raw_gate = float(surprise) * (0.65 + 0.35 * (1.0 - shield) * float(certainty))
        min_gate = self.config.min_surprise_gate * (1.0 - 0.5 * shield)
        eff_gate = max(min_gate, min(1.0, raw_gate))

        # Compact replay mini-batch: triggering surprise + recent distinct session surprises
        batch_items: list[_WorkingMemoryItem] = [trigger_item]
        for mem in reversed(self._working_memory):
            if len(batch_items) >= self.config.replay_batch_size:
                break
            if mem.sample_id != trigger_item.sample_id:
                batch_items.append(mem)

        batch_ids, batch_mask = _pad_prompt_batch(
            [it.prompt_ids for it in batch_items], device=self.device
        )

        self.adapter.apply_decay(decay_eff)
        snap = self.adapter.snapshot()

        if self._is_dual:
            assert isinstance(self.adapter, DualFastWeightAdapter)
            param_groups = [
                {
                    "params": [self.adapter.core.A, self.adapter.core.B],
                    "lr": self.config.core_lr * eff_gate * lr_scale,
                    "weight_decay": self.config.weight_decay,
                },
                {
                    "params": [self.adapter.readout.A, self.adapter.readout.B],
                    "lr": self.config.readout_lr * eff_gate * lr_scale,
                    "weight_decay": self.config.weight_decay,
                },
            ]
            all_params = [
                self.adapter.core.A,
                self.adapter.core.B,
                self.adapter.readout.A,
                self.adapter.readout.B,
            ]
        else:
            assert isinstance(self.adapter, FastWeightAdapter)
            param_groups = [
                {
                    "params": [self.adapter.A, self.adapter.B],
                    "lr": self.config.readout_lr * eff_gate * lr_scale,
                    "weight_decay": self.config.weight_decay,
                }
            ]
            all_params = [self.adapter.A, self.adapter.B]

        optimizer = torch.optim.Adam(param_groups, betas=(0.5, 0.9), eps=1e-6)

        loss_first = 0.0
        loss_last = 0.0
        steps_run = 0
        w_core_aux = float(self.config.core_aux_loss_weight)

        base_ro_lr = param_groups[1]["lr"] if self._is_dual else None
        for step_idx in range(n_steps):
            if self._is_dual and self.config.core_first_warmup_steps > 0 and base_ro_lr is not None:
                if step_idx < self.config.core_first_warmup_steps:
                    optimizer.param_groups[1]["lr"] = base_ro_lr * float(
                        self.config.core_first_readout_lr_mult
                    )
                else:
                    optimizer.param_groups[1]["lr"] = base_ro_lr
            optimizer.zero_grad(set_to_none=True)
            out = self.model(
                batch_ids,
                batch_mask,
                max_ticks=self.config.update_ticks,
                delta_w=self._core_hook(batch_mask),
                adaptive_halt=False,
                return_aux=True,
            )
            logits_core = out.aux["logits_all"][:, -1]  # (B, L_OUT, V) with grad via core

            if self._is_dual:
                h_eff = self._apply_readout(out.h_final)
                logits_out = self.model.coda(h_eff)
                per_item: list[torch.Tensor] = []
                for b_idx, item in enumerate(batch_items):
                    l_out = self._compute_item_loss(logits_out[b_idx], item)
                    if w_core_aux > 0.0:
                        l_core = self._compute_item_loss(logits_core[b_idx], item)
                        per_item.append((1.0 - w_core_aux) * l_out + w_core_aux * l_core)
                    else:
                        per_item.append(l_out)
                task_loss = torch.stack(per_item).mean()
                snap_c, snap_r = snap  # type: ignore[misc]
                assert isinstance(self.adapter, DualFastWeightAdapter)
                anchor_loss = (
                    (self.adapter.core.A - snap_c[0]).pow(2).sum()
                    + (self.adapter.core.B - snap_c[1]).pow(2).sum()
                    + (self.adapter.readout.A - snap_r[0]).pow(2).sum()
                    + (self.adapter.readout.B - snap_r[1]).pow(2).sum()
                )
            else:
                per_item = [
                    self._compute_item_loss(logits_core[b_idx], item)
                    for b_idx, item in enumerate(batch_items)
                ]
                task_loss = torch.stack(per_item).mean()
                snap_a, snap_b = snap  # type: ignore[misc]
                assert isinstance(self.adapter, FastWeightAdapter)
                anchor_loss = (
                    (self.adapter.A - snap_a).pow(2).sum()
                    + (self.adapter.B - snap_b).pow(2).sum()
                )

            total_loss = task_loss + anchor_reg_eff * anchor_loss

            loss_val = float(task_loss.detach().item())
            if step_idx == 0:
                loss_first = loss_val
            loss_last = loss_val

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=self.config.grad_clip_norm)
            optimizer.step()
            self.adapter.project_norm()
            self.adapter.mark_updated(1)
            steps_run += 1

        update_ms = (time.perf_counter() - t0) * 1000.0
        return steps_run, loss_first, loss_last, update_ms

    def _upsert_working_memory(self, item: _WorkingMemoryItem) -> None:
        for idx, existing in enumerate(self._working_memory):
            if existing.sample_id == item.sample_id:
                self._working_memory[idx] = item
                return
        self._working_memory.append(item)

    def solve_episode(
        self,
        sample: GeneratedSample,
        executor: GearLangExecutor,
        *,
        rules: RuleConfig = STANDARD_RULES,
        collect_trajectory: bool = False,
    ) -> EpisodeOutcome:
        """Solve one GearLang episode with surprise-triggered Fast Weights retries."""
        enc = sample.encoded
        compiled: CompiledTask = (
            sample.compiled
            if sample.compiled.rules == rules
            else executor.compile_task(sample.episode, rules=rules, record_trace=True)
        )
        gold_ids = enc.target_ids
        target_mask = enc.target_mask
        prompt_ids = enc.prompt_ids

        attempts: list[AttemptTrace] = []
        solved_attempt: int | None = None
        peak_surprise = 0.0
        total_update_steps = 0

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

        max_att = self.config.max_retries if self.config.enable_adaptation else 1

        for att_idx in range(1, max_att + 1):
            norm_before, _, _ = self._component_norms()
            inf = self._infer_once(
                prompt_ids,
                collect_trajectory=collect_trajectory,
                gold_ids=gold_ids,
                target_mask=target_mask,
            )
            pred_ids: tuple[int, ...] = inf["pred_ids"]
            pred_tokens = tuple(TOKENIZER.decode(pred_ids, strip_pad=False))

            # Deterministic reality wall evaluation (INV-3)
            ev: ExecutionResult = executor.evaluate(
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

            if att_idx == 1:
                self._z_task_acc.append(inf["z_task"])
                if inf["sync_mat_last"] is not None:
                    self._sync_acc.append(inf["sync_mat_last"])

            peak_surprise = max(peak_surprise, surprise)

            upd_steps = 0
            loss_before: float | None = None
            loss_after: float | None = None
            upd_ms = 0.0

            # Strict surprise gating: update W_fast ONLY when reality wall reports surprise > 0
            if not ok and surprise > 0.0 and self.config.enable_adaptation:
                wm_item.surprise = max(wm_item.surprise, surprise)
                wm_item.certainty = float(inf["certainty"])
                wm_item.rejected_preds.add(pred_ids)
                wm_item.last_error_code = err_code
                if self.config.feedback_mode == "observation":
                    # Environment outcome is observed ONLY AFTER the failed prediction
                    wm_item.observed_target_ids = gold_ids
                self._upsert_working_memory(wm_item)

                upd_steps, loss_before, loss_after, upd_ms = self._update_fast_weights(
                    wm_item,
                    surprise=surprise,
                    certainty=float(inf["certainty"]),
                )
                total_update_steps += upd_steps

            norm_after, c_norm_after, r_norm_after = self._component_norms()

            attempts.append(
                AttemptTrace(
                    attempt_idx=att_idx,
                    pred_ids=pred_ids,
                    pred_tokens=pred_tokens,
                    certainty=float(inf["certainty"]),
                    halt_tick=int(inf["halt_tick"]),
                    ok=ok,
                    error_code=err_code,
                    step_failed=step_failed,
                    surprise=surprise,
                    w_fast_norm_before=norm_before,
                    w_fast_norm_after=norm_after,
                    core_norm_after=c_norm_after,
                    readout_norm_after=r_norm_after,
                    update_steps_run=upd_steps,
                    update_loss_before=loss_before,
                    update_loss_after=loss_after,
                    infer_ms=float(inf["infer_ms"]),
                    update_ms=upd_ms,
                    slot_accuracy=s_acc,
                    nlm_trajectory=inf["nlm_trajectory"],
                    h_out_trajectory=inf["h_out_trajectory"],
                    tick_certainties=inf["tick_certainties"],
                    tick_target_probs=inf["tick_target_probs"],
                )
            )

            if ok:
                solved_attempt = att_idx
                break

        first_ok = attempts[0].ok
        final_ok = attempts[-1].ok
        if (not first_ok) and final_ok and peak_surprise > 0.0:
            self._priority_events.append((peak_surprise, sample.sample_id))

        return EpisodeOutcome(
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
            total_update_steps=total_update_steps,
            attempts=attempts,
        )

    def export_consolidation_record(
        self,
        *,
        session_tag: str,
        rules: RuleConfig,
        episodes: Sequence[EpisodeOutcome],
    ) -> ConsolidationRecord:
        """Package converged (z_task, Delta-W) for M4 GearSmith sleep distillation."""
        n = len(episodes)
        if n == 0:
            early_acc = 0.0
            late_acc = 0.0
            retry_acc = 0.0
            peak_s = 0.0
        else:
            split_k = max(1, min(3, n // 2)) if n > 1 else 1
            early_acc = sum(1 for e in episodes[:split_k] if e.first_try_ok) / float(split_k)
            late_slice = episodes[split_k:] if n > split_k else episodes
            late_acc = sum(1 for e in late_slice if e.first_try_ok) / float(len(late_slice))
            retry_acc = sum(1 for e in episodes if e.final_ok) / float(n)
            peak_s = max(e.peak_surprise for e in episodes)

        if self._z_task_acc:
            z_mean = torch.stack(self._z_task_acc, dim=0).mean(dim=0)
        else:
            z_mean = torch.zeros(self.model.config.d_model, dtype=torch.float32)

        sync_mean = (
            torch.stack(self._sync_acc, dim=0).mean(dim=0) if self._sync_acc else None
        )
        priority_sorted = sorted(self._priority_events, key=lambda kv: kv[0], reverse=True)
        priority_ids = tuple(sid for _, sid in priority_sorted[:8])

        total_n, core_n, readout_n = self._component_norms()
        if self._is_dual:
            assert isinstance(self.adapter, DualFastWeightAdapter)
            dw_pairs = self.adapter.as_low_rank_pairs(detach=True)
        else:
            assert isinstance(self.adapter, FastWeightAdapter)
            dw_pairs = {"core": self.adapter.as_low_rank_pair(detach=True)}

        return ConsolidationRecord(
            session_tag=session_tag,
            rule_name=rules.name,
            rule_fingerprint=rules.fingerprint(),
            feedback_mode=self.config.feedback_mode,
            n_episodes=n,
            first_try_acc_early=early_acc,
            first_try_acc_late=late_acc,
            adaptation_gain=late_acc - early_acc,
            retry_final_acc=retry_acc,
            peak_surprise=peak_s,
            w_fast_norm=total_n,
            core_norm=core_n,
            readout_norm=readout_n,
            z_task_summary=z_mean,
            sync_summary=sync_mean,
            delta_w_pairs=dw_pairs,
            priority_sample_ids=priority_ids,
        )

    def run_stream(
        self,
        samples: Sequence[GeneratedSample],
        executor: GearLangExecutor,
        *,
        rules: RuleConfig = STANDARD_RULES,
        session_tag: str = "stream",
        reset_before: bool = True,
        collect_trajectory_indices: set[int] | None = None,
    ) -> StreamOutcome:
        """Run an online stream of unseen episodes under a fixed rule environment."""
        if reset_before:
            self.sleep_reset()
        outcomes: list[EpisodeOutcome] = []
        for idx, sample in enumerate(samples):
            collect = (
                collect_trajectory_indices is not None
                and idx in collect_trajectory_indices
            )
            ep_out = self.solve_episode(
                sample,
                executor,
                rules=rules,
                collect_trajectory=collect,
            )
            outcomes.append(ep_out)

        record = self.export_consolidation_record(
            session_tag=session_tag,
            rules=rules,
            episodes=outcomes,
        )
        return StreamOutcome(
            rule_name=rules.name,
            feedback_mode=self.config.feedback_mode,
            episodes=outcomes,
            consolidation=record,
        )
