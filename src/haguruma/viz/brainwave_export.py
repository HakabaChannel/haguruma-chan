"""Brainwave & Synchrony Matrix S_t JSON/HTML exporter for M2 (T-M2-01, INV-5).

Extracts full per-tick neuron firing histories (Private NLMs), 16x16 decayed synchrony
matrices S_t, synchrony velocity ||dS_t||, inverse-perplexity certainties C_t, and
adaptive halting decisions from a trained SyncCTMModel, then embeds the payload into
the standalone offline template ``viewer/brainwave_viewer.html`` to produce
``out/M2_synchrony_brainwave_viewer.html``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import L_OUT, PAD_ID, TOKENIZER
from haguruma.models.sync_ctm import SyncCTMModel, compute_certainty_details


_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VIEWER_TEMPLATE = _REPO_ROOT / "viewer" / "brainwave_viewer.html"
DATA_PLACEHOLDER = "__BRAINWAVE_DATA_JSON__"


def _round_nested(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [_round_nested(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, ndigits) for k, v in obj.items()}
    return obj


def _format_answer_tokens(token_ids: Sequence[int]) -> str:
    toks = TOKENIZER.decode(list(token_ids))
    clean = [t for t in toks if t != "<PAD>"]
    return " ".join(clean) if clean else "<PAD>"


def _difficulty_tier(depth: int) -> str:
    if depth <= 4:
        return "easy"
    if depth <= 7:
        return "medium"
    return "hard"


@torch.inference_mode()
def collect_brainwave_episodes(
    model: SyncCTMModel,
    items: Sequence[dict[str, Any]],
    *,
    max_ticks: int = 24,
    certainty_threshold: float | None = None,
    min_halt_ticks: int | None = None,
    halt_patience: int | None = None,
    fallback_best_certainty: bool = True,
    executor: GearLangExecutor | None = None,
) -> list[dict[str, Any]]:
    """Run ``model`` with ``collect_brainwave=True`` and serialize rich episode traces.

    Each element of ``items`` must contain:
      - ``sample_id`` (str)
      - ``domain`` (str: logic_chain | logic_reductio | code_grid_stack)
      - ``depth`` (int)
      - ``prompt_ids`` (list[int])
      - ``gold_ids`` (list[int])
      - ``prompt_text`` (str, optional)
      - ``compiled`` (CompiledTask, optional — used for executor verification if provided)
    """
    if not items:
        return []

    model.eval()
    device = next(model.parameters()).device
    tau = float(
        model.config.default_certainty_threshold
        if certainty_threshold is None
        else certainty_threshold
    )
    min_t = int(
        model.config.default_min_halt_ticks if min_halt_ticks is None else min_halt_ticks
    )
    patience = int(
        model.config.default_halt_patience if halt_patience is None else halt_patience
    )

    max_len = max(len(it["prompt_ids"]) for it in items)
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    for idx, it in enumerate(items):
        pids = it["prompt_ids"]
        input_ids[idx, : len(pids)] = torch.tensor(pids, dtype=torch.long, device=device)
        attention_mask[idx, : len(pids)] = True

    # Run full horizon for visualization while recording the exact adaptive halt tick!
    out = model(
        input_ids,
        attention_mask,
        max_ticks=max_ticks,
        adaptive_halt=True,
        certainty_threshold=tau,
        min_halt_ticks=min_t,
        halt_patience=patience,
        fallback_best_certainty=fallback_best_certainty,
        return_aux=True,
        collect_brainwave=True,
        force_full_ticks=True,
    )

    aux = out.aux
    logits_all = aux["logits_all"].cpu()  # (B, T, L_OUT, V)
    certainties = aux["certainties"].cpu()  # (B, T)
    halt_ticks = aux["halt_ticks"].cpu().tolist()
    halted_by_tau = aux["halted_by_threshold"].cpu().tolist()
    best_cert_ticks = aux["best_certainty_ticks"].cpu().tolist()
    h_norms = aux["h_norms"].cpu()  # (B, T)
    sync_deltas = aux["sync_deltas"].cpu()  # (B, T)
    nlm_trace = aux["nlm_trace"].cpu()  # (B, T, D)
    sync_matrices = aux["sync_matrices"].cpu()  # (B, T, G, G)
    final_preds = out.logits.argmax(dim=-1).cpu().tolist()

    cert_details = compute_certainty_details(logits_all, pad_id=model.config.pad_id)
    top1_probs = cert_details["top1_prob"].cpu()  # (B, T)
    active_entropies = cert_details["active_entropy"].cpu()  # (B, T)

    n_groups = model.config.n_sync_groups
    group_dim = model.config.d_model // n_groups

    episodes: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        gold_ids = list(it["gold_ids"])
        gold_str = _format_answer_tokens(gold_ids)
        final_pred_ids = list(final_preds[idx])
        final_pred_str = _format_answer_tokens(final_pred_ids)
        exact_match = final_pred_ids == gold_ids

        # Collapse 128 private NLM neurons into G=16 ensemble EEG channels (signed mean + rms)
        z_bt = nlm_trace[idx]  # (T, D)
        z_grp = z_bt.view(z_bt.size(0), n_groups, group_dim)  # (T, G, D_g)
        eeg_channels = z_grp.mean(dim=-1).transpose(0, 1).tolist()  # (G, T)

        tick_preds = logits_all[idx].argmax(dim=-1).tolist()  # (T, L_OUT)
        tick_pred_strs = [_format_answer_tokens(p) for p in tick_preds]
        tick_correct = [list(p) == gold_ids for p in tick_preds]
        pred_flips = sum(
            1 for t in range(1, len(tick_pred_strs)) if tick_pred_strs[t] != tick_pred_strs[t - 1]
        )

        # Optional deterministic executor check (INV-3)
        exec_status = "OK" if exact_match else "WRONG_STATE"
        surprise = 0.0 if exact_match else 1.0
        if executor is not None:
            prob = it.get("compiled") if it.get("compiled") is not None else it["prompt_ids"]
            res = executor.evaluate(prob, TOKENIZER.decode(final_pred_ids))
            exec_status = "OK" if res.get("ok") else str(res.get("error_code") or "WRONG_STATE")
            surprise = float(res.get("surprise", 0.0))

        prompt_text = it.get("prompt_text") or " ".join(TOKENIZER.decode(it["prompt_ids"]))
        ep = {
            "id": str(it.get("sample_id", f"ep_{idx}")),
            "domain": str(it["domain"]),
            "depth": int(it["depth"]),
            "tier": str(it.get("tier") or _difficulty_tier(int(it["depth"]))),
            "prompt_text": prompt_text,
            "gold_answer": gold_str,
            "final_answer": final_pred_str,
            "exact_match": bool(exact_match),
            "exec_status": exec_status,
            "surprise": round(surprise, 4),
            "halt_tick": int(halt_ticks[idx]),
            "halted_by_threshold": bool(halted_by_tau[idx]),
            "best_certainty_tick": int(best_cert_ticks[idx]),
            "max_ticks": int(max_ticks),
            "certainty_threshold": round(tau, 4),
            "pred_flips": int(pred_flips),
            "certainties": _round_nested(certainties[idx].tolist(), 4),
            "top1_probs": _round_nested(top1_probs[idx].tolist(), 4),
            "active_entropies": _round_nested(active_entropies[idx].tolist(), 4),
            "sync_deltas": _round_nested(sync_deltas[idx].tolist(), 4),
            "h_norms": _round_nested(h_norms[idx].tolist(), 3),
            "tick_answers": tick_pred_strs,
            "tick_correct": tick_correct,
            "eeg_channels": _round_nested(eeg_channels, 4),
            "sync_matrices": _round_nested(sync_matrices[idx].tolist(), 3),
        }
        episodes.append(ep)

    return episodes


def build_brainwave_payload(
    *,
    model: SyncCTMModel,
    episodes: list[dict[str, Any]],
    summary_metrics: dict[str, Any],
    m1_reference: dict[str, Any] | None = None,
    m0_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the complete JSON data bundle embedded inside the M2 HTML viewer."""
    decay_rates = model.synchrony.decay_rates().detach().cpu().tolist()
    return {
        "schema_version": "haguruma.brainwave.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "model_type": model.config.model_type,
            "param_count": model.count_parameters(),
            "param_breakdown": model.parameter_breakdown(),
            "d_model": model.config.d_model,
            "history_len": model.config.history_len,
            "nlm_hidden": model.config.nlm_hidden,
            "n_sync_groups": model.config.n_sync_groups,
            "certainty_threshold": model.config.default_certainty_threshold,
            "min_halt_ticks": model.config.default_min_halt_ticks,
            "halt_patience": model.config.default_halt_patience,
            "decay_rates": _round_nested(decay_rates, 4),
        },
        "summary": summary_metrics,
        "references": {
            "m0_baseline": m0_reference,
            "m1_recurrent": m1_reference,
        },
        "episodes": episodes,
    }


def export_brainwave_viewer_html(
    payload: dict[str, Any],
    output_path: Path | str,
    *,
    template_path: Path | str = DEFAULT_VIEWER_TEMPLATE,
) -> Path:
    """Embed ``payload`` into ``viewer/brainwave_viewer.html`` and write a standalone HTML file."""
    tpl_path = Path(template_path)
    if not tpl_path.exists():
        raise FileNotFoundError(f"Brainwave viewer template not found: {tpl_path}")

    html_template = tpl_path.read_text(encoding="utf-8")
    if DATA_PLACEHOLDER not in html_template:
        raise ValueError(
            f"Template {tpl_path} is missing required placeholder {DATA_PLACEHOLDER!r}"
        )

    # Escape </script> safely so arbitrary GearLang text can never break inline script tags
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    rendered = html_template.replace(DATA_PLACEHOLDER, json_str)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    return out_path
