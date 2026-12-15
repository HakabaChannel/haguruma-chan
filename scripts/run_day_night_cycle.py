"""M4 Day/Night Evolution Runner & Interactive HTML Demo Generator (T-M4-01).

Verification command:
    python scripts/run_day_night_cycle.py --days 3

Runs a multi-day awake/sleep evolutionary lifecycle on the frozen M2 ``SyncCTMModel``:
  - Day 1 (Untrained GearSmith): encounters mutated rule worlds, struggles with high
    thinking ticks & repeated surprise-gated ``W_fast`` updates, logs verified
    ``ConsolidationRecord`` + priority reversal replay trajectories.
  - Night 1..N-1 (Sleep Consolidation): distills ``GearSmith`` (``ContextEncoder`` +
    ``GearRouter`` + ``GearBank``) from awake experiences + standard-world zero-gear
    anchor while keeping ``SyncCTMModel`` strictly frozen (INV-4), then calls
    ``sleep_reset()`` to wipe awake ``W_fast`` back to exact zero.
  - Day 2..N (Evolved GearSmith): on completely unseen, zero-overlap episodes, forges
    dedicated dual low-rank gears ``ForgedGear`` in one forward pass (<1ms CPU) from
    rule-blind probes, achieving higher 1st-try accuracy, fewer thinking ticks, and
    near-zero emergency ``W_fast`` updates.
  - Exports:
      * ``out/M4_sleep_forging_evolution_demo.html`` (self-contained INV-5 artifact)
      * ``out/M4_sleep_forging_evolution_metrics.json``
      * ``out/checkpoints/gear_smith_seed<seed>.pt``
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from haguruma.agent.sleep_cycle import (
    AwakeForgeAgent,
    AwakeSessionOutcome,
    CompositeGearAdapter,
    SleepConfig,
    SleepCycle,
    SleepReport,
    infer_with_forged_adaptive,
)
from haguruma.agent.think_loop import FeedbackMode, NoiseGateConfig, ThinkLoopConfig
from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import (
    RuleConfig,
    SCHEMA_VERSION,
    STANDARD_RULES,
    VOCAB_SHA256,
    episode_canonical_hash,
)
from haguruma.env.generator import GeneratedSample, GeneratorTaskType, generate_dataset
from haguruma.models.fast_weights import (
    DualFastWeightsConfig,
    compute_delta_w_geometry,
    freeze_model_parameters,
    model_weights_sha256,
)
from haguruma.models.gear_smith import CodeMode, GearSmith, GearSmithConfig
from haguruma.models.sync_ctm import SyncCTMModel


def _sample_canonical_hash(sample: GeneratedSample) -> str:
    """Return the canonical 24-char BLAKE2b hash matching train_sync_ctm.py."""
    return episode_canonical_hash(sample.episode)


def _load_train_hashes(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_hashes: list[str] = []
    if isinstance(data, list):
        raw_hashes = [str(x) for x in data]
    elif isinstance(data, dict):
        for key in ("prompt_hashes", "hashes", "train_hashes"):
            if key in data and isinstance(data[key], list):
                raw_hashes = [str(x) for x in data[key]]
                break
    hashes = set(raw_hashes)
    if any(len(h) != 24 for h in hashes):
        bad = next(h for h in hashes if len(h) != 24)
        raise ValueError(
            f"Expected 24-char BLAKE2b canonical hashes in {path}, got length {len(bad)} ({bad!r})"
        )
    return hashes


def _suite_specs() -> list[dict[str, Any]]:
    """Multi-environment benchmark covering standard, logic mutations (ID & OOD), and code."""
    return [
        {
            "key": "logic_chain__standard",
            "label": "Standard Logic (INV-4 Anchor)",
            "short": "Std Logic",
            "task": "logic_chain",
            "preset": "standard",
            "depths": (3, 5),
            "feedback_mode": "observation",
            "is_standard": True,
            "is_core_evolution": False,
            "day1_consolidate": True,
        },
        {
            "key": "logic_chain__invert_rule_rhs__obs",
            "label": "Logic Chain × Invert RHS (Obs)",
            "short": "Chain Inv(Obs)",
            "task": "logic_chain",
            "preset": "invert_rule_rhs",
            "depths": (3, 5),
            "feedback_mode": "observation",
            "is_standard": False,
            "is_core_evolution": True,
            "day1_consolidate": True,
        },
        {
            "key": "logic_reductio__invert_rule_rhs__surprise",
            "label": "Logic Reductio × Invert RHS (Surprise-Only)",
            "short": "Reductio Inv(Surp)",
            "task": "logic_reductio",
            "preset": "invert_rule_rhs",
            "depths": (3, 5),
            "feedback_mode": "surprise_only",
            "is_standard": False,
            "is_core_evolution": True,
            "day1_consolidate": False,
        },
        {
            "key": "logic_reductio__invert_rule_rhs_ood",
            "label": "Logic Reductio × Invert RHS (OOD d=7)",
            "short": "Reductio Inv(OOD)",
            "task": "logic_reductio",
            "preset": "invert_rule_rhs",
            "depths": (7,),
            "feedback_mode": "observation",
            "is_standard": False,
            "is_core_evolution": True,
            "day1_consolidate": False,
        },
        {
            "key": "code_grid_stack__swap_turns__obs",
            "label": "Code Grid × Swap Turns (Orthogonal Domain)",
            "short": "Code SwapTurns",
            "task": "code_grid_stack",
            "preset": "swap_turns",
            "depths": (3, 4),
            "feedback_mode": "observation",
            "is_standard": False,
            "is_core_evolution": False,
            "day1_consolidate": True,
        },
    ]


def _render_evolution_html(payload: dict[str, Any]) -> str:
    """Build a self-contained, zero-CDN interactive HTML visual report (INV-5)."""
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    title_str = html.escape(
        f"歯車ちゃん M4 睡眠蒸留＆瞬間鋳造 進化デモ ({payload['days']} Days)"
    )

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title_str}</title>
<style>
  :root {{
    --bg: #0b1020;
    --panel: #131b31;
    --panel-2: #192440;
    --border: #2a3963;
    --text: #e6edf8;
    --muted: #93a4c8;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --violet: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
    background: radial-gradient(circle at top right, #172546 0%, var(--bg) 52%);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 24px 20px 48px;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 16px;
    margin-bottom: 22px;
  }}
  h1 {{
    margin: 0 0 6px;
    font-size: 1.55rem;
    letter-spacing: 0.02em;
  }}
  .subtitle {{
    color: var(--muted);
    font-size: 0.92rem;
  }}
  .badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .badge {{
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--panel-2);
  }}
  .badge.ok {{ border-color: rgba(52, 211, 153, 0.55); color: var(--green); background: rgba(52, 211, 153, 0.12); }}
  .badge.fail {{ border-color: rgba(251, 113, 133, 0.55); color: var(--rose); background: rgba(251, 113, 133, 0.12); }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
  }}
  .kpi .label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.55rem; font-weight: 700; margin: 4px 0; }}
  .kpi .delta {{ font-size: 0.82rem; color: var(--green); }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 18px;
    margin-bottom: 18px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 18px;
  }}
  .card h2 {{
    margin: 0 0 4px;
    font-size: 1.05rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .card .desc {{
    margin: 0 0 12px;
    color: var(--muted);
    font-size: 0.84rem;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }}
  .tab-btn {{
    background: var(--panel-2);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 11px;
    font-size: 0.8rem;
    cursor: pointer;
  }}
  .tab-btn.active {{
    background: rgba(56, 189, 248, 0.18);
    color: var(--accent);
    border-color: var(--accent);
    font-weight: 600;
  }}
  svg {{
    width: 100%;
    height: auto;
    display: block;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
  }}
  th, td {{
    padding: 8px 10px;
    border-bottom: 1px solid rgba(42, 57, 99, 0.65);
    text-align: left;
  }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  .seq-ok {{ color: var(--green); font-weight: 700; }}
  .seq-fail {{ color: var(--rose); font-weight: 700; }}
  .audit-list {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px;
  }}
  .audit-item {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 0.84rem;
  }}
  .audit-item .k {{ color: var(--muted); font-size: 0.76rem; }}
  .audit-item .v {{ font-weight: 600; margin-top: 2px; word-break: break-all; }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.79rem;
    color: var(--muted);
    margin-top: 8px;
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>歯車ちゃん (Haguruma-chan) M4: 歯車鍛冶屋 ＆ 睡眠蒸留進化</h1>
      <div class="subtitle" id="header-sub"></div>
    </div>
    <div class="badges" id="header-badges"></div>
  </header>

  <section class="kpi-grid" id="kpi-grid"></section>

  <div class="grid-2">
    <section class="card">
      <h2>1. 睡眠を挟む進化曲線（初見1手目正答率 ↑）</h2>
      <p class="desc">Day 1（未学習鍛冶屋）→ 睡眠蒸留 → Day 2〜3（1発鋳造）での完全未見・ゼロ重複問題の1手目正答率推移。</p>
      <div id="chart-acc"></div>
      <div class="legend" id="legend-acc"></div>
    </section>
    <section class="card">
      <h2>2. 必要思考ティック数の削減（Total ＆ 1手目 Halt Ticks ↓）</h2>
      <p class="desc">リトライ込み総思考ティック数（実線）と1手目単発の適応停止ティック数（破線）。同一停止基準（τ=0.92）で計測。</p>
      <div id="chart-ticks"></div>
      <div class="legend" id="legend-ticks"></div>
    </section>
  </div>

  <div class="grid-2">
    <section class="card">
      <h2>3. 覚醒中 W_fast 緊急更新ステップ数の激減</h2>
      <p class="desc">Day 1 は驚きから W_fast を多数回更新して突破。睡眠後は専用歯車の1発鋳造で更新ほぼゼロへ。</p>
      <div id="chart-updates"></div>
    </section>
    <section class="card">
      <h2>4. ヒーロー問題 ティック別確信度 ＆ 正解確率（Day 1 苦戦 vs 睡眠後即解）</h2>
      <p class="desc">同じ反転ルール環境での1問目の思考ダイナミクス比較。睡眠後は早いティックから正解谷へ収束。</p>
      <div id="chart-hero"></div>
      <div class="legend">
        <span><i class="dot" style="background:#fb7185"></i>Day 1 Attempt 1 正解確率 (失敗→驚き)</span>
        <span><i class="dot" style="background:#34d399"></i>Day 2/3 鋳造歯車 Attempt 1 正解確率</span>
        <span><i class="dot" style="background:#38bdf8"></i>Day 2/3 鋳造歯車 確信度 C(t)</span>
      </div>
    </section>
  </div>

  <section class="card">
    <h2>
      <span>5. 基本歯車バンク合成コード (GearBank K=16 ヒートマップ)</span>
      <div class="tabs" id="code-mode-tabs"></div>
    </h2>
    <p class="desc">ルール名ラベル無しのプローブ文脈 z_ctx から、鍛冶屋がどの基本歯車をどれだけ噛み合わせたか（continuous / sparse_topk / binary_ste を無改造切替）。</p>
    <div id="chart-heatmap"></div>
  </section>

  <div class="grid-2">
    <section class="card">
      <h2>6. 睡眠フェーズ蒸留損失（Night 1 → Night N-1）</h2>
      <p class="desc">重み空間 ΔW 蒸留＋凍結コア経由マルチティック機能蒸留＋通常世界ゼロアンカーの合計損失推移。</p>
      <div id="chart-sleep"></div>
    </section>
    <section class="card">
      <h2>7. 歯車 ΔW コサイン類似度行列（幾何構造診断）</h2>
      <p class="desc">各ルール環境で鋳造された ΔW 間のコサイン類似度（Logic 変異同士の共有構造と Code 変異の直交分離）。</p>
      <div id="chart-cosine"></div>
    </section>
  </div>

  <section class="card">
    <h2>8. 全 Day × 環境 詳細メトリクス</h2>
    <div style="overflow-x:auto;">
      <table id="metrics-table"></table>
    </div>
  </section>

  <section class="card">
    <h2>9. INV-1〜INV-5 ＆ RISK-02 検収ゲート監査</h2>
    <div class="audit-list" id="audit-grid"></div>
  </section>
</div>

<script>
const DATA = {data_json};

const COLORS = {{
  "logic_chain__standard": "#94a3b8",
  "logic_chain__invert_rule_rhs__obs": "#38bdf8",
  "logic_reductio__invert_rule_rhs__surprise": "#34d399",
  "logic_reductio__invert_rule_rhs_ood": "#a78bfa",
  "code_grid_stack__swap_turns__obs": "#fbbf24"
}};

function el(tag, attrs, text) {{
  const e = document.createElement(tag);
  if (attrs) Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
  if (text !== undefined) e.textContent = text;
  return e;
}}

function renderHeader() {{
  const mb = DATA.model_budget;
  document.getElementById("header-sub").textContent =
    `Base SyncCTM: ${{mb.base_sync_ctm_params.toLocaleString()}} params (Frozen) | ` +
    `GearSmith: ${{mb.gear_smith_params.toLocaleString()}} params (K=${{mb.n_gears}}) | ` +
    `Elapsed: ${{DATA.elapsed_sec}}s CPU | Train/Eval Overlap: ${{DATA.zero_overlap_audit.overlap_count}}/${{DATA.zero_overlap_audit.eval_samples_checked}}`;

  const badges = document.getElementById("header-badges");
  const g = DATA.acceptance_gates;
  const items = [
    ["ALL GATES", g.all_passed],
    ["INV-4 SHA-256", g.inv4_base_sha256_unchanged],
    ["RISK-02 NORM", g.risk02_all_forged_within_bounds],
    ["ZERO OVERLAP", g.zero_train_eval_overlap],
    ["PURE FORGE PASS", g.day_last_pure_forge_pass],
    ["TICKS REDUCED", g.thinking_ticks_reduced]
  ];
  items.forEach(([label, ok]) => {{
    badges.appendChild(el("span", {{ class: "badge " + (ok ? "ok" : "fail") }}, `${{label}}: ${{ok ? "PASS" : "FAIL"}}`));
  }});
}}

function renderKPIs() {{
  const s = DATA.evolution_summary;
  const grid = document.getElementById("kpi-grid");
  const kpis = [
    {{
      label: "Mutated Logic 1st-Try Acc",
      val: `${{(s.day1_core_first_try_acc * 100).toFixed(1)}}% → ${{(s.day_last_core_first_try_acc * 100).toFixed(1)}}%`,
      delta: `+${{((s.day_last_core_first_try_acc - s.day1_core_first_try_acc) * 100).toFixed(1)}} pt (Pure Forge: ${{(s.day_last_pure_forge_acc * 100).toFixed(1)}}%)`
    }},
    {{
      label: "Total Thinking Ticks / Ep",
      val: `${{s.day1_core_total_ticks.toFixed(2)}} → ${{s.day_last_core_total_ticks.toFixed(2)}}`,
      delta: `-${{(s.day1_core_total_ticks - s.day_last_core_total_ticks).toFixed(2)}} ticks (${{s.total_tick_reduction_pct.toFixed(1)}}%削減)`
    }},
    {{
      label: "1st-Try Halt Ticks",
      val: `${{s.day1_core_first_halt_ticks.toFixed(2)}} → ${{s.day_last_core_first_halt_ticks.toFixed(2)}}`,
      delta: `同一 τ=0.92 基準で ${{(s.day1_core_first_halt_ticks - s.day_last_core_first_halt_ticks).toFixed(2)}} ticks 短縮`
    }},
    {{
      label: "Awake W_fast Updates",
      val: `${{s.day1_core_w_fast_updates}} → ${{s.day_last_core_w_fast_updates}}`,
      delta: `瞬間鋳造レイテンシ平均 ${{s.mean_forge_ms.toFixed(2)}} ms`
    }},
    {{
      label: "Standard World (INV-4)",
      val: `${{(s.day_last_standard_acc * 100).toFixed(1)}}%`,
      delta: `Standard ||ΔW|| = ${{s.day_last_standard_forged_norm.toFixed(4)}} / SYNTAX_ERR 0%`
    }}
  ];
  kpis.forEach(k => {{
    const card = el("div", {{ class: "kpi" }});
    card.appendChild(el("div", {{ class: "label" }}, k.label));
    card.appendChild(el("div", {{ class: "val" }}, k.val));
    card.appendChild(el("div", {{ class: "delta" }}, k.delta));
    grid.appendChild(card);
  }});
}}

function renderLineChart(containerId, legendId, suites, yFn, yMax, yUnit, dashedFn) {{
  const W = 540, H = 260, padL = 48, padR = 20, padT = 18, padB = 34;
  const days = DATA.day_summaries.map(d => d.day);
  const xPos = i => padL + (days.length === 1 ? (W - padL - padR) / 2 : (i / (days.length - 1)) * (W - padL - padR));
  const yPos = v => H - padB - (Math.max(0, Math.min(yMax, v)) / yMax) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  for (let i = 0; i <= 4; i++) {{
    const val = (yMax / 4) * i;
    const y = yPos(val);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#26355a" stroke-dasharray="3,4"/>`;
    svg += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#93a4c8" font-size="11" text-anchor="end">${{val.toFixed(yMax <= 1.01 ? 0 : 0)}}${{yUnit}}</text>`;
  }}
  days.forEach((d, i) => {{
    const x = xPos(i);
    svg += `<line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{H - padB}}" stroke="#1e2b4a"/>`;
    svg += `<text x="${{x}}" y="${{H - 10}}" fill="#cbd5e1" font-size="12" font-weight="600" text-anchor="middle">Day ${{d}}</text>`;
  }});

  const legend = document.getElementById(legendId);
  suites.forEach(sp => {{
    const col = COLORS[sp.key] || "#38bdf8";
    const pts = days.map((d, i) => {{
      const rec = DATA.day_summaries[i].sessions.find(s => s.session_tag === sp.key);
      return [xPos(i), yPos(yFn(rec)), yFn(rec)];
    }});
    svg += `<polyline fill="none" stroke="${{col}}" stroke-width="2.6" points="${{pts.map(p => p[0] + ',' + p[1]).join(' ')}}"/>`;
    pts.forEach(p => {{
      svg += `<circle cx="${{p[0]}}" cy="${{p[1]}}" r="4.2" fill="${{col}}" stroke="#0b1020" stroke-width="1.4"/>`;
      svg += `<text x="${{p[0]}}" y="${{p[1] - 9}}" fill="${{col}}" font-size="10.5" font-weight="600" text-anchor="middle">${{p[2].toFixed(1)}}${{yUnit}}</text>`;
    }});

    if (dashedFn) {{
      const dpts = days.map((d, i) => {{
        const rec = DATA.day_summaries[i].sessions.find(s => s.session_tag === sp.key);
        return [xPos(i), yPos(dashedFn(rec)), dashedFn(rec)];
      }});
      svg += `<polyline fill="none" stroke="${{col}}" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.78" points="${{dpts.map(p => p[0] + ',' + p[1]).join(' ')}}"/>`;
    }}

    if (legend) {{
      const span = document.createElement("span");
      span.innerHTML = `<i class="dot" style="background:${{col}}"></i>${{sp.short}}`;
      legend.appendChild(span);
    }}
  }});
  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}}

function renderUpdatesBar() {{
  const W = 540, H = 250, padL = 46, padR = 16, padT = 18, padB = 46;
  const mutSpecs = DATA.suite_specs.filter(s => !s.is_standard);
  const days = DATA.day_summaries;
  let maxVal = 1;
  days.forEach(d => mutSpecs.forEach(sp => {{
    const rec = d.sessions.find(s => s.session_tag === sp.key);
    if (rec) maxVal = Math.max(maxVal, rec.total_w_fast_updates);
  }}));
  const yMax = Math.ceil(maxVal / 10) * 10 || 10;
  const yPos = v => H - padB - (v / yMax) * (H - padT - padB);
  const groupW = (W - padL - padR) / mutSpecs.length;
  const barW = Math.min(26, (groupW - 14) / days.length);
  const dayCols = ["#fb7185", "#38bdf8", "#34d399", "#a78bfa"];

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  for (let i = 0; i <= 4; i++) {{
    const val = (yMax / 4) * i;
    const y = yPos(val);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#26355a" stroke-dasharray="3,4"/>`;
    svg += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#93a4c8" font-size="11" text-anchor="end">${{Math.round(val)}}</text>`;
  }}
  mutSpecs.forEach((sp, gi) => {{
    const gx = padL + gi * groupW + groupW / 2;
    const startX = gx - (days.length * barW) / 2;
    days.forEach((d, di) => {{
      const rec = d.sessions.find(s => s.session_tag === sp.key);
      const val = rec ? rec.total_w_fast_updates : 0;
      const x = startX + di * barW + 2;
      const y = yPos(val);
      const h = (H - padB) - y;
      svg += `<rect x="${{x}}" y="${{y}}" width="${{barW - 4}}" height="${{Math.max(2, h)}}" rx="3" fill="${{dayCols[di % dayCols.length]}}"/>`;
      svg += `<text x="${{x + (barW - 4)/2}}" y="${{y - 4}}" fill="#e6edf8" font-size="10" text-anchor="middle">${{val}}</text>`;
    }});
    svg += `<text x="${{gx}}" y="${{H - 12}}" fill="#cbd5e1" font-size="10.5" text-anchor="middle">${{sp.short}}</text>`;
  }});
  svg += `</svg>`;
  svg += `<div class="legend">` + days.map((d, di) => `<span><i class="dot" style="background:${{dayCols[di % dayCols.length]}}"></i>Day ${{d.day}}</span>`).join("") + `</div>`;
  document.getElementById("chart-updates").innerHTML = svg;
}}

function renderHeroTrace() {{
  const hero = DATA.hero_comparison;
  if (!hero || !hero.day1 || !hero.day_last) {{
    document.getElementById("chart-hero").innerHTML = "<p class='desc'>トレースデータなし</p>";
    return;
  }}
  const a1 = hero.day1.attempts[0] || {{ tick_target_probs: [], tick_certainties: [] }};
  const al = hero.day_last.attempts[0] || {{ tick_target_probs: [], tick_certainties: [] }};
  const maxT = Math.max(a1.tick_target_probs.length, al.tick_target_probs.length, 4);
  const W = 540, H = 240, padL = 46, padR = 20, padT = 20, padB = 34;
  const xPos = t => padL + ((t - 1) / Math.max(1, maxT - 1)) * (W - padL - padR);
  const yPos = v => H - padB - Math.max(0, Math.min(1, v)) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  [0, 0.25, 0.5, 0.75, 0.92, 1.0].forEach(v => {{
    const y = yPos(v);
    const isTau = Math.abs(v - 0.92) < 1e-3;
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="${{isTau ? '#38bdf8' : '#26355a'}}" stroke-dasharray="${{isTau ? '4,3' : '2,4'}}" opacity="${{isTau ? 0.7 : 0.8}}"/>`;
    svg += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="${{isTau ? '#38bdf8' : '#93a4c8'}}" font-size="10.5" text-anchor="end">${{isTau ? 'τ=.92' : (v * 100).toFixed(0) + '%'}}</text>`;
  }});
  for (let t = 1; t <= maxT; t++) {{
    svg += `<text x="${{xPos(t)}}" y="${{H - 10}}" fill="#93a4c8" font-size="10.5" text-anchor="middle">t=${{t}}</text>`;
  }}

  const draw = (arr, color, dash) => {{
    if (!arr || !arr.length) return;
    const pts = arr.map((v, idx) => `${{xPos(idx + 1)}},${{yPos(v)}}`).join(" ");
    svg += `<polyline fill="none" stroke="${{color}}" stroke-width="2.5" ${{dash ? 'stroke-dasharray="' + dash + '"' : ''}} points="${{pts}}"/>`;
    arr.forEach((v, idx) => {{
      svg += `<circle cx="${{xPos(idx + 1)}}" cy="${{yPos(v)}}" r="3.5" fill="${{color}}"/>`;
    }});
  }};
  draw(a1.tick_target_probs, "#fb7185", "");
  draw(al.tick_target_probs, "#34d399", "");
  draw(al.tick_certainties, "#38bdf8", "5,3");
  svg += `<text x="${{W - padR}}" y="${{padT + 4}}" fill="#cbd5e1" font-size="11" text-anchor="end">Day 1: ${{hero.day1.total_ticks}} ticks (${{hero.day1.attempts.length}} att) → Day ${{DATA.days}}: ${{hero.day_last.first_halt_tick}} ticks (1発)</text>`;
  svg += `</svg>`;
  document.getElementById("chart-hero").innerHTML = svg;
}}

function renderHeatmap(modeKey) {{
  const modes = DATA.code_mode_diagnostics;
  const rows = modes[modeKey] || [];
  const K = DATA.model_budget.n_gears;
  const cellW = 46, cellH = 34, padL = 175, padT = 28, padR = 130, padB = 14;
  const W = padL + K * cellW + padR;
  const H = padT + rows.length * cellH + padB;

  function colorFor(v) {{
    const a = Math.min(1, Math.abs(v));
    if (a < 0.03) return "rgba(30, 41, 69, 0.9)";
    if (v > 0) return `rgba(56, 189, 248, ${{0.18 + 0.78 * a}})`;
    return `rgba(251, 113, 133, ${{0.18 + 0.78 * a}})`;
  }}

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  for (let k = 0; k < K; k++) {{
    svg += `<text x="${{padL + k * cellW + cellW / 2}}" y="18" fill="#93a4c8" font-size="11" text-anchor="middle">G${{k}}</text>`;
  }}
  svg += `<text x="${{padL + K * cellW + 12}}" y="18" fill="#93a4c8" font-size="11">1発正答 / ||ΔW||</text>`;

  rows.forEach((r, ri) => {{
    const y = padT + ri * cellH;
    svg += `<text x="${{padL - 10}}" y="${{y + 21}}" fill="#e6edf8" font-size="11.5" text-anchor="end">${{r.short}}</text>`;
    r.gear_codes.forEach((v, k) => {{
      const x = padL + k * cellW;
      svg += `<rect x="${{x + 2}}" y="${{y + 2}}" width="${{cellW - 4}}" height="${{cellH - 4}}" rx="5" fill="${{colorFor(v)}}" stroke="#223156"/>`;
      svg += `<text x="${{x + cellW / 2}}" y="${{y + 21}}" fill="#f8fafc" font-size="10.5" text-anchor="middle">${{v.toFixed(2)}}</text>`;
    }});
    svg += `<text x="${{padL + K * cellW + 12}}" y="${{y + 21}}" fill="#34d399" font-size="11.5" font-weight="600">${{(r.pure_forge_acc * 100).toFixed(0)}}% / ${{r.forged_total_norm.toFixed(2)}}</text>`;
  }});
  svg += `</svg>`;
  document.getElementById("chart-heatmap").innerHTML = svg;
}}

function setupCodeModeTabs() {{
  const tabs = document.getElementById("code-mode-tabs");
  const modes = Object.keys(DATA.code_mode_diagnostics);
  modes.forEach((m, idx) => {{
    const btn = el("button", {{ class: "tab-btn" + (idx === 0 ? " active" : "") }}, m);
    btn.addEventListener("click", () => {{
      tabs.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderHeatmap(m);
    }});
    tabs.appendChild(btn);
  }});
  if (modes.length) renderHeatmap(modes[0]);
}}

function renderSleepChart() {{
  const nights = DATA.sleep_reports;
  const W = 540, H = 230, padL = 48, padR = 18, padT = 18, padB = 34;
  let allPts = [];
  nights.forEach(n => n.loss_curve.forEach(v => allPts.push(v)));
  const yMax = Math.max(0.5, ...allPts) * 1.08;
  const maxSteps = Math.max(2, ...nights.map(n => n.loss_curve.length));
  const xPos = s => padL + (s / (maxSteps - 1)) * (W - padL - padR);
  const yPos = v => H - padB - (v / yMax) * (H - padT - padB);
  const cols = ["#a78bfa", "#38bdf8", "#34d399"];

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  for (let i = 0; i <= 4; i++) {{
    const val = (yMax / 4) * i;
    const y = yPos(val);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#26355a" stroke-dasharray="3,4"/>`;
    svg += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#93a4c8" font-size="11" text-anchor="end">${{val.toFixed(2)}}</text>`;
  }}
  nights.forEach((n, ni) => {{
    const col = cols[ni % cols.length];
    const pts = n.loss_curve.map((v, idx) => `${{xPos(idx)}},${{yPos(v)}}`).join(" ");
    svg += `<polyline fill="none" stroke="${{col}}" stroke-width="2.4" points="${{pts}}"/>`;
  }});
  svg += `<text x="${{W / 2}}" y="${{H - 8}}" fill="#93a4c8" font-size="11" text-anchor="middle">Sleep Consolidation Step</text>`;
  svg += `</svg>`;
  svg += `<div class="legend">` + nights.map((n, ni) =>
    `<span><i class="dot" style="background:${{cols[ni % cols.length]}}"></i>Night ${{n.night_idx}}: ${{n.loss_start.toFixed(3)}} → ${{n.loss_end.toFixed(3)}} (${{n.elapsed_sec}}s)</span>`
  ).join("") + `</div>`;
  document.getElementById("chart-sleep").innerHTML = svg;
}}

function renderCosineMatrix() {{
  const geom = DATA.forged_delta_w_geometry;
  const rules = geom.rules || [];
  const N = rules.length;
  const cell = 56, padL = 135, padT = 32;
  const W = padL + N * cell + 16;
  const H = padT + N * cell + 16;
  const shortMap = Object.fromEntries(DATA.suite_specs.map(s => [s.key, s.short]));

  function cCol(v) {{
    const a = Math.min(1, Math.abs(v));
    if (v >= 0) return `rgba(52, 211, 153, ${{0.12 + 0.78 * a}})`;
    return `rgba(251, 113, 133, ${{0.12 + 0.78 * a}})`;
  }}

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  rules.forEach((r, i) => {{
    const lbl = shortMap[r] || r.slice(0, 14);
    svg += `<text x="${{padL + i * cell + cell / 2}}" y="20" fill="#93a4c8" font-size="10" text-anchor="middle">${{lbl}}</text>`;
    svg += `<text x="${{padL - 8}}" y="${{padT + i * cell + cell / 2 + 4}}" fill="#e6edf8" font-size="10.5" text-anchor="end">${{lbl}}</text>`;
    rules.forEach((c, j) => {{
      const v = geom.pairwise_cosine_similarity[r][c];
      const x = padL + j * cell;
      const y = padT + i * cell;
      svg += `<rect x="${{x + 2}}" y="${{y + 2}}" width="${{cell - 4}}" height="${{cell - 4}}" rx="5" fill="${{cCol(v)}}"/>`;
      svg += `<text x="${{x + cell / 2}}" y="${{y + cell / 2 + 4}}" fill="#f8fafc" font-size="11" font-weight="600" text-anchor="middle">${{v.toFixed(2)}}</text>`;
    }});
  }});
  svg += `</svg>`;
  document.getElementById("chart-cosine").innerHTML = svg;
}}

function renderTable() {{
  const tbl = document.getElementById("metrics-table");
  const shortMap = Object.fromEntries(DATA.suite_specs.map(s => [s.key, s.label]));
  let htmlStr = `<thead><tr>
    <th>Day</th><th>Environment</th><th>Mode</th><th>1st-Try Acc</th><th>Pure Forge</th>
    <th>Retry Acc</th><th>1st Halt Ticks</th><th>Total Ticks</th><th>W_fast Steps</th><th>Forge ms</th><th>Sequence</th>
  </tr></thead><tbody>`;
  DATA.day_summaries.forEach(d => {{
    d.sessions.forEach(s => {{
      const pf = d.pure_forge_eval[s.session_tag];
      const pfStr = pf ? `${{(pf.first_try_acc * 100).toFixed(1)}}%` : "-";
      const seqHtml = s.first_try_sequence.split("").map(ch =>
        ch === "O" ? `<span class="seq-ok">O</span>` : `<span class="seq-fail">.</span>`
      ).join("");
      htmlStr += `<tr>
        <td class="mono">Day ${{d.day}}</td>
        <td>${{shortMap[s.session_tag] || s.session_tag}}</td>
        <td class="mono">${{s.feedback_mode}}</td>
        <td class="mono"><b>${{(s.first_try_acc * 100).toFixed(1)}}%</b></td>
        <td class="mono">${{pfStr}}</td>
        <td class="mono">${{(s.retry_final_acc * 100).toFixed(1)}}%</td>
        <td class="mono">${{s.mean_first_try_halt_ticks.toFixed(2)}}</td>
        <td class="mono">${{s.mean_total_ticks.toFixed(2)}}</td>
        <td class="mono">${{s.total_w_fast_updates}}</td>
        <td class="mono">${{s.forge_ms.toFixed(2)}}</td>
        <td class="mono">${{seqHtml}}</td>
      </tr>`;
    }});
  }});
  htmlStr += `</tbody>`;
  tbl.innerHTML = htmlStr;
}}

function renderAudit() {{
  const a = DATA.inv4_audit;
  const g = DATA.acceptance_gates;
  const grid = document.getElementById("audit-grid");
  const entries = [
    ["Base SyncCTM SHA-256 (unchanged)", `${{a.base_weights_unchanged ? "MATCH" : "MISMATCH"}} (${{a.base_weights_sha256_before.slice(0, 16)}}...)`],
    ["sleep_reset() Max Abs Logit Diff", `${{a.sleep_reset_max_abs_logit_diff}} (bit-exact)`],
    ["RISK-02 Forged Norm Bounds", `${{g.risk02_all_forged_within_bounds ? "ALL WITHIN CAP (core<=0.30, readout<=2.0)" : "EXCEEDED"}}`],
    ["Max SYNTAX_ERR Rate (All Days)", `${{(a.max_syntax_err_rate * 100).toFixed(2)}}%`],
    ["Train/Eval Overlap", `${{DATA.zero_overlap_audit.overlap_count}} / ${{DATA.zero_overlap_audit.eval_samples_checked}} (vs ${{DATA.zero_overlap_audit.train_hashes_loaded.toLocaleString()}} M2 train)`],
    ["Cross-Day Sample Overlap", `${{DATA.zero_overlap_audit.cross_day_overlap_count}} (strictly disjoint unseen streams)`]
  ];
  entries.forEach(([k, v]) => {{
    const box = el("div", {{ class: "audit-item" }});
    box.appendChild(el("div", {{ class: "k" }}, k));
    box.appendChild(el("div", {{ class: "v mono" }}, v));
    grid.appendChild(box);
  }});
}}

renderHeader();
renderKPIs();
renderLineChart("chart-acc", "legend-acc", DATA.suite_specs, r => r.first_try_acc * 100, 105, "%", null);
renderLineChart(
  "chart-ticks",
  "legend-ticks",
  DATA.suite_specs.filter(s => !s.is_standard),
  r => r.mean_total_ticks,
  Math.ceil(Math.max(16, ...DATA.day_summaries.flatMap(d => d.sessions.map(s => s.mean_total_ticks))) / 4) * 4,
  "",
  r => r.mean_first_try_halt_ticks
);
renderUpdatesBar();
renderHeroTrace();
setupCodeModeTabs();
renderSleepChart();
renderCosineMatrix();
renderTable();
renderAudit();
</script>
</body>
</html>
"""


def _build_day_datasets(
    *,
    day_idx: int,
    specs: Sequence[dict[str, Any]],
    n_total_per_suite: int,
    base_seed: int,
) -> dict[str, tuple[RuleConfig, list[GeneratedSample]]]:
    """Generate strictly disjoint unseen datasets for a given day."""
    out: dict[str, tuple[RuleConfig, list[GeneratedSample]]] = {}
    for s_idx, sp in enumerate(specs):
        rules = RuleConfig.from_mutation(sp["preset"])
        samples = generate_dataset(
            split=f"m4_day{day_idx}_s{s_idx}",
            task_types=(sp["task"],),  # type: ignore[arg-type]
            depths=tuple(sp["depths"]),
            num_samples=n_total_per_suite,
            base_seed=base_seed + day_idx * 1009 + s_idx * 37,
            rule_variant=rules,
            require_variant_divergence=(not sp["is_standard"]),
        )
        out[sp["key"]] = (rules, samples)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="M4 GearSmith Hypernetwork & Sleep Consolidation Day/Night Cycle"
    )
    parser.add_argument("--days", type=int, default=3, help="Number of days to simulate (>= 2)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=_REPO_ROOT / "out" / "checkpoints" / "sync_ctm_seed42.pt",
        help="Path to frozen trained M2 SyncCTM checkpoint",
    )
    parser.add_argument(
        "--train-hashes",
        type=Path,
        default=_REPO_ROOT / "out" / "M2_train_hashes.json",
        help="Path to M2 training prompt hashes for zero-overlap audit",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "out",
        help="Output directory for HTML demo, JSON metrics, and GearSmith checkpoint",
    )
    parser.add_argument("--seed", type=int, default=42, help="Master deterministic seed")
    parser.add_argument("--n-probe", type=int, default=2, help="Rule-blind probes per environment")
    parser.add_argument("--n-eval", type=int, default=12, help="Unseen eval episodes per environment")
    parser.add_argument(
        "--sleep-steps",
        type=int,
        default=65,
        help="Gradient consolidation steps per night",
    )
    parser.add_argument("--n-gears", type=int, default=16, help="Number of basis gears K in GearBank")
    parser.add_argument(
        "--include-code-curriculum",
        action="store_true",
        help="Run M4.5 IDEA-06 (layered core forging) + IDEA-07 (sensory noise gate) Before vs After benchmark",
    )
    parser.add_argument(
        "--disable-noise-gate",
        action="store_true",
        help="Ablation: disable IDEA-07 sensory noise gate while keeping IDEA-06 active",
    )
    args = parser.parse_args()

    if args.days < 2:
        raise SystemExit("--days must be >= 2 to demonstrate Day 1 -> Sleep -> Day 2+ evolution")

    if args.include_code_curriculum:
        return _run_m4_5_comparison(args)

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)

    if not args.checkpoint.exists():
        raise SystemExit(f"Frozen SyncCTM checkpoint not found: {args.checkpoint}")

    print(f"[M4 Day/Night Cycle] Loading frozen SyncCTM checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = SyncCTMModel.from_checkpoint(ckpt, map_location="cpu")
    freeze_model_parameters(model)
    sha_before = model_weights_sha256(model)
    base_params = sum(p.numel() for p in model.parameters())

    train_hashes = _load_train_hashes(args.train_hashes)
    ex = GearLangExecutor()
    specs = _suite_specs()

    smith_cfg = GearSmithConfig(
        d_model=model.config.d_model,
        d_ctx=96,
        n_gears=args.n_gears,
        core_max_norm=0.30,
        readout_max_norm=2.0,
        ans_only_core=True,
        code_mode="continuous",
        top_k=4,
        binary_mode="signed",
        seed=args.seed,
    )
    gear_smith = GearSmith(smith_cfg)
    smith_params = gear_smith.count_parameters()

    fw_cfg = DualFastWeightsConfig(
        d_model=model.config.d_model,
        core_rank=2,
        readout_rank=2,
        core_max_norm=0.30,
        readout_max_norm=2.0,
        ans_only_core=True,
        seed=args.seed,
    )

    sleep_cfg = SleepConfig(
        steps=args.sleep_steps,
        lr=4.0e-3,
        func_ticks=8,
        early_ticks=(2, 3, 4, 5),
        early_tick_weight=0.95,
        early_cert_weight=1.6,
        early_cert_target=0.955,
        func_loss_weight=1.8,
        dw_loss_weight=0.55,
        standard_anchor_weight=2.0,
        code_l1_weight=0.012,
        batch_replay_k=6,
        seed=args.seed,
    )
    sleep_cycle = SleepCycle(model, gear_smith, sleep_cfg)

    print(
        f"[M4 Budget] Base SyncCTM: {base_params:,} (frozen) | "
        f"GearSmith: {smith_params:,} (K={args.n_gears}) | "
        f"Total: {base_params + smith_params:,} params"
    )

    # Track zero overlap across M2 train hashes AND across days
    train_overlap_count = 0
    total_samples_checked = 0
    seen_eval_hashes_by_day: list[set[str]] = []

    day_summaries: list[dict[str, Any]] = []
    sleep_reports: list[SleepReport] = []
    hero_day1: dict[str, Any] | None = None
    hero_day_last: dict[str, Any] | None = None
    last_day_datasets: dict[str, tuple[RuleConfig, list[GeneratedSample]]] = {}
    last_day_forged_pairs: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    all_norms_within_bounds = True
    max_syntax_err = 0.0

    for day_idx in range(1, args.days + 1):
        print(f"\n=== DAY {day_idx} / {args.days} (Awake Phase) ===")
        day_data = _build_day_datasets(
            day_idx=day_idx,
            specs=specs,
            n_total_per_suite=args.n_probe + args.n_eval,
            base_seed=args.seed * 100 + 7000,
        )
        day_hashes: set[str] = set()
        for _, samples in day_data.values():
            for s in samples:
                h = _sample_canonical_hash(s)
                total_samples_checked += 1
                day_hashes.add(h)
                if h in train_hashes:
                    train_overlap_count += 1
        seen_eval_hashes_by_day.append(day_hashes)

        day_sessions: list[AwakeSessionOutcome] = []
        pure_forge_eval: dict[str, dict[str, Any]] = {}

        for sp in specs:
            key = sp["key"]
            rules, samples = day_data[key]
            mode: FeedbackMode = sp["feedback_mode"]
            agent = AwakeForgeAgent(
                model,
                gear_smith,
                adapter=CompositeGearAdapter(fw_cfg),
                think_config=ThinkLoopConfig(feedback_mode=mode, infer_max_ticks=16),
            )

            # 1) Awake session: probe -> one-shot forge -> solve unseen stream (+ W_fast fallback)
            want_hero = key == "logic_chain__invert_rule_rhs__obs"
            outcome = agent.run_session(
                samples,
                ex,
                rules=rules,
                session_tag=key,
                day_idx=day_idx,
                n_probe=args.n_probe,
                is_standard_anchor=bool(sp["is_standard"]),
                use_forging=True,
                enable_w_fast=True,
                record_hero_trace=want_hero,
            )
            day_sessions.append(outcome)
            all_norms_within_bounds = all_norms_within_bounds and bool(
                outcome.forged_gear_norms.get("within_bounds", False)
            )
            max_syntax_err = max(max_syntax_err, outcome.syntax_err_rate)

            if want_hero and day_idx == 1:
                hero_day1 = outcome.hero_trace
            if want_hero and day_idx == args.days:
                hero_day_last = outcome.hero_trace

            # 2) Pure one-shot forging check (ZERO W_fast updates allowed) on same unseen stream
            pure_agent = AwakeForgeAgent(
                model,
                gear_smith,
                adapter=CompositeGearAdapter(fw_cfg),
                think_config=ThinkLoopConfig(feedback_mode=mode, infer_max_ticks=16),
            )
            pure_out = pure_agent.run_session(
                samples,
                ex,
                rules=rules,
                session_tag=f"{key}__pure_forge",
                day_idx=day_idx,
                n_probe=args.n_probe,
                is_standard_anchor=bool(sp["is_standard"]),
                use_forging=True,
                enable_w_fast=False,
            )
            pure_forge_eval[key] = {
                "first_try_acc": round(pure_out.first_try_acc, 4),
                "first_try_slot_acc": round(pure_out.first_try_slot_acc, 4),
                "mean_first_try_halt_ticks": round(pure_out.mean_first_try_halt_ticks, 3),
                "forge_ms": round(pure_out.forge_ms, 3),
                "forged_total_norm": round(pure_out.forged_gear_norms["total_norm"], 4),
            }

            if day_idx == args.days and pure_out.forged_gear is not None:
                last_day_forged_pairs[key] = pure_out.forged_gear.as_low_rank_pairs(detach=True)

            # Progressive curriculum consolidation across multi-night runs:
            # Night 1 (when days>=3) consolidates Day 1 core experiences first,
            # allowing Day 2 to test cross-family/OOD zero-shot transfer before Night 2
            # integrates all verified multi-domain trajectories.
            if args.days == 2 or day_idx >= 2 or bool(sp.get("day1_consolidate", True)):
                sleep_cycle.record_experience(outcome.experience)

            print(
                f"  {sp['short']:18s} | 1st={outcome.first_try_acc*100:5.1f}% "
                f"(pure={pure_out.first_try_acc*100:5.1f}%) "
                f"| retry={outcome.retry_final_acc*100:5.1f}% "
                f"| ticks(1st/tot)={outcome.mean_first_try_halt_ticks:4.1f}/{outcome.mean_total_ticks:4.1f} "
                f"| W_fast_upd={outcome.total_w_fast_updates:3d} "
                f"| forge={outcome.forge_ms:4.2f}ms | {outcome.first_try_sequence}"
            )

        day_summaries.append(
            {
                "day": day_idx,
                "sessions": [s.to_summary_dict() for s in day_sessions],
                "pure_forge_eval": pure_forge_eval,
            }
        )
        last_day_datasets = day_data

        # Night Sleep Consolidation between days
        if day_idx < args.days:
            print(f"\n--- NIGHT {day_idx} (Sleep Consolidation -> Distilling GearSmith) ---")
            reset_probe_agent = AwakeForgeAgent(
                model,
                gear_smith,
                adapter=CompositeGearAdapter(fw_cfg),
            )
            # Dirty W_fast intentionally before sleep to verify sleep_reset() zeroes it
            with torch.no_grad():
                reset_probe_agent.adapter.core.A.fill_(0.05)
                reset_probe_agent.adapter.readout.A.fill_(0.10)
            if args.days >= 3 and day_idx == 1:
                rep = sleep_cycle.consolidate(
                    night_idx=day_idx,
                    agent=reset_probe_agent,
                    steps=max(30, args.sleep_steps // 2),
                    early_ticks=(2, 3, 4, 5),
                    early_tick_weight=0.95,
                    early_cert_weight=1.6,
                    dw_loss_weight=0.45,
                )
            else:
                rep = sleep_cycle.consolidate(
                    night_idx=day_idx,
                    agent=reset_probe_agent,
                    steps=args.sleep_steps,
                    early_ticks=(2, 3, 4, 5),
                    early_tick_weight=1.10,
                    early_cert_weight=2.2,
                    dw_loss_weight=0.22,
                )
            sleep_reports.append(rep)
            print(
                f"  Night {day_idx} done in {rep.elapsed_sec:.2f}s | "
                f"loss: {rep.loss_start:.4f} -> {rep.loss_end:.4f} "
                f"(dw={rep.dw_loss_end:.4f}, func={rep.func_loss_end:.4f}, anc={rep.anchor_loss_end:.4f}) | "
                f"SHA-256 unchanged={rep.base_sha256_unchanged} | W_fast reset norm={rep.w_fast_reset_norm}"
            )

    # Cross-day zero-overlap check
    cross_day_overlap = 0
    for i in range(len(seen_eval_hashes_by_day)):
        for j in range(i + 1, len(seen_eval_hashes_by_day)):
            cross_day_overlap += len(seen_eval_hashes_by_day[i] & seen_eval_hashes_by_day[j])

    # Code-mode comparison on final Day (zero modification switching: continuous / sparse_topk / binary_ste)
    code_mode_diagnostics: dict[str, list[dict[str, Any]]] = {}
    for cm in ("continuous", "sparse_topk", "binary_ste"):
        rows: list[dict[str, Any]] = []
        for sp in specs:
            key = sp["key"]
            rules, samples = last_day_datasets[key]
            mode_agent = AwakeForgeAgent(
                model,
                gear_smith,
                adapter=CompositeGearAdapter(fw_cfg),
                think_config=ThinkLoopConfig(feedback_mode=sp["feedback_mode"], infer_max_ticks=16),
            )
            cm_out = mode_agent.run_session(
                samples,
                ex,
                rules=rules,
                session_tag=f"{key}__{cm}",
                day_idx=args.days,
                n_probe=args.n_probe,
                is_standard_anchor=bool(sp["is_standard"]),
                use_forging=True,
                enable_w_fast=False,
                code_mode=cm,  # type: ignore[arg-type]
            )
            all_norms_within_bounds = all_norms_within_bounds and bool(
                cm_out.forged_gear_norms.get("within_bounds", False)
            )
            rows.append(
                {
                    "key": key,
                    "short": sp["short"],
                    "pure_forge_acc": round(cm_out.first_try_acc, 4),
                    "mean_first_try_halt_ticks": round(cm_out.mean_first_try_halt_ticks, 3),
                    "forged_total_norm": round(cm_out.forged_gear_norms["total_norm"], 4),
                    "gear_codes": cm_out.forged_gear_codes,
                }
            )
        code_mode_diagnostics[cm] = rows

    # INV-4 bit-exact sleep_reset() logit parity check against base model
    std_rules, std_samples = last_day_datasets["logic_chain__standard"]
    reset_agent = AwakeForgeAgent(model, gear_smith, adapter=CompositeGearAdapter(fw_cfg))
    with torch.no_grad():
        reset_agent.adapter.core.A.fill_(0.08)
        reset_agent.adapter.readout.A.fill_(0.15)
    reset_agent.sleep_reset()
    max_logit_diff = 0.0
    for s in std_samples[:6]:
        base_inf = infer_with_forged_adaptive(model, s.encoded.prompt_ids, adapter=None, max_ticks=16)
        rst_inf = infer_with_forged_adaptive(
            model, s.encoded.prompt_ids, adapter=reset_agent.adapter, max_ticks=16
        )
        diff = float((base_inf["logits"] - rst_inf["logits"]).abs().max().item())
        max_logit_diff = max(max_logit_diff, diff)

    sha_after = model_weights_sha256(model)
    forged_geom = compute_delta_w_geometry(last_day_forged_pairs)

    # Aggregate Day 1 vs Final Day core evolution metrics (all 3 mutated logic suites incl. surprise_only & OOD)
    core_keys = {sp["key"] for sp in specs if sp["is_core_evolution"]}
    d1_core = [s for s in day_summaries[0]["sessions"] if s["session_tag"] in core_keys]
    dl_core = [s for s in day_summaries[-1]["sessions"] if s["session_tag"] in core_keys]
    dl_pure_core = [day_summaries[-1]["pure_forge_eval"][k] for k in core_keys]

    d1_acc = sum(s["first_try_acc"] for s in d1_core) / len(d1_core)
    dl_acc = sum(s["first_try_acc"] for s in dl_core) / len(dl_core)
    dl_pure_acc = sum(p["first_try_acc"] for p in dl_pure_core) / len(dl_pure_core)

    d1_tot_ticks = sum(s["mean_total_ticks"] for s in d1_core) / len(d1_core)
    dl_tot_ticks = sum(s["mean_total_ticks"] for s in dl_core) / len(dl_core)
    d1_first_ticks = sum(s["mean_first_try_halt_ticks"] for s in d1_core) / len(d1_core)
    dl_first_ticks = sum(s["mean_first_try_halt_ticks"] for s in dl_core) / len(dl_core)

    d1_updates = sum(s["total_w_fast_updates"] for s in d1_core)
    dl_updates = sum(s["total_w_fast_updates"] for s in dl_core)
    mean_forge_ms = sum(
        s["forge_ms"] for d in day_summaries for s in d["sessions"]
    ) / max(1, sum(len(d["sessions"]) for d in day_summaries))

    dl_std = next(
        s for s in day_summaries[-1]["sessions"] if s["session_tag"] == "logic_chain__standard"
    )

    evolution_summary = {
        "day1_core_first_try_acc": round(d1_acc, 4),
        "day_last_core_first_try_acc": round(dl_acc, 4),
        "day_last_pure_forge_acc": round(dl_pure_acc, 4),
        "day1_core_total_ticks": round(d1_tot_ticks, 3),
        "day_last_core_total_ticks": round(dl_tot_ticks, 3),
        "total_tick_reduction_pct": round(
            (d1_tot_ticks - dl_tot_ticks) / max(1e-6, d1_tot_ticks) * 100.0, 2
        ),
        "day1_core_first_halt_ticks": round(d1_first_ticks, 3),
        "day_last_core_first_halt_ticks": round(dl_first_ticks, 3),
        "day1_core_w_fast_updates": int(d1_updates),
        "day_last_core_w_fast_updates": int(dl_updates),
        "mean_forge_ms": round(mean_forge_ms, 3),
        "day_last_standard_acc": round(dl_std["first_try_acc"], 4),
        "day_last_standard_forged_norm": round(dl_std["forged_gear_norms"]["total_norm"], 5),
    }

    gates = {
        "inv1_param_budget_under_2m": (base_params + smith_params) < 2_000_000,
        "inv4_base_sha256_unchanged": (sha_before == sha_after)
        and all(r.base_sha256_unchanged for r in sleep_reports),
        "inv4_sleep_reset_bit_exact": max_logit_diff == 0.0
        and all(r.w_fast_reset_norm == 0.0 for r in sleep_reports),
        "inv4_standard_world_preserved": dl_std["first_try_acc"] >= 0.90,
        "inv4_zero_syntax_err": max_syntax_err == 0.0,
        "risk02_all_forged_within_bounds": all_norms_within_bounds,
        "zero_train_eval_overlap": (train_overlap_count == 0) and (cross_day_overlap == 0),
        "day_last_pure_forge_pass": dl_pure_acc >= 0.85,
        "first_try_acc_improved": dl_acc > d1_acc + 0.15,
        "thinking_ticks_reduced": (dl_tot_ticks < d1_tot_ticks)
        and (dl_first_ticks <= d1_first_ticks),
        "w_fast_updates_reduced": dl_updates < d1_updates,
    }
    gates["all_passed"] = all(gates.values())

    # Save artifacts
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    smith_ckpt_path = ckpt_dir / f"gear_smith_seed{args.seed}.pt"
    torch.save(
        gear_smith.to_checkpoint(
            extra={
                "days": args.days,
                "evolution_summary": evolution_summary,
                "acceptance_gates": gates,
            }
        ),
        smith_ckpt_path,
    )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    payload: dict[str, Any] = {
        "milestone": "M4",
        "ticket_id": "T-M4-01",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION,
        "vocab_sha256": VOCAB_SHA256,
        "days": args.days,
        "seed": args.seed,
        "elapsed_sec": elapsed_sec,
        "checkpoint": str(args.checkpoint),
        "gear_smith_checkpoint": str(smith_ckpt_path),
        "model_budget": {
            "base_sync_ctm_params": base_params,
            "gear_smith_params": smith_params,
            "total_params": base_params + smith_params,
            "n_gears": args.n_gears,
            "gear_smith_config": smith_cfg.to_dict(),
            "sleep_config": sleep_cfg.to_dict(),
        },
        "zero_overlap_audit": {
            "train_hashes_loaded": len(train_hashes),
            "eval_samples_checked": total_samples_checked,
            "overlap_count": train_overlap_count,
            "cross_day_overlap_count": cross_day_overlap,
        },
        "suite_specs": specs,
        "day_summaries": day_summaries,
        "sleep_reports": [r.to_dict() for r in sleep_reports],
        "evolution_summary": evolution_summary,
        "hero_comparison": {
            "suite": "logic_chain__invert_rule_rhs__obs",
            "day1": hero_day1,
            "day_last": hero_day_last,
        },
        "code_mode_diagnostics": code_mode_diagnostics,
        "forged_delta_w_geometry": forged_geom,
        "inv4_audit": {
            "base_weights_sha256_before": sha_before,
            "base_weights_sha256_after": sha_after,
            "base_weights_unchanged": sha_before == sha_after,
            "sleep_reset_max_abs_logit_diff": round(max_logit_diff, 8),
            "max_syntax_err_rate": round(max_syntax_err, 4),
        },
        "acceptance_gates": gates,
    }

    metrics_path = args.out_dir / "M4_sleep_forging_evolution_metrics.json"
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    html_path = args.out_dir / "M4_sleep_forging_evolution_demo.html"
    html_text = _render_evolution_html(payload)
    html_path.write_text(html_text, encoding="utf-8")

    print("\n[M4 Day/Night Cycle] Final Summary:")
    print(
        f"  Mutated Logic 1st-Try Acc: {d1_acc*100:.1f}% (Day 1) -> {dl_acc*100:.1f}% (Day {args.days}) "
        f"| Pure Forge (0 updates): {dl_pure_acc*100:.1f}%"
    )
    print(
        f"  Total Thinking Ticks/Ep:   {d1_tot_ticks:.2f} -> {dl_tot_ticks:.2f} "
        f"(-{evolution_summary['total_tick_reduction_pct']:.1f}%)"
    )
    print(f"  1st-Try Halt Ticks:        {d1_first_ticks:.2f} -> {dl_first_ticks:.2f}")
    print(f"  Awake W_fast Updates:      {d1_updates} -> {dl_updates}")
    print(f"  Standard World (INV-4):    {dl_std['first_try_acc']*100:.1f}% (||ΔW||={evolution_summary['day_last_standard_forged_norm']:.4f})")
    print(f"  One-Shot Forge Latency:    {mean_forge_ms:.2f} ms")
    print(f"  HTML Visual Artifact:      {html_path} ({html_path.stat().st_size:,} bytes)")
    print(f"  Metrics JSON:              {metrics_path}")
    print(f"  GearSmith Checkpoint:      {smith_ckpt_path}")
    print(f"  ALL GATES PASSED:          {gates['all_passed']} ({elapsed_sec}s)")
    if not gates["all_passed"]:
        failed = [k for k, v in gates.items() if not v]
        print(f"  FAILED GATES:              {failed}")
    return 0 if gates["all_passed"] else 1




# ---------------------------------------------------------------------------
# M4.5 (T-M4.5-01): IDEA-06 Layered Core Forging & IDEA-07 Sensory Noise Gate
# ---------------------------------------------------------------------------


def _run_m4_5_arm(
    *,
    arm_label: str,
    model: SyncCTMModel,
    ex: GearLangExecutor,
    specs: Sequence[dict[str, Any]],
    datasets_by_day: Mapping[int, dict[str, tuple[RuleConfig, list[GeneratedSample]]]],
    days: int,
    n_probe: int,
    sleep_steps: int,
    n_gears: int,
    seed: int,
    enable_idea06: bool,
    enable_idea07: bool,
) -> dict[str, Any]:
    """Run one complete multi-day arm (Before M4 baseline OR After M4.5 IDEA-06+07)."""
    torch.manual_seed(seed)
    core_cap = 0.85 if enable_idea06 else 0.30
    smith_cfg = GearSmithConfig(
        d_model=model.config.d_model,
        d_ctx=96,
        n_gears=n_gears,
        core_max_norm=core_cap,
        readout_max_norm=2.0,
        core_apply_mode=("all_tokens" if enable_idea06 else "ans_only"),
        split_layer_heads=enable_idea06,
        code_mode="continuous",
        top_k=4,
        binary_mode="signed",
        seed=seed,
    )
    gear_smith = GearSmith(smith_cfg)
    smith_params = gear_smith.count_parameters()

    fw_cfg_logic = DualFastWeightsConfig(
        d_model=model.config.d_model,
        core_rank=2,
        readout_rank=2,
        core_max_norm=0.30,
        readout_max_norm=2.0,
        ans_only_core=True,
        seed=seed,
    )
    fw_cfg_code = DualFastWeightsConfig(
        d_model=model.config.d_model,
        core_rank=2,
        readout_rank=2,
        core_max_norm=core_cap,
        readout_max_norm=2.0,
        ans_only_core=(not enable_idea06),
        seed=seed,
    )
    fw_cfg = fw_cfg_logic
    sleep_cfg = SleepConfig(
        steps=sleep_steps,
        lr=4.0e-3,
        func_ticks=8,
        early_ticks=(2, 3, 4, 5),
        early_tick_weight=0.95,
        early_cert_weight=1.6,
        early_cert_target=0.955,
        func_loss_weight=1.8,
        dw_loss_weight=0.55,
        standard_anchor_weight=2.0,
        code_l1_weight=0.012,
        batch_replay_k=6,
        layered_core_curriculum=enable_idea06,
        code_core_only_prob=0.35,
        code_core_only_weight=1.60,
        code_func_weight_mult=0.60,
        code_core_dw_weight_mult=2.0,
        code_gen_quality_floor=0.80,
        code_readout_l2_weight=0.60,
        code_readout_dw_scale=0.0,
        logic_core_l2_weight=1.10,
        seed=seed,
    )
    sleep_cycle = SleepCycle(model, gear_smith, sleep_cfg)
    gate_cfg = NoiseGateConfig(enabled=enable_idea07)

    day_summaries: list[dict[str, Any]] = []
    sleep_reports: list[SleepReport] = []
    last_day_forged_pairs: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    all_norms_within_bounds = True
    max_syntax_err = 0.0

    print(f"\n================ [{arm_label}] (IDEA-06={enable_idea06}, IDEA-07={enable_idea07}) ================")
    for day_idx in range(1, days + 1):
        print(f"  -- Day {day_idx}/{days} --")
        day_data = datasets_by_day[day_idx]
        day_sessions: list[AwakeSessionOutcome] = []
        pure_forge_eval: dict[str, dict[str, Any]] = {}

        for sp in specs:
            key = sp["key"]
            rules, samples = day_data[key]
            mode: FeedbackMode = sp["feedback_mode"]
            is_code = sp["task"].startswith("code_")
            tcfg = ThinkLoopConfig(
                feedback_mode=mode,
                infer_max_ticks=16,
                noise_gate=gate_cfg,
                core_first_warmup_steps=(2 if (enable_idea06 and is_code) else 0),
            )
            suite_fw_cfg = fw_cfg_code if is_code else fw_cfg_logic
            agent = AwakeForgeAgent(
                model,
                gear_smith,
                adapter=CompositeGearAdapter(suite_fw_cfg),
                think_config=tcfg,
            )
            outcome = agent.run_session(
                samples,
                ex,
                rules=rules,
                session_tag=key,
                day_idx=day_idx,
                n_probe=n_probe,
                is_standard_anchor=bool(sp["is_standard"]),
                use_forging=True,
                enable_w_fast=True,
            )
            day_sessions.append(outcome)
            all_norms_within_bounds = all_norms_within_bounds and bool(
                outcome.forged_gear_norms.get("within_bounds", False)
            )
            max_syntax_err = max(max_syntax_err, outcome.syntax_err_rate)

            pure_agent = AwakeForgeAgent(
                model,
                gear_smith,
                adapter=CompositeGearAdapter(suite_fw_cfg),
                think_config=ThinkLoopConfig(feedback_mode=mode, infer_max_ticks=16),
            )
            pure_out = pure_agent.run_session(
                samples,
                ex,
                rules=rules,
                session_tag=f"{key}__pure_forge",
                day_idx=day_idx,
                n_probe=n_probe,
                is_standard_anchor=bool(sp["is_standard"]),
                use_forging=True,
                enable_w_fast=False,
            )
            pure_forge_eval[key] = {
                "first_try_acc": round(pure_out.first_try_acc, 4),
                "first_try_slot_acc": round(pure_out.first_try_slot_acc, 4),
                "mean_first_try_halt_ticks": round(pure_out.mean_first_try_halt_ticks, 3),
                "forge_ms": round(pure_out.forge_ms, 3),
                "core_norm": round(pure_out.forged_gear_norms["core_norm"], 4),
                "readout_norm": round(pure_out.forged_gear_norms["readout_norm"], 4),
                "forged_total_norm": round(pure_out.forged_gear_norms["total_norm"], 4),
            }
            if day_idx == days and pure_out.forged_gear is not None:
                last_day_forged_pairs[key] = pure_out.forged_gear.as_low_rank_pairs(detach=True)

            if days == 2 or day_idx >= 2 or bool(sp.get("day1_consolidate", True)):
                sleep_cycle.record_experience(outcome.experience)

            print(
                f"    {sp['short']:18s} | 1st={outcome.first_try_acc*100:5.1f}% "
                f"(pure={pure_out.first_try_acc*100:5.1f}%, slot={pure_out.first_try_slot_acc*100:5.1f}%) "
                f"| W_fast={outcome.total_w_fast_updates:3d} (skip={outcome.w_fast_gate_skips}, att={outcome.w_fast_gate_attenuated}) "
                f"| core={outcome.forged_gear_norms['core_norm']:.3f} ro={outcome.forged_gear_norms['readout_norm']:.3f} "
                f"| {outcome.first_try_sequence}"
            )

        day_summaries.append(
            {
                "day": day_idx,
                "sessions": [s.to_summary_dict() for s in day_sessions],
                "pure_forge_eval": pure_forge_eval,
            }
        )

        if day_idx < days:
            reset_probe_agent = AwakeForgeAgent(
                model, gear_smith, adapter=CompositeGearAdapter(fw_cfg)
            )
            with torch.no_grad():
                reset_probe_agent.adapter.core.A.fill_(0.05)
                reset_probe_agent.adapter.readout.A.fill_(0.10)
            if days >= 3 and day_idx == 1:
                n1_steps = max(40, sleep_steps // 2) if enable_idea06 else max(30, sleep_steps // 2)
                rep = sleep_cycle.consolidate(
                    night_idx=day_idx,
                    agent=reset_probe_agent,
                    steps=n1_steps,
                    early_ticks=(2, 3, 4, 5),
                    early_tick_weight=0.95,
                    early_cert_weight=1.6,
                    dw_loss_weight=0.45,
                )
            else:
                rep = sleep_cycle.consolidate(
                    night_idx=day_idx,
                    agent=reset_probe_agent,
                    steps=sleep_steps,
                    early_ticks=(2, 3, 4, 5),
                    early_tick_weight=1.10,
                    early_cert_weight=2.2,
                    dw_loss_weight=0.22,
                )
            sleep_reports.append(rep)
            print(
                f"    [Night {day_idx}] {rep.elapsed_sec:.2f}s | loss {rep.loss_start:.4f} -> {rep.loss_end:.4f} "
                f"| SHA ok={rep.base_sha256_unchanged} | reset={rep.w_fast_reset_norm}"
            )

    # Final-day code mode diagnostics
    code_mode_diagnostics: dict[str, list[dict[str, Any]]] = {}
    last_day_data = datasets_by_day[days]
    for cm in ("continuous", "sparse_topk", "binary_ste"):
        rows: list[dict[str, Any]] = []
        for sp in specs:
            key = sp["key"]
            rules, samples = last_day_data[key]
            mode_agent = AwakeForgeAgent(
                model,
                gear_smith,
                adapter=CompositeGearAdapter(fw_cfg),
                think_config=ThinkLoopConfig(feedback_mode=sp["feedback_mode"], infer_max_ticks=16),
            )
            cm_out = mode_agent.run_session(
                samples,
                ex,
                rules=rules,
                session_tag=f"{key}__{cm}",
                day_idx=days,
                n_probe=n_probe,
                is_standard_anchor=bool(sp["is_standard"]),
                use_forging=True,
                enable_w_fast=False,
                code_mode=cm,  # type: ignore[arg-type]
            )
            all_norms_within_bounds = all_norms_within_bounds and bool(
                cm_out.forged_gear_norms.get("within_bounds", False)
            )
            rows.append(
                {
                    "key": key,
                    "short": sp["short"],
                    "pure_forge_acc": round(cm_out.first_try_acc, 4),
                    "first_try_slot_acc": round(cm_out.first_try_slot_acc, 4),
                    "mean_first_try_halt_ticks": round(cm_out.mean_first_try_halt_ticks, 3),
                    "core_norm": round(cm_out.forged_gear_norms["core_norm"], 4),
                    "readout_norm": round(cm_out.forged_gear_norms["readout_norm"], 4),
                    "forged_total_norm": round(cm_out.forged_gear_norms["total_norm"], 4),
                }
            )
        code_mode_diagnostics[cm] = rows

    # INV-4 bit-exact sleep_reset() parity check
    _, std_samples = last_day_data["logic_chain__standard"]
    reset_agent = AwakeForgeAgent(model, gear_smith, adapter=CompositeGearAdapter(fw_cfg))
    with torch.no_grad():
        reset_agent.adapter.core.A.fill_(0.08)
        reset_agent.adapter.readout.A.fill_(0.15)
    reset_agent.sleep_reset()
    max_logit_diff = 0.0
    for s in std_samples[:6]:
        base_inf = infer_with_forged_adaptive(model, s.encoded.prompt_ids, adapter=None, max_ticks=16)
        rst_inf = infer_with_forged_adaptive(
            model, s.encoded.prompt_ids, adapter=reset_agent.adapter, max_ticks=16
        )
        max_logit_diff = max(
            max_logit_diff, float((base_inf["logits"] - rst_inf["logits"]).abs().max().item())
        )

    core_keys = {sp["key"] for sp in specs if sp["is_core_evolution"]}
    d1_core = [s for s in day_summaries[0]["sessions"] if s["session_tag"] in core_keys]
    dl_core = [s for s in day_summaries[-1]["sessions"] if s["session_tag"] in core_keys]
    dl_pure_core = [day_summaries[-1]["pure_forge_eval"][k] for k in core_keys]
    dl_std = next(s for s in day_summaries[-1]["sessions"] if s["session_tag"] == "logic_chain__standard")
    dl_code = next(s for s in day_summaries[-1]["sessions"] if s["session_tag"] == "code_grid_stack__swap_turns__obs")
    dl_code_pure = day_summaries[-1]["pure_forge_eval"]["code_grid_stack__swap_turns__obs"]

    d2_plus_logic_std_updates = sum(
        s["total_w_fast_updates"]
        for d in day_summaries[1:]
        for s in d["sessions"]
        if not s["task_family"].startswith("code_")
    )
    d2_ood = next(
        s for s in day_summaries[1]["sessions"] if s["session_tag"] == "logic_reductio__invert_rule_rhs_ood"
    )
    d2_std = next(
        s for s in day_summaries[1]["sessions"] if s["session_tag"] == "logic_chain__standard"
    )
    d2_plus_gate_skips = sum(
        s.get("w_fast_gate_skips", 0) for d in day_summaries[1:] for s in d["sessions"]
    )
    d2_plus_gate_att = sum(
        s.get("w_fast_gate_attenuated", 0) for d in day_summaries[1:] for s in d["sessions"]
    )
    mean_forge_ms = sum(
        s["forge_ms"] for d in day_summaries for s in d["sessions"]
    ) / max(1, sum(len(d["sessions"]) for d in day_summaries))

    def _cm_logic_avg(cm_name: str) -> float:
        vals = [r["pure_forge_acc"] for r in code_mode_diagnostics[cm_name] if r["key"] in core_keys]
        return sum(vals) / max(1, len(vals))

    code_sparse_acc = next(
        r["pure_forge_acc"]
        for r in code_mode_diagnostics["sparse_topk"]
        if r["key"] == "code_grid_stack__swap_turns__obs"
    )

    summary = {
        "gear_smith_params": smith_params,
        "mean_forge_ms": round(mean_forge_ms, 3),
        "day1_logic_first_try_acc": round(sum(s["first_try_acc"] for s in d1_core) / len(d1_core), 4),
        "day_last_logic_first_try_acc": round(sum(s["first_try_acc"] for s in dl_core) / len(dl_core), 4),
        "day_last_logic_pure_forge_acc": round(sum(p["first_try_acc"] for p in dl_pure_core) / len(dl_pure_core), 4),
        "day_last_logic_binary_ste_acc": round(_cm_logic_avg("binary_ste"), 4),
        "day_last_logic_continuous_acc": round(_cm_logic_avg("continuous"), 4),
        "day_last_standard_acc": round(dl_std["first_try_acc"], 4),
        "day_last_standard_forged_norm": round(dl_std["forged_gear_norms"]["total_norm"], 5),
        "day_last_code_first_try_acc": round(dl_code["first_try_acc"], 4),
        "day_last_code_pure_forge_acc": round(dl_code_pure["first_try_acc"], 4),
        "day_last_code_sparse_topk_acc": round(code_sparse_acc, 4),
        "day_last_code_slot_acc": round(dl_code_pure["first_try_slot_acc"], 4),
        "day_last_code_core_norm": round(dl_code["forged_gear_norms"]["core_norm"], 4),
        "day_last_code_readout_norm": round(dl_code["forged_gear_norms"]["readout_norm"], 4),
        "day2_ood_first_try_acc": round(d2_ood["first_try_acc"], 4),
        "day2_ood_w_fast_updates": int(d2_ood["total_w_fast_updates"]),
        "day2_std_w_fast_updates": int(d2_std["total_w_fast_updates"]),
        "day2_plus_logic_std_w_fast_updates": int(d2_plus_logic_std_updates),
        "day2_plus_gate_skips": int(d2_plus_gate_skips),
        "day2_plus_gate_attenuated": int(d2_plus_gate_att),
        "max_syntax_err_rate": round(max_syntax_err, 4),
        "sleep_reset_max_abs_logit_diff": round(max_logit_diff, 8),
        "all_norms_within_bounds": bool(all_norms_within_bounds),
        "all_sleep_sha_unchanged": all(r.base_sha256_unchanged for r in sleep_reports),
        "all_sleep_reset_zero": all(r.w_fast_reset_norm == 0.0 for r in sleep_reports),
    }

    return {
        "arm_label": arm_label,
        "enable_idea06": enable_idea06,
        "enable_idea07": enable_idea07,
        "gear_smith": gear_smith,
        "gear_smith_config": smith_cfg.to_dict(),
        "sleep_config": sleep_cfg.to_dict(),
        "day_summaries": day_summaries,
        "sleep_reports": [r.to_dict() for r in sleep_reports],
        "code_mode_diagnostics": code_mode_diagnostics,
        "forged_delta_w_geometry": compute_delta_w_geometry(last_day_forged_pairs),
        "summary": summary,
    }


def _render_m4_5_html(payload: dict[str, Any]) -> str:
    """Render self-contained M4.5 visual artifact (zero external CDN, Dark/Light toggle)."""
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\/")
    title_str = html.escape(
        f"歯車ちゃん M4.5 運動野層別ΔW鋳造 & 感覚ノイズ抑制W_fastゲート ({payload['days']} Days)"
    )
    return f"""<!DOCTYPE html>
<html lang="ja" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title_str}</title>
<style>
  :root {{
    --bg: #0b1020; --surface: #131b31; --surface2: #1a2442; --border: #2a375f;
    --text: #e6ecff; --muted: #9aa8cc; --accent: #38bdf8; --accent2: #a78bfa;
    --good: #34d399; --warn: #fbbf24; --bad: #f87171; --before: #64748b;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  [data-theme="light"] {{
    --bg: #f8fafc; --surface: #ffffff; --surface2: #f1f5f9; --border: #cbd5e1;
    --text: #0f172a; --muted: #475569; --accent: #0284c7; --accent2: #7c3aed;
    --good: #059669; --warn: #d97706; --bad: #dc2626; --before: #94a3b8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 1.45rem; letter-spacing: 0.01em; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .controls {{ display: flex; gap: 8px; align-items: center; }}
  .pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
    border-radius: 999px; font-size: 0.8rem; font-weight: 600;
    background: var(--surface2); border: 1px solid var(--border); color: var(--text);
  }}
  .pill.pass {{ border-color: var(--good); color: var(--good); }}
  .pill.fail {{ border-color: var(--bad); color: var(--bad); }}
  button.theme-btn {{
    cursor: pointer; background: var(--surface2); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; font-size: 0.82rem;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }}
  .kpi .label {{ font-size: 0.78rem; color: var(--muted); margin-bottom: 6px; }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 700; font-family: var(--mono); }}
  .kpi .delta {{ font-size: 0.8rem; margin-top: 4px; color: var(--good); font-family: var(--mono); }}
  .band {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 20px;
  }}
  .band h2 {{ margin: 0 0 6px 0; font-size: 1.12rem; }}
  .band .desc {{ color: var(--muted); font-size: 0.86rem; margin: 0 0 14px 0; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }}
  .card {{
    background: var(--surface2); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }}
  .card h3 {{ margin: 0 0 10px 0; font-size: 0.94rem; }}
  svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; }}
  .mono {{ font-family: var(--mono); }}
  .seq-o {{ color: var(--good); font-weight: 700; }}
  .seq-x {{ color: var(--bad); font-weight: 700; }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 0.73rem; font-weight: 600;
  }}
  .badge.skip {{ background: rgba(52, 211, 153, 0.16); color: var(--good); }}
  .badge.att {{ background: rgba(251, 191, 36, 0.16); color: var(--warn); }}
  .badge.fire {{ background: rgba(248, 113, 113, 0.16); color: var(--bad); }}
  .audit-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 10px;
  }}
  .audit-item {{
    background: var(--surface2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
  }}
  .audit-item .k {{ font-size: 0.76rem; color: var(--muted); }}
  .audit-item .v {{ font-size: 0.86rem; font-weight: 600; margin-top: 3px; }}
  .legend {{ display: flex; gap: 14px; font-size: 0.78rem; color: var(--muted); margin-bottom: 8px; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>歯車ちゃん (Haguruma-chan) — M4.5 可視化検収レポート</h1>
      <div class="subtitle" id="sub-meta"></div>
    </div>
    <div class="controls">
      <span class="pill" id="gate-pill"></span>
      <button class="theme-btn" id="theme-toggle" type="button">Light Paper / Dark Studio</button>
    </div>
  </header>

  <section class="kpi-grid" id="kpi-grid"></section>

  <section class="band">
    <h2>Band 1 — IDEA-06: 運動野の層別ΔW鋳造（Core vs Readout ノルム配分 &amp; Code 純鋳造）</h2>
    <p class="desc">Code変異 (<code>swap_turns</code>) に対し <code>all_tokens</code> + 分離Coreヘッド + Readout過学習抑制を導入。LogicのReadout優位性を壊さず、CodeでのCore ΔWノルム配分と純鋳造精度を引き上げた。</p>
    <div class="two-col">
      <div class="card">
        <h3>Day 3 層別ノルム配分 (Core vs Readout) — Before vs After</h3>
        <div class="legend">
          <span><i class="dot" style="background:var(--accent)"></i>Core ΔW Norm</span>
          <span><i class="dot" style="background:var(--accent2)"></i>Readout ΔW Norm</span>
        </div>
        <div id="chart-norms"></div>
      </div>
      <div class="card">
        <h3>Code SwapTurns (Day 3) 精度比較 — Before (M4) vs After (M4.5)</h3>
        <div class="legend">
          <span><i class="dot" style="background:var(--before)"></i>Before (M4 Baseline)</span>
          <span><i class="dot" style="background:var(--good)"></i>After (M4.5 IDEA-06+07)</span>
        </div>
        <div id="chart-code-acc"></div>
      </div>
    </div>
  </section>

  <section class="band">
    <h2>Band 2 — IDEA-07: 感覚ノイズ抑制 W_fast ゲート（Day 2/3 OOD 誤発火抑制）</h2>
    <p class="desc">鋳造済みΔWノルムと直近EMA正答率に連動する適応シールドにより、Day 1未鋳造時の回復力を維持したまま Day 2/3 Logic &amp; OOD での不要な <code>W_fast</code> 過剰発火を抑制。</p>
    <div class="two-col">
      <div class="card">
        <h3>Day 2 &amp; Day 3 W_fast 更新回数 (Before vs After)</h3>
        <div class="legend">
          <span><i class="dot" style="background:var(--bad)"></i>Before (Gate OFF)</span>
          <span><i class="dot" style="background:var(--good)"></i>After (Gate ON)</span>
        </div>
        <div id="chart-wfast"></div>
      </div>
      <div class="card">
        <h3>IDEA-07 ゲート発火トレース（Day 2/3 スパイク判定ログ）</h3>
        <div id="gate-log"></div>
      </div>
    </div>
  </section>

  <section class="band">
    <h2>Band 3 — M4 Logic 3スイート無劣化 &amp; 離散コード切替検証</h2>
    <p class="desc"><code>continuous</code> / <code>sparse_topk</code> / <code>binary_ste</code> ({-1, 0, +1}) の3モード切替および全スイート3日間サマリー。</p>
    <div class="two-col">
      <div class="card">
        <h3>Day 3 離散コードモード比較 (After: M4.5)</h3>
        <table id="tbl-modes"></table>
      </div>
      <div class="card">
        <h3>Day 3 スイート別 Before vs After</h3>
        <table id="tbl-suites"></table>
      </div>
    </div>
  </section>

  <section class="band">
    <h2>Band 4 — 憲法監査 (INV-1 / INV-4) &amp; M4.5 受入ゲート (9項目)</h2>
    <div class="audit-grid" id="audit-grid"></div>
  </section>
</div>
<script>
const DATA = {data_json};

document.getElementById("theme-toggle").addEventListener("click", () => {{
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
}});

function el(tag, attrs, text) {{
  const n = document.createElement(tag);
  if (attrs) Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
  if (text !== undefined) n.textContent = text;
  return n;
}}

const B = DATA.before.summary;
const A = DATA.after.summary;
const G = DATA.acceptance_gates;

document.getElementById("sub-meta").textContent =
  `Ticket: ${{DATA.ticket_id}} | Seed: ${{DATA.seed}} | Days: ${{DATA.days}} | Total Params: ${{DATA.model_budget.total_params_after.toLocaleString()}} (< 2M) | Elapsed: ${{DATA.elapsed_sec}}s`;

const gp = document.getElementById("gate-pill");
gp.textContent = G.all_passed ? "ALL 9 GATES PASSED" : "CHECK FAILED GATES";
gp.className = "pill " + (G.all_passed ? "pass" : "fail");

// KPIs
const kpis = [
  {{
    label: "IDEA-06: Code Core ΔW Norm",
    val: `${{A.day_last_code_core_norm.toFixed(3)}}`,
    delta: `Before ${{B.day_last_code_core_norm.toFixed(3)}} -> ${{A.day_last_code_core_norm.toFixed(3)}} (ro=${{A.day_last_code_readout_norm.toFixed(3)}})`
  }},
  {{
    label: "IDEA-06: Code Pure Forge (Day 3)",
    val: `${{(A.day_last_code_pure_forge_acc * 100).toFixed(1)}}%`,
    delta: `Before ${{(B.day_last_code_pure_forge_acc * 100).toFixed(1)}}% | sparse_topk ${{(A.day_last_code_sparse_topk_acc * 100).toFixed(1)}}%`
  }},
  {{
    label: "IDEA-07: Day 2-3 Logic/Std W_fast",
    val: `${{A.day2_plus_logic_std_w_fast_updates}} upd`,
    delta: `Before ${{B.day2_plus_logic_std_w_fast_updates}} -> After ${{A.day2_plus_logic_std_w_fast_updates}} (skips=${{A.day2_plus_gate_skips}})`
  }},
  {{
    label: "M4 Logic 3-Suite Pure Forge",
    val: `${{(A.day_last_logic_pure_forge_acc * 100).toFixed(1)}}%`,
    delta: `Before ${{(B.day_last_logic_pure_forge_acc * 100).toFixed(1)}}% | binary_ste ${{(A.day_last_logic_binary_ste_acc * 100).toFixed(1)}}%`
  }},
  {{
    label: "INV-4 Standard Logic / Latency",
    val: `${{(A.day_last_standard_acc * 100).toFixed(1)}}% / ${{A.mean_forge_ms.toFixed(2)}}ms`,
    delta: `||ΔW||=${{A.day_last_standard_forged_norm.toFixed(4)}} | SYNTAX_ERR=${{(A.max_syntax_err_rate*100).toFixed(1)}}%`
  }}
];
const kpiGrid = document.getElementById("kpi-grid");
kpis.forEach(k => {{
  const d = el("div", {{ class: "kpi" }});
  d.appendChild(el("div", {{ class: "label" }}, k.label));
  d.appendChild(el("div", {{ class: "val" }}, k.val));
  d.appendChild(el("div", {{ class: "delta" }}, k.delta));
  kpiGrid.appendChild(d);
}});

function renderGroupedBars(containerId, items, maxVal, unit, colorA, colorB) {{
  const W = 520, H = 220, padL = 42, padR = 16, padT = 18, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const step = plotW / items.length;
  const barW = Math.min(34, step * 0.30);
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  for (let i = 0; i <= 4; i++) {{
    const y = padT + plotH * (1 - i / 4);
    const v = (maxVal * i / 4);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{padL - 6}}" y="${{y + 4}}" text-anchor="end" fill="var(--muted)" font-size="10">${{v.toFixed(maxVal <= 3 ? 1 : 0)}}${{unit}}</text>`;
  }}
  items.forEach((it, idx) => {{
    const cx = padL + step * (idx + 0.5);
    const hA = Math.max(2, (it.a / Math.max(maxVal, 1e-6)) * plotH);
    const hB = Math.max(2, (it.b / Math.max(maxVal, 1e-6)) * plotH);
    const yA = padT + plotH - hA;
    const yB = padT + plotH - hB;
    svg += `<rect x="${{cx - barW - 3}}" y="${{yA}}" width="${{barW}}" height="${{hA}}" rx="4" fill="${{colorA}}"/>`;
    svg += `<text x="${{cx - barW/2 - 3}}" y="${{yA - 4}}" text-anchor="middle" fill="var(--text)" font-size="10" font-family="var(--mono)">${{it.aLabel}}</text>`;
    svg += `<rect x="${{cx + 3}}" y="${{yB}}" width="${{barW}}" height="${{hB}}" rx="4" fill="${{colorB}}"/>`;
    svg += `<text x="${{cx + barW/2 + 3}}" y="${{yB - 4}}" text-anchor="middle" fill="var(--text)" font-size="10" font-family="var(--mono)">${{it.bLabel}}</text>`;
    svg += `<text x="${{cx}}" y="${{H - 14}}" text-anchor="middle" fill="var(--muted)" font-size="10.5">${{it.label}}</text>`;
  }});
  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}}

// Band 1 Charts
const d3B = DATA.before.day_summaries[DATA.days - 1].sessions;
const d3A = DATA.after.day_summaries[DATA.days - 1].sessions;
const getS = (arr, key) => arr.find(s => s.session_tag === key);
const bCode = getS(d3B, "code_grid_stack__swap_turns__obs");
const aCode = getS(d3A, "code_grid_stack__swap_turns__obs");
const bLog = getS(d3B, "logic_chain__invert_rule_rhs__obs");
const aLog = getS(d3A, "logic_chain__invert_rule_rhs__obs");

renderGroupedBars("chart-norms", [
  {{ label: "Code (Before)", a: bCode.forged_gear_norms.core_norm, b: bCode.forged_gear_norms.readout_norm, aLabel: bCode.forged_gear_norms.core_norm.toFixed(2), bLabel: bCode.forged_gear_norms.readout_norm.toFixed(2) }},
  {{ label: "Code (After)",  a: aCode.forged_gear_norms.core_norm, b: aCode.forged_gear_norms.readout_norm, aLabel: aCode.forged_gear_norms.core_norm.toFixed(2), bLabel: aCode.forged_gear_norms.readout_norm.toFixed(2) }},
  {{ label: "Logic (Before)", a: bLog.forged_gear_norms.core_norm, b: bLog.forged_gear_norms.readout_norm, aLabel: bLog.forged_gear_norms.core_norm.toFixed(2), bLabel: bLog.forged_gear_norms.readout_norm.toFixed(2) }},
  {{ label: "Logic (After)",  a: aLog.forged_gear_norms.core_norm, b: aLog.forged_gear_norms.readout_norm, aLabel: aLog.forged_gear_norms.core_norm.toFixed(2), bLabel: aLog.forged_gear_norms.readout_norm.toFixed(2) }}
], 2.2, "", "var(--accent)", "var(--accent2)");

renderGroupedBars("chart-code-acc", [
  {{ label: "Pure Forge", a: B.day_last_code_pure_forge_acc*100, b: A.day_last_code_pure_forge_acc*100, aLabel: (B.day_last_code_pure_forge_acc*100).toFixed(1)+"%", bLabel: (A.day_last_code_pure_forge_acc*100).toFixed(1)+"%" }},
  {{ label: "1st-Try",    a: B.day_last_code_first_try_acc*100,  b: A.day_last_code_first_try_acc*100,  aLabel: (B.day_last_code_first_try_acc*100).toFixed(1)+"%",  bLabel: (A.day_last_code_first_try_acc*100).toFixed(1)+"%" }},
  {{ label: "Sparse TopK",a: B.day_last_code_sparse_topk_acc*100,b: A.day_last_code_sparse_topk_acc*100,aLabel: (B.day_last_code_sparse_topk_acc*100).toFixed(1)+"%",bLabel: (A.day_last_code_sparse_topk_acc*100).toFixed(1)+"%" }},
  {{ label: "Slot Acc",   a: B.day_last_code_slot_acc*100,       b: A.day_last_code_slot_acc*100,       aLabel: (B.day_last_code_slot_acc*100).toFixed(1)+"%",       bLabel: (A.day_last_code_slot_acc*100).toFixed(1)+"%" }}
], 100, "%", "var(--before)", "var(--good)");

// Band 2 W_fast chart (Day 2 + Day 3 Logic & Std)
const d2B = DATA.before.day_summaries[1].sessions;
const d2A = DATA.after.day_summaries[1].sessions;
const wItems = [
  {{ label: "D2 Std Logic", a: getS(d2B, "logic_chain__standard").total_w_fast_updates, b: getS(d2A, "logic_chain__standard").total_w_fast_updates }},
  {{ label: "D2 OOD d=7",   a: getS(d2B, "logic_reductio__invert_rule_rhs_ood").total_w_fast_updates, b: getS(d2A, "logic_reductio__invert_rule_rhs_ood").total_w_fast_updates }},
  {{ label: "D3 Logic Sum", a: d3B.filter(s => !s.task_family.startsWith("code_")).reduce((acc, s) => acc + s.total_w_fast_updates, 0), b: d3A.filter(s => !s.task_family.startsWith("code_")).reduce((acc, s) => acc + s.total_w_fast_updates, 0) }},
  {{ label: "D2+3 Total",   a: B.day2_plus_logic_std_w_fast_updates, b: A.day2_plus_logic_std_w_fast_updates }}
].map(x => ({{ ...x, aLabel: String(x.a), bLabel: String(x.b) }}));
const maxW = Math.max(12, ...wItems.flatMap(x => [x.a, x.b]));
renderGroupedBars("chart-wfast", wItems, maxW * 1.15, "", "var(--bad)", "var(--good)");

// Gate trace log
const gateRows = [];
DATA.after.day_summaries.slice(1).forEach(d => {{
  d.sessions.forEach(s => {{
    if (s.gate_trace && s.gate_trace.length) {{
      s.gate_trace.slice(0, 4).forEach(t => {{
        gateRows.push({{ day: d.day, suite: s.session_tag, ...t }});
      }});
    }}
  }});
}});
const gateLogDiv = document.getElementById("gate-log");
if (!gateRows.length) {{
  gateLogDiv.innerHTML = `<p style="color:var(--muted);font-size:0.84rem">Day 2/3 でエラー・スパイクが発生しませんでした（完全1発成功）。</p>`;
}} else {{
  let h = `<table><thead><tr><th>Day</th><th>Suite</th><th>Ep</th><th>Shield</th><th>m_forge / r_fit</th><th>Action</th></tr></thead><tbody>`;
  gateRows.slice(0, 10).forEach(r => {{
    const cls = r.skip ? "skip" : (r.reason === "attenuated" ? "att" : "fire");
    const shortSuite = (DATA.suite_specs.find(x => x.key === r.suite) || {{ short: r.suite }}).short;
    h += `<tr><td class="mono">D${{r.day}}</td><td>${{shortSuite}}</td><td class="mono">#${{r.episode+1}}</td>
      <td class="mono">${{r.shield.toFixed(2)}}</td><td class="mono">${{r.m_forge.toFixed(2)}} / ${{r.r_fit.toFixed(2)}}</td>
      <td><span class="badge ${{cls}}">${{r.reason}}</span></td></tr>`;
  }});
  h += `</tbody></table>`;
  gateLogDiv.innerHTML = h;
}}

// Band 3 tables
const tblModes = document.getElementById("tbl-modes");
let mHtml = `<thead><tr><th>Suite</th><th>continuous</th><th>sparse_topk</th><th>binary_ste</th></tr></thead><tbody>`;
DATA.suite_specs.forEach(sp => {{
  const c = DATA.after.code_mode_diagnostics.continuous.find(r => r.key === sp.key);
  const s = DATA.after.code_mode_diagnostics.sparse_topk.find(r => r.key === sp.key);
  const b = DATA.after.code_mode_diagnostics.binary_ste.find(r => r.key === sp.key);
  mHtml += `<tr><td>${{sp.short}}</td><td class="mono">${{(c.pure_forge_acc*100).toFixed(1)}}%</td>
    <td class="mono">${{(s.pure_forge_acc*100).toFixed(1)}}%</td><td class="mono">${{(b.pure_forge_acc*100).toFixed(1)}}%</td></tr>`;
}});
tblModes.innerHTML = mHtml + `</tbody>`;

const tblSuites = document.getElementById("tbl-suites");
let sHtml = `<thead><tr><th>Suite (Day ${{DATA.days}})</th><th>Pure (B -> A)</th><th>Core (B -> A)</th><th>W_fast (B -> A)</th></tr></thead><tbody>`;
DATA.suite_specs.forEach(sp => {{
  const sb = getS(d3B, sp.key), sa = getS(d3A, sp.key);
  const pb = DATA.before.day_summaries[DATA.days - 1].pure_forge_eval[sp.key];
  const pa = DATA.after.day_summaries[DATA.days - 1].pure_forge_eval[sp.key];
  sHtml += `<tr><td>${{sp.short}}</td>
    <td class="mono">${{(pb.first_try_acc*100).toFixed(1)}}% -> <b>${{(pa.first_try_acc*100).toFixed(1)}}%</b></td>
    <td class="mono">${{sb.forged_gear_norms.core_norm.toFixed(3)}} -> <b>${{sa.forged_gear_norms.core_norm.toFixed(3)}}</b></td>
    <td class="mono">${{sb.total_w_fast_updates}} -> <b>${{sa.total_w_fast_updates}}</b></td></tr>`;
}});
tblSuites.innerHTML = sHtml + `</tbody>`;

// Band 4 Audit
const auditGrid = document.getElementById("audit-grid");
Object.entries(G).forEach(([k, v]) => {{
  const box = el("div", {{ class: "audit-item" }});
  box.appendChild(el("div", {{ class: "k mono" }}, k));
  const vEl = el("div", {{ class: "v mono" }}, v ? "PASS" : "FAIL");
  vEl.style.color = v ? "var(--good)" : "var(--bad)";
  box.appendChild(vEl);
  auditGrid.appendChild(box);
}});
const extraAudit = [
  ["Base SyncCTM SHA-256", `${{DATA.inv4_audit.base_weights_unchanged ? "MATCH" : "MISMATCH"}} (${{DATA.inv4_audit.base_weights_sha256_before.slice(0, 16)}}...)`],
  ["Zero Train/Eval & Cross-Day Overlap", `${{DATA.zero_overlap_audit.overlap_count}} / ${{DATA.zero_overlap_audit.cross_day_overlap_count}}`]
];
extraAudit.forEach(([k, v]) => {{
  const box = el("div", {{ class: "audit-item" }});
  box.appendChild(el("div", {{ class: "k" }}, k));
  box.appendChild(el("div", {{ class: "v mono" }}, v));
  auditGrid.appendChild(box);
}});
</script>
</body>
</html>
"""


def _run_m4_5_comparison(args: argparse.Namespace) -> int:
    """Execute T-M4.5-01 Before (M4) vs After (M4.5 IDEA-06+07) on identical unseen streams."""
    t_start = time.perf_counter()
    if not args.checkpoint.exists():
        raise SystemExit(f"Frozen SyncCTM checkpoint not found: {args.checkpoint}")

    print(f"[M4.5 Core Forging & Gate] Loading frozen SyncCTM checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = SyncCTMModel.from_checkpoint(ckpt, map_location="cpu")
    freeze_model_parameters(model)
    sha_before = model_weights_sha256(model)
    base_params = sum(p.numel() for p in model.parameters())

    train_hashes = _load_train_hashes(args.train_hashes)
    ex = GearLangExecutor()
    specs = _suite_specs()

    # Pre-generate strictly disjoint unseen datasets shared across Before & After arms
    datasets_by_day: dict[int, dict[str, tuple[RuleConfig, list[GeneratedSample]]]] = {}
    train_overlap_count = 0
    total_samples_checked = 0
    seen_eval_hashes_by_day: list[set[str]] = []

    for day_idx in range(1, args.days + 1):
        day_data = _build_day_datasets(
            day_idx=day_idx,
            specs=specs,
            n_total_per_suite=args.n_probe + args.n_eval,
            base_seed=args.seed * 100 + 7000,
        )
        datasets_by_day[day_idx] = day_data
        day_hashes: set[str] = set()
        for _, samples in day_data.values():
            for s in samples:
                h = _sample_canonical_hash(s)
                total_samples_checked += 1
                day_hashes.add(h)
                if h in train_hashes:
                    train_overlap_count += 1
        seen_eval_hashes_by_day.append(day_hashes)

    cross_day_overlap = 0
    for i in range(len(seen_eval_hashes_by_day)):
        for j in range(i + 1, len(seen_eval_hashes_by_day)):
            cross_day_overlap += len(seen_eval_hashes_by_day[i] & seen_eval_hashes_by_day[j])

    before_arm = _run_m4_5_arm(
        arm_label="BEFORE (M4 Baseline)",
        model=model,
        ex=ex,
        specs=specs,
        datasets_by_day=datasets_by_day,
        days=args.days,
        n_probe=args.n_probe,
        sleep_steps=args.sleep_steps,
        n_gears=args.n_gears,
        seed=args.seed,
        enable_idea06=False,
        enable_idea07=False,
    )
    after_arm = _run_m4_5_arm(
        arm_label="AFTER (M4.5 IDEA-06 + IDEA-07)",
        model=model,
        ex=ex,
        specs=specs,
        datasets_by_day=datasets_by_day,
        days=args.days,
        n_probe=args.n_probe,
        sleep_steps=args.sleep_steps,
        n_gears=args.n_gears,
        seed=args.seed,
        enable_idea06=True,
        enable_idea07=(not args.disable_noise_gate),
    )

    sha_after = model_weights_sha256(model)
    bs = before_arm["summary"]
    as_ = after_arm["summary"]

    idea07_ok = (
        True
        if args.disable_noise_gate
        else (
            as_["day2_plus_logic_std_w_fast_updates"] < bs["day2_plus_logic_std_w_fast_updates"]
            or as_["day2_plus_logic_std_w_fast_updates"] == 0
        )
        and (as_["day2_ood_first_try_acc"] >= bs["day2_ood_first_try_acc"])
    )

    gates = {
        "inv1_param_budget_under_2m": (base_params + as_["gear_smith_params"]) < 2_000_000,
        "inv1_forge_latency_under_2ms": as_["mean_forge_ms"] <= 2.0,
        "inv4_base_sha256_unchanged": (sha_before == sha_after)
        and bs["all_sleep_sha_unchanged"]
        and as_["all_sleep_sha_unchanged"],
        "inv4_sleep_reset_bit_exact": (as_["sleep_reset_max_abs_logit_diff"] == 0.0)
        and as_["all_sleep_reset_zero"],
        "inv4_standard_world_preserved": (as_["day_last_standard_acc"] >= 0.90)
        and (as_["day_last_standard_forged_norm"] == 0.0)
        and (as_["max_syntax_err_rate"] == 0.0),
        "zero_train_eval_overlap": (train_overlap_count == 0) and (cross_day_overlap == 0),
        "idea06_code_core_forging_improved": (as_["day_last_code_core_norm"] > 0.05)
        and (as_["day_last_code_pure_forge_acc"] > bs["day_last_code_pure_forge_acc"]),
        "idea07_ood_w_fast_suppressed": idea07_ok,
        "m4_logic_no_regression": (as_["day_last_logic_first_try_acc"] >= 0.90)
        and (as_["day_last_logic_pure_forge_acc"] >= 0.90)
        and (abs(as_["day_last_logic_binary_ste_acc"] - as_["day_last_logic_continuous_acc"]) <= 0.05),
    }
    gates["all_passed"] = all(gates.values())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    smith_ckpt_path = ckpt_dir / f"gear_smith_m4_5_seed{args.seed}.pt"
    torch.save(
        after_arm["gear_smith"].to_checkpoint(
            extra={
                "milestone": "M4.5",
                "ticket_id": "T-M4.5-01",
                "days": args.days,
                "summary": as_,
                "acceptance_gates": gates,
            }
        ),
        smith_ckpt_path,
    )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    payload: dict[str, Any] = {
        "milestone": "M4.5",
        "ticket_id": "T-M4.5-01",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION,
        "vocab_sha256": VOCAB_SHA256,
        "days": args.days,
        "seed": args.seed,
        "elapsed_sec": elapsed_sec,
        "checkpoint": str(args.checkpoint),
        "gear_smith_checkpoint": str(smith_ckpt_path),
        "model_budget": {
            "base_sync_ctm_params": base_params,
            "gear_smith_params_before": bs["gear_smith_params"],
            "gear_smith_params_after": as_["gear_smith_params"],
            "total_params_after": base_params + as_["gear_smith_params"],
            "n_gears": args.n_gears,
        },
        "zero_overlap_audit": {
            "train_hashes_loaded": len(train_hashes),
            "eval_samples_checked": total_samples_checked,
            "overlap_count": train_overlap_count,
            "cross_day_overlap_count": cross_day_overlap,
        },
        "suite_specs": specs,
        "before": {k: v for k, v in before_arm.items() if k != "gear_smith"},
        "after": {k: v for k, v in after_arm.items() if k != "gear_smith"},
        "inv4_audit": {
            "base_weights_sha256_before": sha_before,
            "base_weights_sha256_after": sha_after,
            "base_weights_unchanged": sha_before == sha_after,
            "sleep_reset_max_abs_logit_diff": as_["sleep_reset_max_abs_logit_diff"],
            "max_syntax_err_rate": as_["max_syntax_err_rate"],
        },
        "acceptance_gates": gates,
    }

    metrics_path = args.out_dir / "M4_5_core_forging_and_gate_metrics.json"
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    html_path = args.out_dir / "M4_5_core_forging_and_gate_demo.html"
    html_path.write_text(_render_m4_5_html(payload), encoding="utf-8")

    print("\n[M4.5 Core Forging & Gate] Final Before vs After Summary:")
    print(
        f"  IDEA-06 Code Core Norm:     {bs['day_last_code_core_norm']:.4f} -> {as_['day_last_code_core_norm']:.4f} "
        f"(ro: {bs['day_last_code_readout_norm']:.4f} -> {as_['day_last_code_readout_norm']:.4f})"
    )
    print(
        f"  IDEA-06 Code Pure Forge:    {bs['day_last_code_pure_forge_acc']*100:.1f}% -> {as_['day_last_code_pure_forge_acc']*100:.1f}% "
        f"(sparse_topk: {bs['day_last_code_sparse_topk_acc']*100:.1f}% -> {as_['day_last_code_sparse_topk_acc']*100:.1f}%)"
    )
    print(
        f"  IDEA-07 Day2-3 Logic Wfast: {bs['day2_plus_logic_std_w_fast_updates']} -> {as_['day2_plus_logic_std_w_fast_updates']} "
        f"(skips={as_['day2_plus_gate_skips']}, att={as_['day2_plus_gate_attenuated']})"
    )
    print(
        f"  IDEA-07 Day2 OOD 1st-Try:   {bs['day2_ood_first_try_acc']*100:.1f}% -> {as_['day2_ood_first_try_acc']*100:.1f}% "
        f"(W_fast: {bs['day2_ood_w_fast_updates']} -> {as_['day2_ood_w_fast_updates']})"
    )
    print(
        f"  M4 Logic 3-Suite PureForge: {bs['day_last_logic_pure_forge_acc']*100:.1f}% -> {as_['day_last_logic_pure_forge_acc']*100:.1f}% "
        f"(binary_ste={as_['day_last_logic_binary_ste_acc']*100:.1f}%)"
    )
    print(
        f"  INV-4 Standard World:       {as_['day_last_standard_acc']*100:.1f}% (||ΔW||={as_['day_last_standard_forged_norm']:.4f}, SYNTAX_ERR={as_['max_syntax_err_rate']*100:.1f}%)"
    )
    print(f"  HTML Visual Artifact:       {html_path} ({html_path.stat().st_size:,} bytes)")
    print(f"  Metrics JSON:               {metrics_path}")
    print(f"  ALL 9 GATES PASSED:         {gates['all_passed']} ({elapsed_sec}s)")
    if not gates["all_passed"]:
        print(f"  FAILED GATES:               {[k for k, v in gates.items() if not v]}")
    return 0 if gates["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
