"""P1A-5: Python <-> JavaScript Cross-Language Exact Parity Verifier.

Extracts the live JS engine directly from `docs/demos/M8_3_adaptive_boss_arena.html`,
runs identical seeds & opponent styles in both Python (`DuelArena` + `AdaptiveBossBrain`
+ `ScriptedPlayerBot`) and Node.js, and verifies exact match on:
  - Every frame's boss action (`action`)
  - Every frame's continuous parameters (`windup_delta_frames`, `lunge_scale`)
  - Every frame's 26-bit gear fingerprint (`m_star_26bit`)
  - Every frame's iterative reasoning depth (`think_ticks`)
  - Final player HP & boss HP
  - Final 40-bit Boss Soul packet (`H2A-XXXX-XXXX`)
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from haguruma.game_env.contracts import load_duel_spec
from haguruma.game_env.duel_arena import DuelArena, ScriptedPlayerBot
from haguruma.game_env.tactical_adapter import AdaptiveBossBrain, AdaptivePlayerBrain

HTML_PATH = ROOT / "docs" / "demos" / "M8_3_adaptive_boss_arena.html"


def _run_python_trace(style: str, seed: int, max_frames: int = 360) -> dict[str, Any]:
    spec = load_duel_spec()
    arena = DuelArena(spec=spec, seed=seed)
    brain = AdaptiveBossBrain(spec=spec, adaptive=True, seed=seed)
    brain.reset(arena.get_delayed_boss_observation())
    is_coevolution = style == "adaptive_player_vs_boss"
    player_brain = AdaptivePlayerBrain(spec=spec, adaptive=True, seed=seed) if is_coevolution else None
    if player_brain is not None:
        player_brain.reset(arena.get_delayed_player_observation())
    bot = None if is_coevolution else ScriptedPlayerBot(style=style, seed=seed, stochastic=False)

    actions: list[int] = []
    windup_deltas: list[int] = []
    lunge_scales: list[float] = []
    m_stars: list[int] = []
    think_ticks: list[int] = []
    player_actions: list[int] = []
    player_m_stars: list[int] = []
    player_think_ticks: list[int] = []

    for _ in range(max_frames):
        if arena.state.done:
            break
        obs = arena.get_delayed_boss_observation()
        dec = brain.decide(obs)
        actions.append(int(dec.action))
        windup_deltas.append(int(dec.windup_delta_frames))
        lunge_scales.append(round(float(dec.lunge_scale), 6))
        m_stars.append(int(dec.m_star_26bit))
        think_ticks.append(int(dec.ctm_ticks))
        if player_brain is not None:
            p_obs = arena.get_delayed_player_observation()
            p_dec = player_brain.decide(p_obs)
            player_actions.append(int(p_dec.action))
            player_m_stars.append(int(p_dec.m_star_26bit))
            player_think_ticks.append(int(p_dec.ctm_ticks))
            p_in = p_dec.player_input
        else:
            assert bot is not None
            p_in = bot.act(arena.state)
        arena.step(
            p_in,
            dec.action,
            windup_delta_frames=dec.windup_delta_frames,
            lunge_scale=dec.lunge_scale,
        )

    soul = brain.export_current_boss_soul()
    p_soul = player_brain.export_current_player_soul() if player_brain is not None else None
    return {
        "style": style,
        "seed": seed,
        "frames": len(actions),
        "actions": actions,
        "windup_deltas": windup_deltas,
        "lunge_scales": lunge_scales,
        "m_stars": m_stars,
        "think_ticks": think_ticks,
        "player_actions": player_actions,
        "player_m_stars": player_m_stars,
        "player_think_ticks": player_think_ticks,
        "player_hp": round(float(arena.state.player.hp), 6),
        "boss_hp": round(float(arena.state.boss.hp), 6),
        "winner": arena.state.winner,
        "soul_packet": soul["packet"],
        "player_soul_packet": p_soul["packet"] if p_soul is not None else "",
        "generation": int(soul["generation"]),
    }


def _extract_js_engine_source(html_text: str) -> tuple[str, str]:
    spec_m = re.search(
        r'<script\s+id="duel-spec-json"\s+type="application/json">\s*(.*?)\s*</script>',
        html_text,
        re.DOTALL,
    )
    if not spec_m:
        raise RuntimeError("Could not find duel-spec-json script block in HTML")
    eng_m = re.search(
        r"// === PARITY_ENGINE_START ===(.*?)// === PARITY_ENGINE_END ===",
        html_text,
        re.DOTALL,
    )
    if not eng_m:
        raise RuntimeError("Could not find PARITY_ENGINE_START/END markers in HTML")
    return spec_m.group(1), eng_m.group(1)


def _run_node_traces(cases: list[tuple[str, int, int]]) -> list[dict[str, Any]]:
    html_text = HTML_PATH.read_text(encoding="utf-8")
    spec_json, engine_js = _extract_js_engine_source(html_text)
    cases_json = json.dumps(cases)

    runner_js = f"""
const SPEC = {spec_json};
{engine_js}
const cases = {cases_json};
const results = [];
for (const [style, seed, maxFrames] of cases) {{
  const arena = new DuelArenaJS();
  const brain = new AdaptiveBossBrainJS();
  brain.adaptive = true;
  brain.reset();
  const isCoEvo = (style === "adaptive_player_vs_boss");
  const playerBrain = isCoEvo ? new AdaptivePlayerBrainJS() : null;
  if (playerBrain) {{ playerBrain.adaptive = true; playerBrain.reset(); }}
  const actions = [];
  const windup_deltas = [];
  const lunge_scales = [];
  const m_stars = [];
  const think_ticks = [];
  const player_actions = [];
  const player_m_stars = [];
  const player_think_ticks = [];
  for (let f = 0; f < maxFrames; f++) {{
    if (arena.done) break;
    const obs = arena.getDelayedObs();
    const dec = brain.decide(obs);
    actions.push(dec.action);
    windup_deltas.push(dec.windupDelta);
    lunge_scales.push(Math.round(dec.lungeScale * 1e6) / 1e6);
    m_stars.push(dec.mStar);
    think_ticks.push(dec.ctmTicks);
    let pIn;
    if (playerBrain) {{
      const pObs = arena.getDelayedPlayerObs();
      const pDec = playerBrain.decide(pObs);
      player_actions.push(pDec.action);
      player_m_stars.push(pDec.mStar);
      player_think_ticks.push(pDec.ctmTicks);
      pIn = pDec.playerInput;
    }} else {{
      pIn = scriptedBotAct(style, arena);
    }}
    arena.step(pIn, dec.action, dec.windupDelta, dec.lungeScale);
  }}
  const soul = brain.exportSoul();
  const pSoul = playerBrain ? playerBrain.exportSoul() : null;
  results.push({{
    style,
    seed,
    frames: actions.length,
    actions,
    windup_deltas,
    lunge_scales,
    m_stars,
    think_ticks,
    player_actions,
    player_m_stars,
    player_think_ticks,
    player_hp: Math.round(arena.p.hp * 1e6) / 1e6,
    boss_hp: Math.round(arena.b.hp * 1e6) / 1e6,
    winner: arena.winner,
    soul_packet: soul.packet,
    player_soul_packet: pSoul ? pSoul.packet : "",
    generation: soul.generation,
  }});
}}
process.stdout.write(JSON.stringify(results));
"""
    proc = subprocess.run(
        ["node", "-e", runner_js],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Node.js parity execution failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return json.loads(proc.stdout)


def verify_python_js_parity(
    cases: list[tuple[str, int, int]] | None = None,
) -> dict[str, Any]:
    if cases is None:
        cases = [
            ("parry_greed", 11, 360),
            ("kite_shooter", 22, 360),
            ("delay_sniper_parry", 33, 360),
            ("crossup_dodge", 44, 360),
            ("rushdown_spin", 55, 360),
            ("chaos_phase_switch", 11, 360),
            ("adaptive_player_vs_boss", 77, 360),
        ]
    py_results = [_run_python_trace(st, sd, mf) for st, sd, mf in cases]
    js_results = _run_node_traces(cases)

    mismatches: list[str] = []
    details: list[dict[str, Any]] = []
    for py_r, js_r in zip(py_results, js_results):
        case_diffs: list[str] = []
        if py_r["frames"] != js_r["frames"]:
            case_diffs.append(f"frames py={py_r['frames']} js={js_r['frames']}")
        for idx, (pa, ja) in enumerate(zip(py_r["actions"], js_r["actions"])):
            if pa != ja:
                case_diffs.append(f"first action diff at f={idx}: py={pa} js={ja}")
                break
        for idx, (pw, jw) in enumerate(zip(py_r["windup_deltas"], js_r["windup_deltas"])):
            if pw != jw:
                case_diffs.append(f"first windup_delta diff at f={idx}: py={pw} js={jw}")
                break
        for idx, (pl, jl) in enumerate(zip(py_r["lunge_scales"], js_r["lunge_scales"])):
            if abs(pl - jl) > 1e-4:
                case_diffs.append(f"first lunge_scale diff at f={idx}: py={pl} js={jl}")
                break
        for idx, (pm, jm) in enumerate(zip(py_r["m_stars"], js_r["m_stars"])):
            if pm != jm:
                case_diffs.append(f"first m_star diff at f={idx}: py={pm} js={jm}")
                break
        for idx, (pt, jt) in enumerate(zip(py_r["think_ticks"], js_r["think_ticks"])):
            if pt != jt:
                case_diffs.append(f"first think_ticks diff at f={idx}: py={pt} js={jt}")
                break
        for idx, (ppa, jpa) in enumerate(zip(py_r["player_actions"], js_r["player_actions"])):
            if ppa != jpa:
                case_diffs.append(f"first player_action diff at f={idx}: py={ppa} js={jpa}")
                break
        for idx, (ppm, jpm) in enumerate(zip(py_r["player_m_stars"], js_r["player_m_stars"])):
            if ppm != jpm:
                case_diffs.append(f"first player_m_star diff at f={idx}: py={ppm} js={jpm}")
                break
        for idx, (ppt, jpt) in enumerate(zip(py_r["player_think_ticks"], js_r["player_think_ticks"])):
            if ppt != jpt:
                case_diffs.append(f"first player_think_ticks diff at f={idx}: py={ppt} js={jpt}")
                break
        if py_r["player_soul_packet"] != js_r["player_soul_packet"]:
            case_diffs.append(f"player_soul_packet py={py_r['player_soul_packet']} js={js_r['player_soul_packet']}")
        if abs(py_r["player_hp"] - js_r["player_hp"]) > 1e-4:
            case_diffs.append(f"player_hp py={py_r['player_hp']} js={js_r['player_hp']}")
        if abs(py_r["boss_hp"] - js_r["boss_hp"]) > 1e-4:
            case_diffs.append(f"boss_hp py={py_r['boss_hp']} js={js_r['boss_hp']}")
        if py_r["soul_packet"] != js_r["soul_packet"]:
            case_diffs.append(f"soul_packet py={py_r['soul_packet']} js={js_r['soul_packet']}")

        if case_diffs:
            mismatches.append(f"{py_r['style']}(seed={py_r['seed']}): " + "; ".join(case_diffs))
        details.append(
            {
                "style": py_r["style"],
                "seed": py_r["seed"],
                "frames": py_r["frames"],
                "matched": len(case_diffs) == 0,
                "think_ticks_matched": (
                    py_r["think_ticks"] == js_r["think_ticks"]
                    and py_r["player_think_ticks"] == js_r["player_think_ticks"]
                ),
                "think_ticks_range": [min(py_r["think_ticks"]), max(py_r["think_ticks"])] if py_r["think_ticks"] else [0, 0],
                "py_soul": py_r["soul_packet"],
                "js_soul": js_r["soul_packet"],
                "py_player_soul": py_r["player_soul_packet"],
                "js_player_soul": js_r["player_soul_packet"],
                "py_hp": [py_r["player_hp"], py_r["boss_hp"]],
                "js_hp": [js_r["player_hp"], js_r["boss_hp"]],
                "diffs": case_diffs,
            }
        )

    return {
        "all_matched": len(mismatches) == 0,
        "cases_checked": len(cases),
        "mismatches": mismatches,
        "details": details,
    }


if __name__ == "__main__":
    summary = verify_python_js_parity()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    sys.exit(0 if summary["all_matched"] else 1)
