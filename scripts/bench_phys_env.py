"""Benchmark & Python <-> Browser JS Cross-Verification for M5 (`phys_world_v0.2`).

Verification command:
    /home/owner/.venvs/haguruma/bin/python scripts/bench_phys_env.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from haguruma.phys_env import (  # noqa: E402
    CPGController,
    MUTATION_NAMES,
    MutationSchedule,
    PhysWorld,
    load_spec,
)
from haguruma.phys_env.world import det_sincos  # noqa: E402

SANDBOX_HTML = REPO_ROOT / "docs" / "demos" / "M5_live_physics_sandbox.html"


def find_chrome_binary() -> str | None:
    """Locate Chrome/Chromium binary (supports WSL2 -> Windows Chrome, Windows, and Linux)."""
    candidates = [
        os.environ.get("HAGURUMA_CHROME", ""),
        "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
        "/mnt/c/Program Files (x86)/Google/Chrome/Application/chrome.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _resolve_wsl_windows_temp_dir() -> Path | None:
    """Dynamically resolve a Windows-accessible temp directory when running inside WSL2."""
    env_override = os.environ.get("HAGURUMA_CHROME_TMP", "").strip()
    if env_override:
        p = Path(env_override)
        if p.exists():
            return p

    # Query Windows %TEMP% via cmd.exe + wslpath (works for any Windows username)
    cmd_exe = Path("/mnt/c/Windows/System32/cmd.exe")
    if cmd_exe.exists():
        try:
            proc = subprocess.run(
                [str(cmd_exe), "/c", "echo", "%TEMP%"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            win_tmp = proc.stdout.strip()
            if win_tmp and "%" not in win_tmp:
                wslpath = shutil.which("wslpath")
                if wslpath:
                    p2 = subprocess.run(
                        [wslpath, "-u", win_tmp],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    cand = Path(p2.stdout.strip())
                    if cand.exists():
                        return cand
                # Manual drive conversion fallback: C:\Users\... -> /mnt/c/Users/...
                m = re.match(r"^([A-Za-z]):[\\/](.*)$", win_tmp)
                if m:
                    cand = Path("/mnt") / m.group(1).lower() / m.group(2).replace("\\", "/")
                    if cand.exists():
                        return cand
        except (OSError, subprocess.SubprocessError):
            pass

    for fallback in (Path("/mnt/c/Windows/Temp"), REPO_ROOT):
        if fallback.exists() and str(fallback.resolve()).startswith("/mnt/"):
            return fallback
    return None


def _make_chrome_temp_dir(chrome_path: str) -> tuple[Path, bool]:
    """Return a temp directory accessible by the Chrome binary and whether it needs Windows file:/// URL."""
    is_win_chrome_from_wsl = chrome_path.startswith("/mnt/") and chrome_path.endswith(".exe")
    if is_win_chrome_from_wsl:
        win_tmp = _resolve_wsl_windows_temp_dir()
        if win_tmp is not None:
            d = Path(tempfile.mkdtemp(prefix="haguruma_m5_", dir=str(win_tmp)))
            return d, True
    d = Path(tempfile.mkdtemp(prefix="haguruma_m5_"))
    return d, (os.name == "nt")


def _path_to_file_url(path: Path, is_win_chrome_from_wsl: bool) -> str:
    if is_win_chrome_from_wsl:
        # Convert /mnt/c/... -> file:///C:/...
        parts = path.resolve().parts
        # ('/', 'mnt', 'c', ...)
        drive = parts[2].upper()
        rest = "/".join(parts[3:])
        return f"file:///{drive}:/{rest}"
    return path.resolve().as_uri()


def run_chrome_parity(scenarios: list[dict[str, Any]], chrome_path: str) -> dict[str, Any]:
    """Execute the exact HTML sandbox in Headless Chrome with inline parity scenarios."""
    html_text = SANDBOX_HTML.read_text(encoding="utf-8")
    payload_tag = (
        '\n  <script id="parity-payload" type="application/json">\n'
        + json.dumps(scenarios)
        + "\n  </script>\n"
    )
    marker = '<script id="phys-world-spec"'
    if marker not in html_text:
        raise RuntimeError("phys-world-spec marker missing in sandbox HTML")
    injected = html_text.replace(marker, payload_tag + "  " + marker, 1)

    tmp_dir, is_wsl_win = _make_chrome_temp_dir(chrome_path)
    try:
        tmp_html = tmp_dir / "m5_parity.html"
        tmp_html.write_text(injected, encoding="utf-8")
        url = _path_to_file_url(tmp_html, is_wsl_win)
        proc = subprocess.run(
            [
                chrome_path,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--dump-dom",
                url,
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Headless Chrome failed (rc={proc.returncode}): {proc.stderr[-400:]}")
        dom = proc.stdout
        m_err = re.search(r'data-js-errors="(\d+)"', dom)
        m_frames = re.search(r'data-canvas-frames="(\d+)"', dom)
        m_done = re.search(r'data-parity-done="([^"]+)"', dom)
        m_out = re.search(r'<pre id="parity-output"[^>]*>(.*?)</pre>', dom, re.S)
        m_err_txt = re.search(r'<pre id="js-errors"[^>]*>(.*?)</pre>', dom, re.S)
        if not m_out or not m_out.group(1).strip():
            raise RuntimeError(
                f"Headless Chrome did not emit parity-output (done={m_done}, errs={m_err_txt.group(1) if m_err_txt else ''})"
            )
        return {
            "js_errors": int(m_err.group(1)) if m_err else -1,
            "js_error_list": m_err_txt.group(1).strip() if m_err_txt else "",
            "canvas_frames": int(m_frames.group(1)) if m_frames else 0,
            "parity_done": m_done.group(1) if m_done else "",
            "data": json.loads(m_out.group(1)),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_python_scenario(sc: dict[str, Any]) -> dict[str, Any]:
    cpg = CPGController()
    sched = None
    if sc.get("schedule"):
        sched = MutationSchedule.from_pairs(
            [(int(ev["step"]), ev["mutation"]) for ev in sc["schedule"]]
        )
    w = PhysWorld(
        mode=sc.get("mode", "obstacle_course"),
        mutation=sc.get("mutation", "standard"),
        weakened_limb=sc.get("weakened_limb", "front"),
        schedule=sched,
        seed=int(sc.get("seed", 42)),
    )
    for ix in sc.get("ice_paint", []):
        w.paint_ice(float(ix), True, 0)
    for ob in sc.get("extra_obstacles", []):
        w.add_obstacle(float(ob["x"]), float(ob["y"]), float(ob["w"]), float(ob["h"]))

    obs = w.get_obs()
    steps = int(sc.get("steps", 1000))
    for s in range(steps):
        if sc.get("controller") == "open_loop":
            t = s * w.dt
            act = (
                0.35 * det_sincos(2.1 * t)[0] + 0.12 * det_sincos(5.3 * t)[1],
                -0.30 + 0.40 * det_sincos(2.7 * t)[1],
                0.35 * det_sincos(2.1 * t + 1.8)[0] - 0.10 * det_sincos(4.7 * t)[0],
                0.30 + 0.40 * det_sincos(2.7 * t + 0.9)[0],
            )
        else:
            act = cpg.act(obs, s)
        obs, _, _, _ = w.step(act)

    return {
        "name": sc["name"],
        "steps": steps,
        "state": w.get_state_vector(),
        "obs": w.get_obs_list(),
        "food_x": w.food_x,
        "food_y": w.food_y,
        "food_eaten": w.food_eaten,
        "gear_angle": w.gear_angle,
        "mutation": w.mutation.name,
    }


def default_parity_scenarios() -> list[dict[str, Any]]:
    return [
        {"name": "std_course_1000", "mode": "obstacle_course", "mutation": "standard", "controller": "cpg", "steps": 1000, "seed": 42},
        {"name": "std_food_1500_eat", "mode": "food_chase", "mutation": "standard", "controller": "cpg", "steps": 1500, "seed": 42},
        {"name": "ice_floor_1000", "mode": "obstacle_course", "mutation": "ice_floor", "controller": "cpg", "steps": 1000, "seed": 42},
        {"name": "low_gravity_1000", "mode": "food_chase", "mutation": "low_gravity", "controller": "cpg", "steps": 1000, "seed": 42},
        {"name": "heavy_gravity_1000", "mode": "obstacle_course", "mutation": "heavy_gravity", "controller": "cpg", "steps": 1000, "seed": 42},
        {"name": "limb_weak_front_1000", "mode": "food_chase", "mutation": "limb_weakened", "weakened_limb": "front", "controller": "cpg", "steps": 1000, "seed": 42},
        {"name": "limb_weak_rear_1000", "mode": "food_chase", "mutation": "limb_weakened", "weakened_limb": "rear", "controller": "cpg", "steps": 1000, "seed": 42},
        {"name": "actuator_swap_1000", "mode": "obstacle_course", "mutation": "actuator_swap", "controller": "cpg", "steps": 1000, "seed": 42},
        {"name": "compound_ice_weak", "mode": "obstacle_course", "mutation": "ice_floor+limb_weakened", "controller": "cpg", "steps": 1000, "seed": 42},
        {"name": "compound_heavy_swap", "mode": "food_chase", "mutation": "heavy_gravity+actuator_swap", "controller": "cpg", "steps": 1000, "seed": 42},
        {
            "name": "mid_shock_ice_wall",
            "mode": "food_chase",
            "mutation": "standard",
            "schedule": [
                {"step": 250, "mutation": "ice_floor"},
                {"step": 550, "mutation": "ice_floor+limb_weakened"},
            ],
            "ice_paint": [1.0, 1.5, 2.0],
            "extra_obstacles": [{"x": 1.8, "y": 0.0, "w": 0.65, "h": 0.24}],
            "controller": "cpg",
            "steps": 1000,
            "seed": 123,
        },
        {"name": "open_loop_course_1000", "mode": "obstacle_course", "mutation": "standard", "controller": "open_loop", "steps": 1000, "seed": 7},
        {
            "name": "deep_wall_overlap_1000",
            "mode": "food_chase",
            "mutation": "low_gravity+heavy_gravity",
            "extra_obstacles": [{"x": 0.10, "y": 0.40, "w": 0.70, "h": 0.50}],
            "controller": "cpg",
            "steps": 1000,
            "seed": 77,
        },
    ]


def main() -> int:
    spec = load_spec()
    print(f"=== Haguruma-chan M5 Physics Benchmark ({spec['schema_version']}) ===")

    # 1. Throughput benchmark
    cpg = CPGController(spec)
    bench_steps = 3000
    sps_results: dict[str, float] = {}
    print("\n[1] Python Throughput Benchmark (target >= 1,000 steps/sec):")
    for mode in ("obstacle_course", "food_chase"):
        w = PhysWorld(mode=mode, mutation="standard", seed=42, spec=spec)
        obs = w.get_obs()
        t0 = time.perf_counter()
        for s in range(bench_steps):
            obs, _, _, _ = w.step(cpg.act(obs, s))
        elapsed = time.perf_counter() - t0
        sps = bench_steps / elapsed
        sps_results[mode] = sps
        print(
            f"  {mode:16s} | {sps:9.1f} steps/s | {1000.0 * elapsed / bench_steps:.4f} ms/step "
            f"| final_x={w.x:6.2f}m | food_eaten={w.food_eaten}"
        )

    # 2. Mutation contrast summary (1,200 steps = 20s)
    print("\n[2] Mutation Behavioral Contrast (1,200 steps, obstacle_course):")
    for mut in list(MUTATION_NAMES) + ["ice_floor+limb_weakened", "heavy_gravity+actuator_swap"]:
        w = PhysWorld(mode="obstacle_course", mutation=mut, seed=42, spec=spec)
        obs = w.get_obs()
        slip_sum = 0.0
        max_th = 0.0
        for s in range(1200):
            obs, _, _, info = w.step(cpg.act(obs, s))
            slip_sum += abs(info["front_slip"]) + abs(info["rear_slip"])
            if abs(w.theta) > max_th:
                max_th = abs(w.theta)
        print(
            f"  {mut:28s} | x={w.x:6.2f}m | max|th|={max_th:4.2f} rad | "
            f"mean_slip={slip_sum / 1200.0:.3f} | food={w.food_eaten}"
        )

    # 3. Headless Chrome Python <-> JS 1,000-step cross-verification
    chrome = find_chrome_binary()
    if chrome is None:
        print("\n[3] ERROR: Chrome/Chromium binary not found for Python <-> JS parity check.")
        return 1

    print(f"\n[3] Python <-> Vanilla JS Cross-Verification via Headless Chrome ({chrome}):")
    scenarios = default_parity_scenarios()
    py_map = {sc["name"]: run_python_scenario(sc) for sc in scenarios}
    js_run = run_chrome_parity(scenarios, chrome)
    print(
        f"  Chrome DOM check: js_errors={js_run['js_errors']} | "
        f"canvas_frames={js_run['canvas_frames']} | parity_done={js_run['parity_done']}"
    )

    max_state_diff = 0.0
    max_obs_diff = 0.0
    max_food_diff = 0.0
    all_parity_ok = True

    for jres in js_run["data"]["results"]:
        pres = py_map[jres["name"]]
        s_diff = max(abs(a - b) for a, b in zip(pres["state"], jres["state"]))
        o_diff = max(abs(a - b) for a, b in zip(pres["obs"], jres["obs"]))
        f_diff = max(abs(pres["food_x"] - jres["food_x"]), abs(pres["food_y"] - jres["food_y"]))
        eaten_ok = pres["food_eaten"] == jres["food_eaten"]
        mut_ok = pres["mutation"] == jres["mutation"]
        max_state_diff = max(max_state_diff, s_diff)
        max_obs_diff = max(max_obs_diff, o_diff)
        max_food_diff = max(max_food_diff, f_diff)
        if s_diff >= 1e-5 or o_diff >= 1e-5 or f_diff >= 1e-5 or not eaten_ok or not mut_ok:
            all_parity_ok = False
        print(
            f"  {jres['name']:24s} | state_diff={s_diff:.3e} | obs_diff={o_diff:.3e} "
            f"| food_diff={f_diff:.3e} | eaten={pres['food_eaten']}/{jres['food_eaten']} | mut={pres['mutation']}"
        )

    # Gate checks
    min_sps = min(sps_results.values())
    gate_sps = min_sps >= 1000.0
    gate_parity = all_parity_ok and max_state_diff < 1e-5 and max_obs_diff < 1e-5
    gate_browser = js_run["js_errors"] == 0 and js_run["canvas_frames"] >= 1

    print("\n=== M5 VERIFICATION GATES ===")
    print(f"  [{'PASS' if gate_sps else 'FAIL'}] Python Throughput >= 1,000 steps/s (min={min_sps:.1f} steps/s)")
    print(f"  [{'PASS' if gate_parity else 'FAIL'}] Python <-> JS 1,000-step Parity < 1e-5 (max_state={max_state_diff:.3e}, max_obs={max_obs_diff:.3e})")
    print(f"  [{'PASS' if gate_browser else 'FAIL'}] Browser Render & Zero JS Errors (js_errors={js_run['js_errors']}, frames={js_run['canvas_frames']})")

    return 0 if (gate_sps and gate_parity and gate_browser) else 1


if __name__ == "__main__":
    raise SystemExit(main())
