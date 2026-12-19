# ⚙ Haguruma-chan (歯車ちゃん) — Stage 2 Core Complete & M8.3 Adaptive Boss (v4.0 Roadmap)

**A sub-1M CPU-native dynamic cerebellum & body-agnostic Ghost that thinks in time (`SyncCTM`), adapts online via surprise-gated Fast Weights, forges 40-bit sparse ternary `ΔW` gears (`H2A-XXXX-XXXX`), and scales by *Abstract Depth* rather than parameter count.**

*Built and audited on a GPU-less Intel Core i5-10500 (16GB RAM) office desktop (+ Google AI Pro Colab Lv.1 bursts).*

[Live Interactive Showcase & 60 FPS Demos](https://hakabachannel.github.io/haguruma-chan/)

---

## Live 60 FPS Browser Playable Demos (Zero CDN)

- **M8.3 — 1ms Adaptive Duel Boss Arena (`Q3 SDK Core`)**: [`docs/demos/M8_3_adaptive_boss_arena.html`](docs/demos/M8_3_adaptive_boss_arena.html) — Iterative synchrony core (`1..4 ticks`), human-equivalent `10F (167ms)` visual delay (zero input-reading cheats), CPU `0.1297 ms/step`, Python↔JS `6/6` exact parity, 5-byte Boss Soul (`H2A-XXXX-XXXX`) exchange.
- **M8 — Living Terrarium v2**: [`docs/demos/M8_living_terrarium_v2.html`](docs/demos/M8_living_terrarium_v2.html) — Live environment breaking (ice, gravity, weakened limb, actuator swap, `A+B`), Exafference + 5ch SMC + SafeMicroProbe, 40-bit genetic packets, 2-critter Ghost Racing, sleep breeding audition, 1-click PNG Genetic Passport.
- **M7 — SyncCTM × 4-Step Flow "Denoising Fan"**: [`docs/demos/M7_diffusion_action_live.html`](docs/demos/M7_diffusion_action_live.html) — Multimodal wall-avoidance trajectory crystallization (`95%` vs `50%` MSE) & adaptive tick stretching (`1.34×`).
- **M6 — V-JEPA "Dream Overlay"**: [`docs/demos/M6_dream_overlay_viewer.html`](docs/demos/M6_dream_overlay_viewer.html) — 26ch goal-agnostic latent world prediction & `>=3σ` surprise spikes.
- **M5 — 2D Physics Terrarium (`phys_world_v0.2`)**: [`docs/demos/M5_live_physics_sandbox.html`](docs/demos/M5_live_physics_sandbox.html) — Bit-exact Python↔JS 4-DOF crawler physics sandbox.

---

## Stage 2 Core Benchmark Summary (M5 → M8 — Complete)

All figures match `roadmap.json` and `out/*.json` verbatim (measured on Intel Core i5-10500 CPU).

| Milestone | Key Mechanism | Verified CPU Result |
| :--- | :--- | :--- |
| **M5** | Shared `phys_world_v0.2` 4-DOF 2-leg crawler (Python ↔ Vanilla JS) | 1,000-step Python↔JS max diff **`0.000e+00`**; **`8,500–13,500 steps/s`** |
| **M6** | V-JEPA Latent World Model (`46.5k`, EMA + VICReg, 26ch) + Dream Overlay | CPU **`0.565–0.569 ms/step`** (`p95 0.624–0.639 ms`); held-out 3σ FPR **`0.93%–1.00%`** (`0/0` overlap); Py↔JS diff `<= 1.6e-6` |
| **M7** | `EmbodiedSyncCTM` + 4-Step Flow Action Head (`87.4k`) + Latent MPC | Multimodal fork **`95%`** (`Flow+MPC K=6`, entropy `0.9887 bits`) vs unimodal MSE **`50%`** (`0.0 bits`); tick stretch `4.13 → 5.52` (**`1.34×`**); CPU **`1.498 ms/step`** (`K=1: 0.961 ms/step`, ONNX diff `1.19e-7`) |
| **M8** | Online `W_fast` + Latent Gear Diffusion + 40-bit Packet (`CRC-4`) + Strict Elite-Preserving Breeding Audition | **7/7 gates PASS** (`77.59s`): `H1` non-commutative `actuator_swap+limb_weakened` **`1.2559`** > `no_gear 1.1987` / `comm 1.0240` / `rev 1.0141` / `core=0 0.8186`; `H2` std FPR **`0.877%`** (`ice 100%`, `limb 80%` 3-step, `0.0%` std deg); `H3` 26-bit probe Macro-F1 **`0.9153`**; `H4` Flow+MPC **`1.480 ms/step`** (no-MPC **`0.877 ms/step`**); `A5` bimodal diff `0.3933` vs MSE `0.0251`; `INV-4` SHA-256 immutable & `sleep_reset=0.0` |

## M8.3 Benchmark Summary (1ms Adaptive Duel Boss / Thin 3-Layer SDK Core)

Measured via `scripts/eval_adaptive_boss.py` and `scripts/check_python_js_parity.py` (`out/M8_3_adaptive_boss_metrics.json`; `T-M8.3-01` `status: in_progress` pending human browser visual check).

| Metric / Gate | Adaptive Boss (`GearBrainCore`) | Non-Adaptive Baseline | Status |
| :--- | :--- | :--- | :--- |
| **Honest Evaluation Gates (`G1–G13`)** | **13 / 13 PASS** (incl. 3 formal FSM/delay/bounds models, 0 counterexamples) | — | PASS |
| **Overall Win Rate / Mean HP Margin** | **`100.0%`** / **`+72.17`** | `57.5%` / `+30.70` | PASS (`G2`, `G3`, `G8`) |
| **Unseen 4-Style Holdout Win Rate / HP** | **`100.0%`** / **`+73.90`** | `65.0%` / `+54.45` | PASS (`G9`) |
| **3-Round Non-Stationary Re-Adaptation (`G13`)** | **`80.0%`** / **`+40.73`** (`83` gear switches) | `60.0%` / `+23.07` | PASS (`G13`) |
| **CPU Step Latency** | **`0.1297 ms/step`** (`p95 0.1649 ms/step`) | `0.0891 ms/step` | PASS (`G4 <= 1.5ms`) |
| **Causal Delay & Zero Input-Reading** | **`10F (167ms)`** visual delay; zero future/input leakage | `10F (167ms)` | PASS (`CoreB`) |
| **Python ↔ JS Parity & M8 Core Integrity** | **`6 / 6` exact 0-diff** (incl. `think_ticks 1..4`); M8 SHA-256 immutable | — | PASS (`G5`, `G11`) |

---

## Stage 1 Archive (M0 → M4.9 — Audited Close)

All Stage 1 metrics measured on Intel Core i5-10500 (CPU-only) with BLAKE2b zero-overlap verification (`0/112` M3, `0/210` M4/M4.5 against 18,000 `M2_train_hashes.json` entries).

| Milestone | Key Mechanism | Verified CPU Result (with Audit Qualifiers) |
| :--- | :--- | :--- |
| **M0–M1** | GearLang deterministic executor (`0.0756 ms/q`) + Recurrent Core (`420k`) | Logic OOD (`d=6..16`): `T=4: 52.9%` → `T=16: 84.0%` (Code OOD stalled at ~0%, incl. unseen `REPEAT_2/3` at `d>=6`) |
| **M2** | `SyncCTMModel` (`533k`, `16×16` sync matrix, `tau=0.92`) | All-`8,400` tick reduction **`1.54×`** (`24.0 → 15.565` ticks); Logic Easy-vs-Hard batch **`5.06×`** (incl. `~2.08×` seq-len diff) |
| **M3** | `DualFastWeightAdapter` (`1,024` params = `0.192%`) | Mutated Logic 1st-try **`96.16%`** (binary NOT-flip); Code retry **`95.83%`** (same-item; `0–23%` unseen); bit-exact reset (`diff=0.0`) |
| **M4** | `GearSmith` (`96.7k`) + 3-Day Sleep Consolidation | Mutated Logic Pure Forge **`2.78% → 97.22%`** (`0.908 ms` post-probe, ternary match) |
| **M4.5** | Layered Core Forging (IDEA-06) + Sensory Noise Gate (IDEA-07) | Code Pure Forge **`8.33% → 25.0%`** (`1/12 → 3/12`, `n=12`, `core_norm=0.85`, `cos=-0.0056`), Day 2–3 excess `W_fast` **`48 → 0`**, **9/9 gates PASS** (`135.33s`) |
| **M4.9** | Honest Close & Audit Fixes (`T-M4.9-01`) | Fixed BLAKE2b overlap audit (`0/112`, `0/210`), repaired `docs/demos/`, paused Stage 1 paid kits, unlocked **Stage 2** |

---

## Quickstart (CPU-Only)

```bash
python3 -m venv ~/.venvs/haguruma && source ~/.venvs/haguruma/bin/activate
pip install torch numpy pytest
pytest tests/test_gear_brain_sdk.py tests/test_adaptive_boss.py tests/test_adaptive_boss_p1a.py tests/test_embodied_sleep.py -v
python scripts/check_python_js_parity.py
python scripts/eval_adaptive_boss.py
```

---

## Roadmap v4.0 (Ghost Abstract-Depth Scaling) & GPU Quest

**Core Thesis (`INV-8`)**: Treat individual neural networks (`F_θ`) as disposable, swappable *shells*, and continuously evolve a body-agnostic **Ghost** (non-commutative gear operators + MDL hierarchical macros + relative representation anchors) verified by deterministic reality walls (`V(x, y)`).

- **Stage 2 (In Progress — M5–M8.5)**:
  - **M5–M8 (Done ✓)**: 2D physics terrarium, V-JEPA Dream Overlay, SyncCTM + 4-step Flow Denoising Fan, Latent Gear Diffusion + 40-bit packets + strict elite-preserving breeding audition.
  - **M8.3 (In Progress — 13/13 Gates PASS)**: 1ms adaptive duel boss & thin 3-layer SDK core (`Q3` BOOTH/itch.io foundation; awaiting browser visual sign-off).
  - **M8.2 (Optional/Parallel)**: Zero-burn StreetPass Evolution Network (Cloudflare Workers + D1 free tier + 1.5s Web Audio FSK).
  - **M8.5 (Optional/Parallel)**: `¥3,000–¥5,000` ESP32/Pico + SG90 servo + MPU6050 IMU physical desktop crawler.
- **Stage 3 (Unfrozen — Ghost-Socket & Ghost-RSI)**:
  - **M9 (`Ghost-Socket`)**: Jacobian-aware Relative Representations for zero-shot cross-shell/cross-encoder Ghost transfer, `Fool's Ice` tactile Veto gate (`H5`), Teachability selection, and multi-shell score-field composition.
  - **M10 (`Ghost-RSI`)**: Time-iterated external Ghost tape recursion (`h_{t+1} = F_θ(h_t, Read(G, q_t))`), MDL hierarchical renormalization (DreamCoder-style macro promotion), generational rotation `R_{1→2}`, and **Abstract-Depth Scaling** (`v1 < v2 < v1 + ecosystem` at fixed `D`).
- **Stage 4 (Frozen until M10 — Unknown Physics & Real Lab)**:
  - **M11**: Active discovery of exotic unknown physics laws via JEPA × active intervention `do(A)` × formal equation/conservation-law verification.
  - **M12**: Sim-to-Real physical robot observation lab (discovering unmodeled real-world physical residuals via safe `do(A)`).
- **GPU Quest (`MON-1..4`)**:
  - **Lv.0 (Unlocked)**: ESPRIMO Core i5-10500 CPU-only (`¥0`)
  - **Lv.1 (Active · Unlocked)**: **Google AI Pro (Colab GPU)** (`¥0` extra)
  - **Lv.2 (Next Goal · `¥100,000`)**: Dedicated local Ubuntu + used RTX 3060 12GB rig, funded by **Q2/Q3** zero-burn desktop ALife toys & 1ms adaptive NPC brain SDK
  - **Lv.3 (`¥280,000`)**: `16–24GB` VRAM upgrade for larger frozen multimodal encoders

---

## 日本語概要（v4.0 / Stage 2 同期）

**歯車ちゃん (Haguruma-chan)** は、巨大LLMとパラメータ数で競争せず、個々のモデルを交換可能な「義体」と見なして義体非依存の **Ghost（非可換ギア演算子＋MDL階層再正規化＋相対表現空間）** を時間と抽象深度で進化させる極小動的知能プロジェクトです（**Abstract-Depth Scaling / Roadmap v4.0**）。

- **Stage 2 コア（M5〜M8）完了**：Python↔JS 完全同期の2D物理テラリウム（M5：`0.000e+00` 差）、V-JEPA 夢オーバーレイ（M6：`0.565–0.569 ms/step`）、SyncCTM×4ステップFlow デノイズの扇（M7：二択フォーク `95%` vs MSE `50%`）、Latent Gear Diffusion＋40bit遺伝子パケット（`H2A-XXXX-XXXX`）＋エリート保存型交配オーディション（M8：7/7 ゲート PASS、`1.480 ms/step`）をすべて60FPSブラウザデモとして公開済み。
- **M8.3（1ms適応決闘ボス＆3層SDK母体）13/13 ゲート PASS**：人間同等の `10F (167ms)` 遅延・入力読みゼロのもと、時間反復同期コア（`1..4 ticks`）で全体勝率 **`100.0%`（`+72.17`）**・未見4種 **`100.0%`（`+73.90`）**・3連戦非定常 **`80.0%`（`+40.73`）**・CPU **`0.1297 ms/step`**・Python↔JS **`6/6` 完全一致** を達成（[`docs/demos/M8_3_adaptive_boss_arena.html`](docs/demos/M8_3_adaptive_boss_arena.html)／人間視覚検収待ち）。
- **今後のロードマップ（v4.0 & Q2/Q3 GPUクエスト）**：任意並列の M8.2（すれちがい進化ネットワーク）・M8.5（激安実機クローラー）と並行し、Stage 3（M9 Ghost-Socket / M10 Ghost-RSI 抽象深度スケーリング）および Stage 4（M11 未知物理法則の能動発見 / M12 実機観測ラボ）へ進みます。Q2/Q3 の買い切り玩具・1ms適応NPC脳SDK収益で Lv.2 自宅GPU母艦（`¥100,000`）を目指します。
