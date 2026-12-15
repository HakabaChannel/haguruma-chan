# ⚙ Haguruma-chan (歯車ちゃん) — Stage 1 Complete (v3.0 Roadmap)

**A 0.63M CPU-native dynamic cerebellum under LLMs that thinks in time, adapts online via surprise-gated Fast Weights, and forges ternary `ΔW` gears in 0.883 ms during sleep-wake cycles.**

*Built and audited 100% on a GPU-less Intel Core i5-10500 (16GB RAM) office desktop.*

[Live Interactive Showcase & Demos](https://hakabachannel.github.io/haguruma-chan/)

> **Notice (T-M4.9-01)**: Paid Stage 1 starter kits (BOOTH / Gumroad) are currently **paused** while we transition to **Stage 2 (60 FPS browser-playable non-verbal 2D physics + Diffusion)**. All Stage 1 code, interactive HTML viewers, GIFs, and honest audit notes are freely available on GitHub and GitHub Pages.

---

## Why This Exists

Most modern AI scales by adding billions of parameters and giant GPU clusters. **Haguruma-chan** explores the opposite direction—building a tiny **1ms dynamic cerebellum / spinal cord** underneath large language models:

1. **Think in Time, Not Space (`SyncCTM`)**: A tiny 533k-parameter recurrent core with neuron synchronization and certainty-based halting (`1.54×` average tick reduction across 8,400 tasks; `5.06×` batch ratio between short Easy and long Hard Logic items).
2. **Never Corrupt the Cockpit (`Dual Fast Weights`)**: Freeze the base weights (SHA-256 verified) and isolate online adaptation inside 1,024 Fast Weight parameters (`0.192%`) driven by deterministic surprise signals.
3. **Sleep & Forge Discrete Gears (`GearSmith`)**: Distill daytime `W_fast` adaptations overnight into a 98k-parameter hypernetwork that forges rule-specific `ΔW` in **0.883 ms on CPU** (post-probe)—even quantized to ternary codes `{-1, 0, +1}`.

## Real-CPU Benchmark Summary (Stage 1: M0 → M4.9)

All metrics measured on Intel Core i5-10500 (CPU-only). After fixing a SHA-256 vs. BLAKE2b `_prompt_hash` mismatch in `T-M4.9-01`, true zero overlap (`0/112` M3, `0/210` M4/M4.5 against 18,000 `M2_train_hashes.json` BLAKE2b entries) is verified by unit test (`tests/test_overlap_audit.py`).

| Milestone | Key Mechanism | Verified CPU Result (with Audit Qualifiers) |
| :--- | :--- | :--- |
| **M0–M1** | GearLang deterministic executor (`0.0756 ms/q`) + Recurrent Core (`420k`) | Logic OOD (`d=6..16`): `T=4: 52.9%` → `T=16: 84.0%` (Code OOD stalled at ~0%, incl. unseen `REPEAT_2/3` at `d>=6`) |
| **M2** | `SyncCTMModel` (`533k`, `16×16` sync matrix, `tau=0.92`) | All-`8,400` tick reduction **`1.54×`** (`24.0 → 15.565` ticks); Logic Easy-vs-Hard batch **`5.06×`** (incl. `~2.08×` seq-len diff) |
| **M3** | `DualFastWeightAdapter` (`1,024` params = `0.192%`) | Mutated Logic 1st-try **`96.16%`** (binary NOT-flip); Code retry **`95.83%`** (same-item; `0–23%` unseen); bit-exact reset (`diff=0.0`) |
| **M4** | `GearSmith` (`96.7k`) + 3-Day Sleep Consolidation | Mutated Logic Pure Forge **`2.78% → 97.22%`** (`0.908 ms` post-probe, ternary match) |
| **M4.5** | Layered Core Forging (IDEA-06) + Sensory Noise Gate (IDEA-07) | Code Pure Forge **`8.33% → 25.0%`** (`1/12 → 3/12`, `n=12`, `core_norm=0.85`, `cos=-0.0056`), Day 2–3 Logic+Std excess `W_fast` **`48 → 0`**, **9/9 gates PASS** (`135.33s`) |
| **M4.9** | Honest Close & Audit Fixes (`T-M4.9-01`) | Fixed BLAKE2b overlap audit bug (`0/112`, `0/210`), repaired `docs/demos/`, paused paid kits, unlocked **Stage 2** |

### Honest Audit Notes & Lessons (`INV-7`)

1. **Binary Logic NOT-Flip**: Requiring `mutated != standard` on `{T, F}` Logic tasks makes mutations equivalent to `NOT(standard)`, which `binary_ste` solved purely via the readout head (`core_norm = 0.0`).
2. **Code Mutation Sample Size & Unseen Opcodes**: Code `SwapTurns` Pure Forge `25.0%` (`3/12` vs `1/12` before, `n=12`) is small-sample; `d>=6` OOD collapse reflects newly introduced `REPEAT_2/3` opcodes as well as depth.
3. **Artificial Domain Orthogonality**: `cos = -0.0056` between Logic and Code `ΔW` is induced by per-domain L2 regularization inside one model (non-interference), not yet cross-model Platonic alignment (tackled in Stage 3 `M9` via Relative Representations).

## Quickstart (CPU-Only)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy
python -m unittest discover -s tests -p "test_*.py"
python scripts/run_day_night_cycle.py --days 3 --include-code-curriculum
```

## Roadmap v3.0 & GPU Quest

- **Lv.0 (Unlocked)**: ESPRIMO Core i5-10500 CPU-only (`¥0`)
- **Lv.1 (Active · Unlocked)**: **Google AI Pro (Colab GPU)** — unlocked for parallel physics & Diffusion experiments
- **Stage 2 (Now Unfrozen: M5–M8 + optional M8.5)**:
  - **M5**: Shared Python / 60 FPS Browser Canvas 2D physics terrarium (mouse-editable ice, gravity, limb damage, walls)
  - **M6**: V-JEPA latent world predictor (VICReg) + ghostly **"Dream Overlay"** in browser
  - **M7**: SyncCTM + 4-step Flow/Diffusion action head (**"Denoising Fan"**) with world-model credit assignment
  - **M8**: Online `W_fast` + **Latent Gear Diffusion** smith in gear-code space $\mathbb{R}^K$ + 8-char shareable gear codes (`HGR-7F2A`) + compositional `A+B` zero-shot test
  - **M8.5 (Optional/Parallel)**: `¥3,000–¥5,000` ESP32/Pico + servo + IMU physical desktop crawler
- **Lv.2 Target (`¥100,000`)**: Local Ubuntu + RTX 3060 12GB rig, funded after Stage 2 ships playable ALife toys & 1ms adaptive game NPC brain plugins (`Q2` / `Q3`)

---

## 日本語概要

**歯車ちゃん (Haguruma-chan)** は、巨大LLMと競争せずその下に潜る **「1ms 動的適応小脳・脊髄」** を目指す、総パラメータ **63万（0.63M）** の実験プロジェクトです。

- **Stage 1（M0〜M4.9）を誠実に完了**：中古事務PC（Core i5-10500）のみで反復時間思考・Fast Weights・3値離散ギアの睡眠鍛造までを実装し、監査で見つかった課題（Logic 2値反転ショートカット、M2系列長差、ハッシュ照合バグ等）を修正・明記したうえで有償キット販売はいったん休止しました。
- **次は Stage 2（ブラウザ60FPS × 非言語物理 × Diffusion）へ**：Google AI Pro（Colab Lv.1）を活用し、Python学習とブラウザCanvasが完全同期する触れる2D物理世界、V-JEPA脳内予測ゴースト（夢オーバーレイ）、4ステップFlow行動デノイズの扇、Latent Gear Diffusion鍛冶屋＋8文字ギアコード交換（＋並列で¥3,000実機クローラー M8.5）へ進みます。
