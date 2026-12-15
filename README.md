# ⚙ Haguruma-chan (歯車ちゃん) — Stage 1 Complete

**A 0.63M CPU-native AI that thinks in time, adapts online via surprise-gated Fast Weights, and forges its own `ΔW` gears in 0.88 ms during sleep-wake cycles.**

*Built and verified 100% on a GPU-less Intel Core i5-10500 (16GB RAM) office desktop.*

[Live Showcase & Demos](https://YOUR_HANDLE.github.io/haguruma-chan/) · [Repro Kit + Checkpoints (Gumroad $10+)](https://YOUR_HANDLE.gumroad.com/l/haguruma-stage1) · [日本語キット (BOOTH ¥1,000+)](https://YOUR_SHOP.booth.pm/items/YOUR_ITEM_ID)

---

## Why This Exists

Most modern AI scales by adding billions of parameters and giant GPU clusters. **Haguruma-chan** explores the opposite direction:

1. **Think in Time, Not Space (`SyncCTM`)**: A tiny 533k-parameter recurrent core with neuron synchronization and certainty-based True Early-Exit (**5.06× CPU speedup**).
2. **Never Corrupt the Cockpit (`Dual Fast Weights`)**: Freeze the base weights (SHA-256 verified) and isolate online adaptation inside 1,024 Fast Weight parameters (`0.192%`) driven by deterministic surprise signals.
3. **Sleep & Forge Discrete Gears (`GearSmith`)**: Distill daytime `W_fast` adaptations overnight into a 98k-parameter hypernetwork that forges rule-specific `ΔW` in **0.883 ms on CPU**—even quantized to ternary codes `{-1, 0, +1}`.

## Real-CPU Benchmark Summary (Stage 1: M0 → M4.5)

All metrics measured on Intel Core i5-10500 (CPU-only) with `overlap = 0` between train and eval sets:

| Milestone | Key Mechanism | Verified CPU Result |
| :--- | :--- | :--- |
| **M0–M1** | GearLang deterministic executor (`0.0756 ms/q`) + Recurrent Core (`420k`) | Logic OOD (`d=6..16`): `T=4: 52.9%` → `T=16: 84.0%` |
| **M2** | `SyncCTMModel` (`533k`, `16×16` sync matrix, `tau=0.92`) | True Early-Exit **`5.06×`** CPU speedup (`8,400` tasks) |
| **M3** | `DualFastWeightAdapter` (`1,024` params = `0.192%`) | Unseen Logic 1st-try **`96.16%`**, bit-exact sleep reset (`diff=0.0`) |
| **M4** | `GearSmith` (`96.7k`) + 3-Day Sleep Consolidation | Mutated Logic Pure Forge **`2.78% → 97.22%`** (`0.908 ms`, ternary match) |
| **M4.5** | Layered Core Forging (IDEA-06) + Sensory Noise Gate (IDEA-07) | Code Pure Forge **`8.33% → 25.0%`** (`binary_ste` match, cosine `-0.0056`), Day 2–3 excess `W_fast` **`48 → 0`**, Day 2 OOD **`91.67%`**, **9/9 gates PASS** (`135.33s`) |

## Quickstart (CPU-Only)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy
python -m unittest discover -s tests -p "test_*.py"
python scripts/run_day_night_cycle.py --days 3 --include-code-curriculum
```

> Want to skip training and test 0.88ms weight forging immediately? Pretrained checkpoints (`sync_ctm_seed42.pt`, `gear_smith_m4_5_seed42.pt`) + full bilingual engineering postmortems are available in the **Stage 1 Repro Kit** ([Gumroad $10+](https://YOUR_HANDLE.gumroad.com/l/haguruma-stage1) / [BOOTH ¥1,000+](https://YOUR_SHOP.booth.pm/items/YOUR_ITEM_ID)).

## GPU Upgrade Quest (Lv.0 → Lv.1)

100% of kit proceeds go toward buying Haguruma-chan her first GPU brain:
- **Lv.0 (Current)**: ESPRIMO Core i5-10500 CPU-only (`¥0`)
- **Lv.1 (Next Goal)**: Cloud GPU burst budget (`¥20,000` / ~$135) for **Stage 2: Non-Verbal 2D Physics Terrarium (V-JEPA + Flow Action Head)**

---

## 日本語概要

**歯車ちゃん (Haguruma-chan)** は、GPUなしの中古事務PC（Core i5-10500 / 16GB RAM）だけで動く、総パラメータ **63万（0.63M）** の極小自律適応AIプロジェクトです。

- **時間で賢くなる（M0〜M2）**: 小さな共有反復コアの思考ティック数とニューロン同期リズムで難問を解き、簡単な問題は早期終了（CPU実測 5.06倍高速化）。
- **操縦席を壊さず瞬間適応（M3）**: 本体コアを凍結（SHA-256検証）したまま、0.19%の Fast Weights だけで突然のルール変異に適応。
- **眠って歯車を鋳造する（M4〜M4.5）**: 睡眠フェーズで昼間の適応を鍛冶屋（GearSmith）へ蒸留し、翌朝には **0.883 ms** で離散ギア `{-1, 0, +1}` の差分重みを1発鋳造。感覚ノイズ抑制ゲートにより Day 2〜3 の不要な `W_fast` 誤発火も `48回 → 0回` へ抑え込み、Stage 1 の全9ゲートを突破しました。

詳しい開発記は Zenn/note 記事へ、学習済みモデル同梱の再現キットは [BOOTH](https://YOUR_SHOP.booth.pm/items/YOUR_ITEM_ID) からどうぞ！
