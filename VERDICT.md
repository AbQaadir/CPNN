# Reproducibility Verdict — `arXiv:2508.21380v5` (Local-First Core)

**Verdict:** **`VERIFIED (Core Local Claims)`**  
**Paper:** *The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network* (Sandmann, Lapuschkin, Samek — NeurIPS 2026 Oral)  
**Hardware:** Apple M5 Pro (24 GB Unified Memory, PyTorch `2.15.0` on deterministic `cpu` per Apple Silicon guardrail)

---

## 1. Side-by-Side Verification Matrix (Zero Shortcuts)

Every reproduced metric was freshly computed locally from raw `lc0-original.onnx`, Lichess puzzle datasets, an independently sampled deterministic `10,000`-position CCRL dataset (`seed=42`, sorted `os.walk`), and freshly computed Stockfish 8 ARM64 safety deltas (`data/fresh_sf8_safety_deltas_10k.pkl`).

| Claim / Metric | Paper Target | Reproduced Locally | Delta | Status |
| :--- | :---: | :---: | :---: | :---: |
| Unsteered 10k general baseline | `88.6%` | **`88.56%`** (`8,856 / 10,000`) | `-0.04 pp` | `PASS` |
| Layer 13 `threats_opponent_ph` held-out (`200` splits, `seed=0`) | `92.43 ± 0.25%` | **`92.39 ± 0.25%`** | `-0.04 pp` | `PASS` |
| Fixed Layer 13 `α = -0.5` on all 10k general puzzles | `92.46%` | **`92.44%`** | `-0.02 pp` | `PASS` |
| Fixed Layer 13 `α = -0.5` gained / regressed puzzles | `+519 / -129` | **`+515 / -127`** | `-4 / -2` | `PASS` |
| Fixed Layer 13 `α = -0.5` general-forgotten / never-solved | `62.4% / 34.4%` | **`61.92% / 34.10%`** | — | `PASS` |
| Separate forgotten exclusion (`8,648 − overlaps`) | `53 → 8,595` | **`53 → 8,595`** | `0` | `PASS` |
| Separate forgotten transfer (`n = 8,595`, frozen `α = -0.5`) | `71.7%` | **`71.39%`** (`6,136 / 8,595`) | `-0.31 pp` | `PASS` |

---

## 2. Independent Legitimacy & Leakage Audits

1. **Stockfish 8 ARM64 Provenance (`logs/stockfish8_audit.json`):**
   - Compiled modified Stockfish 8 locally (`ARCH=apple-silicon COMP=clang`) and audited `200` exact CCRL positions (`5,553` legal moves, `521,982` concept-move pairs).
   - Max discrepancy vs. `concept_deltas_raw.pkl`: **`1.78e-15 cp`** (safety) / **`3.55e-15 cp`** (all concepts) → **`PASSED`**.
2. **From-Scratch CCRL Gradient, Norm & Cross-OS `os.walk` Audit (`logs/ccrl_alignment_audit.json`):**
   - Verified `0 / 10,000` legal-move mismatches between `concept_deltas.pkl` FENs and `concept_deltas_raw.pkl`.
   - Caught an upstream cross-OS bug: `list_pgn_files()` uses unsorted `os.walk()`, so macOS APFS and Linux `ext4` draw disjoint CCRL subsets under `seed=42`. Sorting `os.walk()` deterministically, computing `10,000` fresh Stockfish 8 safety deltas locally, and recomputing the Layer 13 gradient via PyTorch autograd yielded **`0.9972`** post-hoc cosine similarity vs. the authors' isolated Linux gradient (`2.77%` 100-board norm sampling variance), **`100.00%`** puzzle-for-puzzle baseline agreement, and **`99.90%`** puzzle-for-puzzle Layer 13 `α = -0.5` agreement.
3. **Bonus FEN-Level Leakage Check (`logs/leakage_audit.json`):**
   - Beyond the `53` exact `PuzzleId` overlaps, checking normalized 4-field FENs after `Moves[0]` found **`0`** additional shared positions (recovery unchanged at **`71.39%`**).
4. **Bit-for-Bit `BoardCache` Parity:**
   - Pre-parsed `PuzzleBoardCache` matched naive `LeelaBoard.from_pgn()` **`100.00%`** (`unsteered_pv_fm_exact_match=True`, `steered_pv_fm_exact_match=True`, `max_entropy_abs_diff=0.0`).

---

## 3. Multi-Seed 200-Split MCCV Robustness

| Outer RNG Seed | Held-Out Mean | Held-Out SD | Most Selected α |
| :--- | :---: | :---: | :---: |
| Seed `0` | `92.39%` | `±0.25%` | `-0.50` |
| Seed `1` | `92.41%` | `±0.26%` | `-0.50` |
| Seed `2` | `92.40%` | `±0.24%` | `-0.50` |
| Seed `3` | `92.41%` | `±0.27%` | `-0.50` |
| Seed `4` | `92.39%` | `±0.28%` | `-0.50` |

---

## 4. Scope Note

This Milestone 1 verdict independently verifies the headline Layer 13 opponent-threat steering claim, from-scratch gradient derivation, Stockfish 8 delta provenance, `53`-puzzle exclusion, `200`-split MCCV protocol, and `8,595` transfer recovery on local Apple Silicon CPU. Full `16`-layer × `54`-direction (`4` safety concepts + `50` matched random-direction controls = `10,368` conditions) Strict-FP32 scaling on Modal `L40S` GPUs is queued next in Milestone 2.
