# CPNN

Zero-shortcut reproduction of **Layer 13 concept steering in Leela Chess Zero** from *"The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network"* (Sandmann et al., NeurIPS 2026 Oral, [`arXiv:2508.21380v5`](https://arxiv.org/abs/2508.21380)) for the **NeurIPS 2026 × ML Intern Repro Hackathon**.

**Status:** `VERIFIED (Local Core)` · *Full 16-layer × 50 random-control Modal sweep next* · Full audit proofs in [`VERDICT.md`](VERDICT.md)

## Results

| Metric | Paper | Reproduced | Status |
| :--- | :---: | :---: | :---: |
| Unsteered baseline (`10k` puzzles) | `88.6%` | **`88.56%`** (`8,856 / 10,000`) | PASS |
| Layer 13 `Threats (opp.)` (`200` splits, `seed=0`) | `92.43 ± 0.25%` | **`92.39 ± 0.25%`** (`α = -0.5`) | PASS |
| Forgotten-set exclusion (`8,648 − overlaps`) | `53 → 8,595` | **`53 → 8,595`** (`0` hidden FEN leaks) | PASS |
| Forgotten-puzzle transfer (`n = 8,595`, `α = -0.5`) | `71.7%` | **`71.39%`** (`6,136 / 8,595`) | PASS |
| Full `16`-layer + `50` random-direction controls | Gray 95% CI band | Queued on Modal `L40S` (Strict FP32) | NEXT |

![Reproduced Figure 6 (Local Core L13)](outputs/figure6_local_reproduced.png)

<details>
<summary>Layer 13 diagnostic breakdown (12-strength curve, 200-split histogram & transfer)</summary>

![Layer 13 Diagnostic Panel](outputs/layer13_diagnostics.png)

</details>

## Quickstart

```bash
uv sync && source .venv/bin/activate
./reproduce.sh --smoke        # Fast ~2 min end-to-end verification
./reproduce.sh --local-core   # Full local reproduction, audits & plots
uv run pytest -v              # Automated verification suite
```

## Key Findings & Project Layout

- **Zero shortcuts:** Compiled Stockfish 8 locally (audited `521,982` concept-move pairs to `3.55e-15 cp`), computed `10,000` fresh safety deltas on an independent deterministic CCRL sample (`0.9972` gradient cosine vs. author ref), and fixed an upstream cross-OS `os.walk` ordering bug.
- **Layout:** `src/cpnn/` (library) · `scripts/01..04_*.py` (pipeline) · `logs/` (JSON audits & sanitized logs) · `outputs/` (metrics & plots) · [`VERDICT.md`](VERDICT.md) (detailed report).

## Citation & License

Original paper by Sandmann, Lapuschkin, & Samek (2026) · Upstream assets [`hartigel/leela-logit-lens`](https://github.com/hartigel/leela-logit-lens) & Figshare [`29959928`](https://doi.org/10.6084/m9.figshare.29959928). Released under the [MIT License](LICENSE).
