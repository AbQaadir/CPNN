# CPNN

Zero-shortcut, **100% Strict IEEE FP32** reproduction of **Layer 13 concept steering & matched random-direction controls in Leela Chess Zero** from *"The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network"* (Sandmann et al., NeurIPS 2026 Oral, [`arXiv:2508.21380v5`](https://arxiv.org/abs/2508.21380)) for the **NeurIPS 2026 × ML Intern Repro Hackathon**.

**Verdict:** `VERIFIED (100% Full Paper Claims + 50 Matched Random Controls)` · Full audit proofs & Modal receipt in [`VERDICT.md`](VERDICT.md)  
**Interactive 10-Scene Film & Playable Space:** [`https://huggingface.co/spaces/Qaadir/CPNN`](https://huggingface.co/spaces/Qaadir/CPNN)  
**Dedicated Steering Vectors Model (`model.safetensors`):** [`https://huggingface.co/Qaadir/CPNN-steering-vectors`](https://huggingface.co/Qaadir/CPNN-steering-vectors)  
**Complete Zero-Pickle Modal Artifacts Dataset (`103.69M` evals, `64` + `50` FP32 vectors, norms, transfer & SF8 deltas):** [`https://huggingface.co/datasets/Qaadir/CPNN-repro-artifacts`](https://huggingface.co/datasets/Qaadir/CPNN-repro-artifacts) · **Agent Trace:** [`trace/agent_workflow_trace.md`](trace/agent_workflow_trace.md)

## Results (`10,368` Conditions · Strict IEEE FP32 on `8 × NVIDIA L40S`)

| Metric | Paper | Reproduced (Zero Shortcuts) | Status |
| :--- | :---: | :---: | :---: |
| Unsteered baseline (`10k` puzzles) | `88.6%` | **`88.56%`** (`8,856 / 10,000`) | PASS |
| Layer 13 `Threats (opp.)` (`200` splits, `seed=0`) | `92.43 ± 0.25%` | **`92.38 ± 0.25%`** (`200/200` joint wins, `α = -0.5`) | PASS |
| Layer 13 `50` matched random controls (95% CI) | `~88.5–89.1%` | **`88.96%`** (`[88.79%, 89.13%]`, `+3.42 pp`, `z=5.84`, `p=0.0196`) | PASS |
| Forgotten-set exclusion (`8,648 − overlaps`) | `53 → 8,595` | **`53 → 8,595`** (`0` hidden FEN leaks) | PASS |
| Forgotten-puzzle transfer (`n = 8,595`, `α = -0.5`) | `71.7%` | **`71.39%`** (`n=100` norm) · **`71.69%`** (`n=10k` norm) | PASS |

![Reproduced Figure 6 (Full 16 Layers x 54 Directions, Strict FP32)](outputs/figure6_full_reproduced.png)

<details>
<summary>Layer 13 diagnostic breakdown (12-strength curve, 200-split histogram & transfer norm ablation)</summary>

![Layer 13 Diagnostic Panel](outputs/layer13_diagnostics.png)

</details>

## Quickstart

```bash
uv sync && source .venv/bin/activate
./reproduce.sh --smoke                            # Fast end-to-end check (~2 min)
./reproduce.sh --full                             # Full local claim + raw logs + plots + tests
./reproduce.sh --local-core                       # Local audits, Stockfish 8 check, baseline & L13
./reproduce.sh --modal-full --max-budget-usd 35   # Full Strict-FP32 8x L40S sweep, then evaluate/test
uv run pytest -v
```

## Hackathon Submission Checklist

| Requirement | Artifact |
| :--- | :--- |
| **Code — one script start-to-finish** | `reproduce.sh` (`--smoke`, `--local-core`, `--full`, `--modal-full`) |
| **Environment** | `pyproject.toml`, `uv.lock`, `.python-version` |
| **Results — paper vs reproduced** | table above and [`VERDICT.md`](VERDICT.md) |
| **Logs — full output of every run** | [`logs/raw/`](logs/raw/) with `MANIFEST.md` and `FAILURES.md` |
| **Verdict** | `VERIFIED` — [`VERDICT.md`](VERDICT.md) |
| **Agent trace** | [`trace/agent_workflow_trace.md`](trace/agent_workflow_trace.md) and [`trace/README.md`](trace/README.md) |

The public Space mirrors these artifacts: [`Qaadir/CPNN`](https://huggingface.co/spaces/Qaadir/CPNN).

## Key Findings & Project Layout

- **Zero shortcuts & Strict FP32:** Compiled Stockfish 8 locally (`3.55e-15 cp` audit over `521,982` pairs), computed `10,000` fresh safety deltas on an independent deterministic CCRL sample (fixing an upstream unsorted-`os.walk` cross-OS bug), verified `100.00%` exact Markov `FXSplitLc0` parity on CPU & `L40S`, and ran all `10,368` conditions in Strict FP32 (`15.77` L40S GPU-hr, **`$35.77`** metered / **`$0.00`** billed; [`logs/modal_billing_summary.json`](logs/modal_billing_summary.json)).
- **Layout:** `src/cpnn/` (library + `fast_gpu.py`) · `modal_app.py` (Modal 1.7 orchestrator) · `scripts/01..09_*.py` (local reproduction, Space bundle export, HF Space/Dataset/Model publishers & Kokoro narration render) · `space/` (10-scene narrated interactive React/Vite/Three.js explainer & 2D playable chess lab) · `logs/` (sanitized JSON audits, Modal telemetry & billing receipt) · `outputs/` (metrics & publication plots) · [`trace/agent_workflow_trace.md`](trace/agent_workflow_trace.md) · [`VERDICT.md`](VERDICT.md).

## Citation & License

Original paper by Sandmann, Lapuschkin, & Samek (2026) · Upstream assets [`hartigel/leela-logit-lens`](https://github.com/hartigel/leela-logit-lens) & Figshare [`29959928`](https://doi.org/10.6084/m9.figshare.29959928). Released under the [MIT License](LICENSE).
