# Archived authoritative full-run logs

These are the complete stdout logs from the authoritative full CPNN reproduction run, archived
here so the raw evidence sits beside the newer per-step transaction logs.

| Step | Status | Log |
| :--- | :---: | :--- |
| 1. Local data audit + Stockfish 8 provenance | PASS | `01_audit_data.log` |
| 2. Local core: baseline, gradients, 8,595 transfer, 12-strength L13 sweep, 200-split MCCV | PASS | `02_local_core.log` |
| 3. Figure 6 / Layer 13 diagnostics / metrics | PASS | `04_evaluate_and_plot.log` |
| 4. Test suite | PASS | `pytest.log` |
| 5. Modal Strict-FP32 calibration | PASS | `modal_calibration.json` |
| 6. Modal Strict-FP32 35-shard sweep telemetry | PASS | `modal_sweep_telemetry.json` |
| 7. Modal gradient cosine audit | PASS | `modal_gradients_audit.json` |
| 8. Modal metered billing receipt / summary | PASS | `modal_billing_receipt.json`, `modal_billing_summary.json` |

Notes:

- Step 2 is the full local core run used in `VERDICT.md` (10,000 puzzles, `seed=42/0`, 12 Layer-13 strengths).
- Modal shard-level telemetry is preserved as JSON (`modal_sweep_telemetry.json`), which records every
  shard's assigned directions, layer, strengths, puzzle count, GPU type, and wall-clock time.
- New runs created by `./reproduce.sh` write complete per-step stdout to a timestamped sibling
  directory together with `MANIFEST.md` and `FAILURES.md`.
