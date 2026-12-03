# Raw reproduction logs

Every `./reproduce.sh` run creates a UTC-stamped directory here:

```text
logs/raw/20261203T112500Z/
├── MANIFEST.md          # run metadata, per-step command, PASS/FAIL, log link
├── FAILURES.md          # one section per failed step (empty when all steps pass)
├── 01_01_audit_data.log
├── 02_02_reproduce_local_core.log
├── 03_04_evaluate_and_plot.log
└── 04_pytest.log
```

Rules for these logs:

- They are the **complete streamed stdout/stderr** for each step, not summaries.
- Failed steps keep their full log and are also indexed in `FAILURES.md`; the run still exits non-zero.
- Home paths, credentials, and email addresses are redacted on the way into the log via the
  sanitizer in `reproduce.sh`. Nothing else is truncated.
- `MANIFEST.md` maps each step to the exact command that produced it.
- `archived-full-run/` holds the authoritative full-run stdout, including the Modal calibration,
  35-shard sweep telemetry, gradient audit, and billing receipt.

To reproduce from a clean checkout:

```bash
uv sync
./reproduce.sh --full                 # local claim: audits, baseline, L13, plots, tests
./reproduce.sh --modal-full           # full 16-layer x 54-direction Strict-FP32 sweep on Modal
./reproduce.sh --smoke                # quick end-to-end check
```

The current run is also copied into the public Space under `logs/raw/` by
`scripts/06_publish_hf_space.py`.
