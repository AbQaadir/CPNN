# Agent trace

This directory contains the public trace of the AI-agent session that produced the CPNN
reproduction.

| File | Contents |
| :--- | :--- |
| `agent_workflow_trace.md` | Chronological narrative trace: phases, commands, audits, failures, fixes, and decisions. |
| `README.md` | This file. |

## Where the trace is published

- **Hugging Face Space:** `trace/agent_workflow_trace.md` (this directory).
- **Hugging Face Dataset:** `Qaadir/CPNN-repro-artifacts` under `audits/agent_workflow_trace.md`, with the
  same file mirrored under `traces/` on the next dataset export.
- **GitHub:** `trace/agent_workflow_trace.md`.

## Reproducing / updating the trace

ML Intern exposes a **Publish Trace** action that uploads the full session trace to a Hub
dataset. If that action is unavailable, export the redacted transcript as Markdown or JSONL
and place it here, then run:

```bash
uv run python scripts/06_publish_hf_space.py --publish --repo-id Qaadir/CPNN
uv run --with pyarrow python scripts/08_publish_hf_dataset.py --publish --repo-id Qaadir/CPNN-repro-artifacts
```

## Privacy policy

Before publishing any trace:

- Remove absolute home paths, usernames, email addresses, tokens, API keys, and private URLs.
- Keep commands, errors, timings, and decisions so reviewers can audit the work.
- Never include raw model weights, pickles, or `.env` contents.
