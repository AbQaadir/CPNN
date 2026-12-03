# CPNN reproduction run — 20261203T112254Z

- Mode: `--smoke`
- Host: `Darwin 27.2.0 arm64`
- Command: `./reproduce.sh --smoke`
- All-directions: `0`
- Raw log directory: `logs/raw/20261203T112254Z`


### Step 1: 01_audit_data

```bash
uv run python scripts/01_audit_data.py --skip-stockfish --skip-ccrl-align 
```

**Status:** PASS

**Log:** `logs/raw/20261203T112254Z/01_01_audit_data.log`


### Step 2: 02_reproduce_local_core

```bash
uv run python scripts/02_reproduce_local_core.py --mode smoke --smoke-puzzles 100 --smoke-grad-positions 64 
```

**Status:** PASS

**Log:** `logs/raw/20261203T112254Z/02_02_reproduce_local_core.log`


### Step 3: 03_steering_worker0

```bash
uv run python scripts/03_steering_worker.py --output-dir outputs/steering_smoke --concepts safety --random-vectors 2 --layers input\,5\,11\,13\,14 --strengths=-0.5\,0.5 --max-puzzles 100 --max-grad-positions 64 --worker-id 0 --num-workers 2 
```

**Status:** PASS

**Log:** `logs/raw/20261203T112254Z/03_03_steering_worker0.log`


### Step 4: 03_steering_worker1

```bash
uv run python scripts/03_steering_worker.py --output-dir outputs/steering_smoke --concepts safety --random-vectors 2 --layers input\,5\,11\,13\,14 --strengths=-0.5\,0.5 --max-puzzles 100 --max-grad-positions 64 --worker-id 1 --num-workers 2 
```

**Status:** PASS

**Log:** `logs/raw/20261203T112254Z/04_03_steering_worker1.log`


### Step 5: 03_merge

```bash
uv run python scripts/03_steering_worker.py --output-dir outputs/steering_smoke --max-puzzles 100 --merge-only 
```

**Status:** PASS

**Log:** `logs/raw/20261203T112254Z/05_03_merge.log`


Run finished at 2026-12-03T11:23:19Z.
All steps passed.
