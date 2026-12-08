# Abraxas DR

AI/ML-based intelligent dead reckoning for seamless vehicle navigation during GNSS blackouts
(Smart India Hackathon 2026, Problem Statement 26168, Team Abraxas).

> **All accuracy results in this repository come from seeded simulation runs unless explicitly
> labelled LIVE.** See `docs/RESULTS.md` (generated, never hand-edited) and `docs/MATH.md`.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash; use .venv/bin/activate on Linux/macOS
pip install -r requirements.lock && pip install -e . --no-deps
git config core.hooksPath tools/git-hooks
python -m pytest -q
```

The development plan is in `docs/PLAYBOOK.md`.

## Reproduce

Everything runs offline and is seeded. One command regenerates every committed number:

```bash
python -m abraxas all                 # datasets -> model -> one test evaluation -> ablation -> docs/RESULTS.md
python -m abraxas all --quick         # the same chain on a few routes (writes *_quick outputs only)
```

Or stage by stage:

```bash
python -m abraxas train --build --final   # ML datasets (train/val/test routes are disjoint), model, experiments/ml_eval.json
python -m abraxas ablate                  # 5 rungs x 5 scenarios x 30/60/120 s x test seeds 40-49 x 2 worlds
python -m abraxas report                  # docs/RESULTS.md + docs/figures/*.png from experiments/
python -m abraxas run --scenario tunnel --seed 42 --blackout 60 --plot   # one showcase stream, all rungs
```

Measured on the development machine (32 logical CPUs, shared with other jobs, so treat these as rough): model
selection, calibration and test evaluation with existing datasets 7 min 3 s; the full ablation with
`--workers 20` 9 min 11 s; `abraxas all --quick --workers 4` 87 s. Dataset building was not timed.

**Bit-identity scope.** With `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`, the same seed gives
byte-identical CSVs, model arrays and reports on the same machine in the pinned environment (`requirements.lock`);
`tests/test_determinism.py` checks this in separate processes (`pytest -m integration`). Across machines or
library versions, results can differ in the last bits. PNG figures are byte-stable only in the pinned environment.

## Live demo (Phase 5)

`python run_stream.py --ssl` serves a phone sensor streamer and a cockpit HUD on the LAN; see
`docs/LIVE_DEMO.md`. Live numbers are labelled **LIVE: reference is phone GNSS, not ground truth** and are
never mixed into `docs/RESULTS.md`. `python -m abraxas replay tests/fixtures/session_small.jsonl` replays the
synthetic session without a phone.
