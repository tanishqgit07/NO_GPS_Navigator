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
