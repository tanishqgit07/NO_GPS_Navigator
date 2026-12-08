# Abraxas DR — Development Playbook

**Project:** Abraxas DR — AI/ML-based Intelligent Dead Reckoning for seamless vehicle navigation
**Event:** Smart India Hackathon 2026 · Problem Statement **26168** · Theme: Smart Vehicles · Category: Software
**Team:** Abraxas
**Document status:** APPROVED v1.0 (2026-12-08). Parameters resolved as listed in §0.3a.

> This playbook comes before the code. No application code exists yet. Every milestone below is a gate:
> do its tasks, run its tests, tick its checklist, and only then commit, push and start the next one.
> When a test fails, fix it or roll back. Never skip ahead.

---

## 0. How to use this playbook

### 0.1 Status legend (used in every Test Case table)

| Symbol | Meaning |
|---|---|
| ⬜ Pending | Not run yet |
| ✅ Pass | Ran, passed. Record the command output or log path in the PR/commit body |
| ❌ Fail | Ran, failed. The milestone is blocked |
| ⏭ N/A | Not applicable on this machine. Record the reason (e.g. no Android SDK) |

### 0.2 Global ground rules (apply to every milestone)

| # | Rule | How it is enforced |
|---|---|---|
| G1 | **Offline-first.** The core library (`abraxas/`) makes no network calls at runtime: no cloud APIs, no dataset downloads. | `tests/test_offline.py` monkeypatches `socket.socket.connect` to raise, then runs the full sim→fusion→eval pipeline. The browser HUD's map tiles are the only network exception (§0.3, P-10). |
| G2 | **Determinism.** Every random number comes from one `numpy.random.Generator` created by `abraxas.config.make_rng(seed)` and passed down explicitly. No `np.random.*` legacy globals, no `random` module, no `time`-seeded anything. | `tests/test_determinism.py` (same seed gives bit-identical arrays and file hashes) plus `tests/test_lint_rng.py` (AST scan that bans `np.random.seed`, `np.random.rand*`, `import random`, `default_rng()` without a seed). |
| G3 | **Honest metrics.** No hand-typed accuracy, drift or latency number appears anywhere. Every number in `docs/RESULTS.md`, `experiments/*.csv`, slides or the README comes from `abraxas/eval/` on seeded runs and carries its seed, config hash and git commit. Simulation results are always labeled **SIMULATION**. | `tests/test_report.py` regenerates `docs/RESULTS.md` and diffs it byte-for-byte against the committed copy. The report generator stamps the `SIMULATION` banner. |
| G4 | **Never snap to roads.** Map information enters only as a soft 1-D perpendicular-offset measurement with χ² gating. | `tests/test_mapmatch.py::MM-05` asserts the post-update position is **not** on the polyline when the covariance says it shouldn't be. |
| G5 | **No deep sequence models.** The ML head uses quantile gradient-boosted trees (scikit-learn), with pure-NumPy inference and optional ONNX export. | Code review; `pyproject.toml` has no torch, tensorflow or jax. |
| G6 | **Strictly causal features, no route leakage.** | `tests/test_ml.py::ML-03` (future perturbation leaves features unchanged) and `ML-05` (train/val/test route IDs and seeds are disjoint). |
| G7 | **Every blackout position carries its calibrated uncertainty.** | `FusionOutput` is a frozen dataclass whose `P_pos` field is required, and the API schema rejects a position without a covariance. |
| G8 | **Authorship.** No AI tool, assistant or vendor appears as an author, co-author, committer or contributor anywhere: no `Co-Authored-By:` trailers in commits, PRs, code comments, README or `pyproject.toml`. | `tools/git-hooks/commit-msg` rejects any message that contains `Co-Authored-By` (case-insensitive) and is enabled by `git config core.hooksPath tools/git-hooks` in Milestone 0.1. The pre-push check in §0.5 repeats it. |
| G9 | **Synthetic labels are disclosed.** Every ML and metric artifact says its training and evaluation labels came from the simulator. | The `SIMULATION` banner in reports; the "Known issues" section of each phase checkpoint. |

### 0.3 Open parameters (confirm or override before Milestone 0.1)

These are minor choices the spec doesn't pin down. Each has a recommended default. Reply "defaults OK" or list overrides by ID.

| ID | Parameter | Recommended default | Why it matters |
|---|---|---|---|
| P-01 | Python version range | `requires-python = ">=3.11,<3.14"`. The dev machine has 3.13.1. | Pinned wheels must exist for every version in range. |
| P-02 | Dependency pinning | Milestone 0.1 installs the latest compatible releases in a fresh venv, then **records the exact versions** with `pip freeze` into `pyproject.toml` (`==`) and `requirements.lock`. No version numbers are guessed in advance. | Reproducibility without inventing version numbers. |
| P-03 | Extra runtime deps beyond the spec list | `pydantic` (already pulled in by FastAPI, used for schemas), `uvicorn[standard]` (WebSocket support), `cryptography` (self-signed cert generation in pure Python; avoids needing the OpenSSL CLI on Windows). Optional extra `[onnx]`: `skl2onnx`, `onnxruntime`. Dev extras: `pytest-cov`, `ruff`, `httpx` (FastAPI TestClient). | The spec list omits them, but they are needed. |
| P-04 | Simulator rates | Truth sampled analytically at the IMU rate. IMU **100 Hz**, GNSS **1 Hz**, simulated GNSS latency 0 ms (configurable). | Matches the phone streamer's target (60–100 Hz IMU, ~1 Hz GNSS). |
| P-05 | Earth model in INS/ESKF | Flat, non-rotating local ENU tangent plane: **no Earth rate, no transport rate**, constant `g_n = [0,0,-9.80665]`. The simulator uses the same model, so the oracle is self-consistent. | Earth rate (≈7.3e-5 rad/s ≈ 15 °/h) is at or below consumer-MEMS gyro bias levels. This is documented as a limitation in `docs/MATH.md`. |
| P-06 | Meaning of the "1e-6 INS round-trip" in Phase 1 | (a) Simulator physics round-trip: integrate the **continuous** ideal IMU `f_b(t), ω_b(t)` with `scipy.integrate.solve_ivp` (DOP853, rtol=atol=1e-12) and match the analytic truth to **≤1e-6 m, ≤1e-6 m/s, ≤1e-6 rad** over 60 s. (b) The discrete `ins.py` (Phase 2) is then checked for **2nd-order convergence** (error ratio ≈4 when dt halves), because a trapezoidal integrator at 100 Hz can't reach 1e-6 m in general. | Makes the 1e-6 gate physically achievable and meaningful instead of fudged. |
| P-07 | Vehicle–phone mount prior | Nominal dash-cradle pose (screen facing the driver: `x_d = +y_b`, `y_d = −z_b`, `z_d = −x_b`) plus a seeded random perturbation of up to ±15° per axis. A config flag `mount.mode = "random_full"` gives a fully random SO(3) mount for stress tests. | Sets what `mount.py` must recover. |
| P-08 | ML target | Primary: **forward body speed** quantiles `[q10, q50, q90]`, used as a pseudo-measurement of `v_b,x`. Secondary (optional, Phase 3 stretch): along-track INS position-residual quantiles. | Speed is directly observable, well-posed, and gateable. |
| P-09 | ML model class | `sklearn.ensemble.GradientBoostingRegressor(loss="quantile")`, one model per quantile. Its trees (`tree_.children_left/right, feature, threshold, value`) export cleanly to pure-NumPy arrays. `HistGradientBoostingRegressor` is faster to train but its tree internals are private API. | Lets the NumPy fallback rely only on stable public attributes. |
| P-10 | Map tiles and Leaflet | Leaflet JS/CSS **vendored** into `abraxas/io/static/vendor/leaflet/` with its BSD-2 license. No CDN. Free OpenStreetMap tiles with a CSS dark filter and the required "© OpenStreetMap contributors" attribution. When offline, the HUD falls back to a blank dark grid, so trajectory and cone still render. Tile use stays within the OSM tile usage policy (interactive, low volume). | Keeps the offline rule true for everything except optional background tiles. |
| P-11 | Seeds, split and ablation grid | 50 seeds per scenario: **train 0–29, validation 30–39, test 40–49** (60/20/20, split by route ID **and** seed). Ablation: 5 rungs × outage lengths {30, 60, 120} s × scenarios {tunnel, underpass, parking, urban canyon, forest} × the 10 test seeds = 750 runs. | Determines `abraxas ablate` runtime. Add seeds once the runtime is measured. |
| P-12 | System-level accuracy targets | **No targets are claimed in advance.** Unit-level gates (math identities, convergence orders, χ² consistency) are hard pass/fail. System metrics (drift %, CEP95, TTR) are **measured and recorded**. If SIH judging needs target numbers, the team supplies them and they are tracked as goals, never as results. | Keeps G3 intact. |
| P-13 | C++ linear algebra | Own header-only fixed-size `Mat<R,C>` on `std::array<double>`, with **no Eigen**, built with `-ffp-contract=off` (GCC/Clang) or `/fp:precise` (MSVC). The C++ port uses the **Taylor** discretization, so parity is checked against the Python Taylor path. | Zero dependencies for the NDK, and bit-level parity is achievable. |
| P-14 | Android baseline | Kotlin, `minSdk 26` (uncalibrated accel/gyro need API 26), `compileSdk`/`targetSdk` = the latest the installed Android Studio offers (record the value). `LocationManager.GPS_PROVIDER` only, with **no Google Play Services**, to keep the app offline-first. | Uncalibrated sensors and no proprietary dependencies. |
| P-15 | Git flow | The spec asks for `git push origin main` after every verified milestone, so that is the default. Optional alternative: one branch per phase, merged to `main` at the Phase Completion Checkpoint. Phase tags: `phase-N-complete`. | Rollback anchors. |
| P-16 | Committing the playbook itself | Commit `docs/PLAYBOOK.md` as the very first commit, before Milestone 0.1, after the team approves it. | First rollback anchor. |

### 0.3a Resolved parameter decisions (2026-12-08)

The team approved the defaults with these resolutions:

| ID | Resolution |
|---|---|
| P-01 | `>=3.11,<3.14`; developed on Python 3.13.1. |
| P-02 | Exact pins recorded from the verified venv: numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, fastapi 0.165.2, uvicorn 0.56.0, pydantic 2.14.4, cryptography 51.0.1 (full set in `requirements.lock`). |
| P-03 | Accepted as proposed. |
| P-04 – P-11 | Defaults accepted. |
| P-12 | No targets claimed; all system metrics are measured. |
| P-13 | Accepted. Host C++ builds and tests run in WSL Ubuntu 22.04 (g++ 11) with CMake from pip; Android builds use the SDK CMake and NDK clang. |
| P-14 | Accepted. Android SDK installed by the team at `C:\Android\sdk` (platform 35, build-tools 35.0.0, NDK, CMake). Gradle 8.10.2 with AGP 8.7.x on JDK 17. |
| P-15 | Commits by the team identity `N1mblee`, no co-author trailers; pushed to `origin main` after the `git log -n 3` identity check. |
| P-16 | Playbook committed first. |
| **P-17 (new)** | **Android is a first-class target:** the on-device C++ port is extended beyond the original scope to include ZUPT/ZARU, adaptive NHC, online mount alignment and the quantile-tree ML speed model (inference only, trees exported from Python), so the phone runs the full dead-reckoning stack offline with its own HUD. Map matching stays Python-only (no offline map on the phone). |
| **P-18 (new)** | **Simulation strength:** in addition to the matched-model runs, the ablation includes a model-mismatch world (sensor noise parameters perturbed ±50 % from the filter's assumptions) so reported numbers are not only best-case. |

### 0.4 Environment notes (dev machine, checked 2026-12-08)

| Tool | Status on dev machine | Needed for | Action |
|---|---|---|---|
| Python | 3.13.1 ✅ | Phases 0–5 | Use a venv: `python -m venv .venv` |
| GNU make | **missing** | `Makefile` convenience | `abraxas/cli.py` is the canonical runner (`python -m abraxas <cmd>`). `Makefile` targets are thin wrappers, usable from WSL, Git-for-Windows' make (`winget install ezwinports.make`), or CI. |
| CMake + C++17 compiler | **missing** | Phase 6 | Install Visual Studio Build Tools (MSVC) + CMake, or use WSL `g++`/`cmake`. Phase 6 C++ tests are ⏭ N/A until installed. |
| Java | 26 ✅ (JDK 17 also on PATH) | Phase 6 Android | Android Studio ships its own JDK (use it for Gradle). |
| Android SDK/NDK | not checked | Phase 6 | Install via Android Studio SDK Manager. |
| Git identity | `user.name = N1mblee` | every commit | Confirm this is the identity the team wants on `tanishqgit07/abraxas-dr` commits (§0.5 check). |

### 0.5 Standard Git procedure (referenced by every Git Checkpoint)

**Never commit** (all covered by `.gitignore` from Milestone 0.1): `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, `.coverage`, `htmlcov/`, `data/` (generated sim datasets and recorded sessions), `models/` (trained `.pkl`/`.joblib`/`.onnx`), `experiments/runs/` (raw run dumps), `certs/` and any `*.pem`, `*.key`, `*.crt`, `*.p12`, `.env*`, `build/`, `cmake-build-*/`, `out/`, `android/.gradle/`, `android/**/build/`, `android/local.properties`, `*.keystore`, `*.jks`, `.idea/`, `.vscode/` (except a shared `extensions.json` if the team wants it), OS junk (`.DS_Store`, `Thumbs.db`).

**May be committed** (small, deterministic, reviewed): `docs/RESULTS.md`, `experiments/ablation.csv`, `docs/figures/*.png` produced by `abraxas report`, `tests/golden/*.csv` (Phase 6 parity fixtures, < 1 MB total), `tests/fixtures/*.json` (sample sensor payloads).

**Pre-commit routine** (every milestone):
```bash
git status                                  # only the milestone's scoped paths should be modified/untracked
python -m pytest -q                         # full suite green (not just the new tests)
python -m ruff check abraxas tests          # lint clean
git diff --cached --stat                    # after `git add`, re-check the staged set
```

**Commit message format:** Conventional Commits, team identity only. No trailers, and in particular **no `Co-Authored-By:`**.
```bash
git commit -m "feat(frames): implement SO(3) math and Bowring ENU transforms"
```

**Pre-push routine** (mandatory before every `git push`):
```bash
git log -n 3 --format='%h | author: %an <%ae> | committer: %cn <%ce>%n%B---'
#  -> verify ONLY your own git user.name / user.email appear on every listed commit
git log --format=%B origin/main..HEAD 2>/dev/null | grep -i "co-authored-by" && echo "STOP: AI/co-author trailer found" || echo "trailers clean"
git push origin main
```
On the very first push there is no `origin/main` yet: use `git log --format=%B | grep -i "co-authored-by"` instead (it must print nothing).

**Standard rollback options** (each milestone lists its exact form):

| Situation | Command | Effect |
|---|---|---|
| Committed, **not pushed**, keep the work for fixing | `git reset --soft HEAD~1` | Undo the commit, keep changes staged |
| Committed, **not pushed**, discard the work | `git reset --hard HEAD~1` | ⚠ Destroys the milestone's changes. Run `git stash` first if unsure |
| **Pushed** to shared `main` | `git revert --no-edit <milestone-commit-hash>` then `git push origin main` | New commit undoes it. Never force-push shared `main` |
| Return to a phase anchor locally | `git switch -c recovery/<name> phase-N-complete` | Inspect or rebuild from the tag without touching `main` |
| First commit in the repo, not pushed | `git update-ref -d HEAD` | Removes the only commit, keeps the files |

---

## 1. Target repository layout

```
abraxas-dr/
├── pyproject.toml              # pinned deps, console script `abraxas`
├── requirements.lock           # pip freeze from the verified venv
├── Makefile                    # thin wrappers around `python -m abraxas ...`
├── README.md
├── .gitignore
├── run_stream.py               # Phase 5 entry point (--ssl)
├── tools/git-hooks/commit-msg  # rejects Co-Authored-By trailers
├── abraxas/
│   ├── __init__.py  __main__.py  cli.py  config.py  frames.py  fusion.py
│   ├── sim/        trajectory.py  road_network.py  sensor_model.py  outage.py
│   ├── nav/        ins.py  eskf.py  constraints.py  mount.py  mapmatch.py
│   ├── ml/         features.py  model.py  train.py  gate.py
│   ├── eval/       metrics.py  ablation.py  report.py
│   ├── viz/        plot.py
│   └── io/         stream_receiver.py  server.py  certs.py
│                   static/ mobile.html  dashboard.html  vendor/leaflet/
├── tests/          test_*.py  fixtures/  golden/
├── docs/           PLAYBOOK.md  MATH.md  RESULTS.md  figures/
├── experiments/    ablation.csv  (runs/ is gitignored)
├── cpp/            include/abraxas/{types,ins,eskf}.hpp  src/jni_bridge.cpp  tests/  CMakeLists.txt
└── android/        settings.gradle.kts  app/src/main/{java/.../MainActivity.kt, SensorService.kt,
                    JniBridge.kt, ReplayManager.kt}  app/src/main/cpp -> ../../../../cpp
```

## 2. Milestone index and dependency chain

| Phase | Milestones | Exit gate |
|---|---|---|
| 0 Setup & math foundations | 0.1 Skeleton & hygiene → 0.2 Config & determinism core → 0.3 SO(3)/quaternions → 0.4 WGS-84/ENU geodesy → 0.5 MATH.md & convention lock | `test_frames.py` green, hooks active |
| 1 Ground-truth simulator | 1.1 Analytic trajectory → 1.2 Road network & routes → 1.3 Ideal IMU/GNSS → 1.4 MEMS & GNSS error models → 1.5 Outage scheduler → 1.6 Round-trip verification & dataset export | 1e-6 physics round-trip (P-06a) |
| 2 INS, ESKF, constraints | 2.1 Strapdown INS → 2.2 ESKF propagation & Jacobians → 2.3 ESKF updates, Joseph, gating → 2.4 ZUPT/ZARU → 2.5 Adaptive NHC → 2.6 Online mount alignment → 2.7 Monte-Carlo filter consistency | NEES/NIS consistent on sim |
| 3 Quantile ML | 3.1 Causal features → 3.2 Leakage-proof dataset → 3.3 Quantile GBT + NumPy/ONNX → 3.4 Training & calibration → 3.5 Uncertainty gate & ESKF pseudo-measurement | Zero leakage, monotone quantiles, measured coverage |
| 4 Map, integration, evaluation | 4.1 Soft map matching → 4.2 Fusion orchestrator & mode machine → 4.3 Metrics → 4.4 Ablation ladder → 4.5 Report & plots → 4.6 CLI & determinism | `RESULTS.md` regenerates byte-identically |
| 5 Live streaming & HUD | 5.1 Schemas & receiver core → 5.2 FastAPI server & `--ssl` → 5.3 `mobile.html` → 5.4 `dashboard.html` HUD → 5.5 Live pipeline, blackout sim, record/replay | Phone → HUD end to end on LAN |
| 6 On-device portability | 6.1 C++ types & math → 6.2 C++ INS & ESKF → 6.3 Golden-file parity → 6.4 JNI bridge → 6.5 Android scaffold → 6.6 ReplayManager & emulator CI | C++ ↔ Python parity within tolerance |

Each milestone depends on the one before it unless its `Depends On:` line says otherwise.

---
# Phase 0 — Project Setup, Git Hygiene & Mathematical Foundations

---

## Milestone 0.1 — Repository skeleton, dependency pinning & Git hygiene

**1. Milestone Name:** 0.1 Repository skeleton, dependency pinning & Git hygiene
**Depends On:** Playbook approved; open parameters P-01, P-02, P-03, P-15, P-16 confirmed.

**2. Objective:** Get an installable, testable, lint-clean, empty package with pinned dependencies, a working `abraxas` CLI stub, and Git safeguards (ignore rules plus a commit-msg hook that blocks AI co-author trailers) in place before any physics code exists.

**3. Tasks to Complete**
- [ ] `python -m venv .venv` and activate (Git Bash: `source .venv/Scripts/activate`; PowerShell: `.venv\Scripts\Activate.ps1`).
- [ ] Write `pyproject.toml` (PEP 621, build backend `setuptools>=68`): name `abraxas-dr`, `requires-python` per P-01, runtime deps `numpy scipy scikit-learn matplotlib fastapi uvicorn[standard] pydantic cryptography`, extras `dev = [pytest, pytest-cov, ruff, httpx]` and `onnx = [skl2onnx, onnxruntime]`, console script `abraxas = "abraxas.cli:main"`, `[tool.pytest.ini_options] testpaths=["tests"] addopts="-ra --strict-markers"` with markers `slow`, `integration`.
- [ ] `pip install -e ".[dev]"`, then `pip freeze --exclude-editable > requirements.lock`, and copy the resolved versions back into `pyproject.toml` as `==` pins (P-02).
- [ ] `.gitignore` covering every "never commit" path in §0.5.
- [ ] `abraxas/__init__.py` (`__version__ = "0.1.0"`), `abraxas/__main__.py` (calls `cli.main()`), `abraxas/cli.py` with `argparse` sub-commands registered as stubs: `version`, `sim`, `train`, `ablate`, `report`, `stream`. Unimplemented stubs exit with code 2 and the message `"not implemented until Milestone X.Y"`.
- [ ] Sub-package dirs with empty `__init__.py`: `sim/ nav/ ml/ eval/ viz/ io/`.
- [ ] `Makefile` targets: `install test lint sim train ablate report stream clean`, each a one-liner calling `python -m abraxas ...` or `pytest`.
- [ ] `tools/git-hooks/commit-msg` (POSIX sh, executable, LF line endings): `grep -qi 'co-authored-by' "$1" && { echo "commit-msg: Co-Authored-By trailers are not allowed in this repo"; exit 1; }; exit 0`. Then `git config core.hooksPath tools/git-hooks`.
- [ ] `.gitattributes`: `* text=auto eol=lf`, `*.png binary`, and `tools/git-hooks/* text eol=lf`.
- [ ] `README.md`: one paragraph of purpose, setup commands, and a "Results are simulation-only until stated otherwise" notice. No authorship or tool attributions.
- [ ] `tests/test_smoke.py`, `tests/test_lint_rng.py` (AST scan, initially passing on an empty package), `tests/test_offline.py` (fixture that blocks sockets; trivial body for now).

**4. Files / Modules Affected:** `pyproject.toml`, `requirements.lock`, `.gitignore`, `.gitattributes`, `Makefile`, `README.md`, `tools/git-hooks/commit-msg`, `abraxas/{__init__,__main__,cli}.py`, `abraxas/{sim,nav,ml,eval,viz,io}/__init__.py`, `tests/{test_smoke,test_lint_rng,test_offline}.py`, `tests/conftest.py`.

**5. Implementation Guidance**
- **Why setuptools + PEP 621:** standard, no extra tool (Poetry/PDM) for judges to install.
- **`tests/conftest.py`** defines a session fixture `no_network` that patches `socket.socket.connect` and `socket.create_connection` to raise `RuntimeError("network access attempted")`. `test_offline.py` and the later end-to-end tests use it.
- **`test_lint_rng.py`** walks `abraxas/**/*.py` with `ast` and fails on: `import random`, `from random import`, attribute chains `np.random.seed|rand|randn|randint|normal|uniform|choice|shuffle|permutation`, `np.random.default_rng()` with zero args, and `np.random.RandomState(` anywhere except inside `abraxas/config.py` (the one sanctioned adapter for sklearn, see 0.2).
- **Trap:** on Windows the hook must have LF endings and no BOM, or Git for Windows' sh can't run it. `.gitattributes` enforces this.
- **Trap:** `uvicorn[standard]` pulls `websockets` and `httptools`. Pin them all via `requirements.lock`.
- **Trap:** don't commit `.venv` even by accident. Check `git status` shows nothing under `.venv/`.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| SET-01 | Package imports (positive) | venv active, editable install | `python -c "import abraxas; print(abraxas.__version__)"` | Prints `0.1.0` | ⬜ Pending |
| SET-02 | CLI entry point (positive) | same | `abraxas version` and `python -m abraxas version` | Both print `0.1.0`, exit 0 | ⬜ Pending |
| SET-03 | Unimplemented command (negative) | same | `abraxas sim` | Exit code 2, message names Milestone 1.6 | ⬜ Pending |
| SET-04 | RNG lint catches violations (validation) | temp file with `np.random.seed(0)` injected via `tmp_path` | Run the scanner function on it | Scanner reports 1 violation | ⬜ Pending |
| SET-05 | RNG lint clean on package (regression) | — | `pytest tests/test_lint_rng.py` | 0 violations | ⬜ Pending |
| SET-06 | Commit hook blocks co-author trailer (negative) | hooksPath set | `git commit --allow-empty -m "x" -m "Co-Authored-By: Someone <a@b>"` | Commit rejected, message shown | ⬜ Pending |
| SET-07 | Commit hook allows normal message (positive) | hooksPath set | `git commit --allow-empty -m "chore: hook probe"` then `git reset --soft HEAD~1` | Commit accepted (then undone) | ⬜ Pending |
| SET-08 | Ignore rules (validation) | — | `mkdir -p data models certs && touch data/x.npz models/m.pkl certs/k.pem && git status --porcelain` | None of the three paths listed | ⬜ Pending |
| SET-09 | Offline guard works (offline) | fixture active | Test attempts `socket.create_connection(("example.com",80))` | Raises `RuntimeError` | ⬜ Pending |
| SET-10 | Lock reproducibility (regression) | fresh second venv | `pip install -r requirements.lock && pip install -e . --no-deps && pytest -q` | All green | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check abraxas tests
abraxas version
git config core.hooksPath            # -> tools/git-hooks
git check-ignore -v data/x.npz models/m.pkl certs/k.pem
```

**8. Milestone Completion Criteria:** SET-01…SET-10 ✅. `requirements.lock` exists, and every runtime dependency in `pyproject.toml` has an exact pin that matches it. The hook rejects co-author trailers. `git status` shows only intended files.

**9. Git Checkpoint**
```bash
git status
git add pyproject.toml requirements.lock .gitignore .gitattributes Makefile README.md tools/git-hooks/commit-msg abraxas/ tests/
git diff --cached --stat
git commit -m "chore(setup): project skeleton, pinned deps, CLI stub and git hygiene hooks"
# pre-push routine (§0.5): git log -n 3 ... ; trailer grep must print nothing
git push origin main
```
*Must NOT be committed:* `.venv/`, `data/`, `models/`, `certs/`, any probe files created by SET-08, IDE folders.

**10. Rollback / Recovery**
- Not pushed: `git reset --soft HEAD~1` (fix and re-commit), or `git reset --hard HEAD~1` to discard.
- Pushed: `git revert --no-edit <0.1-hash> && git push origin main`.
- If the hook misbehaves: `git config --unset core.hooksPath` restores default hooks; fix the script and re-enable.

---

## Milestone 0.2 — Configuration & determinism core (`config.py`)

**1. Milestone Name:** 0.2 Configuration & determinism core
**Depends On:** 0.1

**2. Objective:** One typed, immutable configuration tree and one RNG entry point, so every later module gets its parameters and randomness explicitly and every run can be reproduced from `(config, seed)`.

**3. Tasks to Complete**
- [ ] Frozen `@dataclass(frozen=True, slots=True)` sections: `SimConfig` (rates P-04, durations), `ImuNoiseConfig`, `GnssNoiseConfig`, `MountConfig` (P-07), `OutageConfig`, `EskfConfig` (initial σ, process-noise densities, χ² probability), `ConstraintConfig`, `MlConfig`, `MapMatchConfig`, `EvalConfig` (P-11), `StreamConfig`, all collected in a root `AbraxasConfig`.
- [ ] `default_config() -> AbraxasConfig`, `AbraxasConfig.to_dict()`, `from_dict()` (strict: unknown keys raise), `config_hash()` = SHA-256 of canonical JSON (`sort_keys=True, separators=(",",":")`, floats via `repr`).
- [ ] `make_rng(seed: int) -> np.random.Generator` using `np.random.Generator(np.random.PCG64(seed))`. Reject negative or non-int seeds.
- [ ] `child_rng(rng, tag: str)`: derives an independent child stream **from the parent generator** (`rng.integers(0, 2**63-1)` → new `PCG64`). It is called in a fixed order so adding a consumer later doesn't shift earlier streams unexpectedly. Document the call order.
- [ ] `sklearn_random_state(rng) -> int`: the only sanctioned bridge to scikit-learn (`int(rng.integers(0, 2**31-1))`).
- [ ] `run_metadata(cfg, seed) -> dict` holding `config_hash`, `seed`, `git_commit` (via `git rev-parse HEAD` subprocess; `"unknown"` if unavailable; local process, no network), `numpy_version`, and `label: "SIMULATION"`.
- [ ] `tests/test_config.py`.

**4. Files / Modules Affected:** `abraxas/config.py`, `tests/test_config.py`.

**5. Implementation Guidance**
- **Single Generator rule (G2):** top-level commands call `make_rng(seed)` exactly once and pass the `Generator` (or children from `child_rng`) down. Library functions take `rng: np.random.Generator` as a required keyword-only argument and never create their own.
- **Why PCG64 explicitly:** `default_rng` currently uses PCG64 too, but naming it guards against a future change of the default bit generator.
- **Units in field names:** `accel_vrw_mps2_per_rthz`, `gyro_arw_rps_per_rthz`, `bias_tau_s`, so unit mistakes show in review.
- **Trap:** a mutable default (list/dict) in a frozen dataclass breaks hashing. Use tuples or `field(default_factory=...)` with tuple conversion.
- **Trap:** float repr in the hash. `json.dumps` uses `repr` for floats in CPython 3, which is round-trip exact, so the hash is stable. Test it.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| CFG-01 | Default config builds (positive) | — | `default_config()` | All sections present, frozen | ⬜ Pending |
| CFG-02 | Immutability (negative) | CFG-01 | Assign to a field | `FrozenInstanceError` | ⬜ Pending |
| CFG-03 | Dict round-trip (validation) | — | `from_dict(to_dict(cfg)) == cfg` | True | ⬜ Pending |
| CFG-04 | Unknown key rejected (negative) | — | `from_dict({... "typo": 1})` | `ValueError` naming the key | ⬜ Pending |
| CFG-05 | Hash stability (regression) | — | Hash computed twice, and in a subprocess | Identical hex digests | ⬜ Pending |
| CFG-06 | Hash sensitivity (edge) | — | Change one float by 1 ulp (`np.nextafter`) | Hash differs | ⬜ Pending |
| CFG-07 | Same seed gives same stream (determinism) | — | `make_rng(7).normal(size=1000)` twice | `np.array_equal` True | ⬜ Pending |
| CFG-08 | Child streams independent and reproducible | — | Two children by tag order; repeat | Repeats identical; children differ from each other | ⬜ Pending |
| CFG-09 | Bad seed (negative) | — | `make_rng(-1)`, `make_rng(1.5)` | `ValueError` | ⬜ Pending |
| CFG-10 | Metadata labeled simulation (validation) | — | `run_metadata(cfg, 1)["label"]` | `"SIMULATION"` | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_config.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** CFG-01…10 ✅. The RNG lint still passes. No module other than `config.py` constructs a bit generator.

**9. Git Checkpoint**
```bash
git status
git add abraxas/config.py tests/test_config.py
git commit -m "feat(config): frozen config tree, config hashing and seeded RNG factory"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* scratch notebooks, any `config_local*.json`.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <0.2-hash> && git push origin main`.

---

## Milestone 0.3 — SO(3) & Hamilton quaternion algebra (`frames.py`, part A)

**1. Milestone Name:** 0.3 SO(3) & quaternion algebra
**Depends On:** 0.2

**2. Objective:** Exact, tested rotation primitives that every later module uses. No module re-implements rotation math.

**3. Tasks to Complete**
- [ ] `skew(v)`, `vee(S)`.
- [ ] Quaternions `[qw, qx, qy, qz]` (Hamilton): `quat_mul(p, q)`, `quat_conj`, `quat_normalize` (enforce `qw ≥ 0` canonical sign only where noted), `quat_to_dcm(q)`, `dcm_to_quat(C)` (Shepperd's method), `quat_exp(phi)` (rotation vector → unit quaternion), `quat_log(q)`, `quat_rotate(q, v)`.
- [ ] `so3_exp(phi)` (Rodrigues) and `so3_log(C)`.
- [ ] Euler helpers for **readability only** (initialization, plotting): `dcm_from_heading_pitch_roll(psi, theta, phi)` using the ENU/FRD construction in §5 below, plus its inverse.
- [ ] Constants: `C_D2B_NOMINAL` (P-07 dash-cradle mount), `G_N = np.array([0.0, 0.0, -9.80665])`.
- [ ] Vectorised versions (`..._batch`) accepting `(N,4)`/`(N,3,3)` arrays for the simulator.
- [ ] `tests/test_frames.py` (rotation part).

**4. Files / Modules Affected:** `abraxas/frames.py`, `tests/test_frames.py`.

**5. Implementation Guidance**
- **Hamilton product:** `p⊗q = [pw qw − p·q, pw q + qw p + p × q]`. The DCM of `q = q_b^n` maps body → nav: `v_n = C(q) v_b` with
  `C = [[1−2(y²+z²), 2(xy−wz), 2(xz+wy)], [2(xy+wz), 1−2(x²+z²), 2(yz−wx)], [2(xz−wy), 2(yz+wx), 1−2(x²+y²)]]`.
- **Composition right-to-left:** `C_d^n = C_b^n @ C_d^b`, `q_d^n = q_b^n ⊗ q_d^b`. Attitude propagation with body rates is a **right** multiplication: `q_{k+1} = q_k ⊗ exp(ω_b Δt)`.
- **Quaternion exponential:** `exp(φ) = [cos(‖φ‖/2), sin(‖φ‖/2)·φ/‖φ‖]`. For `‖φ‖ < 1e-8` use the Taylor form `[1 − ‖φ‖²/8, (1/2 − ‖φ‖²/48)·φ]` so there's no 0/0.
- **Rodrigues:** `C = I + sin θ/θ [φ×] + (1 − cos θ)/θ² [φ×]²` with the same small-angle Taylor fallback (`sinθ/θ ≈ 1 − θ²/6`, `(1−cosθ)/θ² ≈ 1/2 − θ²/24`).
- **`so3_log` near π:** use the quaternion path (`dcm_to_quat` → `quat_log`) to avoid the `acos` ill-conditioning at θ ≈ π.
- **Heading convention (ENU nav, FRD body):** heading ψ is measured **from North, clockwise** (navigation convention), pitch θ is nose-up positive, roll φ is right-wing-down positive. With zero roll, the body axes expressed in n are
  - forward `t = [sinψ cosθ, cosψ cosθ, sinθ]`
  - right `r = [cosψ, −sinψ, 0]`
  - down `d = t × r`.

  Then `C_b^n = [t | r | d]` (columns). Roll then rotates `r, d` about `t`: `C_b^n = [t|r|d] @ R_x(φ)`. Check: ψ=θ=φ=0 gives `t = North`, `r = East`, `d = [0,0,−1]` (down) ✓, `det = +1` ✓.
- **Trap:** quaternion sign ambiguity (`q` and `−q` are the same rotation). Compare rotations via `C` or via the angle of `q1⁻¹⊗q2`, never component-wise.
- **Trap:** renormalize after every propagation step, but **not** inside `quat_mul` (hidden renormalization masks bugs in tests).

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| FR-01 | `vee(skew(v)) == v` (positive) | seeded random v ×1000 | apply | exact equality | ⬜ Pending |
| FR-02 | DCM orthonormal, det +1 (validation) | 1000 seeded random unit q | `C Cᵀ`, `det C` | `‖CCᵀ−I‖∞ < 1e-12`, `|det−1| < 1e-12` | ⬜ Pending |
| FR-03 | quat ↔ DCM round-trip | 1000 random q, incl. near-180° | `dcm_to_quat(quat_to_dcm(q))` | same rotation (angle diff < 1e-12 rad) | ⬜ Pending |
| FR-04 | exp/log inverse incl. small angles (edge) | ‖φ‖ ∈ {0, 1e-12, 1e-8, 1e-3, 1, π−1e-6} | `quat_log(quat_exp(φ))` | `‖Δ‖ < 1e-12` (relative for large) | ⬜ Pending |
| FR-05 | Hamilton product matches DCM product (validation) | random p, q | `C(p⊗q)` vs `C(p) C(q)` | `< 1e-12` | ⬜ Pending |
| FR-06 | Composition order (regression) | `C_b^n` = 90° yaw, `C_d^b` = nominal mount | device z-axis in n | equals `C_b^n @ (C_d^b @ e_z)` and **≠** reversed order | ⬜ Pending |
| FR-07 | Heading convention (validation) | ψ = 90°, θ = φ = 0 | `C_b^n @ [1,0,0]` | `[1,0,0]` (body forward points East) | ⬜ Pending |
| FR-08 | Gravity reading at rest (integration) | level vehicle, nominal mount | `f_b = C_n^b(0 − g_n)`, `f_d = C_b^d f_b` | `f_b = [0,0,−9.80665]`, `f_d = [0,9.80665,0]` (phone upright in cradle, y up) | ⬜ Pending |
| FR-09 | Non-unit quaternion input (negative) | ‖q‖ = 2 | `quat_to_dcm` with `strict=True` | `ValueError` | ⬜ Pending |
| FR-10 | Batch equals scalar (regression) | N=500 | compare batch vs loop | bit-identical | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_frames.py -v -k "FR or rotation"
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** FR-01…10 ✅. Conventions documented in docstrings. No rotation code outside `frames.py`.

**9. Git Checkpoint**
```bash
git status
git add abraxas/frames.py tests/test_frames.py
git commit -m "feat(frames): implement SO(3) and Hamilton quaternion algebra"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* debug plots, `*.ipynb` checkpoints.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <0.3-hash> && git push origin main`.

---

## Milestone 0.4 — WGS-84 geodesy: geodetic ↔ ECEF ↔ ENU (`frames.py`, part B)

**1. Milestone Name:** 0.4 WGS-84 / Bowring / ENU transforms
**Depends On:** 0.3

**2. Objective:** Exact conversions between phone GNSS fixes (lat, lon, h) and the local ENU navigation frame, with a reusable `LocalTangentPlane` anchored at the first fix.

**3. Tasks to Complete**
- [ ] WGS-84 constants: `a = 6378137.0`, `f = 1/298.257223563`, `b = a(1−f)`, `e² = f(2−f)`, `e'² = e²/(1−e²)`.
- [ ] `geodetic_to_ecef(lat, lon, h)` (closed form).
- [ ] `ecef_to_geodetic(x, y, z)` via **Bowring** (parametric-latitude initialization), iterated to convergence (max 5 iterations, stop at Δlat < 1e-14 rad).
- [ ] `ecef_to_enu(ecef, ref_lat, ref_lon, ref_h)`, `enu_to_ecef(...)`, `R_ecef_to_enu(lat, lon)`.
- [ ] `class LocalTangentPlane(lat0, lon0, h0)` with `.to_enu(lat, lon, h)`, `.to_geodetic(e, n, u)`, `.cov_enu_to_ellipse(P2x2, k)` (returns semi-axes and orientation for the HUD cone, used again in Phase 5).
- [ ] Vectorised over arrays. Degrees at the API boundary (`*_deg` suffix), radians internally.
- [ ] Extend `tests/test_frames.py`.

**4. Files / Modules Affected:** `abraxas/frames.py`, `tests/test_frames.py`.

**5. Implementation Guidance**
- **Forward:** `N(φ) = a / sqrt(1 − e² sin²φ)`; `X = (N+h) cosφ cosλ`, `Y = (N+h) cosφ sinλ`, `Z = (N(1−e²)+h) sinφ`.
- **Bowring inverse:** `p = sqrt(X²+Y²)`, `λ = atan2(Y, X)`, initial `β = atan2(a Z, b p)`. Iterate
  `φ = atan2(Z + e'² b sin³β, p − e² a cos³β)`, then `β = atan(√(1−e²)·tanφ)` (equivalently `atan2((1−f) sinφ, cosφ)`).
  Height uses the formula that is stable at every latitude: `h = p cosφ + Z sinφ − a² / N(φ)` (**not** `p/cosφ − N`, which blows up near the poles).
- **ENU rotation:** `R = [[−sinλ, cosλ, 0], [−sinφ cosλ, −sinφ sinλ, cosφ], [cosφ cosλ, cosφ sinλ, sinφ]]`, `enu = R (ecef − ecef₀)`.
- **Covariance ellipse:** eigen-decompose the 2×2 East-North block `P = VΛVᵀ`. Semi-axes are `k·sqrt(λᵢ)`, and the orientation is `atan2(V[1,0], V[0,0])` (East = x). **2-D probability content:** the k=1 ellipse contains **39.35 %** and k=2 contains **86.47 %** (`1 − e^{−k²/2}`). The 95 % ellipse uses `k = sqrt(χ²₂(0.95)) = 2.4477`. Document this, and later label the HUD legend with the true percentages, not "68 %/95 %".
- **Trap:** the far side of the antimeridian and `lon` wrap. Normalize to (−180°, 180°].
- **Trap:** float cancellation in `ecef − ecef₀` is fine at city scale (≤ 100 km). Document the validity range.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| GEO-01 | Round-trip geodetic→ECEF→geodetic (positive) | 10 000 seeded points, lat ∈ [−89.9°, 89.9°], h ∈ [−500, 9000] m | apply both | `|Δlat|,|Δlon| < 1e-12 rad`, `|Δh| < 1e-6 m` | ⬜ Pending |
| GEO-02 | Pole and equator (edge) | lat = ±90°, 0°; lon = 0°, 180° | round-trip | no NaN; `|Δh| < 1e-6 m` | ⬜ Pending |
| GEO-03 | Known reference point (validation) | lat 0, lon 0, h 0 | forward | `[6378137, 0, 0]` exactly | ⬜ Pending |
| GEO-04 | Known reference point (validation) | lat 90°, h 0 | forward | `Z = b = 6356752.314245…` (within 1e-6 m) | ⬜ Pending |
| GEO-05 | ENU of reference is zero | ref = New Delhi approx. | `to_enu(ref)` | `[0,0,0]` within 1e-9 m | ⬜ Pending |
| GEO-06 | ENU axes directions (validation) | ref at lat 28.6°, lon 77.2° | small +lat step; small +lon step; +h | +N, +E, +U respectively | ⬜ Pending |
| GEO-07 | ENU ↔ geodetic round-trip (positive) | points within 50 km | `to_geodetic(to_enu(x))` | `|Δh| < 1e-6 m`, horizontal < 1e-6 m | ⬜ Pending |
| GEO-08 | Ellipse from covariance (validation) | `P = diag(4, 1)` | k = 1 | semi-axes (2, 1), angle 0 | ⬜ Pending |
| GEO-09 | Ellipse rotated (validation) | `P = R(30°) diag(4,1) R(30°)ᵀ` | k = 2 | semi-axes (4, 2), angle 30° (mod 180°) | ⬜ Pending |
| GEO-10 | Non-PSD covariance (negative) | `P = [[1,2],[2,1]]` | ellipse | `ValueError` | ⬜ Pending |
| GEO-11 | Ellipse probability content (validation) | 200 000 seeded Gaussian samples | fraction inside k=1, k=2 | 0.3935 ± 0.003, 0.8647 ± 0.003 | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_frames.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** GEO-01…11 ✅. Round-trip ≤ 1e-6 m everywhere tested.

**9. Git Checkpoint**
```bash
git status
git add abraxas/frames.py tests/test_frames.py
git commit -m "feat(frames): implement SO(3) math and Bowring ENU transforms"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <0.4-hash> && git push origin main`.

---

## Milestone 0.5 — `docs/MATH.md` & frame-convention lock-in

**1. Milestone Name:** 0.5 Mathematical reference & convention lock
**Depends On:** 0.4

**2. Objective:** A single written source of truth for frames, symbols, equations and noise models that code reviews check against, enforced by tests.

**3. Tasks to Complete**
- [ ] `docs/MATH.md` sections: (1) frames n/b/d with diagrams in ASCII, (2) quaternion and DCM conventions, (3) geodesy, (4) analytic trajectory (filled in Phase 1), (5) IMU and GNSS measurement models, (6) strapdown mechanization, (7) ESKF error-state model, Jacobians, discretization and reset, (8) constraints (ZUPT/ZARU/NHC), (9) map-match measurement, (10) ML pseudo-measurement and gating, (11) metric definitions, (12) assumptions and limitations (P-05 flat non-rotating Earth, no coning/sculling compensation, no lever arm).
- [ ] Symbol table with units.
- [ ] `tests/test_conventions.py`: executable versions of the doc's worked examples (FR-06/07/08 restated against the doc text), plus a check that every `abraxas/*.py` module docstring that cites "MATH.md §X" points to a section that exists.
- [ ] Phase 0 tag after verification.

**4. Files / Modules Affected:** `docs/MATH.md`, `tests/test_conventions.py`.

**5. Implementation Guidance**
- Write equations in GitHub-renderable LaTeX (`$...$`, `$$...$$`).
- Every later milestone that introduces an equation **updates MATH.md in the same commit**. Reviewers reject code whose equations aren't in MATH.md.
- References to cite (no copied text): J. Solà, *Quaternion kinematics for the error-state Kalman filter* (2017); P. D. Groves, *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems* (2nd ed.); C. F. Van Loan, *Computing integrals involving the matrix exponential* (IEEE TAC 1978); B. R. Bowring, *Transformation from spatial to geographical coordinates* (Survey Review 1976).

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| CON-01 | Doc sections exist (validation) | MATH.md written | parse headings | sections 1–12 present | ⬜ Pending |
| CON-02 | Section citations resolve (regression) | — | scan module docstrings for `MATH.md §N` | every N exists | ⬜ Pending |
| CON-03 | Worked example: device frame at rest (integration) | — | compute per doc | matches doc's stated numbers | ⬜ Pending |
| CON-04 | Gravity sign (validation) | — | `G_N[2]` | `−9.80665` | ⬜ Pending |
| CON-05 | Broken citation detected (negative) | temp module cites `§99` | run checker | failure reported | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_conventions.py tests/test_frames.py -v
python -m pytest -q --cov=abraxas --cov-report=term-missing
python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** CON-01…05 ✅. MATH.md reviewed by at least one teammate other than the author.

**9. Git Checkpoint**
```bash
git status
git add docs/MATH.md tests/test_conventions.py
git commit -m "docs(math): frame conventions, geodesy and notation reference"
# pre-push routine (§0.5)
git push origin main
git tag -a phase-0-complete -m "Phase 0 complete: setup and math foundations" && git push origin phase-0-complete
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <0.5-hash> && git push origin main`. A wrong tag: `git tag -d phase-0-complete && git push origin :refs/tags/phase-0-complete`.

---

## Phase 0 Completion Checkpoint

| Item | Content |
|---|---|
| Completed milestones | 0.1, 0.2, 0.3, 0.4, 0.5 |
| Tests passed | `python -m pytest -q` → all of SET-*, CFG-*, FR-*, GEO-*, CON-* green; `ruff check` clean; coverage of `config.py` and `frames.py` ≥ 95 % lines (measured, recorded) |
| Known issues / limitations | Flat non-rotating Earth (P-05); ENU valid for ≤ ~100 km from the anchor; `make` unavailable on the dev Windows machine (CLI is canonical) |
| Git commit / hash | `phase-0-complete` → `<hash>` |
| Overall verification | Hooks active (SET-06), ignore rules proven (SET-08), determinism primitives proven (CFG-07/08) |
| Go / No-Go for Phase 1 | **GO** only if every row above is ✅. Otherwise fix within Phase 0 |

---
# Phase 1 — Physics-Based Ground-Truth Trajectory & MEMS Sensor Simulator

Every truth signal in this phase is a closed-form function of time, so the oracle is exact and the INS/ESKF/ML can be graded against it without any external dataset.

---

## Milestone 1.1 — Analytic, C¹/C²-continuous trajectory primitives (`trajectory.py`)

**1. Milestone Name:** 1.1 Analytic trajectory kinematics
**Depends On:** Phase 0 GO

**2. Objective:** Generate exact position, velocity, acceleration, attitude and angular rate at any time `t` from a path made of lines, clothoids and arcs, a jerk-limited speed profile, and a smooth vertical profile.

**3. Tasks to Complete**
- [ ] `PathSegment` types: `Line(L)`, `Clothoid(L, κ0, κ1)` (curvature linear in s), `Arc(L, κ)`. Curvature `κ > 0` means a **right** turn (heading increases clockwise from North).
- [ ] `HorizontalPath`: chains segments, enforces heading and curvature continuity at the joints (curvature continuity is what makes lateral acceleration continuous), and exposes `pos(s), heading(s), curvature(s)`.
- [ ] `VerticalProfile`: grade `γ(s) = dU/ds` made of constant-grade pieces with raised-cosine transitions; `U(s)` closed form.
- [ ] `SpeedProfile`: list of phases `cruise(v, T)`, `change(v0→v1, T)` with raised-cosine acceleration, and `stop(T_dwell)`. Exposes closed-form `s(t), ṡ(t), s̈(t)`.
- [ ] Optional sideslip `β(t) = k_β · a_lat(t)` (config `sideslip_gain_rad_per_mps2`, default 0.002) so that NHC is *not* exactly true in turns, as on a real tyre.
- [ ] `Trajectory.truth(t) -> TruthState(p_n, v_n, a_n, q_bn, C_bn, omega_b, heading, pitch, roll, s, speed)`, vectorised over `t`.
- [ ] `tests/test_trajectory.py`.

**4. Files / Modules Affected:** `abraxas/sim/trajectory.py`, `tests/test_trajectory.py`, `docs/MATH.md` §4.

**5. Implementation Guidance**
- **Heading along the path:** `ψ(s) = ψ₀ + κ₀ s + ½ c s²` with `c = (κ₁ − κ₀)/L`. Horizontal position: `E' = sin ψ`, `N' = cos ψ`. Lines and arcs have closed forms. Clothoids use **Fresnel integrals** (`scipy.special.fresnel`) after completing the square, `ψ = ψ₀ − κ₀²/(2c) + (c/2)(s + κ₀/c)²`, with the substitution `u = sqrt(|c|/π)(s + κ₀/c)`. Handle `c < 0` by mirroring, and fall back to the arc formula when `|c| < 1e-12`.
- **Cross-check:** compare every closed form against 64-point Gauss–Legendre quadrature (`numpy.polynomial.legendre.leggauss`) per segment. They must agree to < 1e-9 m.
- **Kinematics** (horizontal arc length `s`, grade `γ`):
  `v_n = ṡ·[sinψ, cosψ, γ]`
  `a_n = s̈·[sinψ, cosψ, γ] + ṡ²·[κ cosψ, −κ sinψ, γ′]`.
- **Attitude:** forward axis = velocity direction rotated by sideslip `β` about body-down. Pitch `θ = atan(γ)`, roll 0 by default (an optional bank model can be added later). `C_b^n` comes from `frames.dcm_from_heading_pitch_roll(ψ − β, θ, 0)`.
- **Angular rate:** `[ω_b×] = C_b^nᵀ Ċ_b^n`, with `Ċ` from the analytic chain rule (`ψ̇ = κṡ − β̇`, `θ̇ = γ′ṡ/(1+γ²)`). Then `ω_b = vee(...)`. Never use finite differences in production code; use them only in tests.
- **Speed blend (jerk-limited):** for a change Δv over T, `s̈(τ) = (Δv/T)(1 − cos(2πτ/T))`, `ṡ(τ) = v₀ + (Δv/T)(τ − (T/2π) sin(2πτ/T))`, and `s(τ)` integrated in closed form. Acceleration is continuous (C²-continuous position), which exceeds the C¹ requirement and keeps the IMU free of steps.
- **Comfort limits (validation, configurable):** `|a_lat| = ṡ²|κ| ≤ 3 m/s²`, `|s̈| ≤ 3 m/s²`. The builder raises if a profile violates them.
- **Trap:** heading wrap. Keep ψ unwrapped internally and wrap only for output.
- **Trap:** at `ṡ = 0` (stops) the heading must hold its last value. The direction comes from the path, not from velocity, so there's no `atan2(0,0)`.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| TRJ-01 | Straight line, constant speed (positive) | Line 1 km, 20 m/s | `truth(t)` | `a_n = 0`, `ω_b = 0`, position linear in t (exact to 1e-9 m) | ⬜ Pending |
| TRJ-02 | Constant-radius arc (validation) | R = 100 m, v = 10 m/s | `truth(t)` | `|a_lat| = v²/R = 1.0 m/s²`, `ω_z,b = v/R = 0.1 rad/s` (FRD z-down, right turn gives positive) | ⬜ Pending |
| TRJ-03 | Clothoid closed form vs quadrature | random κ₀, κ₁, L (seeded) | compare | `< 1e-9 m` | ⬜ Pending |
| TRJ-04 | Continuity at joints (validation) | Line→Clothoid→Arc→Clothoid→Line | evaluate at `t_joint ± 1e-9` | p, v, a, C, ω continuous (jumps < 1e-6 in each) | ⬜ Pending |
| TRJ-05 | Velocity = d(position)/dt (validation) | random route | central difference h = 1e-4 s | `< 1e-6 m/s` | ⬜ Pending |
| TRJ-06 | Accel = d(velocity)/dt (validation) | same | central difference | `< 1e-5 m/s²` | ⬜ Pending |
| TRJ-07 | ω matches attitude derivative (validation) | same | `so3_log(C(t)ᵀC(t+h))/h` | `< 1e-6 rad/s` | ⬜ Pending |
| TRJ-08 | Stop and dwell (edge) | `stop(10 s)` | truth during dwell | v = a = ω = 0 exactly, heading held | ⬜ Pending |
| TRJ-09 | Comfort violation (negative) | R = 20 m at 25 m/s | build | `ValueError` naming the limit | ⬜ Pending |
| TRJ-10 | Ramp grade (edge) | 12 % grade ramp | pitch | `θ = atan(0.12)` within 1e-12 on the constant part | ⬜ Pending |
| TRJ-11 | Vectorised = scalar (regression) | 10 000 times | compare | bit-identical | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_trajectory.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** TRJ-01…11 ✅. MATH.md §4 updated with the formulas exactly as implemented.

**9. Git Checkpoint**
```bash
git status
git add abraxas/sim/trajectory.py tests/test_trajectory.py docs/MATH.md
git commit -m "feat(sim): analytic clothoid trajectory with jerk-limited speed and grade profiles"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* exploratory plots of trajectories (put them under `data/`).

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <1.1-hash> && git push origin main`.

---

## Milestone 1.2 — Road network & seeded route library (`road_network.py`)

**1. Milestone Name:** 1.2 Road network & scenario route library
**Depends On:** 1.1

**2. Objective:** Seeded, reproducible routes that cover the target scenarios (tunnel, underpass, underground parking, urban canyon, forest road), each with a route ID, tagged intervals and a map (centerline polylines including distractor roads) that is *deliberately imperfect*.

**3. Tasks to Complete**
- [ ] `Road(road_id, centerline_enu: (M,3), lane_width, n_lanes, tags)` and `RoadNetwork(roads, adjacency)`.
- [ ] `Route(route_id, trajectory, scenario, tagged_intervals: list[(s0, s1, tag)], network)`.
- [ ] Scenario templates (seeded parameter draws):
  - `tunnel`: 0.4–2.0 km straight or gentle curve, 50–80 km/h, entry and exit grade ±3 %.
  - `underpass`: 40–150 m covered section, 30–60 km/h.
  - `parking`: underground, ≤ 15 km/h, ±12 % ramps, tight turns (R 6–12 m), 2–4 stops of 5–30 s.
  - `urban_canyon`: grid with 90° turns via clothoids, traffic-light stops, 20–50 km/h.
  - `forest`: winding two-lane road (R 60–300 m), 40–70 km/h.
- [ ] Route IDs are deterministic: `f"{scenario}-{seed:05d}"`. A `route_split(route_id)` helper is reserved for Phase 3.
- [ ] Map generation: centerline sampled every 1 m from truth, then a seeded **map error** added (constant offset 0–1.5 m plus smooth lateral wander σ 0.3 m, correlation length 50 m). Add 1–3 distractor roads: a parallel road 12–30 m away, a crossing road, and for `parking` a ramp level above or below.
- [ ] `RoadNetwork.query_candidates(p_enu, radius)` (grid-bucket spatial index; no external libs).
- [ ] `tests/test_road_network.py`.

**4. Files / Modules Affected:** `abraxas/sim/road_network.py`, `tests/test_road_network.py`.

**5. Implementation Guidance**
- **Why distractors and map error:** a perfect, isolated centerline would overstate the value of map matching in the ablation (G3). The map must be "as wrong as a real OSM extract".
- **Spatial index:** uniform grid hashing of segment bounding boxes (cell 25 m). That is O(1) per query, pure NumPy/dict, deterministic iteration order (sorted keys).
- **Trap:** dict or set iteration order affecting results. Always sort candidate IDs.
- **Trap:** clothoid lengths for 90° urban turns must keep `|a_lat| ≤ 3 m/s²` at the turn speed. Pick the speed first, then compute the minimum radius.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| RN-01 | Each scenario builds (positive) | seeds 0..9 | build 5 scenarios × 10 | all valid, comfort limits satisfied | ⬜ Pending |
| RN-02 | Deterministic generation | seed 3 | build twice | identical centerlines and tags (bit-identical) | ⬜ Pending |
| RN-03 | Different seeds give different routes | seeds 3, 4 | compare | differ | ⬜ Pending |
| RN-04 | Tags cover the GNSS-denied structure (validation) | tunnel route | tagged intervals | exactly one `tunnel` interval, length within template range | ⬜ Pending |
| RN-05 | Map error is present and bounded (validation) | any route | distance truth→map centerline | mean within configured offset ± 3σ, never 0 everywhere | ⬜ Pending |
| RN-06 | Candidate query (positive) | point on route | `query_candidates(p, 20)` | contains the route road; sorted | ⬜ Pending |
| RN-07 | Query far away (edge) | point 5 km away | query | empty list | ⬜ Pending |
| RN-08 | Parallel distractor exists (validation) | urban seed | roads within 30 m laterally | ≥ 1 distractor | ⬜ Pending |
| RN-09 | Invalid scenario name (negative) | — | `build_route("moon", 1)` | `ValueError` | ⬜ Pending |
| RN-10 | Parking stops present (edge) | parking seeds | count dwell phases | 2–4 | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_road_network.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** RN-01…10 ✅. Route library documented in MATH.md §4 (templates table).

**9. Git Checkpoint**
```bash
git status
git add abraxas/sim/road_network.py tests/test_road_network.py docs/MATH.md
git commit -m "feat(sim): seeded scenario route library with imperfect road maps"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <1.2-hash> && git push origin main`.

---

## Milestone 1.3 — Ideal IMU & GNSS observation physics (`sensor_model.py`, part A)

**1. Milestone Name:** 1.3 Ideal (noise-free) sensor physics
**Depends On:** 1.2

**2. Objective:** Turn the truth into what a perfect phone IMU and GNSS receiver would report, in the **device** frame and in geodetic coordinates, as continuous functions of time.

**3. Tasks to Complete**
- [ ] `ideal_specific_force_b(t) = C_b^nᵀ (a_n − g_n)`.
- [ ] `ideal_gyro_b(t) = ω_b(t)` (flat non-rotating Earth, P-05).
- [ ] Device frame through the mount: `f_d = C_d^bᵀ f_b`, `ω_d = C_d^bᵀ ω_b` (rigid mount; lever arm neglected, as documented).
- [ ] `IdealImu(trajectory, C_d^b).sample(t_grid)` and `.at(t)` (continuous, for the Phase-1 round-trip).
- [ ] `IdealGnss(trajectory, ltp).sample(t_grid)` → `lat, lon, h, v_enu, speed, course`.
- [ ] Mount sampling `sample_mount(rng, cfg) -> C_d^b` per P-07 (nominal ⊗ seeded small rotation, or uniform random SO(3) via a normalized 4-D Gaussian quaternion).
- [ ] `tests/test_sensor_ideal.py`.

**4. Files / Modules Affected:** `abraxas/sim/sensor_model.py`, `tests/test_sensor_ideal.py`, `docs/MATH.md` §5.

**5. Implementation Guidance**
- **Sign check:** at rest and level, `f_b = [0, 0, −9.80665]` (FRD: the accelerometer feels the upward support force, and up is −z). In the nominal cradle mount, `f_d = [0, +9.80665, 0]`.
- **Uniform random rotation:** `q = normalize(rng.standard_normal(4))` is uniform on SO(3).
- **Trap:** `C_d^bᵀ` vs `C_d^b`. Measurements go from b to d, so use the transpose. FR-06/FR-08 already lock this in; reuse them.
- **Trap:** GNSS course is undefined at zero speed. Return NaN, as phones do (`coords.heading` is null when stationary).

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| SI-01 | Gravity at rest (validation) | dwell phase, nominal mount | sample | `f_d = [0, 9.80665, 0]` within 1e-12 | ⬜ Pending |
| SI-02 | Level turn specific force (validation) | arc R = 100 m, 10 m/s | `f_b` | `[0, +1.0, −9.80665]` (right turn: centripetal force to the right, +y) | ⬜ Pending |
| SI-03 | Mount invariance of norms (positive) | random mounts | `‖f_d‖` vs `‖f_b‖`, `‖ω_d‖` vs `‖ω_b‖` | equal within 1e-12 | ⬜ Pending |
| SI-04 | Uniform random mount (validation) | 20 000 seeded mounts | distribution of the rotation angle | KS test vs the SO(3) Haar angle density, p > 0.01 | ⬜ Pending |
| SI-05 | GNSS geodetic round-trip | sampled fixes | `ltp.to_enu(lat,lon,h)` vs truth | `< 1e-6 m` | ⬜ Pending |
| SI-06 | Course undefined at rest (edge) | dwell | course | NaN | ⬜ Pending |
| SI-07 | Mount perturbation bound (validation) | P-07 nominal ± 15° | 1000 seeds | every Euler perturbation within ±15° | ⬜ Pending |
| SI-08 | Continuous vs sampled consistency (regression) | — | `.at(t_k)` vs `.sample(grid)[k]` | bit-identical | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_sensor_ideal.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** SI-01…08 ✅. MATH.md §5 lists the ideal measurement equations.

**9. Git Checkpoint**
```bash
git status
git add abraxas/sim/sensor_model.py tests/test_sensor_ideal.py docs/MATH.md
git commit -m "feat(sim): ideal device-frame IMU and GNSS observation physics"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <1.3-hash> && git push origin main`.

---

## Milestone 1.4 — MEMS & GNSS error models (`sensor_model.py`, part B)

**1. Milestone Name:** 1.4 Consumer MEMS IMU and phone-GNSS error models
**Depends On:** 1.3

**2. Objective:** Add realistic, seeded and statistically verified errors: white noise, exact discrete Gauss–Markov biases, turn-on biases, scale factors, speed-dependent road vibration and engine idle vibration for the IMU; time-correlated position error, velocity noise, multipath bursts and imperfect reported-accuracy values for GNSS.

**3. Tasks to Complete**
- [ ] IMU measurement: `f̃_d = (I + S_a) f_d + b_a,ton + b_a,GM(t) + vib_d(t) + n_a`, and the same for the gyro (no vibration term on the gyro by default; small optional term).
- [ ] White noise: `σ_d = N / sqrt(Δt)` from density `N` (`accel_vrw_mps2_per_rthz`, `gyro_arw_rps_per_rthz`).
- [ ] **Exact discrete Gauss–Markov:** `b_{k+1} = φ b_k + w_k`, `φ = exp(−Δt/τ)`, `w_k ~ N(0, σ²(1 − φ²))`, `b₀ ~ N(0, σ²)` (stationary start).
- [ ] Vibration: wheel-rotation harmonics at `f_w = v/(2π r_wheel)` (r_wheel ≈ 0.3 m, first 3 harmonics, amplitude ∝ v) plus road roughness (seeded AR(2) band-pass 8–20 Hz, amplitude ∝ v), plus engine idle (25–35 Hz tone, small amplitude, present when `engine_on`, including stops). Everything is mapped into the device frame through the mount.
- [ ] GNSS error: horizontal and vertical position error = first-order GM (τ_gnss 30–60 s) + white. Velocity white noise. `urban_canyon` adds multipath bursts (seeded Poisson onsets, 2–10 m biases decaying over 5–20 s). Reported `accuracy_m = σ_true × LogNormal(0, 0.3)`, because phone accuracy estimates are themselves imperfect.
- [ ] Default numbers in `ImuNoiseConfig`/`GnssNoiseConfig` labeled in comments **"representative consumer-grade order of magnitude; replace with Allan-variance values of the team's phone (Phase 5 stretch)"**. No datasheet is claimed.
- [ ] `tests/test_sensor_noise.py` (statistical checks with fixed seeds and generous sample sizes).

**4. Files / Modules Affected:** `abraxas/sim/sensor_model.py`, `abraxas/config.py` (noise sections), `tests/test_sensor_noise.py`, `docs/MATH.md` §5.

**5. Implementation Guidance**
- **Why exact GM discretization:** the Euler form `φ ≈ 1 − Δt/τ` with `σ_w² ≈ 2σ²Δt/τ` drifts the stationary variance away from σ² over long runs. The exact form keeps `Var(b) = σ²` for any Δt.
- **Matching ESKF process noise (used in 2.2):** continuous GM driving PSD `q_c = 2σ²/τ`.
- **Allan-variance check (validation):** for pure white noise the Allan deviation at τ_avg equals `N/sqrt(τ_avg)`. Use it as a statistical test of the implementation.
- **RNG stream order:** draw from `child_rng(rng, "imu.accel")`, `"imu.gyro"`, `"imu.vib"`, `"gnss"`, `"mount"` in a fixed documented order. Adding vibration must not change the GNSS noise realization (stream isolation).
- **Honesty trap:** the ML speed model in Phase 3 learns *this* vibration–speed relationship. Results are therefore simulation-conditioned. This is recorded as a known limitation, and the coupling strength is a config knob so ablations can show sensitivity.
- **Trap:** the vibration term must be generated at the IMU rate and must not alias. Keep harmonics below Nyquist (50 Hz at 100 Hz) or drop them.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| SN-01 | White-noise std (validation) | stationary, biases off, 1e6 samples | `std(f̃ − f)` | `N/sqrt(Δt)` within ±1 % | ⬜ Pending |
| SN-02 | GM stationary variance (validation) | σ = 0.01, τ = 100 s, Δt = 0.01, 2000 independent seeds × 1 h | variance at end | σ² within ±5 % | ⬜ Pending |
| SN-03 | GM autocorrelation (validation) | long run | lag-τ autocorrelation | `e^{−1}` ± 0.05 | ⬜ Pending |
| SN-04 | Exact vs Euler GM (regression) | Δt = 1 s, τ = 2 s | stationary variance of each | exact ≈ σ²; Euler deviates (documents the reason) | ⬜ Pending |
| SN-05 | Allan deviation slope (validation) | 2 h white-noise run | slope on log-log | −0.5 ± 0.05 | ⬜ Pending |
| SN-06 | Vibration scales with speed (validation) | 10 vs 20 m/s cruise | band 8–20 Hz RMS | ratio ≈ 2 (±15 %) | ⬜ Pending |
| SN-07 | Idle vibration at stop (edge) | dwell, engine on | spectrum | peak in 25–35 Hz; zero mean | ⬜ Pending |
| SN-08 | Noise-off switch (regression) | all errors disabled | compare to ideal | bit-identical to 1.3 output | ⬜ Pending |
| SN-09 | Stream isolation (determinism) | toggle vibration on/off | GNSS noise realization | identical | ⬜ Pending |
| SN-10 | Multipath only in canyon (validation) | tunnel vs canyon routes | count bursts | 0 vs ≥ 1 (seeded) | ⬜ Pending |
| SN-11 | Negative σ or τ (negative) | config σ = −1 | build | `ValueError` | ⬜ Pending |
| SN-12 | Reported accuracy imperfect (validation) | 10 000 fixes | ratio reported/true σ | median ≈ 1, spread > 0 | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_sensor_noise.py -v -m "not slow"
python -m pytest tests/test_sensor_noise.py -v -m slow      # SN-02, SN-05 (long statistical runs)
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** SN-01…12 ✅. Default parameter values documented in MATH.md §5 with the "representative, not datasheet" note.

**9. Git Checkpoint**
```bash
git status
git add abraxas/sim/sensor_model.py abraxas/config.py tests/test_sensor_noise.py docs/MATH.md
git commit -m "feat(sim): exact Gauss-Markov MEMS biases, vibration and GNSS error models"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <1.4-hash> && git push origin main`.

---

## Milestone 1.5 — Outage scheduler (`outage.py`)

**1. Milestone Name:** 1.5 GNSS availability and outage scheduling
**Depends On:** 1.4

**2. Objective:** Produce a GNSS availability timeline per route, driven by scenario geometry (tunnel interval = denied) and by controlled injected blackouts of exact lengths for the ablation grid, including realistic re-acquisition.

**3. Tasks to Complete**
- [ ] `GnssState` enum: `AVAILABLE`, `DEGRADED`, `DENIED`, `REACQUIRING`.
- [ ] `schedule_from_tags(route)`: `tunnel`, `underpass` and `parking` (covered parts) give `DENIED`; `urban_canyon` gives `DEGRADED` (inflated σ plus multipath, seeded 1–5 s drop-outs); `forest` gives `DEGRADED` with intermittent drops.
- [ ] `inject_blackout(timeline, duration_s, rng, min_warmup_s=120, require_motion=True)`: places a blackout of **exact** duration starting at a seeded time when the vehicle is moving, after a GNSS warm-up (so the ESKF has converged biases, which the ablation needs for fairness).
- [ ] Re-acquisition model: after `DENIED`, the first fix arrives after `U(1, 5) s` (`REACQUIRING`), with accuracy inflated ×3 decaying to ×1 over 10 s.
- [ ] `apply_outage(gnss_samples, timeline) -> masked samples` (denied samples are **removed**, not NaN-filled, the way a phone emits no fix).
- [ ] `tests/test_outage.py`.

**4. Files / Modules Affected:** `abraxas/sim/outage.py`, `tests/test_outage.py`.

**5. Implementation Guidance**
- Represent the timeline as sorted, non-overlapping `(t0, t1, state)` intervals. Merging uses a sweep line with the deterministic priority `DENIED > REACQUIRING > DEGRADED > AVAILABLE`.
- Keep the truth for denied epochs in the dataset (the oracle needs it), separate from what the filter sees.
- **Trap:** an injected blackout overlapping a tagged tunnel would change the effective duration. Either forbid overlap or report the effective duration. Default: forbid, and resample the start with the same RNG stream (deterministic).

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| OUT-01 | Tunnel denies GNSS (positive) | tunnel route | schedule | `DENIED` exactly over the tunnel interval (± 1 epoch) | ⬜ Pending |
| OUT-02 | Exact injected duration (validation) | 60 s blackout | inject | `t1 − t0 = 60.000 s` | ⬜ Pending |
| OUT-03 | Warm-up respected (validation) | 100 seeds | inject | start ≥ 120 s; vehicle speed > 1 m/s at start | ⬜ Pending |
| OUT-04 | No overlap with tags (edge) | tunnel route + injection | inject | no overlap; deterministic re-draw | ⬜ Pending |
| OUT-05 | Re-acquisition delay and inflation (validation) | after DENIED | inspect first fixes | delay 1–5 s, σ ×3 → ×1 over 10 s | ⬜ Pending |
| OUT-06 | Denied fixes absent (validation) | masked samples | count during DENIED | 0 | ⬜ Pending |
| OUT-07 | Impossible request (negative) | 600 s blackout on a 300 s route | inject | `ValueError` | ⬜ Pending |
| OUT-08 | Determinism | same seed twice | compare timelines | identical | ⬜ Pending |
| OUT-09 | Intervals sorted and non-overlapping (regression) | random composite timelines | check invariants | hold | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_outage.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** OUT-01…09 ✅.

**9. Git Checkpoint**
```bash
git status
git add abraxas/sim/outage.py tests/test_outage.py
git commit -m "feat(sim): scenario-driven GNSS outage scheduler with re-acquisition model"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <1.5-hash> && git push origin main`.

---

## Milestone 1.6 — Simulator round-trip verification & dataset export (`test_sim.py`, `abraxas sim`)

**1. Milestone Name:** 1.6 Noise-free 1e-6 physics round-trip and dataset export
**Depends On:** 1.5

**2. Objective:** Prove the simulator's IMU physics is exactly consistent with its truth (P-06a), and give every later phase a single reproducible dataset format and CLI.

**3. Tasks to Complete**
- [ ] `tests/test_sim.py::SIM-01`: integrate the **continuous** ideal device IMU (rotated back to the body frame with the known true mount) with `scipy.integrate.solve_ivp(method="DOP853", rtol=1e-12, atol=1e-12)`. State is `[p(3), v(3), q(4)]` with `q̇ = ½ q ⊗ [0, ω_b]`, `v̇ = C(q) f_b + g_n`, `ṗ = v`. Integrate **segment by segment**, restarting at every path or speed-profile breakpoint (jerk is discontinuous there). Compare with the analytic truth at 1 Hz over 60 s.
- [ ] `SimDataset` (dataclass, one `.npz` + one `.json` metadata file): `t_imu, f_d, w_d, t_gnss, lat, lon, h, v_enu, acc_h, acc_v, gnss_state_timeline, truth_*`, `C_d^b_true`, `route_id`, `scenario`, `seed`, `config_hash`, `label="SIMULATION"`.
- [ ] `abraxas sim --scenario tunnel --seed 1 [--blackout 60] --out data/sim/` (CLI implemented). Writes only under the gitignored `data/`.
- [ ] `abraxas sim --batch --split all --out data/sim/` builds the whole P-11 grid, reproducibly.
- [ ] Dataset loader with schema validation (missing keys or wrong dtype raise).

**4. Files / Modules Affected:** `tests/test_sim.py`, `abraxas/sim/__init__.py` (dataset), `abraxas/cli.py` (`sim` command), `docs/MATH.md` §4–5 (round-trip description).

**5. Implementation Guidance**
- **Why this round-trip is meaningful:** it validates `f_b = Cᵀ(a − g)`, the gravity sign, the attitude/ω derivation and the mount transpose all at once. Any sign or frame error shows up as metres of drift, not 1e-6.
- **Discrete-INS convergence** (P-06b) is tested in 2.1, not here, because `ins.py` doesn't exist yet. This keeps Phase 1 free of Phase 2 dependencies.
- **Trap:** `solve_ivp` dense output across breakpoints smooths discontinuities. That is why it restarts per segment.
- **Trap:** the quaternion norm drifts in `solve_ivp`. With rtol 1e-12 over 60 s it stays below 1e-10, so normalize only when comparing, and assert the drift is small.
- **Data size:** 100 Hz × 600 s × 6 floats64 ≈ 2.9 MB per route. Use `np.savez_compressed`. Never commit the files.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| SIM-01 | Noise-free physics round-trip (validation) | each of the 5 scenarios, seed 0, 60 s, noise off | integrate ideal IMU | max `‖Δp‖ ≤ 1e-6 m`, `‖Δv‖ ≤ 1e-6 m/s`, attitude angle error `≤ 1e-6 rad` | ⬜ Pending |
| SIM-02 | Round-trip detects a frame bug (negative) | flip the gravity sign in a test double | integrate | error > 1 m (proves the test has teeth) | ⬜ Pending |
| SIM-03 | Round-trip detects a mount transpose bug (negative) | use `C_d^b` instead of its transpose | integrate | error > 1 m | ⬜ Pending |
| SIM-04 | Dataset save/load (positive) | sim run | save → load | arrays bit-identical, metadata equal | ⬜ Pending |
| SIM-05 | Schema violation (negative) | npz missing `f_d` | load | `ValueError` naming the key | ⬜ Pending |
| SIM-06 | CLI end-to-end (integration) | — | `abraxas sim --scenario parking --seed 2 --out <tmp>` | exit 0; files exist; label SIMULATION | ⬜ Pending |
| SIM-07 | Determinism across processes | — | run the CLI twice in subprocesses | identical SHA-256 of `.npz` contents (hash the arrays, not the zip container) | ⬜ Pending |
| SIM-08 | Offline (offline) | `no_network` fixture | run the batch for 2 seeds | no socket use | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_sim.py -v
abraxas sim --scenario tunnel --seed 1 --blackout 60 --out data/sim
python -m pytest -q && python -m ruff check abraxas tests
git status            # data/sim must NOT appear
```

**8. Milestone Completion Criteria:** SIM-01…08 ✅. The 1e-6 gate passes on all 5 scenarios. The measured max errors are printed and recorded in the commit body. `data/` is untracked.

**9. Git Checkpoint**
```bash
git status
git add tests/test_sim.py abraxas/sim/__init__.py abraxas/cli.py docs/MATH.md
git commit -m "test(sim): 1e-6 noise-free physics round-trip and dataset export CLI"
# pre-push routine (§0.5)
git push origin main
git tag -a phase-1-complete -m "Phase 1 complete: ground-truth simulator" && git push origin phase-1-complete
```
*Must NOT be committed:* `data/sim/**`, any `.npz`.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <1.6-hash> && git push origin main`. Back to the Phase 0 anchor for investigation: `git switch -c recovery/p1 phase-0-complete`.

---

## Phase 1 Completion Checkpoint

| Item | Content |
|---|---|
| Completed milestones | 1.1, 1.2, 1.3, 1.4, 1.5, 1.6 |
| Tests passed | `python -m pytest -q` (all) and `python -m pytest -m slow tests/test_sensor_noise.py`. Key gates: SIM-01 (1e-6), SN-02/03 (GM statistics), TRJ-04 (continuity), OUT-02 (exact durations) |
| Known issues / limitations | Flat non-rotating Earth; no lever arm; no coning/sculling; zero roll (no banking); noise parameters are representative, not a specific phone's datasheet; the vibration–speed coupling is a modeling assumption that Phase 3 ML will learn (simulation-conditioned) |
| Git commit / hash | `phase-1-complete` → `<hash>` |
| Overall verification | Dataset CLI reproducible across processes (SIM-07); offline (SIM-08) |
| Go / No-Go for Phase 2 | **GO** only if SIM-01 passes on all scenarios with recorded numbers |

---
# Phase 2 — Strapdown INS, 15-State ESKF & Kinematic Constraints

Error-state convention (fixed for the whole project): **local (body-frame) attitude error**, `q = q̂ ⊗ exp(δθ)`, `C_b^n = Ĉ (I + [δθ×])`. Error-state order: `δx = [δp(0:3), δv(3:6), δθ(6:9), δb_a(9:12), δb_g(12:15)]`. Biases are expressed in the **body** frame, after the device IMU has been rotated by the current mount estimate `Ĉ_d^b`.

---

## Milestone 2.1 — Strapdown INS mechanization (`ins.py`)

**1. Milestone Name:** 2.1 Strapdown INS (trapezoidal acceleration + quaternion exponential)
**Depends On:** Phase 1 GO

**2. Objective:** A minimal, exact-where-possible mechanization that propagates the nominal state `(p, v, q, b_a, b_g)` at the IMU rate with variable Δt, and whose numerical order is verified.

**3. Tasks to Complete**
- [ ] `NominalState` dataclass (`p_n, v_n, q_bn, b_a, b_g, t`).
- [ ] `ins_step(x, imu_k, imu_k1, dt, g_n) -> x_next` using:
  - `ω̄ = ½(ω_k + ω_{k+1}) − b_g`; `q_{k+1} = normalize(q_k ⊗ quat_exp(ω̄ Δt))`
  - `a_k = C(q_k)(f_k − b_a) + g_n`, `a_{k+1} = C(q_{k+1})(f_{k+1} − b_a) + g_n`
  - `v_{k+1} = v_k + ½(a_k + a_{k+1})Δt`; `p_{k+1} = p_k + ½(v_k + v_{k+1})Δt`
- [ ] `rotate_device_to_body(f_d, ω_d, C_d^b_hat)`.
- [ ] Δt guard: `dt <= 0` raises; `dt > dt_gap` (config, 0.1 s) is returned to the caller as a "gap" flag (the fusion layer decides what to do).
- [ ] `tests/test_ins.py`.

**4. Files / Modules Affected:** `abraxas/nav/ins.py`, `tests/test_ins.py`, `docs/MATH.md` §6.

**5. Implementation Guidance**
- **Why trapezoidal plus quaternion exponential:** the exponential map is exact for constant ω over the step. The trapezoid is second-order and cheap, which fits a phone CPU budget and ports directly to C++.
- **Coning and sculling** corrections are omitted at vehicle dynamics and 100 Hz. This is documented as a limitation with an estimate of its size, measured in INS-04 (not assumed).
- **Trap:** the order of operations matters. The attitude is propagated first, so `a_{k+1}` uses `q_{k+1}`. The C++ port (Phase 6) must do the same.
- **Trap:** never integrate the DCM directly with Euler steps. Always use the quaternion exponential, then renormalize.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| INS-01 | Stationary hold (positive) | ideal IMU at rest, level, correct biases | 600 s at 100 Hz | `‖p‖ < 1e-9 m` (rounding only) | ⬜ Pending |
| INS-02 | Constant-rate rotation exact (validation) | constant ω, zero f except gravity-consistent | 10 s | attitude error `< 1e-12 rad` | ⬜ Pending |
| INS-03 | 2nd-order convergence (validation, P-06b) | noise-free sim, 60 s, dt ∈ {0.04, 0.02, 0.01, 0.005} | 30 s error `e(dt)` = position + 30 s × velocity, dt down to 0.0025 | log-log slope of `e(dt)` within [1.8, 2.3] (revised in 2.7: single-halving ratios at the 1e-5 m level are dominated by the phase of curvature transitions relative to the step grid, not by the order) | ⬜ Pending |
| INS-04 | Absolute noise-free drift at 100 Hz (validation, measured) | each scenario, 60 s | final error | recorded in the commit body; asserted only against a loose regression bound set after the first measurement | ⬜ Pending |
| INS-05 | Bias compensation (positive) | known constant biases injected, set in the state | 60 s | matches the no-bias run within 1e-9 | ⬜ Pending |
| INS-06 | Wrong gravity sign (negative) | `g_n = +9.80665 ẑ` | 10 s at rest | vertical error ≈ ½·2g·t² (proves sensitivity) | ⬜ Pending |
| INS-07 | Bad dt (negative / edge) | dt = 0, dt = −0.01, dt = 0.5 | step | raises, raises, gap flag | ⬜ Pending |
| INS-08 | Quaternion stays unit (regression) | 1 h random motion | norm | `|‖q‖ − 1| < 1e-14` each step | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_ins.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** INS-01…08 ✅. The convergence ratios and INS-04 numbers are pasted in the commit body.

**9. Git Checkpoint**
```bash
git status
git add abraxas/nav/ins.py tests/test_ins.py docs/MATH.md
git commit -m "feat(nav): strapdown INS with trapezoidal velocity and quaternion exponential attitude"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <2.1-hash> && git push origin main`.

---

## Milestone 2.2 — ESKF propagation: error dynamics, discretization & Jacobian verification (`eskf.py` part A, `test_jacobian.py`)

**1. Milestone Name:** 2.2 ESKF error-state propagation
**Depends On:** 2.1

**2. Objective:** A covariance propagation that is mathematically correct (Jacobians verified numerically) and discretized two ways: Van Loan (reference) and 2nd-order Taylor (fast path, also used by C++).

**3. Tasks to Complete**
- [ ] Continuous error model:
  - `δṗ = δv`
  - `δv̇ = −Ĉ[f̂×]δθ − Ĉ δb_a − Ĉ n_a`
  - `δθ̇ = −[ω̂×]δθ − δb_g − n_g`
  - `δḃ_a = −δb_a/τ_a + w_a`
  - `δḃ_g = −δb_g/τ_g + w_g`

  with `f̂ = f − b̂_a` and `ω̂ = ω − b̂_g`.
- [ ] `F(x̂, f̂, ω̂)` (15×15), `G(x̂)` (15×12), `Qc = diag(N_a² I, N_g² I, (2σ_ba²/τ_a) I, (2σ_bg²/τ_g) I)`.
- [ ] `discretize_van_loan(F, G, Qc, dt)`: `A = [[−F, G Qc Gᵀ],[0, Fᵀ]]·dt`, `B = scipy.linalg.expm(A)`, `Φ = B[15:,15:]ᵀ`, `Qd = Φ @ B[:15,15:]`.
- [ ] `discretize_taylor(F, G, Qc, dt)`: `Φ = I + F dt + ½(F dt)²`, `Qd = ½(Φ G Qc Gᵀ Φᵀ + G Qc Gᵀ)·dt` (trapezoid).
- [ ] `Eskf.predict(imu_k, imu_k1, dt)`: nominal via `ins_step`, then `P = Φ P Φᵀ + Qd`, symmetrize `P = ½(P + Pᵀ)`.
- [ ] Config `eskf.discretization ∈ {"van_loan", "taylor"}`, default `"taylor"` (with Van Loan in tests and as a debug option).
- [ ] `tests/test_jacobian.py`, `tests/test_eskf.py` (propagation part).

**4. Files / Modules Affected:** `abraxas/nav/eskf.py`, `tests/test_jacobian.py`, `tests/test_eskf.py`, `docs/MATH.md` §7.

**5. Implementation Guidance**
- **Jacobian verification by finite differences** (the strongest test in the project): define the exact nonlinear error derivative `ė(x̂, δx)`, computed as the true-state derivative minus the nominal derivative mapped into error coordinates, with `x = x̂ ⊞ δx`. Then `J_fd[:,j] = (ė(+ε e_j) − ė(−ε e_j)) / (2ε)` with `ε = 1e-6`. Compare it to `F`.
- **Van Loan correctness:** it is exact for LTI over the step, so it is the reference. The Taylor version's error is O(dt³) in Φ.
- **Trap:** using `Qc` entries in the wrong units. VRW in m/s²/√Hz is squared to an m²/s³ PSD. The tests compare the predicted covariance growth against a Monte Carlo of the error model (EK-04).
- **Trap:** Φ and Qd use `f̂, ω̂` at the **start** of the step (or the average, but the choice must match the C++ port). Default: the average of k and k+1, documented.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| JAC-01 | F matches finite differences (validation) | 200 random nominal states and IMU samples (seeded) | `J_fd` vs `F` | `max|J_fd − F| < 1e-6` | ⬜ Pending |
| JAC-02 | Deliberate sign error caught (negative) | flip the sign of the `−Ĉ[f̂×]` block in a test double | compare | test fails (assert raises) | ⬜ Pending |
| JAC-03 | Van Loan vs Taylor (validation) | dt = 0.01 | compare Φ, Qd | `max|ΔΦ| ≤ 1e-5`; halving dt reduces it by a factor of 8 ± 2 (O(dt³)) | ⬜ Pending |
| JAC-04 | Van Loan for a pure integrator (validation) | `F = [[0,1],[0,0]]`, `GQGᵀ = diag(0,q)` | discretize | `Qd = q·[[dt³/3, dt²/2],[dt²/2, dt]]` exactly (1e-15) | ⬜ Pending |
| EK-01 | P stays symmetric PSD (regression) | 1 h of propagation | eigenvalues | `min λ ≥ −1e-12·max λ`, symmetric to 1e-15 | ⬜ Pending |
| EK-02 | Bias covariance steady state (validation) | GM only | long propagation | `P_bb → σ_b²` | ⬜ Pending |
| EK-03 | Position variance growth (validation) | white accel noise only | 10 s | `P_pp ≈ N_a² t³/3` (± 1 %) | ⬜ Pending |
| EK-04 | Covariance vs Monte Carlo (validation) | 500 seeded error-model runs, 30 s | sample cov vs P | each diagonal within ± 15 % | ⬜ Pending |
| EK-05 | Discretization choice is respected (regression) | config switch | predict | uses the selected method (spy) | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_jacobian.py tests/test_eskf.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** JAC-01…04 and EK-01…05 ✅. MATH.md §7 contains F, G, Qc and both discretizations.

**9. Git Checkpoint**
```bash
git status
git add abraxas/nav/eskf.py tests/test_jacobian.py tests/test_eskf.py docs/MATH.md
git commit -m "feat(eskf): 15-state error propagation with Van Loan and Taylor discretization"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <2.2-hash> && git push origin main`.

---

## Milestone 2.3 — ESKF measurement updates: Joseph form, injection/reset, χ² gating, NIS, GNSS (`eskf.py` part B, `test_gating.py`)

**1. Milestone Name:** 2.3 ESKF update machinery and GNSS aiding
**Depends On:** 2.2

**2. Objective:** One generic, numerically safe update routine that every sensor and pseudo-measurement goes through (GNSS, ZUPT, ZARU, NHC, ML, map), with gating, NIS logging and a correct error reset, plus coarse initial alignment.

**3. Tasks to Complete**
- [ ] `Eskf.update(name, z, h_fn, H, R, gate_prob=0.99, mode="normal"|"consider_biases")`:
  - `ν = z − h(x̂)`, `S = H P Hᵀ + R`, Cholesky `S = LLᵀ`, `NIS = ‖L⁻¹ν‖²`
  - gate: accept if `NIS ≤ χ²_m(gate_prob)` (`scipy.stats.chi2.ppf`, cached per m)
  - `K = P Hᵀ S⁻¹` (via `cho_solve`)
  - `consider_biases` zeroes the rows of K for `δb_a, δb_g` (used by adaptive NHC in 2.5)
  - **Joseph form:** `P = (I − KH) P (I − KH)ᵀ + K R Kᵀ`, then symmetrize
  - inject: `p += δp, v += δv, q = q ⊗ exp(δθ), b_a += δb_a, b_g += δb_g`
  - reset: `P = Γ P Γᵀ`, `Γ = blkdiag(I, I, I − ½[δθ×], I, I)`
- [ ] `NisLog`: append `(t, name, m, NIS, threshold, accepted, decision)` to a ring buffer and an optional list for evaluation.
- [ ] GNSS position update (`H = [I 0 0 0 0]`, `R = diag(σ_h², σ_h², σ_v²)` from reported accuracy with floor and inflation factors) and GNSS velocity update (`H = [0 I 0 0 0]`).
- [ ] Coarse alignment `initialize_from(gnss_fixes, imu_window)`: roll and pitch from the mean specific force (levelling) while stationary or at low acceleration; heading from GNSS course once speed > `v_align` (3 m/s); covariances from the configured initial σ.
- [ ] `tests/test_eskf.py` (update part) and `tests/test_gating.py`.

**4. Files / Modules Affected:** `abraxas/nav/eskf.py`, `tests/test_eskf.py`, `tests/test_gating.py`, `docs/MATH.md` §7.

**5. Implementation Guidance**
- **Why Joseph form:** it keeps P symmetric positive-definite for *any* gain K, including the suboptimal "consider" gain used to protect biases. The short form `(I−KH)P` does not.
- **Why reset Γ:** after injecting δθ into q, the error-state mean is zeroed in a rotated tangent space. Γ maps the covariance accordingly (Solà 2017 §7.2). Omitting it is a common silent inconsistency.
- **Gating after a long outage:** innovations are large but P has grown as well. If P is honest, the first fix passes. If it is rejected `k_reject_reset` times in a row (default 3), the fusion layer (4.2) re-initializes the position from GNSS with inflated covariance and logs it. Never accept blindly.
- **Trap:** computing `S⁻¹` explicitly. Use Cholesky everywhere. A failed Cholesky means a non-PSD S: raise with diagnostics.
- **Trap:** phone `accuracy` is a 68 % horizontal radius, not a per-axis σ. Map it as `σ_E = σ_N = accuracy/sqrt(2)·k_acc` with `k_acc` configurable, and document the assumption.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| EK-06 | Joseph equals the standard form for optimal K (validation) | random P, H, R | both forms | equal within 1e-12 | ⬜ Pending |
| EK-07 | Joseph stays PSD for suboptimal K (validation) | K scaled by 0.5, bias rows zeroed | update | P PSD; standard form fails the PSD check | ⬜ Pending |
| EK-08 | Injection and reset (validation) | δθ = 0.01 rad known | inject | `q_new = q ⊗ exp(δθ)`; `P_θθ` transformed by Γ | ⬜ Pending |
| EK-09 | GNSS-aided convergence (integration) | noise-on sim, 300 s of GNSS | run | estimated biases enter ±3σ of truth by 300 s (measured; time recorded) | ⬜ Pending |
| EK-10 | Coarse alignment (validation) | stationary 5 s, then motion | init | roll/pitch error < 1° and heading error < 5° at noise defaults (measured, recorded) | ⬜ Pending |
| EK-11 | Non-PSD S (negative) | R = −I | update | `LinAlgError` with context | ⬜ Pending |
| GAT-01 | Outlier rejected (negative) | 50 m GNSS jump with σ 3 m | update | rejected; state unchanged; log `decision="reject"` | ⬜ Pending |
| GAT-02 | Nominal fix accepted (positive) | consistent fix | update | accepted | ⬜ Pending |
| GAT-03 | χ² thresholds (validation) | m = 1, 2, 3 at 0.99 | threshold | 6.635, 9.210, 11.345 (± 1e-3) | ⬜ Pending |
| GAT-04 | NIS distribution (validation) | 5000 consistent synthetic updates, m = 3 | mean NIS; fraction > threshold | mean 3 ± 0.1; ≈ 1 % rejected (± 0.4 %) | ⬜ Pending |
| GAT-05 | Re-acquisition after a long outage (edge) | 120 s blackout, honest P | first fix | accepted (no forced reset) on default seeds; counted | ⬜ Pending |
| GAT-06 | Repeated rejection escalation (edge) | P artificially shrunk | 3 rejections | escalation flag raised for the fusion layer | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_eskf.py tests/test_gating.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** EK-06…11 and GAT-01…06 ✅. Measured EK-09/EK-10 numbers recorded.

**9. Git Checkpoint**
```bash
git status
git add abraxas/nav/eskf.py tests/test_eskf.py tests/test_gating.py docs/MATH.md
git commit -m "feat(eskf): Joseph-form updates, error reset, chi-squared gating and GNSS aiding"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <2.3-hash> && git push origin main`.

---

## Milestone 2.4 — Stationary detection with hysteresis, ZUPT & ZARU (`constraints.py` part A)

**1. Milestone Name:** 2.4 ZUPT / ZARU with hysteresis detector
**Depends On:** 2.3

**2. Objective:** Detect standstill robustly (traffic lights, parking stops) despite engine-idle vibration, and apply zero-velocity and zero-angular-rate pseudo-measurements.

**3. Tasks to Complete**
- [ ] `StationaryDetector` over a causal window `W` (0.5 s): statistics `σ_‖f‖` (std of the specific-force norm) and `μ_‖ω‖`. Enter "stationary" after `T_on` (0.3 s) with `σ_‖f‖ < s_on` **and** `μ_‖ω‖ < w_on`. Exit after `T_off` (0.1 s) with `σ_‖f‖ > s_off` **or** `μ_‖ω‖ > w_off`, where `s_off > s_on` and `w_off > w_on` (hysteresis). When GNSS is available, an optional gate `speed_gnss < 0.3 m/s`.
- [ ] ZUPT: `z = 0₃`, `h = v̂_n`, `H = [0 I 0 0 0]`, `R = σ_zupt² I` (σ_zupt = 0.02 m/s).
- [ ] ZARU: when stationary the true rate is 0, so the gyro measures only its bias: measurement `z = ω̄_m` (window mean), model `h(x) = b_g`, innovation `ν = ω̄_m − b̂_g`, `H = [0 0 0 0 I]`, `R = σ_zaru² I` (with σ_zaru ≈ the gyro white-noise σ averaged over the window).
- [ ] Thresholds calibrated **only on training routes** (Phase 3's split also applies here: never tune on test routes).
- [ ] `tests/test_constraints.py`.

**4. Files / Modules Affected:** `abraxas/nav/constraints.py`, `tests/test_constraints.py`, `docs/MATH.md` §8.

**5. Implementation Guidance**
- **Why hysteresis:** idle vibration sits near the threshold. A single threshold chatters, applying ZUPT intermittently while creeping, which corrupts velocity.
- **ZARU sign:** `ω_m = ω + b_g + n`, so with `ω = 0` the innovation is `ν = ω_m − b̂_g = δb_g + n`. Hence `H` selects `δb_g` with a **+I** block.
- **Trap:** ZUPT during slow creep (< 0.5 m/s in parking) is wrong. Report the detector's false-positive rate during creep explicitly.
- **Trap:** applying ZUPT at 100 Hz with tiny R over-weights the correlated vibration noise. Apply at 10 Hz (decimated), configurable.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| ZU-01 | Detects true stops (positive) | 20 parking/urban train routes | precision/recall vs truth `speed < 0.05` | measured and recorded; recall ≥ 0.95 used as the acceptance target (team may revise) | ⬜ Pending |
| ZU-02 | No chatter (validation) | idle-vibration stop | count enter/exit transitions per stop | exactly 1 enter, 1 exit | ⬜ Pending |
| ZU-03 | Creep rejection (edge) | 0.3–0.5 m/s creep | detector | not stationary (false-positive rate recorded) | ⬜ Pending |
| ZU-04 | ZUPT bounds velocity drift (integration) | 60 s stop, GNSS denied | `‖v̂‖` at the end | < 3σ_zupt; P_vv shrinks | ⬜ Pending |
| ZU-05 | ZARU observes the gyro bias (validation) | stop with bias 0.01 rad/s | ZARU updates | `b̂_g` within 3σ of truth; P_bgbg shrinks | ⬜ Pending |
| ZU-06 | H for ZUPT/ZARU vs finite difference (validation) | random states | `h(x̂ ⊞ δx)` | matches H within 1e-7 | ⬜ Pending |
| ZU-07 | Causality (regression) | perturb future samples | detector output at t | unchanged | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_constraints.py -v -k "ZU"
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** ZU-01…07 ✅. Thresholds stored in config and derived from training routes only (the commit body names the seeds used).

**9. Git Checkpoint**
```bash
git status
git add abraxas/nav/constraints.py abraxas/config.py tests/test_constraints.py docs/MATH.md
git commit -m "feat(nav): hysteresis stationary detector with ZUPT and ZARU updates"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <2.4-hash> && git push origin main`.

---

## Milestone 2.5 — Adaptive non-holonomic constraint with bias protection (`constraints.py` part B, `test_nhc.py`)

**1. Milestone Name:** 2.5 Adaptive NHC
**Depends On:** 2.4

**2. Objective:** Constrain lateral and vertical body velocity to near zero, relax the lateral constraint as the yaw rate grows (sideslip), and keep NHC from corrupting the IMU bias estimates during turns.

**3. Tasks to Complete**
- [ ] Measurement `h(x̂) = [v_b,y, v_b,z]` with `v_b = Ĉᵀ v̂_n`, `z = [0, 0]`.
- [ ] Jacobian: `∂v_b/∂δv = Ĉᵀ`, `∂v_b/∂δθ = [v̂_b×]`. `H` takes rows y and z of `[0, Ĉᵀ, [v̂_b×], 0, 0]`.
- [ ] Adaptive noise: `σ_lat = σ_lat0 + k_ω |ω̂_z|` (or `σ_lat0·sqrt(1 + (|ω̂_z|/ω_ref)²)`, configurable), and `σ_vert` constant.
- [ ] Bias protection: if `|ω̂_z| > ω_protect`, call `update(..., mode="consider_biases")` (bias rows of K zeroed, Joseph form keeps P valid).
- [ ] Applicability: skip when `speed < v_min` (ZUPT handles it), when the mount isn't converged (flag from 2.6), or when the detector says stationary. Apply at 10 Hz.
- [ ] `tests/test_nhc.py`.

**4. Files / Modules Affected:** `abraxas/nav/constraints.py`, `tests/test_nhc.py`, `docs/MATH.md` §8.

**5. Implementation Guidance**
- **Derivation (record in MATH.md):** `C = Ĉ(I + [δθ×])`, so `Cᵀ = (I − [δθ×])Ĉᵀ` and `v_b ≈ Ĉᵀv̂ + Ĉᵀδv − [δθ×]Ĉᵀv̂ = v̂_b + Ĉᵀδv + [v̂_b×]δθ`.
- **Why relax with |ω_z|:** tyre sideslip is roughly proportional to lateral acceleration `≈ v·ω_z`. A fixed tight NHC in turns pushes the slip into a heading error and a gyro bias. The simulator's sideslip model (1.1) makes this measurable.
- **Trap:** NHC with a mis-estimated mount yaw turns forward speed into "lateral velocity", a systematic heading pull. That is why NHC is gated on mount convergence.
- **Trap:** reversing. NHC still holds (lateral ≈ 0). Never assume `v_b,x > 0`.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| NHC-01 | H vs finite difference (validation) | random states with v ≠ 0 | compare | `< 1e-7` | ⬜ Pending |
| NHC-02 | Straight-road outage drift reduced (integration) | tunnel routes, 60 s blackout, 10 seeds | final horizontal error with NHC vs without | NHC ≤ no-NHC on the seeded set (measured, recorded) | ⬜ Pending |
| NHC-03 | Adaptive vs fixed in turns (integration) | forest routes with sideslip, 10 seeds | gyro-bias estimate error and heading error | adaptive ≤ fixed (measured, recorded; investigate if not, do not retune on test seeds) | ⬜ Pending |
| NHC-04 | Bias protection exact (validation) | `|ω_z| > ω_protect` | NHC update | `b̂_a, b̂_g` unchanged bit-for-bit; P still PSD | ⬜ Pending |
| NHC-05 | Skipped at low speed / unconverged mount (edge) | v = 0.2 m/s, or mount flag false | step | no NHC update logged | ⬜ Pending |
| NHC-06 | Reverse driving (edge) | v_b,x = −3 m/s straight | NHC | consistent NIS, no heading pull | ⬜ Pending |
| NHC-07 | σ_lat monotone in |ω_z| (validation) | sweep ω_z | σ_lat | non-decreasing | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_nhc.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** NHC-01…07 ✅. The NHC-02/03 measured numbers are in the commit body.

**9. Git Checkpoint**
```bash
git status
git add abraxas/nav/constraints.py tests/test_nhc.py docs/MATH.md
git commit -m "feat(nav): adaptive non-holonomic constraint with turn-rate relaxation and bias protection"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <2.5-hash> && git push origin main`.

---

## Milestone 2.6 — Online phone-mount alignment (`mount.py`)

**1. Milestone Name:** 2.6 Online `C_d^b` estimation
**Depends On:** 2.5

**2. Objective:** Recover the unknown seeded phone-to-vehicle rotation online from gravity (at stops) and from longitudinal acceleration correlated with GNSS speed changes, with a convergence flag the other modules can trust.

**3. Tasks to Complete**
- [ ] **Down axis:** during detector-stationary windows, accumulate the mean `f̄_d`. The body down axis expressed in d is `z_b^d = −f̄_d/‖f̄_d‖`. Average across multiple stops to suppress the road-grade error, and track its spread.
- [ ] **Forward axis:** in non-turning windows (`‖ω‖ < ω_straight`) with GNSS, project `f_d` onto the plane ⟂ `z_b^d` (horizontal part `a_h,d`) and accumulate `Σ a_h,d · a_long`, where `a_long` is the GNSS speed derivative (central difference of 1 Hz speeds, aligned in time). Then `x_b^d ∝ Σ a_h,d · a_long`, which gives the sign and direction together.
- [ ] Orthonormalize: `y_b^d = z_b^d × x_b^d`, re-orthogonalize via SVD (nearest rotation), `C_d^b = [x_b^d y_b^d z_b^d]ᵀ`, since the rows of `C_d^b` are the body axes expressed in d.
- [ ] Convergence: enough excitation `Σ a_long² > E_min`, at least one stop, and the angle change over the last 30 s below 0.5°. Expose `converged`, `angle_change_deg`, `n_stops`.
- [ ] Re-mount detection: a sudden change (> 10°) in the stationary gravity direction resets the estimator and the `converged` flag.
- [ ] `tests/test_mount.py`.

**4. Files / Modules Affected:** `abraxas/nav/mount.py`, `tests/test_mount.py`, `docs/MATH.md` §8.

**5. Implementation Guidance**
- **Why least-squares correlation rather than PCA:** PCA gives an axis but not its sign, and it is easily dominated by braking/acceleration asymmetry and lateral turns. Correlating with GNSS-derived longitudinal acceleration resolves the sign and filters out lateral content.
- **Limitation:** it needs GNSS before the first outage. If the drive starts inside a parking garage, the forward axis is unknown, NHC stays off and ML features fall back to mount-invariant ones (3.1). This is documented.
- **Trap:** a time misalignment between the GNSS speed derivative (≈ 0.5 s centered delay) and the IMU. Align the IMU window to the GNSS central-difference midpoint.
- **Trap:** grade at stops tilts `z_b^d`. Averaging over stops at different grades, and reporting the spread, mitigates it. Don't hide it.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| MNT-01 | Recovers the nominal ± 15° mount (positive) | urban routes, 10 train seeds | run to convergence | final angle error measured; acceptance target ≤ 2° (team may revise after measurement) | ⬜ Pending |
| MNT-02 | Recovers a fully random mount (edge) | `random_full`, 10 seeds | run | error measured and recorded; flag only when converged | ⬜ Pending |
| MNT-03 | Sign resolution (validation) | mount yaw = 180° | run | forward axis not flipped | ⬜ Pending |
| MNT-04 | No convergence without excitation (negative) | constant-speed straight with no stops | run | `converged == False` | ⬜ Pending |
| MNT-05 | Re-mount detection (edge) | mount changed at t = 300 s | run | reset within one stop; re-converges | ⬜ Pending |
| MNT-06 | Output is a proper rotation (validation) | any | `C Cᵀ`, det | I and +1 within 1e-12 | ⬜ Pending |
| MNT-07 | Causality (regression) | perturb the future | estimate at t | unchanged | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_mount.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** MNT-01…07 ✅. Measured angle errors recorded.

**9. Git Checkpoint**
```bash
git status
git add abraxas/nav/mount.py tests/test_mount.py docs/MATH.md
git commit -m "feat(nav): online phone mount alignment from gravity and GNSS-correlated acceleration"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <2.6-hash> && git push origin main`.

---

## Milestone 2.7 — Monte-Carlo filter consistency (NEES/NIS) on simulated outages

**1. Milestone Name:** 2.7 Filter consistency gate
**Depends On:** 2.6

**2. Objective:** Show statistically that the ESKF covariance is *calibrated*: neither overconfident nor overly pessimistic, both while GNSS-aided and during blackouts. This is the backbone of the "confidence cone" claim.

**3. Tasks to Complete**
- [ ] `tests/test_consistency.py` (marked `slow`): N = 50 seeded runs per scenario, with a 60 s blackout, using INS + ESKF + ZUPT/ZARU + NHC (no ML, no map yet).
- [ ] Average NEES over position (3-dof) and over the full 15-state, with two-sided 95 % bounds `[χ²_{dN}(0.025)/N, χ²_{dN}(0.975)/N]`.
- [ ] GNSS NIS average with the same type of bounds.
- [ ] Horizontal cone coverage: the fraction of epochs where the truth lies inside the k = 1 and k = 2 ellipses (expected 39.35 % and 86.47 %) and inside the 95 % ellipse.
- [ ] **Model-mismatch run:** simulate with noise parameters perturbed ±50 % (seeded) while the filter keeps the nominal Q, and record how consistency degrades. Real phones won't match the nominal model.
- [ ] Q tuning only on **training** seeds. Document any inflation factor in config with a justification line.

**4. Files / Modules Affected:** `tests/test_consistency.py`, `abraxas/config.py` (possible Q inflation), `docs/MATH.md` §11.

**5. Implementation Guidance**
- NEES uses the error-state definition: `e = x ⊟ x̂` (with `so3_log` for attitude), `ε = eᵀ P⁻¹ e`.
- Overconfidence (NEES above the upper bound) is the dangerous failure for a safety claim. If it happens, inflate Q, or add an under-modeled error source (e.g. scale factor) as a state or as noise, and record what was done.
- **Honesty:** consistency on matched-model simulation is a necessary, not sufficient, condition. The mismatch run documents the gap.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| CNS-01 | Position NEES aided (validation) | 50 runs × 5 scenarios | average NEES over GNSS-aided epochs | within the 95 % bounds (or the documented Q inflation that achieves it) | ⬜ Pending |
| CNS-02 | Position NEES in blackout (validation) | same | NEES during the blackout | within bounds, or the deviation is quantified and listed as a known issue | ⬜ Pending |
| CNS-03 | GNSS NIS (validation) | same | mean NIS | ≈ 3 within bounds | ⬜ Pending |
| CNS-04 | Cone coverage (validation) | same | coverage at k = 1, 2 and 95 % | 39.35 %, 86.47 %, 95 % ± the binomial CI (recorded) | ⬜ Pending |
| CNS-05 | Mismatch robustness (validation, measured) | ±50 % parameter mismatch | same metrics | recorded; no pass/fail, it feeds the known issues | ⬜ Pending |
| CNS-06 | Determinism of the MC (regression) | rerun | metrics | bit-identical | ⬜ Pending |
| CNS-07 | Train/test separation of tuning (validation) | inspect config provenance | seeds used for tuning ∩ test seeds | ∅ | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_consistency.py -v -m slow
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** CNS-01, 03, 04, 06 and 07 ✅. CNS-02 and CNS-05 are recorded with their numbers in the commit body and in the Phase 2 known issues.

**9. Git Checkpoint**
```bash
git status
git add tests/test_consistency.py abraxas/config.py docs/MATH.md
git commit -m "test(eskf): Monte-Carlo NEES/NIS consistency and confidence-cone coverage"
# pre-push routine (§0.5)
git push origin main
git tag -a phase-2-complete -m "Phase 2 complete: INS, ESKF, constraints" && git push origin phase-2-complete
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <2.7-hash> && git push origin main`. If a Q change caused regressions: `git revert` that config commit only.

---

## Phase 2 Completion Checkpoint

| Item | Content |
|---|---|
| Completed milestones | 2.1 – 2.7 |
| Tests passed | `python -m pytest -q` plus `python -m pytest -m slow tests/test_consistency.py`. Key gates: JAC-01 (Jacobians), INS-03 (2nd-order), GAT-04 (NIS), CNS-01/03/04 (calibrated covariance) |
| Known issues / limitations | No coning/sculling; flat Earth; mount alignment needs GNSS before the first outage; ZUPT may false-trigger on slow creep (rate recorded); blackout NEES and mismatch results as recorded in CNS-02/05 |
| Git commit / hash | `phase-2-complete` → `<hash>` |
| Overall verification | The filter is consistent on matched-model simulation, and the degradation under mismatch is quantified |
| Go / No-Go for Phase 3 | **GO** if JAC-01 and CNS-01/03/04 pass. A failed CNS-04 means the cone is not calibrated: **No-Go** |

---
# Phase 3 — Uncertainty-Aware Quantile ML Correction

The ML head predicts **forward vehicle speed quantiles** `[q10, q50, q90]` from strictly causal IMU windows (P-08). The ESKF then uses them as a gated, uncertainty-weighted pseudo-measurement during GNSS denial. All labels come from the simulator, and every ML result is labeled **SIMULATION**.

**Split rule (applies to everything from here on, including threshold and Q tuning):** per scenario, seeds `0–29` are **train**, `30–39` are **validation**, `40–49` are **test** (P-11, 60/20/20). Route ID = `f"{scenario}-{seed:05d}"`. Route geometry and noise both derive from the seed, so disjoint seeds mean disjoint routes *and* disjoint noise realizations.

---

## Milestone 3.1 — Strictly causal multi-scale features (`features.py`)

**1. Milestone Name:** 3.1 Causal feature extraction
**Depends On:** Phase 2 GO

**2. Objective:** A deterministic, versioned feature vector at 10 Hz, computed only from samples at or before time t, that is cheap enough for a phone and robust to an unconverged mount.

**3. Tasks to Complete**
- [ ] Windows of 0.5 s, 1 s and 2 s (50/100/200 samples at 100 Hz) that **end at** sample k inclusive. Output stride 0.1 s. No output until the longest window is full.
- [ ] Mount-invariant group (always available): for `‖f‖` and `‖ω‖`: mean, std, min, max, range. Jerk `Δ‖f‖/Δt`: std and RMS. Spectral (1 s and 2 s windows only): Hann-windowed `rfft` of the detrended `‖f‖`, band energies {0–2, 2–5, 5–10, 10–20, 20–35, 35–50} Hz normalized by window length, plus the dominant frequency and the spectral centroid.
- [ ] Body-frame group (only when `mount.converged`, otherwise NaN plus an `mount_ok` = 0 flag): mean `f_b,x` (longitudinal), mean `f_b,y` (lateral), mean `ω_b,z`, and the std of `f_b,z`.
- [ ] Context group (causal): `time_since_gnss_loss_s`, `last_gnss_speed_mps` (the last accepted fix before the loss), `zupt_active`.
- [ ] `FEATURE_VERSION` and `FEATURE_NAMES` constants. A changed list requires a bumped version, and models store the version they were trained with.
- [ ] Incremental (streaming) implementation with ring buffers, reused unchanged by the live stream in Phase 5, plus a batch wrapper for training.
- [ ] `tests/test_features.py`, which also holds the causality parts of `test_ml.py` (ML-01…03).

**4. Files / Modules Affected:** `abraxas/ml/features.py`, `tests/test_features.py`, `tests/test_ml.py`, `docs/MATH.md` §10.

**5. Implementation Guidance**
- **Why mount-invariant features first:** norms are unchanged by any rotation, so the model still works before mount convergence (an underground start, or a phone that just moved).
- **Why spectral bands:** in the simulator (and plausibly on real roads), wheel and road excitation frequency and energy scale with speed. This is the physical cue a tree model can use without a sequence model (G5).
- **Batch = stream (critical):** training features from the batch path and live features from the streaming path must be **bit-identical**. Implement the batch path *by calling* the streaming path, or test equality exhaustively.
- **Trap (look-ahead):** `np.convolve(mode="same")`, centered rolling windows, `scipy.signal.filtfilt` and global normalization over a route are all **forbidden**. Feature scaling, if any, uses statistics from the training split only, stored in the model artifact.
- **Trap:** variable Δt from the phone stream. Spectral features assume uniform sampling, so resample the window to 100 Hz by linear interpolation of the (causal) samples first, and record a `dt_jitter` feature.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| ML-01 | Feature shape and names (positive) | a 600 s sim | extract | `(n, len(FEATURE_NAMES))`, version tag present | ⬜ Pending |
| ML-02 | Known-signal spectral check (validation) | synthetic 12 Hz sine on `‖f‖` | extract | the 10–20 Hz band holds > 95 % of the energy; dominant frequency 12 ± 0.5 Hz | ⬜ Pending |
| ML-03 | **No look-ahead (causality)** | random sim | perturb every sample after index k by large noise | all features at times ≤ t_k are bit-identical | ⬜ Pending |
| ML-04 | Batch equals stream (regression) | 3 routes | batch vs incremental | bit-identical | ⬜ Pending |
| FT-01 | Mount invariance (validation) | the same drive with two different mounts | invariant group | equal within 1e-12 | ⬜ Pending |
| FT-02 | Body group gated on the mount flag (edge) | mount not converged | extract | body features NaN, `mount_ok = 0` | ⬜ Pending |
| FT-03 | Warm-up (edge) | first 1.99 s | extract | no rows emitted | ⬜ Pending |
| FT-04 | Constant input (edge) | stationary, noise off | extract | std = 0, no NaN or inf, spectral energies = 0 | ⬜ Pending |
| FT-05 | Jittered timestamps (edge) | ±3 ms jitter | extract | resampled features finite; `dt_jitter` reflects the jitter | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_features.py tests/test_ml.py -v -k "ML-0 or FT"
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** ML-01…04 and FT-01…05 ✅. The feature list is documented in MATH.md §10.

**9. Git Checkpoint**
```bash
git status
git add abraxas/ml/features.py tests/test_features.py tests/test_ml.py docs/MATH.md
git commit -m "feat(ml): strictly causal multi-scale statistical, jerk and spectral features"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <3.1-hash> && git push origin main`.

---

## Milestone 3.2 — Leakage-proof dataset builder (`train.py` part A)

**1. Milestone Name:** 3.2 Route- and seed-split dataset
**Depends On:** 3.1

**2. Objective:** Build the train/val/test feature tables from simulation so that leakage is impossible by construction and proven by tests.

**3. Tasks to Complete**
- [ ] `split_of(route_id) -> {"train","val","test"}` per the split rule. It is the *only* split function in the codebase.
- [ ] `build_dataset(split, cfg, rng)`: simulate the routes of that split only, inject training blackouts (so the context features take realistic values), extract features, and set the target `y = true forward body speed` at each feature timestamp.
- [ ] Store `X, y, route_id, seed, t, scenario, feature_version` in `data/ml/<split>.npz` (gitignored) with a manifest JSON (route list and hash).
- [ ] Assertions at build time: the route-ID sets of all three splits are pairwise disjoint, the seed sets are disjoint, and every row's `route_id` maps to its split.
- [ ] `tests/test_ml.py` leakage cases.

**4. Files / Modules Affected:** `abraxas/ml/train.py`, `tests/test_ml.py`.

**5. Implementation Guidance**
- **Why split by route and seed rather than by row:** rows from the same route are heavily autocorrelated (overlapping windows). A row-level random split inflates test scores, which is the most common ML self-deception in navigation papers.
- Use `GroupKFold(groups=route_id)` for any cross-validation within train. Never use plain `KFold` or `train_test_split`.
- **Trap:** a global feature scaler fitted on all data leaks. Fit on train only, or avoid scaling (trees don't need it). Default: no scaling.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| ML-05 | **Zero route leakage** | built splits | intersect route-ID sets pairwise | all ∅ | ⬜ Pending |
| ML-06 | **Zero seed leakage** | built splits | intersect seed sets | all ∅ | ⬜ Pending |
| ML-07 | Row→split integrity (validation) | — | `split_of(route_id[i]) == split` for every row | True | ⬜ Pending |
| ML-08 | Leak detector has teeth (negative) | inject one train route into test | build assertion | raises `LeakageError` | ⬜ Pending |
| ML-09 | CV is group-aware (validation) | GroupKFold on train | folds | no route in both the train and val part of a fold | ⬜ Pending |
| ML-10 | Dataset determinism | build twice | array hashes | identical | ⬜ Pending |
| ML-11 | Target sanity (validation) | — | `y` vs truth speed | identical; `y ≥ 0` except in reverse segments (signed speed) | ⬜ Pending |
| ML-12 | Offline build (offline) | `no_network` | build the val split | no socket use | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_ml.py -v -k "ML-05 or ML-06 or ML-07 or ML-08 or ML-09 or ML-10 or ML-11 or ML-12"
python -m abraxas train --build-only --out data/ml
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** ML-05…12 ✅.

**9. Git Checkpoint**
```bash
git status
git add abraxas/ml/train.py tests/test_ml.py
git commit -m "feat(ml): leakage-proof route/seed split dataset builder"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* `data/ml/**`.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <3.2-hash> && git push origin main`.

---

## Milestone 3.3 — Quantile GBT model with pure-NumPy inference and optional ONNX (`model.py`)

**1. Milestone Name:** 3.3 Quantile model and portable inference
**Depends On:** 3.2

**2. Objective:** A small quantile regressor whose inference runs in pure NumPy (and is portable to C++/Kotlin later) and matches scikit-learn to floating-point precision.

**3. Tasks to Complete**
- [ ] `QuantileSpeedModel(quantiles=(0.1, 0.5, 0.9))`: three `GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators, max_depth=3, learning_rate, subsample=0.8, random_state=sklearn_random_state(rng))`.
- [ ] **Non-crossing:** sort the three predictions per row (monotone rearrangement). Log the crossing rate before sorting as a diagnostic.
- [ ] `export_numpy(path)`: for each model, the init constant plus the arrays `children_left, children_right, feature, threshold, value` for every tree, plus `learning_rate`, `FEATURE_VERSION`, `FEATURE_NAMES` and the training manifest hash. Saved to `models/*.npz` (gitignored).
- [ ] `NumpyQuantileModel.load(path).predict(X)`: vectorized tree traversal (an iterative descent over all rows at once, bounded by tree depth). NaN handling must match sklearn: GradientBoostingRegressor has no native missing-value support, so impute NaN with a training-split constant stored in the artifact, and apply the same rule in both paths.
- [ ] Optional `export_onnx(path)` behind the `[onnx]` extra (`skl2onnx`). Inference via `onnxruntime` in tests only.
- [ ] Per-row inference latency measured with `time.perf_counter` and written to `experiments/latency.csv` with machine info. It is **not** part of the deterministic results (it varies run to run).
- [ ] `tests/test_model.py`.

**4. Files / Modules Affected:** `abraxas/ml/model.py`, `tests/test_model.py`, `pyproject.toml` (extra `[onnx]` already declared).

**5. Implementation Guidance**
- **Why GradientBoostingRegressor (P-09):** its `estimators_[i,0].tree_` arrays are public, stable API, so the NumPy export doesn't depend on private internals. Training cost is acceptable at this data size.
- **Init constant:** read it via `model.init_.predict(X[:1])` (a DummyRegressor quantile), stored as a float, not re-derived.
- **Trap (ONNX):** ONNX TreeEnsemble evaluates thresholds in float32. Rows within float32 rounding of a split threshold can take a different branch. Measure and report the fraction of rows that differ by more than 1e-4 m/s instead of asserting exact parity.
- **Trap:** quantile loss with `subsample < 1` uses randomness. Pass the derived `random_state` (G2) and check determinism.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| MDL-01 | NumPy = sklearn (validation) | trained on the train split | predict on val | `max|Δ| ≤ 1e-12` | ⬜ Pending |
| MDL-02 | **Quantile monotonicity** (validation) | any input, including adversarial random X | predict | `q10 ≤ q50 ≤ q90` on every row | ⬜ Pending |
| MDL-03 | Crossing diagnostic (validation) | val | pre-sort crossing rate | recorded (no threshold) | ⬜ Pending |
| MDL-04 | Feature-version mismatch (negative) | artifact v1, features v2 | load and predict | `ValueError` | ⬜ Pending |
| MDL-05 | NaN handling parity (edge) | rows with body features NaN | both paths | identical outputs | ⬜ Pending |
| MDL-06 | Training determinism | train twice with the same seed | compare exported arrays | identical | ⬜ Pending |
| MDL-07 | ONNX parity (ML/optional) | `[onnx]` installed | compare | fraction of rows > 1e-4 recorded; ⏭ N/A if the extra is absent | ⬜ Pending |
| MDL-08 | Artifact contains no training data (security) | exported npz | list keys | only model arrays and metadata | ⬜ Pending |
| MDL-09 | Latency measured (performance) | 10 000 rows | NumPy predict | p50/p95 per row written to `experiments/latency.csv` with CPU info | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_model.py -v
pip install -e ".[onnx]" && python -m pytest tests/test_model.py -v -k MDL-07   # optional
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** MDL-01…06, 08, 09 ✅. MDL-07 ✅ or ⏭ with the reason.

**9. Git Checkpoint**
```bash
git status
git add abraxas/ml/model.py tests/test_model.py
git commit -m "feat(ml): quantile gradient-boosted speed model with NumPy inference and ONNX export"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* `models/**` (`.npz`, `.pkl`, `.onnx`), `experiments/latency.csv` (machine-specific; regenerated on demand).

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <3.3-hash> && git push origin main`.

---

## Milestone 3.4 — Training pipeline, conformal calibration & honest evaluation (`train.py` part B)

**1. Milestone Name:** 3.4 Training & interval calibration
**Depends On:** 3.3

**2. Objective:** Train with model selection on validation only, calibrate the prediction interval so that `[q10, q90]` actually covers about 80 %, and evaluate once on test against simple baselines.

**3. Tasks to Complete**
- [ ] `abraxas train --seed S`: a small grid (n_estimators × learning_rate × max_depth ≤ 12 configurations) selected by validation pinball loss.
- [ ] **Conformalized quantile regression (CQR)** on the validation split: conformity scores `E_i = max(q10_i − y_i, y_i − q90_i)`, and the correction `Q̂` = the ⌈(n+1)(1−α)⌉/n empirical quantile with α = 0.2, applied as `[q10 − Q̂, q90 + Q̂]`. Store `Q̂` in the artifact. Because validation rows are autocorrelated within a route, also compute a **route-blocked** variant (one score per route, the max) and record both.
- [ ] Test-split evaluation, **run once** after selection: per-quantile pinball loss, interval coverage, median absolute error of q50, and coverage versus `time_since_gnss_loss`.
- [ ] Baselines on the same test rows: (B1) hold the last GNSS speed; (B2) ESKF free-running speed from Phase 2 (R1 rung). Report whether the model beats them, as measured.
- [ ] Write `models/speed_q.npz`, `models/speed_q.meta.json` (config hash, split manifests, selected hyperparameters, metrics, `label: SIMULATION`).

**4. Files / Modules Affected:** `abraxas/ml/train.py`, `abraxas/cli.py` (`train`), `tests/test_ml.py`, `docs/MATH.md` §10.

**5. Implementation Guidance**
- **Why CQR:** raw quantile GBTs are often under- or over-covering. CQR gives a finite-sample marginal coverage guarantee under exchangeability. Exchangeability is only approximate for time series, which is why the route-blocked variant exists. State this limitation.
- **Single-shot test evaluation:** the training command refuses to evaluate on test unless `--final` is given, and records that it was done, so nobody iterates on test metrics.
- **Trap:** the context features (`last_gnss_speed`) make early-outage prediction easy. Report metrics by outage-time bins so this doesn't flatter the long-outage performance.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| TR-01 | Selection uses val only (validation) | spy on data access | train | test arrays never loaded without `--final` | ⬜ Pending |
| TR-02 | CQR coverage on val (validation) | trained | coverage after CQR | ≥ 80 % (finite-sample guarantee on val) | ⬜ Pending |
| TR-03 | Test coverage reported (ML, measured) | `--final` | coverage on test overall and per outage bin | recorded in meta.json; no claim beyond the measured value | ⬜ Pending |
| TR-04 | Baseline comparison (ML, measured) | — | q50 MAE vs B1, B2 | recorded with paired bootstrap 95 % CI (seeded) | ⬜ Pending |
| TR-05 | Meta file completeness (validation) | — | read meta | contains config_hash, manifests, label SIMULATION, git commit | ⬜ Pending |
| TR-06 | End-to-end determinism | train twice | meta (minus timing) and arrays | identical | ⬜ Pending |
| TR-07 | Tiny-data smoke (edge) | 2 routes per split | train | completes; warns about low data | ⬜ Pending |
| TR-08 | Missing dataset (negative) | no `data/ml` | `abraxas train` | clear error suggesting `--build` | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m abraxas train --seed 0 --out models/          # selection + CQR on val
python -m abraxas train --seed 0 --out models/ --final  # one-time test evaluation
python -m pytest tests/test_ml.py -v -k "TR"
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** TR-01, 02, 05, 06, 07, 08 ✅. TR-03/04 numbers recorded in `meta.json` and summarized in the commit body (as SIMULATION).

**9. Git Checkpoint**
```bash
git status
git add abraxas/ml/train.py abraxas/cli.py tests/test_ml.py docs/MATH.md
git commit -m "feat(ml): validation-only selection, conformal interval calibration and test evaluation"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* `models/**`, `data/**`.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <3.4-hash> && git push origin main`.

---

## Milestone 3.5 — Uncertainty gate & ESKF speed pseudo-measurement (`gate.py`)

**1. Milestone Name:** 3.5 ML gating and filter integration
**Depends On:** 3.4

**2. Objective:** Feed ML speed into the ESKF only when it is trustworthy, with a variance derived from its calibrated interval, and log every accept, down-weight or reject decision.

**3. Tasks to Complete**
- [ ] Measurement: `h(x̂) = v_b,x = e₁ᵀ Ĉᵀ v̂_n`, `H = e₁ᵀ[0, Ĉᵀ, [v̂_b×], 0, 0]` (row x of the NHC Jacobian), `z = q50`.
- [ ] Variance from the calibrated interval: `σ_ml = (q90' − q10') / (2 · 1.2816)` (Gaussian equivalent), times the config `ml.r_inflation` (default 1.0, tuned on val only).
- [ ] `MlGate.decide(pred, nis, ctx) -> {"accept", "downweight", "reject"}`:
  - reject if `q90' − q10' > spread_reject` **or** `NIS > χ²₁(0.99)` **or** `feature_version` mismatch **or** NaN
  - down-weight (R × `k_dw`, default 4) if `spread > spread_dw` **or** `χ²₁(0.95) < NIS ≤ χ²₁(0.99)`
  - otherwise accept
- [ ] Apply at **1 Hz** and only in `GNSS-DENIED` (and optionally `RECOVERING`). Log `(t, q10, q50, q90, σ, NIS, decision, reason)`.
- [ ] Consistency re-check: rerun the CNS-04 cone-coverage test with ML enabled during blackouts (val seeds for tuning, test seeds for the record).
- [ ] `tests/test_ml.py` gate cases.

**4. Files / Modules Affected:** `abraxas/ml/gate.py`, `abraxas/nav/constraints.py` (shared Jacobian helper), `tests/test_ml.py`, `tests/test_consistency.py`, `docs/MATH.md` §10.

**5. Implementation Guidance**
- **Why 1 Hz:** successive predictions share overlapping windows, so their errors are correlated. Feeding them at 10 Hz as if independent shrinks P too fast (an overconfident cone). 1 Hz plus the consistency re-check is the guard.
- **Why the NIS gate on top of the spread gate:** the model can be confidently wrong on out-of-distribution input (e.g. a road surface unlike the simulator's). NIS catches disagreement with the INS/NHC state.
- **Trap:** using ML when the mount isn't converged *and* the model leans on body-frame features. Those features are NaN-imputed; the gate reads `mount_ok` and down-weights.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| GT-01 | Wide interval rejected (negative) | spread > spread_reject | decide | reject, reason "spread" | ⬜ Pending |
| GT-02 | Inconsistent prediction rejected (negative) | NIS = 20 | decide | reject, reason "nis" | ⬜ Pending |
| GT-03 | Borderline down-weighted (edge) | NIS = 5.0 (between 3.84 and 6.63) | decide | downweight; R × k_dw | ⬜ Pending |
| GT-04 | Good prediction accepted (positive) | narrow spread, NIS = 0.5 | decide | accept | ⬜ Pending |
| GT-05 | H vs finite difference (validation) | random states | compare | `< 1e-7` | ⬜ Pending |
| GT-06 | Only in DENIED mode (validation) | GNSS-aided sim | run | zero ML updates logged | ⬜ Pending |
| GT-07 | Rate limit (validation) | 60 s blackout | count updates | ≤ 61 | ⬜ Pending |
| GT-08 | Cone still calibrated with ML (validation) | test seeds, blackouts | coverage at k = 1, 2, 95 % | within binomial CI of the nominal, or the deviation recorded as a known issue → **No-Go** if overconfident | ⬜ Pending |
| GT-09 | Decision log completeness (validation) | run | every prediction has a log row | True | ⬜ Pending |
| GT-10 | Corrupted model file (negative) | truncated npz | load | clean error; fusion continues without ML and logs it | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_ml.py -v -k "GT"
python -m pytest tests/test_consistency.py -v -m slow -k ml
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** GT-01…10 ✅. GT-08 is not overconfident.

**9. Git Checkpoint**
```bash
git status
git add abraxas/ml/gate.py abraxas/nav/constraints.py tests/test_ml.py tests/test_consistency.py docs/MATH.md
git commit -m "feat(ml): uncertainty and chi-squared gate for ML speed pseudo-measurements"
# pre-push routine (§0.5)
git push origin main
git tag -a phase-3-complete -m "Phase 3 complete: quantile ML correction" && git push origin phase-3-complete
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <3.5-hash> && git push origin main`. ML can also be disabled without a revert via config `ml.enabled = false` (the R2 rung behavior).

---

## Phase 3 Completion Checkpoint

| Item | Content |
|---|---|
| Completed milestones | 3.1 – 3.5 |
| Tests passed | `python -m pytest -q` plus the `slow` ML-consistency tests. Key gates: ML-03 (causality), ML-05/06 (zero leakage), MDL-01 (NumPy parity), MDL-02 (monotonicity), GT-08 (calibrated cone with ML) |
| Known issues / limitations | **Labels are synthetic.** The model learns the simulator's vibration–speed relationship, and real-road transfer is **unverified**. Conformal coverage is only approximately valid for autocorrelated data. ONNX float32 threshold differences (MDL-07). Latency numbers are machine-specific |
| Git commit / hash | `phase-3-complete` → `<hash>` |
| Overall verification | Test-split metrics recorded once (`--final`), with baselines and CIs |
| Go / No-Go for Phase 4 | **GO** if ML-03, ML-05, ML-06, MDL-02 and GT-08 pass. Any leakage or an overconfident cone is **No-Go** |

---
# Phase 4 — Soft Map Matching, Full Pipeline Integration, Ablation & Visualization

---

## Milestone 4.1 — Soft 1-D map matching (`mapmatch.py`)

**1. Milestone Name:** 4.1 Soft centerline-offset map matching
**Depends On:** Phase 3 GO

**2. Objective:** Use the (imperfect) road map as a weak, gated, 1-D lateral measurement that shrinks cross-track uncertainty without ever snapping the position to the road.

**3. Tasks to Complete**
- [ ] Candidate search: `network.query_candidates(p̂, r_search)`, where `r_search = 3·sqrt(λ_max(P_EN)) + road_halfwidth`, so the search grows with uncertainty.
- [ ] For each candidate segment `(a, b)`: along-track parameter `u = (p̂ − a)·t̂ / ‖b − a‖` with `u ∈ [−0.05, 1.05]`, otherwise skip. Unit normal `n̂ = [t̂_N, −t̂_E]` in EN. Signed offset `d = n̂ᵀ(p̂_EN − a_EN)`.
- [ ] Heading gate: `|wrap(ψ̂ − ψ_seg)| < ψ_gate` for one-way roads; for two-way roads compare modulo π. `ψ_gate` widens with `sqrt(P_ψψ)`: `ψ_gate = ψ_gate0 + 3σ_ψ`.
- [ ] Vertical gate (multi-level parking): `|Û − U_road| < 3 m + 3σ_U`.
- [ ] Measurement: `z = 0`, `h = d`, `H = [n̂_E, n̂_N, 0 | 0…0]` (1×15), `R = σ_road² + σ_map²` with `σ_road = halfwidth/sqrt(3)` (uniform across the drivable width).
- [ ] Ambiguity rule: if ≥ 2 candidates pass the gates and the second-best Mahalanobis distance is less than `κ_amb ×` the best (default 2), **skip** the update and log "ambiguous".
- [ ] Off-road rejection: no candidate passes, or `NIS > χ²₁(0.99)` → no update, flag `off_road`.
- [ ] Rate: 1 Hz. Enabled in DENIED and RECOVERING (and optionally AIDED, off by default).
- [ ] `tests/test_mapmatch.py`.

**4. Files / Modules Affected:** `abraxas/nav/mapmatch.py`, `tests/test_mapmatch.py`, `docs/MATH.md` §9.

**5. Implementation Guidance**
- **Why 1-D soft rather than snapping (G4):** snapping erases along-track and cross-track uncertainty and can lock onto the wrong parallel road, producing confident errors. A 1-D measurement with honest `R` constrains only the cross-track direction, by an amount the covariance justifies.
- **Why the uniform-width σ:** the vehicle can be anywhere across the lanes. The variance of a uniform distribution of half-width w is `w²/3`.
- **Map error (from 1.2):** `σ_map` must reflect the configured simulator map error. Setting it to 0 would overstate the benefit and make the filter inconsistent.
- **Trap:** segment-end discontinuities (the normal jumps at polyline vertices). The `u` overlap of ±0.05 plus choosing the best candidate handles it. Test a sharp corner explicitly.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| MM-01 | Offset sign and value (validation) | eastbound road along y = 0; p̂ = (10, 2) | compute d | d = −2 if n̂ points south (`n̂ = [t̂_N, −t̂_E] = [0, −1]`), per the documented convention | ⬜ Pending |
| MM-02 | H vs finite difference (validation) | random | compare | `< 1e-9` | ⬜ Pending |
| MM-03 | Heading gate rejects a crossing road (negative) | at an intersection, vehicle heading N | candidates | the E–W road is rejected | ⬜ Pending |
| MM-04 | Parallel-road ambiguity (edge) | two parallel roads 15 m apart, large P | update | skipped, log "ambiguous" | ⬜ Pending |
| MM-05 | **No snapping** (validation) | p̂ 4 m off center, `HPHᵀ = 16`, `R = 4` | update | post-update offset = 4·R/(HPHᵀ+R) = 0.8 m (not 0); along-track unchanged at first order | ⬜ Pending |
| MM-06 | Off-road rejection (negative) | p̂ 60 m from any road | update | no update; `off_road = True` | ⬜ Pending |
| MM-07 | Multi-level parking (edge) | ramp above/below | vertical gate | only the same-level road matches | ⬜ Pending |
| MM-08 | Sharp corner continuity (edge) | 90° polyline vertex | sweep p̂ across the corner | no NaN; d continuous within tolerance | ⬜ Pending |
| MM-09 | Cross-track variance shrinks; along-track does not (validation) | straight road | update | `P_cross` decreases; `P_along` unchanged within 1e-12 | ⬜ Pending |
| MM-10 | Wrong-map robustness (integration) | map offset 5 m, σ_map set honestly | 60 s blackout run | NIS within bounds; no divergence (measured) | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_mapmatch.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** MM-01…10 ✅. MATH.md §9 updated.

**9. Git Checkpoint**
```bash
git status
git add abraxas/nav/mapmatch.py tests/test_mapmatch.py docs/MATH.md
git commit -m "feat(nav): soft 1-D centerline map matching with heading, level and ambiguity gates"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <4.1-hash> && git push origin main`. Map matching can also be turned off by config (`mapmatch.enabled = false`).

---

## Milestone 4.2 — Fusion orchestrator & navigation mode machine (`fusion.py`)

**1. Milestone Name:** 4.2 Fusion pipeline and GNSS-AIDED / GNSS-DENIED / RECOVERING modes
**Depends On:** 4.1

**2. Objective:** One event-driven pipeline, used identically by simulation replay and live streaming, that orders sensor events, runs every module behind config flags, manages the navigation mode, and always emits position together with covariance.

**3. Tasks to Complete**
- [ ] `FusionEngine(cfg, rng, model=None, network=None)` with `push_imu(t, f_d, ω_d)`, `push_gnss(t, fix)`, `pop_outputs()`.
- [ ] Event ordering: a min-heap by timestamp with a fixed tie-break `(t, type_priority, seq)`. A GNSS fix falling between two IMU samples is handled by **splitting the IMU step at t_fix** (linear interpolation of the IMU) before applying the update.
- [ ] Module flags: `use_eskf`, `use_zupt`, `use_nhc`, `use_mount`, `use_ml`, `use_map` (these define the ablation rungs in 4.4).
- [ ] Mode machine:
  - `GNSS-AIDED`: an accepted fix within the last `T_aid` (2 s)
  - `GNSS-DENIED`: no accepted fix for longer than `T_aid`
  - `RECOVERING`: fixes are back after DENIED; leave it after `N_rec` (5) consecutive accepted fixes with NIS inside the 95 % bounds **and** `σ_h < σ_rec`
- [ ] Smooth recovery: during RECOVERING, apply fixes with `R × r_rec(i)`, a factor decaying from `r0` (4) to 1 over `N_rec` fixes. The covariance stays honest, because inflating R only makes the update more conservative. The re-init escalation from GAT-06 is applied here.
- [ ] `FusionOutput` (frozen dataclass, 10 Hz): `t, lat, lon, h, p_enu, v_enu, heading, P_pos (3×3, required), ellipse_1σ, ellipse_2σ, ellipse_95, mode, b_a, b_g, mount_converged, last_gate_decisions`. The constructor raises if `P_pos` is missing or not PSD (G7).
- [ ] `tests/test_fusion.py`.

**4. Files / Modules Affected:** `abraxas/fusion.py`, `tests/test_fusion.py`, `docs/MATH.md` §7–10 (cross-references).

**5. Implementation Guidance**
- **Why event-driven:** live phone data arrives jittered and out of order (WebSocket batching). The same engine must give identical results whether events arrive in one batch or one at a time.
- **Why no output smoothing:** smoothing the displayed position would hide the true estimate and its covariance. Blending happens *inside* the filter via R scheduling, which is honest.
- **Trap:** an event arriving earlier than the last processed time (late GNSS). Policy: if it is late by less than `t_late_max` (0.2 s), apply it at the current time with R inflated by `(v·Δt_late)²`, otherwise drop it and log. Never rewind the state silently.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| FU-01 | Mode transitions (validation) | AIDED → 60 s blackout → return | run | AIDED → DENIED at +2 s → RECOVERING on the first fix → AIDED after 5 good fixes | ⬜ Pending |
| FU-02 | Covariance always present (validation) | every output | check `P_pos` | present, PSD | ⬜ Pending |
| FU-03 | Missing covariance rejected (negative) | construct `FusionOutput(P_pos=None)` | — | `ValueError` | ⬜ Pending |
| FU-04 | Batch vs streaming equivalence (regression) | the same events pushed all at once vs one by one | outputs | bit-identical | ⬜ Pending |
| FU-05 | IMU step split at a fix time (validation) | fix at a mid-sample time | compare to an analytic reference | error smaller than the no-split variant | ⬜ Pending |
| FU-06 | Late GNSS policy (edge) | fix 0.1 s late; fix 1 s late | push | applied with inflated R; dropped and logged | ⬜ Pending |
| FU-07 | Recovery is smooth (validation) | 120 s blackout | max position change per update in RECOVERING | smaller than without R scheduling (measured), with consistent NIS | ⬜ Pending |
| FU-08 | Flags disable modules (validation) | each flag off | run | zero updates of that type logged | ⬜ Pending |
| FU-09 | Equal timestamps (edge) | IMU and GNSS share t | push | deterministic order by type priority | ⬜ Pending |
| FU-10 | Offline end-to-end (offline) | `no_network` | sim → fusion | no socket use | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_fusion.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** FU-01…10 ✅.

**9. Git Checkpoint**
```bash
git status
git add abraxas/fusion.py tests/test_fusion.py docs/MATH.md
git commit -m "feat(fusion): event-driven fusion engine with navigation mode machine and smooth recovery"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <4.2-hash> && git push origin main`.

---

## Milestone 4.3 — Evaluation metrics (`eval/metrics.py`)

**1. Milestone Name:** 4.3 Metric definitions and implementation
**Depends On:** 4.2

**2. Objective:** Exactly defined, hand-verified metrics. Every reported number comes from here.

**3. Tasks to Complete**
- [ ] `horizontal_error`, `error_3d` per epoch (truth interpolated to the output times; no alignment, because estimate and truth share the ENU frame. State this in the docstring).
- [ ] `ate(e3d)` = RMS of the 3-D error over the evaluation window. `rmse_2d`, `rmse_3d`.
- [ ] `cep(e_h, 50)`, `cep(e_h, 95)` = empirical percentiles (`np.percentile(..., method="linear")`).
- [ ] `drift_pct` = `e_h(t_outage_end) / distance_travelled_during_outage × 100` (distance from the truth path length).
- [ ] `heading_rmse_deg` with angle wrapping.
- [ ] `ttr_s` = time from the first GNSS fix after an outage until `e_h ≤ ttr_threshold_m` (5 m) **and** mode == AIDED, both held for ≥ 5 s. Returns NaN if never reached, counted separately.
- [ ] `nis_stats(log, type)` = mean NIS and the fraction inside the two-sided 95 % χ² interval.
- [ ] `cone_coverage(e_EN, P_EN, k)` = the fraction of epochs with `eᵀP⁻¹e ≤ k²` (k = 1, 2) and `≤ χ²₂(0.95)`.
- [ ] `bootstrap_ci(values, rng, n=2000, paired_with=None)` = a seeded percentile bootstrap (paired when comparing rungs).
- [ ] `tests/test_metrics.py`.

**4. Files / Modules Affected:** `abraxas/eval/metrics.py`, `tests/test_metrics.py`, `docs/MATH.md` §11.

**5. Implementation Guidance**
- **Window conventions:** the outage metrics (drift %, CEP during outage) use `[t_outage_start, t_outage_end]`. The whole-route metrics (ATE) use everything after initial alignment. Each metric's window is written into the CSV column name (e.g. `cep95_outage_m`).
- **Trap:** heading error near ±180°: `wrap(Δψ) = (Δψ + π) mod 2π − π`.
- **Trap:** drift % for near-zero distance (a stopped vehicle in the outage) is undefined. Return NaN and report the count rather than dividing by a tiny number.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| MET-01 | ATE on a known error (validation) | constant 3-4-0 m error | ate | 5.0 exactly | ⬜ Pending |
| MET-02 | CEP percentiles (validation) | e_h = 1..100 | cep50, cep95 | 50.5, 95.05 (linear method) | ⬜ Pending |
| MET-03 | Drift % (validation) | 1000 m travelled, 12 m error at end | drift | 1.2 | ⬜ Pending |
| MET-04 | Drift % with zero distance (edge) | stopped | drift | NaN; counted | ⬜ Pending |
| MET-05 | Heading wrap (edge) | est 179°, truth −179° | error | 2°, not 358° | ⬜ Pending |
| MET-06 | TTR (validation) | synthetic error decaying below 5 m at t = 7 s and staying | ttr | 7.0 (± one epoch) | ⬜ Pending |
| MET-07 | TTR never reached (edge) | error stays at 20 m | ttr | NaN | ⬜ Pending |
| MET-08 | Cone coverage of a perfect Gaussian (validation) | 100 000 seeded samples drawn from P | coverage | 0.3935 / 0.8647 / 0.95 ± 0.005 | ⬜ Pending |
| MET-09 | NIS stats (validation) | χ²₃ samples | mean, inside-fraction | 3 ± 0.05; 0.95 ± 0.005 | ⬜ Pending |
| MET-10 | Bootstrap determinism (regression) | same seed | CI | identical | ⬜ Pending |
| MET-11 | Shape mismatch (negative) | truth and estimate lengths differ | any metric | `ValueError` | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_metrics.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** MET-01…11 ✅. MATH.md §11 contains every definition verbatim.

**9. Git Checkpoint**
```bash
git status
git add abraxas/eval/metrics.py tests/test_metrics.py docs/MATH.md
git commit -m "feat(eval): ATE, RMSE, CEP, drift, heading, TTR, NIS and cone-coverage metrics"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <4.3-hash> && git push origin main`.

---

## Milestone 4.4 — Five-rung ablation ladder (`eval/ablation.py`)

**1. Milestone Name:** 4.4 Ablation ladder over the test split
**Depends On:** 4.3

**2. Objective:** Measure, on identical seeded test routes and outages, how much each component contributes, with paired confidence intervals.

**3. Tasks to Complete**
- [ ] Rungs (cumulative):
  - **R0** Pure strapdown INS: coarse-aligned at the outage start, biases not estimated (raw MEMS drift)
  - **R1** ESKF + GNSS before the outage (biases estimated), free propagation during the outage
  - **R2** R1 + ZUPT/ZARU + adaptive NHC + online mount
  - **R3** R2 + gated ML speed pseudo-measurement
  - **R4** R3 + soft map matching
- [ ] Grid per P-11: rungs × scenarios × outage lengths {30, 60, 120} s × test seeds 40–49. Each job is a pure function `(rung, scenario, outage_s, seed) → metrics row`.
- [ ] Optional parallelism with `ProcessPoolExecutor`. Results are sorted by `(rung, scenario, outage_s, seed)` before writing, so the output is identical for any worker count.
- [ ] Write `experiments/ablation.csv` (one row per job) with all metric columns, plus `n_ml_accept/downweight/reject`, `n_map_accept/ambiguous/offroad`, `route_id, config_hash, git_commit, label=SIMULATION`.
- [ ] Aggregation in `experiments/ablation_summary.csv`: per rung × scenario × outage, the median and mean plus a 95 % bootstrap CI, and **paired** differences R(k) − R(k−1) with CIs.
- [ ] `abraxas ablate [--workers N] [--quick]`, where `--quick` = 1 scenario × 1 outage × 2 seeds for CI and tests.
- [ ] `tests/test_ablation.py`.

**4. Files / Modules Affected:** `abraxas/eval/ablation.py`, `abraxas/cli.py` (`ablate`), `tests/test_ablation.py`, `experiments/ablation.csv`, `experiments/ablation_summary.csv`.

**5. Implementation Guidance**
- **Fairness:** every rung sees the *same* simulated sensor stream for a given `(scenario, seed, outage)`. Simulate once and feed it to all rungs, which also cuts runtime.
- **Claims rule:** a component "improves" a metric only if the paired CI of the difference excludes 0. Otherwise the report says "no significant difference measured". The report generator writes this automatically, so nobody types it.
- **Trap:** the ML model must be trained on train seeds only (3.4), and `abraxas ablate` refuses to run if the model meta's split manifest overlaps the test seeds.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| ABL-01 | Quick ladder runs (integration) | trained model | `abraxas ablate --quick` | 5 rungs × 2 seeds rows; exit 0 | ⬜ Pending |
| ABL-02 | Same input stream across rungs (validation) | spy on the sim | hash the sensor arrays per job | identical across rungs | ⬜ Pending |
| ABL-03 | Worker-count invariance (determinism) | `--workers 1` vs `--workers 4` | diff the CSVs | byte-identical | ⬜ Pending |
| ABL-04 | Leakage guard (negative) | a model meta listing test seeds | ablate | refuses with `LeakageError` | ⬜ Pending |
| ABL-05 | Rung flags correct (validation) | R0 | update counts | zero ESKF/constraint/ML/map updates | ⬜ Pending |
| ABL-06 | Paired CI logic (validation) | synthetic rows with a known difference | summary | the CI excludes 0 when it should and includes 0 for no difference | ⬜ Pending |
| ABL-07 | CSV schema (validation) | output | columns | match the documented schema; label column all `SIMULATION` | ⬜ Pending |
| ABL-08 | Missing model (negative) | no `models/` | ablate R3 | clear error; R0–R2 can still run with `--rungs 0,1,2` | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m abraxas ablate --quick
python -m pytest tests/test_ablation.py -v
python -m abraxas ablate --workers 4          # full grid (record runtime in the commit body)
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** ABL-01…08 ✅. The full-grid CSVs are generated by the CLI and not edited.

**9. Git Checkpoint**
```bash
git status
git add abraxas/eval/ablation.py abraxas/cli.py tests/test_ablation.py experiments/ablation.csv experiments/ablation_summary.csv
git commit -m "feat(eval): five-rung ablation ladder with paired bootstrap confidence intervals"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* `experiments/runs/**` (raw per-job dumps), `models/**`.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <4.4-hash> && git push origin main`. To regenerate the CSVs from code: `python -m abraxas ablate --workers 4`.

---

## Milestone 4.5 — Report & 4-panel figure (`eval/report.py`, `viz/plot.py`)

**1. Milestone Name:** 4.5 Generated results report and comparison figure
**Depends On:** 4.4

**2. Objective:** `docs/RESULTS.md` and the figures are produced only by code, from the committed CSVs, byte-reproducibly, with the SIMULATION label.

**3. Tasks to Complete**
- [ ] `abraxas report`: reads `experiments/ablation*.csv` and writes `docs/RESULTS.md` containing:
  - a banner: `> **SIMULATION RESULTS.** Generated by \`abraxas report\` from experiments/ablation.csv. Do not edit by hand.`
  - provenance (code git commit recorded in the CSV, config hash, seed ranges, grid definition, command lines). **No wall-clock date**, so regeneration stays byte-identical
  - per-scenario tables (median [95 % CI]) for drift %, CEP50/95, ATE, heading RMSE, TTR, NIS mean, cone coverage
  - the auto-generated improvement statements under the claims rule from 4.4
  - the known-limitations section pulled from a fixed template (synthetic labels, flat Earth, etc.)
- [ ] `viz/plot.py` 4-panel figure per showcase scenario:
  - (a) map view: truth, R1, R2, R4 tracks, the blackout segment shaded, 95 % cone ellipses every 5 s
  - (b) horizontal error vs time with the ±2σ envelope `2·sqrt(λ_max(P_EN))`
  - (c) bar chart of drift % by rung with CI whiskers
  - (d) calibration: observed vs nominal cone coverage, plus NIS
- [ ] Deterministic PNGs: `matplotlib.use("Agg")`, fixed DPI and figure size, `savefig(..., metadata={"Software": None})`, a fixed font family available offline (DejaVu Sans ships with matplotlib).
- [ ] `tests/test_report.py`.

**4. Files / Modules Affected:** `abraxas/eval/report.py`, `abraxas/viz/plot.py`, `abraxas/cli.py` (`report`), `tests/test_report.py`, `docs/RESULTS.md`, `docs/figures/*.png`.

**5. Implementation Guidance**
- **G3 enforcement:** the RESULTS.md generator is the *only* writer of numbers. The test regenerates it and fails on any byte difference, which catches hand edits.
- Use the `dataviz` conventions for colors: one fixed categorical palette across all figures, the same rung color everywhere, colorblind-safe.
- **Trap:** matplotlib version differences can change PNG bytes. PNG byte-identity is asserted only within the pinned environment (`requirements.lock`). RESULTS.md text identity is asserted everywhere.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| REP-01 | RESULTS.md regenerates identically (regression) | committed CSVs | `abraxas report --out <tmp>`; diff against `docs/RESULTS.md` | no difference | ⬜ Pending |
| REP-02 | Hand edit detected (negative) | modify one number in a temp copy | REP-01 check | fails | ⬜ Pending |
| REP-03 | SIMULATION banner present (validation) | — | grep | present at the top | ⬜ Pending |
| REP-04 | Claims rule (validation) | a summary with an overlapping CI | report | text says "no significant difference measured" | ⬜ Pending |
| REP-05 | Figures render (integration) | — | `abraxas report` | 4-panel PNGs exist, non-empty, expected size | ⬜ Pending |
| REP-06 | PNG determinism (regression, pinned env) | render twice | SHA-256 | identical | ⬜ Pending |
| REP-07 | Missing CSV (negative) | no ablation.csv | report | clear error pointing to `abraxas ablate` | ⬜ Pending |
| REP-08 | Offline rendering (offline) | `no_network` | report | no socket use | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m abraxas report
git diff --stat docs/RESULTS.md docs/figures      # expect changes only after a new ablation
python -m pytest tests/test_report.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** REP-01…08 ✅. RESULTS.md reviewed by a teammate for wording (not numbers: the numbers are not editable).

**9. Git Checkpoint**
```bash
git status
git add abraxas/eval/report.py abraxas/viz/plot.py abraxas/cli.py tests/test_report.py docs/RESULTS.md docs/figures/
git commit -m "feat(report): generated simulation results report and four-panel comparison figures"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <4.5-hash> && git push origin main`. RESULTS.md is always restorable by `python -m abraxas report`.

---

## Milestone 4.6 — CLI integration, Makefile & end-to-end determinism (`cli.py`, `test_determinism.py`)

**1. Milestone Name:** 4.6 One-command reproducibility
**Depends On:** 4.5

**2. Objective:** A judge can reproduce every number with one command, offline, and the same seed gives bit-identical artifacts.

**3. Tasks to Complete**
- [ ] `abraxas run --scenario tunnel --seed 42 --blackout 60 [--rungs 0..4] [--plot]` for a single end-to-end showcase.
- [ ] `abraxas all` = `sim --batch` → `train` → `train --final` → `ablate` → `report`. The `Makefile` target `all` wraps it.
- [ ] `tests/test_determinism.py` (marked `integration`): run a reduced `abraxas all --quick` **twice in separate subprocesses** with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and compare the SHA-256 of `ablation.csv`, the model arrays and `RESULTS.md`. Then run with a different seed and assert they differ.
- [ ] `tests/test_offline.py` completed: `abraxas all --quick` under the `no_network` fixture.
- [ ] README "Reproduce" section with the exact commands and expected runtimes (**measured** on the dev machine, stated as such).

**4. Files / Modules Affected:** `abraxas/cli.py`, `Makefile`, `tests/test_determinism.py`, `tests/test_offline.py`, `README.md`.

**5. Implementation Guidance**
- **Why pin BLAS threads:** multithreaded reductions can reorder floating-point sums and break bit-identity. Single-threaded BLAS removes that variable. The scope of the bit-identity claim is "same machine, same pinned environment", and the README says so.
- **Trap:** dictionary or set iteration, `os.listdir` order and `glob` order all reach outputs. Always sort.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| DET-01 | Same seed is bit-identical (determinism) | clean tmp dirs | run `all --quick` twice in subprocesses | identical hashes for all artifacts | ⬜ Pending |
| DET-02 | Different seed differs (validation) | — | seed 1 vs 2 | hashes differ | ⬜ Pending |
| DET-03 | Full pipeline offline (offline) | `no_network` | `all --quick` | completes; no socket use | ⬜ Pending |
| DET-04 | CLI help and exit codes (API) | — | `abraxas --help`, unknown command | exit 0; exit 2 with usage | ⬜ Pending |
| DET-05 | Showcase run (integration) | trained model | `abraxas run --scenario tunnel --seed 42 --blackout 60 --plot` | metrics printed with the SIMULATION label; figure written under `data/` | ⬜ Pending |
| DET-06 | RNG lint whole tree (regression) | — | `pytest tests/test_lint_rng.py` | 0 violations | ⬜ Pending |
| DET-07 | Fresh clone reproduction (release) | fresh clone + venv from the lock | `abraxas all --quick` then `abraxas report` | RESULTS-quick identical to the CI reference | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest -m integration tests/test_determinism.py tests/test_offline.py -v
python -m abraxas all --quick
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** DET-01…07 ✅.

**9. Git Checkpoint**
```bash
git status
git add abraxas/cli.py Makefile tests/test_determinism.py tests/test_offline.py README.md
git commit -m "feat(cli): one-command reproducible pipeline with end-to-end determinism tests"
# pre-push routine (§0.5)
git push origin main
git tag -a phase-4-complete -m "Phase 4 complete: integrated pipeline, ablation, report" && git push origin phase-4-complete
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <4.6-hash> && git push origin main`. Anchor: `git switch -c recovery/p4 phase-3-complete`.

---

## Phase 4 Completion Checkpoint

| Item | Content |
|---|---|
| Completed milestones | 4.1 – 4.6 |
| Tests passed | `python -m pytest -q`; `python -m pytest -m "slow or integration"`. Key gates: MM-05 (no snapping), FU-02 (covariance always present), MET-* (hand-verified), ABL-03 (worker invariance), REP-01 (byte-identical report), DET-01/03 |
| Known issues / limitations | All results are SIMULATION. The map error model is synthetic. Bit-identity holds within the pinned environment only. TTR depends on the configured threshold. Latency is machine-specific and kept outside the deterministic results |
| Git commit / hash | `phase-4-complete` → `<hash>` |
| Overall verification | `abraxas all` reproduces `docs/RESULTS.md` from scratch offline |
| Go / No-Go for Phase 5 | **GO** if DET-01, DET-03 and REP-01 pass |

---
# Phase 5 — Live Smartphone Sensor Streamer & Real-Time Cockpit HUD

Live mode has **no ground truth**. The HUD and logs label live numbers "LIVE: reference is phone GNSS, not ground truth". Simulated-blackout errors are measured against the *withheld* GNSS fixes, which have their own error (the reported accuracy). Results from this phase are never mixed into `docs/RESULTS.md`.

---

## Milestone 5.1 — Message schemas & stream receiver core (`io/stream_receiver.py`)

**1. Milestone Name:** 5.1 Validated packet schemas, unit/frame conversion and the reorder buffer
**Depends On:** Phase 4 GO

**2. Objective:** Turn untrusted, jittery phone packets (browser or Sensor Logger app) into validated, SI-unit, device-frame events in time order for the `FusionEngine`.

**3. Tasks to Complete**
- [ ] Pydantic v2 models (`extra="forbid"`, finite-float validators):
  - `ImuSample{t_ms: float, ax, ay, az: m/s² (accelerationIncludingGravity), alpha, beta, gamma: deg/s (rotationRate), seq: int}`
  - `ImuBatch{type: "imu_batch", session: str, samples: list[ImuSample] (≤ 200)}`
  - `GnssFix{type: "gnss", t_ms, lat ∈ [−90, 90], lon ∈ [−180, 180], alt: float|None, accuracy > 0, altitude_accuracy: float|None, speed: float|None ≥ 0, heading: float|None ∈ [0, 360), seq}`
  - `ClockSync{type: "clock", perf_now_ms, epoch_ms}`
  - `SensorLoggerPayload`: modeled **from a captured sample of the app version in use**, saved as `tests/fixtures/sensorlogger_sample.json`. Its field names are not assumed in advance.
- [ ] Conversion to the project device frame `d` (Android: +x right, +y up, +z out of screen). W3C DeviceMotion uses the same axes. Rotation-rate mapping: `ω_d = deg2rad([beta, gamma, alpha])` (beta about x, gamma about y, alpha about z).
- [ ] **Sign self-check:** the "place phone flat, screen up" step in `mobile.html` (5.3) expects `a_z ≈ +9.81`. If the session reports ≈ −9.81 (some iOS Safari versions), set the session flag `accel_sign = −1` and log it. Never silently assume.
- [ ] Timestamps: IMU `t = perf_timeOrigin + event.timeStamp` (ms → s). GNSS `position.timestamp` (epoch ms). Clock-offset estimate from `ClockSync` packets (median of `epoch_ms − perf_now_ms`). Everything is mapped to one session time base in seconds.
- [ ] Reorder buffer: hold events for `reorder_window` (200 ms), release in timestamp order, drop duplicates by `seq`, and count gaps and out-of-order arrivals.
- [ ] Rate meters: `packetCount / elapsed` for IMU and GNSS over sliding 5 s windows.
- [ ] `tests/test_stream_receiver.py`.

**4. Files / Modules Affected:** `abraxas/io/stream_receiver.py`, `abraxas/io/schemas.py`, `tests/test_stream_receiver.py`, `tests/fixtures/*.json`.

**5. Implementation Guidance**
- **Why pydantic:** FastAPI already depends on it, it gives strict validation, and it generates the JSON schema the docs can publish for the mobile client.
- **Untrusted input:** cap the message size (256 KB) and batch length, reject NaN/inf, clamp nothing silently (reject and count instead).
- **Trap:** units. `rotationRate` is **deg/s** per the W3C spec, while Android `SensorEvent` gyro is rad/s. Convert exactly once, in this module only.
- **Trap:** `heading`/`speed` are `null` when stationary or unavailable. Keep them `None`, never 0.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| SR-01 | Valid batch parsed (positive) | fixture batch | parse | N samples; SI units; device frame | ⬜ Pending |
| SR-02 | deg/s → rad/s and axis mapping (validation) | alpha = 90 °/s only | convert | `ω_d = [0, 0, π/2]` | ⬜ Pending |
| SR-03 | NaN/inf rejected (negative) | `ax = NaN` | parse | `ValidationError`; counter incremented | ⬜ Pending |
| SR-04 | Out-of-range lat (negative) | lat = 95 | parse | rejected | ⬜ Pending |
| SR-05 | Unknown field (negative) | extra key | parse | rejected (`extra="forbid"`) | ⬜ Pending |
| SR-06 | Oversize message (security) | 1 MB payload | receive | rejected before JSON parse | ⬜ Pending |
| SR-07 | Reordering (edge) | shuffled timestamps within 150 ms | push | released sorted | ⬜ Pending |
| SR-08 | Duplicate seq (edge) | repeated packet | push | dropped once; counter | ⬜ Pending |
| SR-09 | Sign self-check (validation) | flat-phone samples with az ≈ −9.81 | calibrate | `accel_sign = −1`, logged | ⬜ Pending |
| SR-10 | Null speed/heading (edge) | stationary fix | parse | `None` preserved | ⬜ Pending |
| SR-11 | Sensor Logger fixture (API) | captured sample JSON | parse | IMU and GNSS events produced | ⬜ Pending |
| SR-12 | Rate meter (validation) | 100 Hz synthetic for 10 s | rate | 100 ± 1 Hz | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_stream_receiver.py -v
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** SR-01…12 ✅. The JSON schemas are exported to `docs/STREAM_SCHEMA.json` by a CLI helper, not by hand.

**9. Git Checkpoint**
```bash
git status
git add abraxas/io/stream_receiver.py abraxas/io/schemas.py tests/test_stream_receiver.py tests/fixtures/ docs/STREAM_SCHEMA.json
git commit -m "feat(io): validated sensor packet schemas, unit conversion and reorder buffer"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* real recorded sessions containing the team's actual locations (`data/sessions/**`). Fixtures must be synthetic or have their coordinates shifted.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <5.1-hash> && git push origin main`.

---

## Milestone 5.2 — FastAPI server & `run_stream.py --ssl`

**1. Milestone Name:** 5.2 Local HTTPS/WSS server with self-signed certificate and session token
**Depends On:** 5.1

**2. Objective:** Serve the phone page and the dashboard over HTTPS on the LAN (mobile Chrome exposes `navigator.geolocation` and `DeviceMotionEvent` only in secure contexts), accept sensor streams over WebSocket and HTTP, and keep other LAN devices from injecting data.

**3. Tasks to Complete**
- [ ] `abraxas/io/server.py`: `create_app(cfg) -> FastAPI` with:
  - `GET /` (links), `GET /mobile`, `GET /dashboard` (static HTML), `GET /static/...`
  - `WS /ws/sensor?token=…` (phone → server)
  - `WS /ws/dashboard?token=…` (server → HUD at 10 Hz; HUD → server control messages `{"cmd": "blackout", "on": true|false}`)
  - `POST /sensor?token=…` (Sensor Logger HTTP push)
  - `GET /healthz` (no token; returns only `{"ok": true}`)
- [ ] `abraxas/io/certs.py`: generate a self-signed RSA-2048 or EC P-256 cert with the `cryptography` package. SAN = `localhost`, `127.0.0.1` and the detected LAN IPv4 addresses. 30-day validity. Written to `certs/` (gitignored), with the key file permissions restricted where the OS allows.
- [ ] `run_stream.py`: `--host 0.0.0.0 --port 8443 --ssl --cert-dir certs --record data/sessions --model models/speed_q.npz`. It prints the phone URL `https://<LAN-IP>:8443/mobile?token=<token>` and the dashboard URL, and starts `uvicorn.run(app, ssl_certfile=..., ssl_keyfile=...)`.
- [ ] Session token: `secrets.token_urlsafe(16)` per server start. Required on every endpoint except `/healthz`. WebSockets without a valid token are closed with code **1008**.
- [ ] Per-connection limits: max message size 256 KB, max 200 messages/s, at most one active phone session (configurable).
- [ ] `tests/test_server.py` using `fastapi.testclient.TestClient` (HTTP + `websocket_connect`).

**4. Files / Modules Affected:** `abraxas/io/server.py`, `abraxas/io/certs.py`, `run_stream.py`, `abraxas/cli.py` (`stream`), `tests/test_server.py`.

**5. Implementation Guidance**
- **Why self-signed rather than a public CA:** offline-first, no domain and no network. The phone shows a warning once ("Advanced → Proceed"). Document this in the README with screenshots taken by the team.
- **Why a token:** the server binds to the LAN, and without a token anyone on the café or hackathon Wi-Fi could stream fake GNSS into the demo.
- **Trap:** the Windows firewall prompts on the first bind to `0.0.0.0`. Allow it on *Private* networks only.
- **Trap:** never commit `certs/`. Ignore rules exist since 0.1. Verify with `git check-ignore certs/server.key`.
- **Trap:** uvicorn's `--reload` and multiple workers break the single in-memory session. Run with one worker.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| SV-01 | Health endpoint (API) | app | `GET /healthz` | 200 `{"ok": true}` | ⬜ Pending |
| SV-02 | Pages need a token (security) | app | `GET /mobile` without/with token | 403 / 200 | ⬜ Pending |
| SV-03 | WS rejects a bad token (security) | app | connect `/ws/sensor?token=x` | closed with 1008 | ⬜ Pending |
| SV-04 | WS sensor → dashboard flow (integration) | valid token | send the fixture batch; read the dashboard WS | outputs arrive with `P_pos` and `mode` | ⬜ Pending |
| SV-05 | Sensor Logger POST (API) | fixture | `POST /sensor?token=` | 200; events counted | ⬜ Pending |
| SV-06 | Malformed JSON (negative) | — | send `{bad` | error message on the socket; connection stays healthy; counter | ⬜ Pending |
| SV-07 | Rate limit (security) | — | 1000 msgs in 1 s | excess dropped; warning | ⬜ Pending |
| SV-08 | Cert generation (validation) | tmp dir | generate | SAN includes localhost and 127.0.0.1; not-after ≈ +30 d; key file not world-readable (POSIX) | ⬜ Pending |
| SV-09 | Certs ignored by git (security) | — | `git check-ignore certs/server.key` | ignored | ⬜ Pending |
| SV-10 | Blackout control message (API) | dashboard WS | send `{"cmd":"blackout","on":true}` | engine stops receiving GNSS; mode becomes DENIED after `T_aid` | ⬜ Pending |
| SV-11 | Server makes no outbound calls (offline) | `no_network` around the app | run SV-04 | no outbound socket | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_server.py -v
python run_stream.py --ssl          # manual: open the printed URLs on the laptop browser, accept the cert warning
git check-ignore -v certs/server.key
python -m pytest -q && python -m ruff check abraxas tests
```

**8. Milestone Completion Criteria:** SV-01…11 ✅. A manual smoke test on the laptop browser shows both pages loading over HTTPS.

**9. Git Checkpoint**
```bash
git status                                   # certs/ must NOT appear
git add abraxas/io/server.py abraxas/io/certs.py run_stream.py abraxas/cli.py tests/test_server.py
git commit -m "feat(io): FastAPI HTTPS/WSS stream server with self-signed certs and session token"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* `certs/**`, `*.pem`, `*.key`, `*.crt`, the printed tokens (never paste them into docs or issues).

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <5.2-hash> && git push origin main`. **If a key was ever committed:** delete and regenerate it (it is self-signed and local, so revocation isn't needed), and purge it from history before the repo is public (`git filter-repo --path certs --invert-paths`, coordinated with the whole team, because it rewrites history).

---

## Milestone 5.3 — Zero-install phone streamer (`io/static/mobile.html`)

**1. Milestone Name:** 5.3 Mobile browser sensor streamer
**Depends On:** 5.2

**2. Objective:** One self-contained HTML page (no external scripts) that gets permissions, streams IMU (target 60–100 Hz, whatever the browser delivers) and GNSS (~1 Hz) over WebSocket, and shows rates and permission problems clearly.

**3. Tasks to Complete**
- [ ] UI: a **Start** button (a user gesture is required for permissions), a status list (secure context ✓/✗, motion permission, location permission, WS state), live rates `IMU: <packetCount/elapsed> Hz`, `GNSS: <rate> Hz`, the last accuracy, and the packets sent and dropped.
- [ ] Permissions: `if (typeof DeviceMotionEvent.requestPermission === "function")` (iOS) call it inside the click handler. Geolocation via `navigator.geolocation.watchPosition(cb, err, {enableHighAccuracy: true, maximumAge: 0, timeout: 10000})`.
- [ ] Guidance text for each failure: not a secure context ("open the https:// URL and accept the certificate"), permission denied (how to re-enable in site settings), no `devicemotion` events within 2 s (unsupported device or browser).
- [ ] The "place phone flat" 3-second calibration step before streaming. It sends samples for the sign self-check (SR-09).
- [ ] IMU batching every 50 ms into an `imu_batch`. GNSS sent immediately. `ClockSync` every 5 s. Sequence numbers.
- [ ] Reconnect with exponential backoff (max 5 s), plus a bounded local queue (drop oldest, count drops).
- [ ] Screen Wake Lock (`navigator.wakeLock.request("screen")`) where supported. A notice that the page must stay in the foreground, since browsers throttle or stop sensors in background tabs.
- [ ] Sensor Logger fallback section: the URL to paste into the app's HTTP push setting (`https://<ip>:8443/sensor?token=…`).
- [ ] `tests/test_static_pages.py` (static checks) plus a manual test protocol.

**4. Files / Modules Affected:** `abraxas/io/static/mobile.html`, `tests/test_static_pages.py`, `docs/LIVE_DEMO.md` (manual protocol).

**5. Implementation Guidance**
- **Why no framework:** zero install, instant load on the phone, no CDN (offline-first), and easy to review.
- **Rate honesty:** display the *measured* rate (`packetCount / elapsed`), never the requested one. Chrome on Android typically delivers DeviceMotion at the display rate, often ~60 Hz. The HUD shows what was actually measured.
- **Trap:** `event.interval` is a hint, not the truth. Use `event.timeStamp`.
- **Trap:** `accelerationIncludingGravity` can be `null` on some devices. Detect it and show "unsupported" instead of sending zeros.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| MB-01 | No external resources (offline/security) | file | parse for `src=`/`href=` with `http` | none (except same-origin paths) | ⬜ Pending |
| MB-02 | Required handlers present (validation) | file | static scan | `devicemotion`, `watchPosition`, `requestPermission`, `WebSocket`, `wakeLock` referenced | ⬜ Pending |
| MB-03 | Payload matches the schema (integration) | headless: run the page's JS payload builder under Node with a mocked event | build a batch; validate via pydantic | valid | ⬜ Pending |
| MB-04 | Android Chrome real device (manual) | phone on the same Wi-Fi; server `--ssl` | open the URL, accept the cert, Start | IMU rate shown (record the value), GNSS ~1 Hz, dashboard receives | ⬜ Pending |
| MB-05 | Permission denied path (manual, negative) | deny location | Start | clear guidance shown; IMU still streams | ⬜ Pending |
| MB-06 | Insecure http (manual, negative) | open via `http://` | load | "not a secure context" guidance | ⬜ Pending |
| MB-07 | Network drop and reconnect (manual, edge) | toggle Wi-Fi for 5 s | observe | reconnects; drops counted | ⬜ Pending |
| MB-08 | iOS Safari (manual, optional) | iPhone | Start | `requestPermission` prompt appears; sign self-check result logged | ⬜ Pending |
| MB-09 | Sensor Logger fallback (manual, API) | app configured | push | server counts events | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_static_pages.py -v
node tests/js/test_payload_builder.mjs      # if Node is available (it is on the dev machine)
python run_stream.py --ssl                   # then follow docs/LIVE_DEMO.md steps MB-04..MB-09
```

**8. Milestone Completion Criteria:** MB-01…03 ✅. MB-04/05/06/07/09 ✅ on at least one Android phone, with the measured IMU rate recorded in `docs/LIVE_DEMO.md`. MB-08 ✅ or ⏭.

**9. Git Checkpoint**
```bash
git status
git add abraxas/io/static/mobile.html tests/test_static_pages.py tests/js/ docs/LIVE_DEMO.md
git commit -m "feat(io): zero-install mobile sensor streamer page with permission guidance"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* screenshots that show real home or college locations, or tokens.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <5.3-hash> && git push origin main`.

---

## Milestone 5.4 — Dark-mode Leaflet cockpit HUD (`io/static/dashboard.html`)

**1. Milestone Name:** 5.4 Real-time cockpit dashboard
**Depends On:** 5.3

**2. Objective:** A dark cockpit view showing the live trajectory, the calibrated confidence cone, the navigation mode, the sensor biases and the stream health, with keyboard-driven blackout simulation.

**3. Tasks to Complete**
- [ ] Leaflet vendored under `static/vendor/leaflet/` (JS, CSS, images, LICENSE) (P-10).
- [ ] Tile layer: OpenStreetMap standard tiles with the attribution "© OpenStreetMap contributors". Dark mode via CSS on the tile pane only: `filter: invert(1) hue-rotate(180deg) brightness(0.95) contrast(0.9)`. If tiles fail to load, a dark background with a scale grid keeps the HUD usable offline.
- [ ] Layers: the estimated trajectory polyline (decimated to ≤ 5000 points), raw GNSS fixes (small dots, hollow while withheld), and the current **1σ and 2σ ellipses** as polygons. The server computes them (`LocalTangentPlane.cov_enu_to_ellipse` → 64 lat/lon vertices), so the math stays in Python.
- [ ] Legend that states the true 2-D probabilities: "1σ ellipse ≈ 39 %, 2σ ellipse ≈ 86 % (2-D Gaussian)".
- [ ] Mode badge: `GNSS-AIDED` (green), `GNSS-DENIED` (red), `RECOVERING` (amber), with text plus color (not color alone) and `aria-live="polite"`.
- [ ] Telemetry panel: speed, heading, `σ_h`, `b_a` [m/s²] and `b_g` [deg/s] with units, mount status, IMU/GNSS rates, ML gate decision counts, server processing latency p50/p95 (measured).
- [ ] Controls: **[B]** start simulated blackout, **[R]** restore. On-screen buttons do the same, for touch screens. A banner while active: "SIMULATED BLACKOUT: GNSS withheld from the filter; error shown vs withheld GNSS (±accuracy)".
- [ ] Label "LIVE: no ground truth" permanently visible.
- [ ] `tests/test_static_pages.py` extended.

**4. Files / Modules Affected:** `abraxas/io/static/dashboard.html`, `abraxas/io/static/vendor/leaflet/**`, `abraxas/io/server.py` (ellipse polygons in the payload), `tests/test_static_pages.py`.

**5. Implementation Guidance**
- **Why the server sends ellipse polygons:** a single implementation of the covariance→ellipse math (tested in GEO-08/09/11), and Leaflet has no native ellipse.
- **OSM tile policy:** interactive viewing at demo scale is within the policy. Do not pre-fetch or bulk-download tiles. The attribution must stay visible.
- **Performance:** update at ≤ 10 Hz with `requestAnimationFrame` batching. Replace the ellipse polygons' lat/lng in place rather than recreating layers.
- **Trap:** keyboard shortcuts must not fire while a text input has focus.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| DB-01 | Leaflet vendored, no CDN (offline) | file | scan | only same-origin script/link URLs; LICENSE present | ⬜ Pending |
| DB-02 | Ellipse payload correctness (validation) | engine output with known P | server payload | 64 vertices; semi-axes match GEO-09 within 1e-6 m after projecting back | ⬜ Pending |
| DB-03 | Legend percentages (validation) | file | scan | "39" and "86" present; no "68 %/95 %" mislabeling | ⬜ Pending |
| DB-04 | Mode badge states (integration) | replay fixture with a blackout | observe the WS payload sequence | AIDED → DENIED → RECOVERING → AIDED | ⬜ Pending |
| DB-05 | [B]/[R] keys (manual) | live or replay | press B, then R | banner on/off; mode changes; GNSS dots hollow while withheld | ⬜ Pending |
| DB-06 | Offline tiles fallback (manual, offline) | laptop Wi-Fi off, replay mode | open the dashboard | grid background; trajectory and cone render | ⬜ Pending |
| DB-07 | Bias units shown (validation) | file | scan | `m/s²` and `deg/s` labels | ⬜ Pending |
| DB-08 | Accessibility basics (validation) | file | scan | `aria-live` on the badge; buttons mirror the keys; text labels on badges | ⬜ Pending |
| DB-09 | Covariance always drawn with position (validation) | payload | every position message | includes ellipses (G7) | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_static_pages.py tests/test_server.py -v
python -m abraxas stream --replay tests/fixtures/session_small.jsonl --ssl   # manual DB-05/06 with no phone needed
```

**8. Milestone Completion Criteria:** DB-01…04, 07, 08, 09 ✅. DB-05/06 ✅ manually, with screenshots stored in `docs/figures/hud_*.png`, captured from a replay of synthetic data (no real locations).

**9. Git Checkpoint**
```bash
git status
git add abraxas/io/static/dashboard.html abraxas/io/static/vendor/leaflet/ abraxas/io/server.py tests/test_static_pages.py docs/figures/hud_*.png
git commit -m "feat(io): dark-mode Leaflet cockpit HUD with calibrated confidence ellipses and blackout controls"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <5.4-hash> && git push origin main`.

---

## Milestone 5.5 — Live pipeline integration, simulated blackout & record/replay

**1. Milestone Name:** 5.5 End-to-end live session, recording and deterministic replay
**Depends On:** 5.4

**2. Objective:** Phone → server → FusionEngine (with mount alignment, constraints and ML) → HUD, live; every session recorded so it can be replayed bit-identically offline for debugging and demos.

**3. Tasks to Complete**
- [ ] `StreamSession`: wires the receiver's events into `FusionEngine` (map matching disabled in live mode unless a local map file is supplied; loading OSM extracts is out of scope for this phase).
- [ ] Recorder: append every *raw validated* packet as JSONL to `data/sessions/<session_id>.jsonl` (gitignored), with the server receive time and the blackout control events.
- [ ] `abraxas replay <file.jsonl> [--speed 1|max] [--serve]` feeds the recorded packets through the same code path. With `--serve` it drives the HUD for demos without a phone.
- [ ] Simulated blackout: GNSS packets are still recorded and still forwarded to the HUD as hollow dots, but not passed to the engine. On restore, the log records the error vs withheld GNSS at each withheld epoch, labeled `reference=phone_gnss`.
- [ ] `tests/fixtures/session_small.jsonl`: 120 s **synthetic** session generated from the simulator (scenario `tunnel`, seed 42) converted to the browser packet format, including one blackout. A generator script lives in `abraxas/io/fixtures.py`, so the fixture is reproducible.
- [ ] Measure processing latency per packet (p50/p95), shown in the HUD and written to the session summary (machine-specific, not a project claim).
- [ ] `tests/test_live_pipeline.py`.

**4. Files / Modules Affected:** `abraxas/io/session.py`, `abraxas/io/fixtures.py`, `abraxas/io/server.py`, `abraxas/cli.py` (`replay`), `tests/test_live_pipeline.py`, `tests/fixtures/session_small.jsonl`.

**5. Implementation Guidance**
- **Why record raw packets rather than outputs:** replay reproduces everything, including bugs, after code fixes. It is the live-mode equivalent of the simulator seed.
- **Determinism:** replay uses the packet timestamps, never wall-clock time. Two replays of a file must give identical outputs (the same guarantee as FU-04).
- **Privacy:** real sessions contain the team's real locations. They stay in the gitignored `data/sessions/`. Only synthetic fixtures are committed.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| LV-01 | Replay determinism (determinism) | fixture | replay twice | identical output hashes | ⬜ Pending |
| LV-02 | Live = replay (regression) | stream the fixture over the WS test client while recording; then replay the recording | compare outputs | identical | ⬜ Pending |
| LV-03 | Blackout control recorded (validation) | fixture includes a blackout | replay | DENIED during the blackout; withheld-GNSS errors logged with `reference=phone_gnss` | ⬜ Pending |
| LV-04 | Fixture is synthetic and reproducible (validation) | — | regenerate via `fixtures.py` | byte-identical to the committed fixture | ⬜ Pending |
| LV-05 | Corrupted JSONL line (negative) | one broken line | replay | skipped, counted, continues | ⬜ Pending |
| LV-06 | No model available (edge) | `--model` missing | live session | runs without ML; HUD shows "ML: off" | ⬜ Pending |
| LV-07 | Real phone end to end (manual) | Android phone, a car or a walk with the phone fixed in a holder | 10 min session with 2× [B] 60 s blackouts | HUD live, cone grows in blackout and shrinks on recovery; the session summary records measured rates, latency and withheld-GNSS errors (LIVE, not ground truth) | ⬜ Pending |
| LV-08 | Session data ignored by git (security) | after LV-07 | `git status` | `data/sessions` not listed | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m pytest tests/test_live_pipeline.py -v
python -m abraxas replay tests/fixtures/session_small.jsonl --speed max
python run_stream.py --ssl --model models/speed_q.npz      # manual LV-07 per docs/LIVE_DEMO.md
git status
```

**8. Milestone Completion Criteria:** LV-01…06 and LV-08 ✅. LV-07 performed at least once, with its summary in `docs/LIVE_DEMO.md` labeled LIVE (no ground truth). **Safety note in the doc:** the driver never interacts with the phone or laptop while driving; a passenger operates the HUD.

**9. Git Checkpoint**
```bash
git status
git add abraxas/io/session.py abraxas/io/fixtures.py abraxas/io/server.py abraxas/cli.py tests/test_live_pipeline.py tests/fixtures/session_small.jsonl docs/LIVE_DEMO.md
git commit -m "feat(io): live fusion session with simulated blackout, recording and deterministic replay"
# pre-push routine (§0.5)
git push origin main
git tag -a phase-5-complete -m "Phase 5 complete: live streaming and cockpit HUD" && git push origin phase-5-complete
```
*Must NOT be committed:* `data/sessions/**` (real locations), `certs/**`.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <5.5-hash> && git push origin main`. Anchor: `git switch -c recovery/p5 phase-4-complete`.

---

## Phase 5 Completion Checkpoint

| Item | Content |
|---|---|
| Completed milestones | 5.1 – 5.5 |
| Tests passed | `python -m pytest -q`, plus the manual protocol in `docs/LIVE_DEMO.md` (MB-04…09, DB-05/06, LV-07). Key gates: SV-03 (token), SV-09 (certs ignored), DB-02 (ellipse math), LV-01/02 (replay determinism) |
| Known issues / limitations | Live mode has no ground truth (errors are vs phone GNSS). The browser IMU rate is device- and browser-dependent (the measured value is recorded). Sensors stop when the page is backgrounded. The self-signed cert needs a manual accept. Map matching is off in live mode. The ML model was trained on simulation only, so its live behavior is unvalidated |
| Git commit / hash | `phase-5-complete` → `<hash>` |
| Overall verification | Replay of the synthetic fixture drives the HUD offline; one real-phone session completed |
| Go / No-Go for Phase 6 | **GO** if all automated tests pass and LV-07 was performed once |

---
# Phase 6 — On-Device Portability (C++17 Header-Only Core & Android Studio Scaffold)

**Port scope:** the INS, the ESKF predict step (Taylor discretization) and the generic update (Joseph form, gating, reset), with GNSS position/velocity updates. ZUPT/ZARU/NHC reuse the generic update and are a stretch goal. Mount alignment, ML and map matching stay Python-only in this phase, and that is listed as a known limitation.

**Prerequisites not on the dev machine (§0.4):** CMake ≥ 3.20 and a C++17 compiler (MSVC Build Tools, or WSL g++/clang), plus Android Studio with the SDK and NDK. Until they are installed, the C++ and Android tests are ⏭ N/A, and the phase cannot pass its gate.

---

## Milestone 6.1 — C++17 header-only types & rotation math (`cpp/include/abraxas/types.hpp`)

**1. Milestone Name:** 6.1 C++ fixed-size linear algebra and SO(3)
**Depends On:** Phase 5 GO (functionally only Phase 2 is needed; the order is kept so the playbook stays linear)

**2. Objective:** A dependency-free header with fixed-size matrices and the same rotation conventions as `frames.py`, built with deterministic floating-point settings.

**3. Tasks to Complete**
- [ ] `template<std::size_t R, std::size_t C> struct Mat { std::array<double, R*C> a; }` with `operator()`, `+ − *`, transpose, identity, and a block get/set. `using Vec3 = Mat<3,1>`.
- [ ] `struct Quat { double w, x, y, z; }` with `quat_mul`, `quat_conj`, `quat_normalize`, `quat_exp(Vec3)` (with the same small-angle Taylor branch and threshold as Python), `quat_to_dcm`, `skew`.
- [ ] A Cholesky solve for SPD matrices up to 3×3 (enough for every measurement dimension used).
- [ ] χ² threshold table for m = 1, 2, 3 at 0.95/0.99, generated from scipy by a Python helper and pasted by **code generation** (`abraxas export-cpp-constants`), never typed by hand.
- [ ] `cpp/CMakeLists.txt`: `cmake_minimum_required(VERSION 3.20)`, an `INTERFACE` target `abraxas_core`, `CXX_STANDARD 17`, option `ABRAXAS_BUILD_TESTS`, flags `-ffp-contract=off -fno-fast-math` (GCC/Clang) or `/fp:precise` (MSVC), and `-Wall -Wextra -Werror` / `/W4 /WX`.
- [ ] A minimal assertion-based test runner (`cpp/tests/test_main.cpp`) registered with CTest. No GoogleTest, so no network fetch at configure time.

**4. Files / Modules Affected:** `cpp/include/abraxas/types.hpp`, `cpp/include/abraxas/chi2_table.hpp` (generated), `cpp/CMakeLists.txt`, `cpp/tests/test_types.cpp`, `cpp/tests/test_main.cpp`, `abraxas/cli.py` (`export-cpp-constants`).

**5. Implementation Guidance**
- **Why no Eigen (P-13):** zero third-party code to vendor through the NDK, full control over the operation order (needed for parity), and the matrices are tiny (≤ 15×15).
- **Row-major storage**, documented, matching NumPy's default C order for golden files.
- **Trap:** FMA contraction silently changes results. `-ffp-contract=off` is mandatory for parity builds. On Android/Clang, set it in the NDK CMake flags too (6.4).
- **Trap:** `std::sqrt` and `std::sin` can differ in the last ulp between libm implementations. Parity tolerances (6.3) account for this, and bit-identity is *not* claimed across platforms.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| CPP-01 | Builds warning-free (validation) | CMake + compiler | configure and build with `-Werror` | success | ⬜ Pending |
| CPP-02 | Quaternion/DCM identities (validation) | — | C++ analogues of FR-02/03/05 | same tolerances as Python | ⬜ Pending |
| CPP-03 | Small-angle exp branch (edge) | ‖φ‖ ∈ {0, 1e-12, 1e-8} | `quat_exp` | finite, unit norm | ⬜ Pending |
| CPP-04 | Cholesky non-SPD (negative) | indefinite 2×2 | solve | returns an error status (no exception across a future JNI boundary) | ⬜ Pending |
| CPP-05 | χ² table generated (regression) | — | regenerate; diff | identical to the committed header | ⬜ Pending |
| CPP-06 | Header-only include check (validation) | a TU that only includes `types.hpp` | compile | success; no ODR issues (functions `inline`) | ⬜ Pending |

**7. Verification Checklist**
```bash
cmake -S cpp -B build/cpp -DABRAXAS_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp --config Release
ctest --test-dir build/cpp -C Release --output-on-failure
python -m abraxas export-cpp-constants --check
```

**8. Milestone Completion Criteria:** CPP-01…06 ✅ on at least one compiler (record which). `build/` is untracked.

**9. Git Checkpoint**
```bash
git status                                    # build/ must NOT appear
git add cpp/include/abraxas/types.hpp cpp/include/abraxas/chi2_table.hpp cpp/CMakeLists.txt cpp/tests/ abraxas/cli.py
git commit -m "feat(cpp): header-only fixed-size linear algebra and quaternion core"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* `build/`, `cmake-build-*/`, `out/`, `.vs/`, compiled binaries.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <6.1-hash> && git push origin main`.

---

## Milestone 6.2 — C++ INS & ESKF port (`ins.hpp`, `eskf.hpp`)

**1. Milestone Name:** 6.2 Header-only INS and ESKF
**Depends On:** 6.1

**2. Objective:** A line-by-line port of `ins_step`, `Eskf.predict` (Taylor) and `Eskf.update` (Joseph, gating, reset), with no heap allocation in the per-sample path.

**3. Tasks to Complete**
- [ ] `ins.hpp`: `NominalState`, `ins_step(...)` with **the same operation order** as Python 2.1 (attitude first, then the trapezoidal velocity, then the position).
- [ ] `eskf.hpp`: `F`, `G`, `Qc`, `discretize_taylor`, `predict`, `update<M>(z, h, H, R, gate_prob, consider_biases)`, `inject_and_reset`, a NIS ring buffer, and GNSS position/velocity update helpers.
- [ ] Status codes instead of exceptions (`enum class Status { Ok, Rejected, NotSPD, BadInput }`).
- [ ] A `static_assert` that state and measurement dimensions match at compile time.
- [ ] `cpp/tests/test_ins.cpp` and `test_eskf.cpp` with analytic cases (INS-01/02, EK-06/07, GAT-01/03 analogues).

**4. Files / Modules Affected:** `cpp/include/abraxas/ins.hpp`, `cpp/include/abraxas/eskf.hpp`, `cpp/tests/test_ins.cpp`, `cpp/tests/test_eskf.cpp`.

**5. Implementation Guidance**
- **Port checklist per function:** the docstring cites the Python function and the MATH.md section, and the operation order matches the Python code statement by statement (reviewers diff them side by side).
- **Why Taylor only:** `expm` in C++ would need Padé + scaling-and-squaring, which is extra code and risk. The Python Taylor path is the parity reference, and JAC-03 already bounds its difference from Van Loan.
- **Trap:** the Python symmetrization `0.5*(P + P.T)` must happen at the same points in C++, or P drifts apart by many ulps over thousands of steps.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| CPP-07 | Stationary INS hold (validation) | ideal rest input | 60 000 steps | `‖p‖ < 1e-9 m` | ⬜ Pending |
| CPP-08 | Joseph PSD with a consider gain (validation) | random P, H, R | update | P PSD | ⬜ Pending |
| CPP-09 | Gate rejects an outlier (negative) | 50 m jump | update | `Status::Rejected`; state unchanged | ⬜ Pending |
| CPP-10 | χ² thresholds (validation) | table | m = 1, 2, 3 | match GAT-03 | ⬜ Pending |
| CPP-11 | No heap allocation in the step path (performance) | custom `operator new` counter in the test | 10 000 predict+update | 0 allocations | ⬜ Pending |
| CPP-12 | Bad dt (negative) | dt ≤ 0 | predict | `Status::BadInput` | ⬜ Pending |
| CPP-13 | Step time measured (performance) | Release build | 100 000 predicts | ns/step recorded (machine-specific; no claim) | ⬜ Pending |

**7. Verification Checklist**
```bash
cmake --build build/cpp --config Release && ctest --test-dir build/cpp -C Release --output-on-failure
```

**8. Milestone Completion Criteria:** CPP-07…13 ✅.

**9. Git Checkpoint**
```bash
git status
git add cpp/include/abraxas/ins.hpp cpp/include/abraxas/eskf.hpp cpp/tests/test_ins.cpp cpp/tests/test_eskf.cpp
git commit -m "feat(cpp): header-only strapdown INS and 15-state ESKF port"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <6.2-hash> && git push origin main`.

---

## Milestone 6.3 — Golden-file parity harness (Python ↔ C++)

**1. Milestone Name:** 6.3 Golden-file numerical parity
**Depends On:** 6.2

**2. Objective:** Prove that the C++ core reproduces the Python reference within a documented tolerance on a realistic seeded run, and make it a regression gate.

**3. Tasks to Complete**
- [ ] `abraxas export-golden --out tests/golden/`: a seeded sim (scenario `urban_canyon`, seed 7, 120 s, including a 30 s blackout), run through Python with **Taylor** discretization and the same subset of updates as the C++ port. It writes:
  - `inputs.csv`: IMU (body frame, already mount-rotated) and GNSS events, values as **hex floats** (`float.hex()`) for exact transfer
  - `expected_states.csv`: nominal state + P diagonal after every event, plus the full P every 10 s
  - `expected_nis.csv`: NIS and the accept flag per update
  - `manifest.json`: seed, config hash, git commit, tolerance values
- [ ] `cpp/tests/test_parity.cpp`: parses hex floats via `std::strtod` (supports C99 hex-float syntax), replays the events, and compares them.
- [ ] Tolerances (documented in `manifest.json` and MATH.md §12):
  - INS-only segment: max relative state difference ≤ **1e-12** per step, ≤ **1e-9** after the full run
  - ESKF state: ≤ **1e-9** relative
  - P entries: ≤ **1e-9** relative (≤ 1e-12 absolute for tiny entries)
  - gate decisions: **identical**
- [ ] The **measured** maximum differences are printed and recorded in the commit body. If a tolerance can't be met, investigate the operation order first. Loosen the tolerance only with a written justification in MATH.md.
- [ ] `tests/test_golden.py` (Python side): regenerating the golden files reproduces the committed ones byte-for-byte.

**4. Files / Modules Affected:** `abraxas/cli.py` (`export-golden`), `abraxas/io/golden.py`, `tests/golden/*`, `tests/test_golden.py`, `cpp/tests/test_parity.cpp`, `docs/MATH.md` §12.

**5. Implementation Guidance**
- **Why hex floats:** decimal printing with fewer than 17 significant digits loses bits, so parity failures would be caused by the file format rather than the code. Hex floats are exact, and both Python and C++ handle them natively.
- **Size:** 120 s × 100 Hz × ~40 columns of hex text is about 5–8 MB. **Decimate the expected states to 10 Hz** and keep the inputs at full rate, to stay under the 1 MB committed-fixture budget (§0.5). If it still doesn't fit, shorten the run to 60 s.
- **Trap:** the Python golden run must use exactly the update subset the C++ port has (no NHC/ML/map unless ported).

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| PAR-01 | Golden regeneration is identical (regression) | committed golden | regenerate; diff | identical | ⬜ Pending |
| PAR-02 | INS parity (validation) | C++ build | replay INS-only | within the INS tolerances; measured max recorded | ⬜ Pending |
| PAR-03 | ESKF parity incl. blackout (validation) | — | full replay | within tolerances; gate decisions identical | ⬜ Pending |
| PAR-04 | Parity detects an injected bug (negative) | C++ test build flag that perturbs one Jacobian entry by 1e-6 | replay | fails | ⬜ Pending |
| PAR-05 | Hex-float round-trip (validation) | edge values (subnormal, −0.0, 1e308) | Python write → C++ read → C++ write → Python read | bit-identical | ⬜ Pending |
| PAR-06 | Fixture size budget (validation) | — | `du -sh tests/golden` | ≤ 1 MB | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m abraxas export-golden --out tests/golden --check
python -m pytest tests/test_golden.py -v
cmake --build build/cpp --config Release && ctest --test-dir build/cpp -C Release -R parity --output-on-failure
```

**8. Milestone Completion Criteria:** PAR-01…06 ✅. The measured parity numbers are in the commit body and in MATH.md §12.

**9. Git Checkpoint**
```bash
git status
git add abraxas/cli.py abraxas/io/golden.py tests/golden/ tests/test_golden.py cpp/tests/test_parity.cpp docs/MATH.md
git commit -m "test(cpp): golden-file parity harness between Python reference and C++ core"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <6.3-hash> && git push origin main`.

---

## Milestone 6.4 — JNI bridge (`cpp/src/jni_bridge.cpp`)

**1. Milestone Name:** 6.4 JNI bridge with a stable flat-array ABI
**Depends On:** 6.3

**2. Objective:** A thin, exception-safe JNI layer that exposes the C++ engine to Kotlin with fixed array layouts and no C++ exceptions crossing the boundary.

**3. Tasks to Complete**
- [ ] A header-only C++ `Engine` facade (`cpp/include/abraxas/engine.hpp`) that owns `Eskf` and the mode logic subset (AIDED/DENIED/RECOVERING timing), so the JNI file holds only glue.
- [ ] JNI functions (package `org.abraxas.dr`, class `JniBridge`):
  - `nativeCreate(double[] params) : long`, with a parameter layout documented in `engine.hpp` and mirrored in `JniBridge.kt`
  - `nativePushImu(long h, long tNs, double ax, ay, az, gx, gy, gz) : int` (status)
  - `nativePushGnss(long h, long tNs, double lat, lon, alt, acc, speed, bearing, int flags) : int`
  - `nativeGetState(long h, double[] out) : int`. `out` layout (length 30): `t, lat, lon, h, pE, pN, pU, vE, vN, vU, heading, P_pos[9], mode, ba[3], bg[3], σ_h, reserved`
  - `nativeDestroy(long h)`
- [ ] Every entry point is wrapped in `try { … } catch (...) { env->ThrowNew(IllegalStateException) }`. Array lengths are validated, and a null handle returns an error status.
- [ ] A `std::mutex` per engine handle (calls are expected from one sensor thread, but it's guarded anyway).
- [ ] CMake option `ABRAXAS_BUILD_JNI`: on the host it uses `find_package(JNI)` (the JDK is on the dev machine) to compile-check the bridge as a shared library. On Android the NDK provides `jni.h`.
- [ ] `cpp/tests/test_engine.cpp` (tests the facade; the JNI glue gets a host compile check plus the device tests in 6.6).

**4. Files / Modules Affected:** `cpp/include/abraxas/engine.hpp`, `cpp/src/jni_bridge.cpp`, `cpp/CMakeLists.txt`, `cpp/tests/test_engine.cpp`.

**5. Implementation Guidance**
- **Why flat double arrays:** no per-call object allocation, a trivially stable ABI, and the same layout the ReplayManager and golden files use.
- **Clock:** `tNs` is Android `elapsedRealtimeNanos` for both sensors and location (6.5). Convert to seconds relative to the first sample *inside* the engine, so doubles keep sub-µs precision.
- **Trap:** `GetDoubleArrayElements` must always be paired with `Release…` (mode 0 or `JNI_ABORT`), including on error paths. Use a small RAII guard.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| JNI-01 | Host compile of the bridge (validation) | JDK + CMake | build with `ABRAXAS_BUILD_JNI=ON` | shared library builds | ⬜ Pending |
| JNI-02 | Engine facade parity (integration) | golden inputs | run through `Engine` | same as PAR-03 within tolerance | ⬜ Pending |
| JNI-03 | Bad params length (negative) | params of the wrong size | create | error status / null handle | ⬜ Pending |
| JNI-04 | State layout (validation) | engine after the golden run | getState | indices match the documented layout (named-index test) | ⬜ Pending |
| JNI-05 | Destroy twice / null handle (edge) | — | call | no crash; error status | ⬜ Pending |
| JNI-06 | No exception escapes (validation) | force an internal error | push | status returned or `IllegalStateException` (device test in 6.6) | ⬜ Pending |

**7. Verification Checklist**
```bash
cmake -S cpp -B build/cpp -DABRAXAS_BUILD_TESTS=ON -DABRAXAS_BUILD_JNI=ON
cmake --build build/cpp --config Release && ctest --test-dir build/cpp -C Release --output-on-failure
```

**8. Milestone Completion Criteria:** JNI-01…05 ✅. JNI-06 is completed in 6.6.

**9. Git Checkpoint**
```bash
git status
git add cpp/include/abraxas/engine.hpp cpp/src/jni_bridge.cpp cpp/CMakeLists.txt cpp/tests/test_engine.cpp
git commit -m "feat(cpp): engine facade and exception-safe JNI bridge"
# pre-push routine (§0.5)
git push origin main
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <6.4-hash> && git push origin main`.

---

## Milestone 6.5 — Android Studio scaffold (`android/`)

**1. Milestone Name:** 6.5 Kotlin app: activity, foreground sensor service, JNI binding
**Depends On:** 6.4

**2. Objective:** A buildable Android app that collects **uncalibrated** high-rate IMU and raw GNSS on-device, runs the C++ engine through JNI, and shows its state. Offline, with no Google Play Services (P-14).

**3. Tasks to Complete**
- [ ] Gradle Kotlin DSL project, created via Android Studio's "Empty Views Activity" template, then trimmed. **Record** the generated AGP, Kotlin, Gradle, compileSdk and NDK versions in `android/README.md` (they are not guessed in advance). `minSdk 26`.
- [ ] `externalNativeBuild { cmake { path = file("../../cpp/CMakeLists.txt") } }` with `-DABRAXAS_BUILD_JNI=ON`, `abiFilters` `arm64-v8a`, `x86_64`, and C++ flags `-ffp-contract=off`.
- [ ] `JniBridge.kt`: `external fun` declarations, `System.loadLibrary("abraxas_jni")`, and Kotlin constants for the params and state array layouts (mirroring `engine.hpp`).
- [ ] `SensorService.kt`: a foreground service (`foregroundServiceType="location"`) with a `HandlerThread`. Sensors: `TYPE_ACCELEROMETER_UNCALIBRATED` and `TYPE_GYROSCOPE_UNCALIBRATED` at `samplingPeriodUs = 10_000` (100 Hz request). Fall back to the calibrated types if absent, and flag it. Pass `values[0..2]` (raw) to the engine, and log `values[3..5]` (the OS bias estimate) only for comparison. Location: `LocationManager.requestLocationUpdates(GPS_PROVIDER, 1000L, 0f, listener, looper)`. Timestamps: `SensorEvent.timestamp` and `Location.elapsedRealtimeNanos` (the same clock base).
- [ ] `MainActivity.kt`: runtime permissions (`ACCESS_FINE_LOCATION`, `POST_NOTIFICATIONS` on API 33+), a start/stop service button, and a text panel with mode, position, σ_h, biases and the measured sensor rates. No map tiles (offline).
- [ ] Manifest: `ACCESS_FINE_LOCATION`, `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_LOCATION` (API 34+), `POST_NOTIFICATIONS`. `HIGH_SAMPLING_RATE_SENSORS` is **not** needed at 100 Hz (it is only required above 200 Hz on Android 12+), and leaving it out is documented.
- [ ] Local JVM unit tests for the pure-Kotlin parts (array-layout constants, rate meter).

**4. Files / Modules Affected:** `android/settings.gradle.kts`, `android/build.gradle.kts`, `android/gradle/wrapper/*`, `android/app/build.gradle.kts`, `android/app/src/main/AndroidManifest.xml`, `android/app/src/main/java/org/abraxas/dr/{MainActivity,SensorService,JniBridge}.kt`, `android/app/src/test/...`, `android/README.md`.

**5. Implementation Guidance**
- **Why uncalibrated sensors:** the OS's online calibration silently changes the biases (steps) underneath the ESKF's bias states. Raw data plus our own bias estimation is consistent with the simulator's error model.
- **Device frame:** the Android sensor frame equals the project's `d` frame, so no axis remapping is needed (unlike the browser path, which needs the deg/s → rad/s conversion). Mount alignment isn't ported yet, so the on-device engine takes `C_d^b` from a calibration value (params array) entered from a Python mount estimate, or the nominal cradle mount. This is a documented limitation.
- **Trap:** sensor callbacks on the main thread drop samples. Always register with a background `Handler`.
- **Trap:** `gradle-wrapper.jar` *is* normally committed. `local.properties` (SDK path) is **not**.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| AND-01 | Debug build (validation) | Android Studio + NDK | `./gradlew assembleDebug` | APK builds for both ABIs | ⬜ Pending |
| AND-02 | JVM unit tests (regression) | — | `./gradlew testDebugUnitTest` | green | ⬜ Pending |
| AND-03 | Layout constants mirror C++ (validation) | — | a test compares the Kotlin constants with values parsed from `engine.hpp` by a Gradle task | equal | ⬜ Pending |
| AND-04 | Permissions flow (manual) | device | first launch; deny, then grant | clear rationale; the service starts only after a grant | ⬜ Pending |
| AND-05 | Measured sensor rates (manual) | device | run 60 s | IMU and GNSS rates displayed and recorded (no assumed numbers) | ⬜ Pending |
| AND-06 | Uncalibrated fallback (edge) | emulator without uncalibrated sensors | start | falls back; flag shown | ⬜ Pending |
| AND-07 | No network permission (security/offline) | merged manifest | inspect | no `INTERNET` permission requested | ⬜ Pending |

**7. Verification Checklist**
```bash
cd android
./gradlew assembleDebug testDebugUnitTest
./gradlew :app:processDebugManifest && grep -c "android.permission.INTERNET" app/build/intermediates/merged_manifest/debug/AndroidManifest.xml   # expect 0
```

**8. Milestone Completion Criteria:** AND-01…03 and AND-06/07 ✅. AND-04/05 ✅ on one physical device (model recorded in `android/README.md`).

**9. Git Checkpoint**
```bash
git status                                     # android/local.properties, android/**/build must NOT appear
git add android/settings.gradle.kts android/build.gradle.kts android/gradle/ android/gradlew android/gradlew.bat android/app/build.gradle.kts android/app/src/ android/README.md
git commit -m "feat(android): Kotlin scaffold with uncalibrated sensor service and JNI engine binding"
# pre-push routine (§0.5)
git push origin main
```
*Must NOT be committed:* `android/local.properties`, `android/.gradle/`, `android/**/build/`, `*.keystore`, `*.jks`, `android/.idea/`.

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <6.5-hash> && git push origin main`.

---

## Milestone 6.6 — `ReplayManager.kt`, on-device parity & emulator CI

**1. Milestone Name:** 6.6 Offline trace replay on emulator/device
**Depends On:** 6.5

**2. Objective:** Run the golden trace through the real JNI library on an emulator or device and compare the result with the Python reference. This proves the whole on-device path without needing a drive.

**3. Tasks to Complete**
- [ ] `abraxas export-golden --android --out android/app/src/main/assets/replay/`: a compact trace (60 s) plus the expected final state and checkpoints (hex floats; `java.lang.Double.parseDouble` accepts hex-float strings).
- [ ] `ReplayManager.kt`: streams the asset CSV through `JniBridge` at `--speed max` or real time, and exposes progress plus the final state. A UI button "Run replay self-test" shows PASS/FAIL with the measured max difference.
- [ ] Instrumented test `ReplayParityTest` (`androidTest`): runs the replay and asserts the tolerances from 6.3 (6.3's are for x86_64/arm64 Clang with `-ffp-contract=off`; record what was measured on each ABI).
- [ ] JNI-06 device check: force an error path and assert an `IllegalStateException` or error status, with no crash.
- [ ] CI workflow `.github/workflows/ci.yml`: a Python job (lint, tests, `abraxas all --quick`, determinism), a C++ job (CMake + CTest on ubuntu), and an Android job (`assembleDebug`, `testDebugUnitTest`, plus an emulator `connectedDebugAndroidTest` via a maintained emulator-runner action, with the version recorded when added). The workflow has no secrets.

**4. Files / Modules Affected:** `android/app/src/main/java/org/abraxas/dr/ReplayManager.kt`, `android/app/src/main/assets/replay/*`, `android/app/src/androidTest/.../ReplayParityTest.kt`, `.github/workflows/ci.yml`, `abraxas/io/golden.py`.

**5. Implementation Guidance**
- **Why replay:** it is the only deterministic, drive-free proof that sensors → JNI → C++ → state works on the target ABI. It mirrors the Python `abraxas replay`.
- **Trap:** reading a large asset on the main thread triggers ANRs. Use a coroutine on `Dispatchers.Default`.
- **Trap:** emulator ABI x86_64 vs device arm64 can differ in the last ulps of `libm`. That is why parity is tolerance-based, with the measured values recorded per ABI.

**6. Test Cases**

| Test Case ID | Test Scenario | Preconditions | Steps | Expected Result | Status |
|---|---|---|---|---|---|
| RPL-01 | Replay parity on the emulator (integration) | x86_64 emulator | `./gradlew connectedDebugAndroidTest` | within tolerance; measured max recorded | ⬜ Pending |
| RPL-02 | Replay parity on a device (integration, manual) | arm64 phone | self-test button | PASS; numbers recorded | ⬜ Pending |
| RPL-03 | Corrupt asset (negative) | truncated CSV | replay | a clean error message, no crash | ⬜ Pending |
| RPL-04 | Asset matches the golden source (regression) | — | `abraxas export-golden --android --check` | identical | ⬜ Pending |
| RPL-05 | JNI exception safety (validation) | forced error | call | handled (JNI-06) | ⬜ Pending |
| RPL-06 | CI green (release) | push to a branch | GitHub Actions | all jobs pass | ⬜ Pending |

**7. Verification Checklist**
```bash
python -m abraxas export-golden --android --out android/app/src/main/assets/replay --check
cd android && ./gradlew connectedDebugAndroidTest     # emulator running
```

**8. Milestone Completion Criteria:** RPL-01, 03, 04, 05 and 06 ✅. RPL-02 ✅ on one device.

**9. Git Checkpoint**
```bash
git status
git add android/app/src/main/java/org/abraxas/dr/ReplayManager.kt android/app/src/main/assets/replay/ android/app/src/androidTest/ .github/workflows/ci.yml abraxas/io/golden.py
git commit -m "feat(android): replay manager with on-device parity test and CI pipeline"
# pre-push routine (§0.5)
git push origin main
git tag -a phase-6-complete -m "Phase 6 complete: on-device portability" && git push origin phase-6-complete
```

**10. Rollback / Recovery:** Not pushed: `git reset --soft HEAD~1`. Pushed: `git revert --no-edit <6.6-hash> && git push origin main`. Anchor: `git switch -c recovery/p6 phase-5-complete`.

---

## Phase 6 Completion Checkpoint

| Item | Content |
|---|---|
| Completed milestones | 6.1 – 6.6 |
| Tests passed | `ctest --test-dir build/cpp`; `./gradlew assembleDebug testDebugUnitTest connectedDebugAndroidTest`; CI green. Key gates: PAR-02/03 (parity), CPP-11 (no allocation), AND-07 (no INTERNET permission), RPL-01 |
| Known issues / limitations | Mount alignment, ML and map matching are not yet ported (Python-only). On-device `C_d^b` comes from calibration or the nominal mount. Parity is tolerance-based across ABIs (measured values recorded). Background execution limits vary by OEM |
| Git commit / hash | `phase-6-complete` → `<hash>` |
| Overall verification | The golden trace replays within tolerance on an emulator and a device |
| Go / No-Go for release | **GO** to the Final Release Checklist if all gates pass |

---

# Final Release Checklist

Tick every line before tagging `v1.0.0` (or the SIH submission tag).

### Functionality
- [ ] `abraxas all` runs end to end offline from a fresh clone and regenerates `docs/RESULTS.md` byte-identically (REP-01, DET-07).
- [ ] All five ablation rungs run; `experiments/ablation.csv` and `ablation_summary.csv` were produced by the CLI.
- [ ] Mode machine AIDED → DENIED → RECOVERING → AIDED verified in simulation (FU-01) and replay (DB-04).
- [ ] Every position output carries a PSD covariance and its ellipses (FU-02, DB-09).
- [ ] Live demo works phone → HUD over HTTPS on the LAN (LV-07), and the replay demo works with no phone (`abraxas replay --serve`).
- [ ] Android app builds, collects sensors, and passes the replay self-test (RPL-01/02).

### Testing
- [ ] `python -m pytest -q` green; `python -m pytest -m "slow or integration"` green.
- [ ] Coverage report generated (`--cov=abraxas`), with the number recorded rather than claimed in advance.
- [ ] Jacobian (JAC-01), consistency (CNS-01/03/04), causality (ML-03), leakage (ML-05/06), no-snapping (MM-05) and determinism (DET-01) gates all ✅.
- [ ] C++ CTest green and parity measured (PAR-02/03); Android unit and instrumented tests green.
- [ ] Every manual test in `docs/LIVE_DEMO.md` executed, with dates and device models recorded.

### Security & offline
- [ ] `tests/test_offline.py` green: the core pipeline makes no network calls (G1).
- [ ] No secrets, certificates or keys in the repo: `git ls-files | grep -Ei '\.(pem|key|crt|p12|jks|keystore)$|(^|/)\.env'` prints nothing.
- [ ] History scan: `git log --all --name-only --format= | grep -Ei 'certs/|\.pem$|\.key$|\.env'` prints nothing.
- [ ] Server: token required (SV-02/03), message size and rate limits (SR-06, SV-07), binds the LAN only when asked, documented firewall advice.
- [ ] No real personal location data committed: `data/sessions/` is untracked, and fixtures are synthetic (LV-04, LV-08).
- [ ] Android manifest requests no `INTERNET` permission (AND-07).
- [ ] Third-party licenses present for vendored code (Leaflet BSD-2 in `static/vendor/leaflet/LICENSE`), and OSM attribution visible in the HUD.

### Performance (measured, never assumed)
- [ ] Python per-step fusion latency p50/p95 measured and recorded with machine info (not in RESULTS.md determinism scope).
- [ ] ML NumPy inference latency recorded (MDL-09).
- [ ] C++ ns/step recorded (CPP-13); zero heap allocation in the step path (CPP-11).
- [ ] Live server latency p50/p95 recorded in the session summary (5.5).

### Deployment
- [ ] `requirements.lock` installs cleanly into a fresh venv on Python 3.11 and 3.13 (P-01 range ends).
- [ ] `run_stream.py --ssl` generates certs on first run, and the README explains the one-time certificate warning on phones.
- [ ] A debug APK is built by CI and attached to the release (the release APK signing key is never committed).
- [ ] The `v1.0.0` tag points at a commit where every phase tag's gates pass.

### Documentation
- [ ] `README.md`: purpose, the SIMULATION disclaimer, quick start, reproduce commands, live demo steps, Android steps, limitations.
- [ ] `docs/MATH.md` complete (§1–12), and every module's `MATH.md §N` citation resolves (CON-02).
- [ ] `docs/RESULTS.md` generated (never hand-edited) with provenance.
- [ ] `docs/LIVE_DEMO.md` with the manual protocols and recorded measured values (labeled LIVE, no ground truth).
- [ ] `docs/STREAM_SCHEMA.json` generated from the pydantic models.
- [ ] Known limitations consolidated from every Phase Completion Checkpoint into the README.

### Git repository cleanliness
- [ ] `git status` clean; no large files (`git ls-files -z | xargs -0 du -ch | tail -1` reviewed; nothing over 5 MB).
- [ ] `.gitignore` covers every §0.5 "never commit" path; `git check-ignore` verified for `data/`, `models/`, `certs/`, `build/`, `android/local.properties`.
- [ ] **Zero AI co-author attribution:** `git log --all --format=%B | grep -i "co-authored-by"` prints **nothing**.
- [ ] **Author identity check:** `git log --all --format='%an <%ae> | %cn <%ce>' | sort -u` lists only team members' own Git identities.
- [ ] No AI-tool attribution in `README.md`, `pyproject.toml`, source headers or comments: `git grep -niE "co-authored-by|generated (with|by) (claude|chatgpt|copilot|gpt)"` prints nothing.
- [ ] Phase tags `phase-0-complete` … `phase-6-complete` and the release tag pushed.
- [ ] Before the final push: `git log -n 3 --format='%h | author: %an <%ae> | committer: %cn <%ce>%n%B---'` reviewed by the person pushing.

---

## Appendix A — Spec-to-milestone traceability

| Spec requirement | Milestone(s) | Proving test(s) |
|---|---|---|
| Offline-first, no external datasets | 0.1, 1.6, 4.6 | SET-09, SIM-08, DET-03, SV-11 |
| Single seeded Generator, bit-identical | 0.2, 4.6 | CFG-07/08, SET-04/05, DET-01, ABL-03 |
| Honest metrics, simulation label | 0.2, 4.3–4.5 | CFG-10, REP-01/02/03 |
| ENU / ISO FRD / Android frames, Hamilton quaternions, `C_d^n = C_b^n C_d^b` | 0.3–0.5 | FR-06/07/08, CON-03 |
| Exact Bowring WGS-84 ↔ ENU | 0.4 | GEO-01…07 |
| C¹-continuous analytic trajectory | 1.1 | TRJ-04…07 |
| Exact discrete Gauss–Markov biases, seeded mount, vibration | 1.3–1.4 | SN-02…07, SI-04/07 |
| Noise-free 1e-6 round-trip | 1.6 (+2.1 convergence) | SIM-01, INS-03 |
| Trapezoidal + quaternion-exponential INS | 2.1 | INS-02/03 |
| 15-state ESKF, Van Loan / Taylor, Joseph, χ², NIS | 2.2–2.3 | JAC-01…04, EK-06…08, GAT-01…06 |
| ZUPT/ZARU hysteresis, adaptive NHC with bias protection | 2.4–2.5 | ZU-02/05, NHC-03/04 |
| Online mount alignment | 2.6 | MNT-01…05 |
| Causal 0.5/1/2 s features (statistical, jerk, spectral) | 3.1 | ML-02/03/04 |
| Quantile GBT [q10, q50, q90], NumPy fallback, ONNX | 3.3 | MDL-01/02/07 |
| No route leakage | 3.2, 4.4 | ML-05…08, ABL-04 |
| Uncertainty + χ² gate (accept/down-weight/reject) | 3.5 | GT-01…09 |
| Soft 1-D map matching, no snapping | 4.1 | MM-05, MM-09 |
| Metrics (ATE, RMSE, CEP, drift %, heading, TTR, NIS) | 4.3 | MET-01…11 |
| 5-rung ablation, RESULTS.md, ablation.csv, 4-panel plot | 4.4–4.5 | ABL-*, REP-* |
| Calibrated uncertainty for every blackout position | 2.7, 3.5, 4.2 | CNS-04, GT-08, FU-02/03 |
| `run_stream.py --ssl`, mobile.html, Sensor Logger fallback | 5.1–5.3 | SV-*, MB-*, SR-11 |
| Dark Leaflet HUD, 1σ/2σ cone, mode badge, biases, [B]/[R] | 5.4 | DB-01…09 |
| C++17 header-only core with documented parity | 6.1–6.3 | CPP-*, PAR-02/03 |
| JNI bridge, Android scaffold, ReplayManager | 6.4–6.6 | JNI-*, AND-*, RPL-* |
| Zero AI co-author attribution | 0.1, every checkpoint, release | SET-06, release checklist git checks |
