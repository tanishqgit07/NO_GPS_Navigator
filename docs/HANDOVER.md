# Handover: Abraxas DR (SIH 2026, PS 26168)

This page says what is in the repository, how to run each part, what has been measured and what has not.
Accuracy numbers live only in `docs/RESULTS.md`, which `abraxas report` generates. Equations and every tuning
decision, with the seeds it was made on, are in `docs/MATH.md`. **All accuracy figures are SIMULATION**
unless they are labelled LIVE.

## 1. What exists

| Part | Where | State |
|---|---|---|
| Simulator: analytic trajectories, IMU/GNSS/mount error models, 5 scenarios, matched and mismatch noise worlds | `abraxas/sim` | done, seeded |
| Navigation: strapdown INS + 20-state error-state Kalman filter, ZUPT/ZARU, adaptive NHC, online mount estimate, adaptive GNSS noise, RECOVERING mode | `abraxas/nav` | done |
| ML speed pseudo-measurement: quantile gradient-boosted trees with conformal calibration, gated into the filter | `abraxas/ml` | done; trained on train routes, selected on validation, evaluated once on test |
| Soft map matching | `abraxas/nav`, `abraxas/map` | done |
| Ablation R0–R4 with paired bootstrap CIs and the generated report | `abraxas/eval` | done |
| Live demo: phone browser streams sensors to the laptop, cockpit HUD | `run_stream.py`, `docs/LIVE_DEMO.md` | done, tested on the bench |
| C++17 header-only port with golden-file parity against Python | `cpp/` | done, parity 1e-11 to 1e-15 |
| C++ ML speed stage (features, quantile trees, gate) with golden-file parity | `cpp/include/abraxas/ml_*.hpp` | done; the model is exported to a binary ABXM asset |
| Android app (JNI) running rung R3 (R2 + ML speed): self-test of both traces, LIVE mode, track view, simulated GNSS blackout, ML status readout, session CSV | `android/` | done, tested on an x86_64 emulator |

Rungs: **R0** INS only · **R1** + ESKF · **R2** + ZUPT/NHC/mount (the default) · **R3** + ML speed · **R4** + map matching.

## 2. Run it

```bash
python -m venv .venv && source .venv/Scripts/activate      # Linux/macOS: .venv/bin/activate
pip install -r requirements.lock && pip install -e . --no-deps
git config core.hooksPath tools/git-hooks
python -m pytest -q                                         # fast suite
python -m abraxas all                                      # data -> model -> ablation -> docs/RESULTS.md
python -m abraxas run --scenario tunnel --seed 42 --blackout 60 --plot
```

- C++: `cmake -S cpp -B build/cpp -DABRAXAS_BUILD_TESTS=ON && cmake --build build/cpp && ctest --test-dir build/cpp`
- Android: `python -m abraxas train --build --final` (once, writes `models/`), then `python -m abraxas export-model-asset`,
  then `cd android && ./gradlew assembleDebug`, and install with adb (`android/README.md`, "Install on your own phone").
  Without the model asset the app still builds and runs R2, and shows "ML: off".
- Live web demo: `python run_stream.py --ssl` (`docs/LIVE_DEMO.md`).

The slow statistical tests (`pytest -m slow`) and the determinism checks (`pytest -m integration`) take tens of
minutes and are not in CI.

## 3. What the results say (read `docs/RESULTS.md` for the numbers)

- **The filter does the heavy lifting.** R1 (ESKF alone) drifts by tens of metres in a 60 s outage. The vehicle
  constraints (R2) cut that by about an order of magnitude.
- **Map matching (R4) helps** at every outage length.
- **The ML speed model (R3) is honest but weak.** It beats "hold the last GNSS speed", but it is less accurate
  than the filter's own speed estimate. Its improvement in the ablation is statistically significant only for
  30 s outages in the matched noise world. Say this plainly if asked; it is in the report.
- **Confidence cones are calibrated** in the pooled results (95 % coverage near 0.95). Check the "Calibration check"
  section of `RESULTS.md` per scenario before quoting a number for one scenario.

## 4. Not done yet: needs a real phone and a car

1. **arm64 parity.** Install the APK on an ARM phone and press "Run replay self-test". Record the result in the table
   in `android/README.md`.
2. **Drive tests** (playbook MB-04..09, DB-05/06, LV-07): follow "How to demo in a car" in `android/README.md`,
   with two 60 s simulated blackouts, and share the session CSV. The error shown in the app is measured against
   phone GNSS, not ground truth. Say so whenever it is quoted.
3. **Tilted or loose mounts** converge slowly: NHC stays off until the mount estimate is confident. Use a firm cradle.

## 5. Rules the repository enforces

- Train seeds 0–29 and validation seeds 30–39 are for tuning; test seeds 40–49 are for reporting only.
- `docs/RESULTS.md` and `docs/figures/*` are generated; do not hand-edit them.
- When filter code changes, run `python -m abraxas export-cpp-constants` and `python -m abraxas export-golden`,
  then `ctest`, so Python and C++ stay in step (CI checks both).
- `data/`, `models/`, `experiments/runs/`, certificates and APKs are not committed.
