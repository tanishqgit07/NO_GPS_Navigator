# Abraxas DR on Android

The app runs the C++ port of the default fusion pipeline (rung 2: 20-state ESKF with ZUPT/ZARU/NHC and online
mount estimation) through JNI (`cpp/src/jni_bridge.cpp`, library `libabraxas_jni.so`). It has two modes:

- **SIMULATION replay self-test.** Streams the committed golden trace (`tests/golden`, copied into
  `assets/replay/` when the app is built) through the native engine and compares every checkpoint with the
  Python reference. The result is PASS or FAIL, with the maximum differences.
- **LIVE**, labelled "LIVE: reference is phone GNSS, not ground truth". This mode uses three phone inputs:
  - the uncalibrated accelerometer and gyroscope at 100 Hz (the calibrated types are a fallback, and the app flags it when they are used);
  - `LocationManager.GPS_PROVIDER` fixes at 1 Hz;
  - a foreground location service.
  
  Accelerometer and gyroscope events are merged onto a uniform 100 Hz grid by linear interpolation
  (`ImuResampler`), because the engine integrates with a fixed dt. Rates are measured and shown. There is no
  INTERNET permission, and nothing leaves the phone.

## Demo screen

One screen, dark theme (colors from the web HUD in `abraxas/io/static/dashboard.html`):

- **Track view** (`TrackView`, plain Canvas): estimated ENU track (blue, amber underlay while GNSS-DENIED), GNSS
  fixes (green dots; hollow = withheld from the engine), the current 95 % confidence ellipse (from `P_pos`,
  k = sqrt(chi2_2(0.95)) = 2.448), follow camera that zooms to keep the last 20 s and the ellipse in view, scale bar,
  north arrow (north is up).
- **Mode badge**: INIT grey, GNSS-AIDED green, GNSS-DENIED (DR) amber, RECOVERING blue. Readouts: speed, heading,
  1-sigma horizontal (largest axis), time in the current DR stretch.
- **SIMULATION**: "Run replay self-test" (PASS/FAIL text as before) and "Play SIMULATION 1x / 10x", which runs the
  same golden trace (synthetic urban canyon, outage 40-70 s) and plays it on the track view, labelled SIMULATION.
- **LIVE**, labelled "LIVE: reference is phone GNSS, not ground truth". "Simulate GNSS blackout" keeps receiving
  phone fixes but withholds them from the engine. While it is on, each withheld fix is compared with the DR
  estimate (moved to the fix time with its velocity, gap clamped to 2 s) and the banner shows "error vs phone GNSS
  (not ground truth)": now and max for the window. This is not a ground-truth error; phone GNSS itself is off by
  metres.
- **Session CSV**: every LIVE session is written to
  `Android/data/org.abraxas.dr/files/sessions/session_<date>.csv` (5 Hz `est` rows: mode, lat/lon/h, ENU, velocity,
  heading, sigma_h, horizontal P; `fix` rows: raw phone fix, `withheld` flag, `err_vs_phone_m`). "Share session CSV"
  sends the newest file through the Android share sheet (own read-only `SessionFileProvider`, no AndroidX, no
  INTERNET permission).
- The screen stays on during LIVE; the foreground notification stays. The track lives in the process (survives
  rotation); after process death the service is gone too and the CSV on disk is what remains.

![SIMULATION playback during the 40-70 s outage](../docs/figures/android_replay_simulation.png)
![LIVE blackout on the emulator with mock fixes](../docs/figures/android_live_blackout_emulator.png)

The second picture is the emulator with `adb emu geo fix` mock fixes and a static emulated IMU: the engine never
leaves INIT (no motion to align heading), so the estimate stays put while the withheld fixes move on, and the
"error" is just the distance driven by the mock. It shows the UI path, not DR accuracy.

## How to demo in a car (passenger operates the phone)

1. Mount the phone firmly (cradle, not loose on a seat). Driver drives; the passenger handles the phone.
2. Open the app, tap **Play 10x** once to show the SIMULATION run (outage 40-70 s, ellipse grows, then RECOVERING).
3. Tap **Start LIVE**, grant precise location and notifications. Keep the car still for ~10 s.
4. Drive with a few speed changes on a straight road until the badge turns **GNSS-AIDED** green.
5. On a straight or gently curving road, tap **Simulate GNSS blackout**. The badge turns **GNSS-DENIED** amber,
   hollow green dots show where the phone says you are, the blue track is DR, the ellipse grows, and the banner
   counts the error vs phone GNSS.
6. After **60 s**, tap the button again to release. Watch **RECOVERING** blue, then **GNSS-AIDED** green.
7. Drive a minute aided, then do a second **60 s** blackout (ideally with a turn in it) and release.
8. Tap **Stop LIVE**, then **Share session CSV** to send the file to a laptop (Quick Share, Drive, mail).
   Say clearly that the error is against phone GNSS, not ground truth.

## Versions

AGP 8.7.3, Gradle 8.10.2 (wrapper), Kotlin 1.9.24, JDK 17, compileSdk/targetSdk 35, minSdk 26,
NDK 27.0.12077973, CMake 3.22.1, ABIs arm64-v8a and x86_64. Native flags: `-ffp-contract=off -fno-fast-math`
(no FMA contraction, so results match the host and the Python reference to rounding).

## Build and test

```
cd android
./gradlew assembleDebug testDebugUnitTest      # APK: app/build/outputs/apk/debug/app-debug.apk
./gradlew connectedDebugAndroidTest            # needs a device or emulator: replay parity + JNI checks
```

`local.properties` (gitignored) needs `sdk.dir=C:/Android/sdk`, or set ANDROID_HOME.

ML speed model (rung 3): the Gradle task `modelAsset` packages `models/speed_q.abxm` as `assets/ml/speed_q.abxm`.
Create it with `python -m abraxas export-model-asset` after training, or pass `-Pabraxas.python=<python with
abraxas>` and Gradle exports it from `models/speed_q.npz`. Without a model the APK still builds; the engine then
reports "ML: off (no model)" through `nativeGetMl` and runs exactly as rung 2. APK size (debug, both ABIs): 2.35 MB
before the ML port, 2.78 MB with the ML code and the rung-3 replay set, 3.10 MB with the 708 kB model asset
(321 kB compressed).

## Measured replay parity per ABI

The tolerance is rel 1e-9 plus abs 1e-12 (from `tests/golden/manifest.json`). There are 80 checkpoints at 1 Hz.

| ABI | where | result | lat/lon | height | p,v | heading | P_pos | ba,bg |
|---|---|---|---|---|---|---|---|---|
| x86_64 | emulator, API 35, 2026-12-08 | PASS 80/80, 0 mode mismatches | 3.6e-15 | 9.3e-10 (rel 1.8e-12) | 2.0e-12 (rel 2.5e-11) | 1.7e-13 deg | 9.7e-12 | 7.8e-15 |
| arm64-v8a | not measured yet | press "Run replay self-test" on a phone and record it here | | | | | | |
| x86_64, rung 3 | emulator, API 35, 2026-12-08 | PASS 80/80, 29/29 ML decisions identical | 3.6e-15 | 9.3e-10 | 3.2e-12 | 3.4e-13 deg | 3.3e-12 | 7.4e-15 |

The rung-3 row (`MlReplayParityTest`, golden model from `tests/golden/ml`) also compares every ML prediction:
q10/q50/q90, sigma and NIS within rel 2.0e-12. With the production model on the same stream (SIMULATION, no
reference): 29 predictions, 21 accepted, 8 down-weighted.

The table gives max absolute differences, with relative differences where they are informative. The x86_64
row was produced by `ReplayParityTest` (logcat tag `AbraxasParity`). The arm64 library is built and packaged,
but no ARM device or ARM emulator image was available on the build machine.

## Install on your own phone

1. On the phone, enable Developer options (Settings > About phone > tap "Build number" 7 times). Then turn on
   Settings > System > Developer options > USB debugging.
2. Connect the phone by USB and accept the "Allow USB debugging" prompt.
3. On the PC, run:
   `C:\Android\sdk\platform-tools\adb.exe install -r android\app\build\outputs\apk\debug\app-debug.apk`
   As an alternative without adb, copy the APK to the phone, open it in Files, and allow "install unknown apps"
   for that app when Android asks.
4. Open **Abraxas DR** and tap **Run replay self-test**. It should show PASS within about a second.
5. LIVE:
   1. Mount the phone firmly in the car and tap **Start LIVE**.
   2. Grant "Precise" location and notifications.
   3. Keep the car still for a few seconds so the engine can level and detect the stop.
   4. Drive with some speed changes on a straight road; heading alignment needs several GNSS speed-change pairs.
   
   Until alignment the mode is INIT (GNSS-only output). Then it is GNSS-AIDED, and DR during GNSS outages.
   **Stop LIVE** ends the service.

## Limitations

- **Blackout error is against phone GNSS.** The "error vs phone GNSS" includes the phone fix error and the
  time alignment; it is a demo indicator, not a ground-truth accuracy figure.
- **LIVE accuracy is unverified.** Its reference is the phone's own GNSS, so LIVE numbers are not
  ground-truth errors.
- **The ML model is trained on SIMULATION data.** Rung 3 runs on the phone when the model asset is packaged, but its
  speed predictions have not been validated on real drives.
- **Tilted mounts converge slowly.** The online mount estimate needs stops and straight-line accelerations.
  Until it converges, NHC stays off (`mount ok false`).
- **Phone GNSS can be noisy or late.** The engine gates fixes with a chi-square test, adapts R, and handles
  late fixes, as in Python.
