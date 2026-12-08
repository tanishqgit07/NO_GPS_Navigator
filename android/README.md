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

- **LIVE accuracy is unverified.** Its reference is the phone's own GNSS, so LIVE numbers are not
  ground-truth errors.
- **The ML model is trained on SIMULATION data.** Rung 3 runs on the phone when the model asset is packaged, but its
  speed predictions have not been validated on real drives.
- **Tilted mounts converge slowly.** The online mount estimate needs stops and straight-line accelerations.
  Until it converges, NHC stays off (`mount ok false`).
- **Phone GNSS can be noisy or late.** The engine gates fixes with a chi-square test, adapts R, and handles
  late fixes, as in Python.
