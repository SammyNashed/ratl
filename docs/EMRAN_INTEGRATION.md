# Emran integration — measured record

Emran is RATL's first integrator. This records what integrating actually cost,
measured rather than estimated.

## Status

| Step | Status |
|---|---|
| RATL wired into Emran (composite build) | done |
| Real usage site (`RecitationAssessor`) | done |
| Model bundled in app assets, hash-verified on load | done |
| Emran builds with RATL | done |
| APK / AAB size impact | **measured** |
| Integrated RAM on the device | **blocked** — see below |

Integration was performed against the `emran.zip` snapshot dated 2026-08-14,
extracted to `C:\Users\sammy\emran-ratl`. The original working directory
(`C:\Android-Projects\Emran`) no longer exists. If a newer copy exists, these
changes must be re-applied there; they are small and additive.

## What changed in Emran

Three edits and one new file:

1. `settings.gradle.kts` — `includeBuild("C:/Users/sammy/ratl")`
2. `app/build.gradle.kts` — `implementation("ai.ratl:ratl-android:1.0.0-SNAPSHOT")`,
   ABI splits, and `noCompress` for the `.onnx` graph
3. `app/src/main/assets/ratl/` — the model and `vocab.json`
4. `app/src/main/java/com/example/recitation/RecitationAssessor.kt` — the
   integration itself

RATL's `minSdk` was lowered 26 → 24 to match Emran rather than force Emran up.
ONNX Runtime supports 21+, so this costs nothing.

No RATL model, decoder, core logic or gate result was changed.

## Size impact — measured

Debug builds, same configuration before and after.

| Artifact | Bytes | MB |
|---|---|---|
| Emran baseline APK (no RATL) | 24,646,759 | 23.5 |
| Emran + RATL, **arm64-v8a** | 75,710,047 | 72.2 |
| Emran + RATL, armeabi-v7a | 70,296,653 | 67.0 |
| Emran + RATL, universal (all ABIs) | 131,098,850 | 125.0 |
| Emran + RATL, **AAB** | 79,200,004 | 75.5 |

**Incremental cost of RATL on arm64-v8a: 51,063,288 bytes (48.7 MB).**

That splits almost exactly into:

- **31.0 MB** — the ONNX graph, stored uncompressed so first load is fast
- **17.7 MB** — ONNX Runtime native libraries for one ABI

### The universal-APK trap

A universal APK carries ONNX Runtime for **four** ABIs — roughly 68 MB of
native code, most of it for devices the app will never run on. That is the
difference between 125 MB and 72 MB and it is entirely avoidable.

**Integrators should ship an App Bundle or per-ABI splits.** Google Play
delivers only the matching ABI, so a real user download is closer to the 72 MB
figure, less Play's compression. Emran's build now enables ABI splits.

If 31 MB of install size matters more than offline-from-first-launch, the model
can be downloaded on first use instead of bundled — see
[`MODEL_DISTRIBUTION.md`](MODEL_DISTRIBUTION.md).

## Integrated RAM — not yet measured

The standalone RATL benchmark measured **350.7 MB peak RSS** on the Redmi
Note 12 Pro+ 5G, against the 400 MB G6 ceiling. That was a bare instrumentation
process.

**Emran + RATL memory is not simply additive and must not be reported as such.**
Emran is a full Compose application with Room, Glance widgets and an image
loader already resident; the JVM heap, the ONNX arena and the graphics stack
overlap and share pages. The integrated figure could plausibly land either side
of a naive sum, which is exactly why it has to be measured.

`RatlIntegrationMemoryTest` is written and builds. It measures, on the real
device, in one process:

1. baseline RSS with RATL never loaded
2. RSS with the engine constructed but idle, plus model load time
3. RSS during batch assessment at 6 s, 12 s and 20 s
4. RSS during streaming in 500 ms chunks
5. peak RSS from `/proc/self/status VmHWM`
6. RSS after `release()`

### Blocker

Installing Emran on the device fails:

```
INSTALL_FAILED_USER_RESTRICTED: Install canceled by user
```

This is MIUI/HyperOS blocking USB installation of a normal application. RATL's
own instrumentation APK installed fine because `testOnly` APKs are exempt;
Emran's is a real app and is not.

**Fix, on the phone:** Settings → Additional settings → Developer options →
enable **"Install via USB"** (MIUI requires a signed-in Mi account for this,
and sometimes an active SIM). Some builds also have **"USB debugging (Security
settings)"**, which must be enabled to install and grant permissions over USB.

Once that is on:

```bash
cd C:/Users/sammy/emran-ratl
adb install -r -t app/build/outputs/apk/debug/app-arm64-v8a-debug.apk
adb install -r -t app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb shell am instrument -w -r \
  -e class com.example.recitation.RatlIntegrationMemoryTest \
  com.aistudio.imad.salah.tracker.test/androidx.test.runner.AndroidJUnitRunner
adb logcat -d -s RATL-EMRAN:I
```

Until it runs, the honest position is: **integrated RAM is unmeasured, and the
350.7 MB standalone figure is not a substitute for it.**
