#!/usr/bin/env bash
# M3 - deploy RATL to the SPEC 7.3 benchmark device and measure G5 / G6.
#
# Prerequisites on the phone: Developer options -> USB debugging enabled, and
# "Allow USB debugging" accepted for this computer.
#
# Everything below uses the SDK already installed; nothing is downloaded.
set -euo pipefail

ADB="${LOCALAPPDATA}/Android/Sdk/platform-tools/adb.exe"
GRADLE="$(ls -d ~/.gradle/wrapper/dists/gradle-9.3.1-bin/*/gradle-9.3.1 | head -1)/bin/gradle"

echo "== device =="
"$ADB" devices -l
"$ADB" wait-for-device

echo "== pushing model and fixtures =="
"$ADB" shell mkdir -p /sdcard/ratl/model /sdcard/ratl/pcm
"$ADB" push models/out/ratl-align-v1-e2e-fp32.onnx /sdcard/ratl/model/
"$ADB" push models/out/vocab.json                  /sdcard/ratl/model/

# A spread of clip lengths across the five bench reciters, so RTF is not
# measured on one convenient duration.
for f in \
  eval/bench_pcm/Husary_64kbps/001001.s16 \
  eval/bench_pcm/Alafasy_128kbps/018001.s16 \
  eval/bench_pcm/Abdul_Basit_Mujawwad_128kbps/001007.s16 \
  eval/bench_pcm/Hani_Rifai_192kbps/036001.s16 \
  eval/bench_pcm/Minshawy_Murattal_128kbps/055001.s16 ; do
  [ -f "$f" ] && "$ADB" push "$f" /sdcard/ratl/pcm/ || echo "  (skip $f)"
done

echo "== running the on-device benchmark =="
"$GRADLE" :ratl-android:connectedDebugAndroidTest --console=plain

echo "== results from the device =="
"$ADB" shell cat /sdcard/ratl/g5_g6_result.txt || true
"$ADB" pull /sdcard/ratl/g5_g6_result.txt models/g5_g6_device.txt || true
