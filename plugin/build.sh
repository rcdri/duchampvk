#!/usr/bin/env bash
# Builds duchampvk-plugin.apk, in Termux or on GitHub (.github/workflows/release.yml sets CC, CXX, STRIP and ANDROID_JAR).
# The signing key is created once and must be kept for updates.
set -eu; cd "$(dirname "$0")"
CC=${CC:-clang} CXX=${CXX:-clang++} STRIP=${STRIP:-llvm-strip} ANDROID_JAR=${ANDROID_JAR:-$HOME/Android/Sdk/platforms/android-36/android.jar}; export CC
# Version: plugin/version, then the number of merges on main. Android only accepts updates with a higher code.
CODE=$(git rev-list --count --first-parent HEAD); VERSION=$(cat version).$CODE
[ -z "$(git status --porcelain)" ] || VERSION=$VERSION-dev   # built from files that are not committed
../driver/build.sh
rm -rf out; mkdir -p out/lib/arm64-v8a; cp ../driver/out/libvulkan_duchampvk.so out/lib/arm64-v8a/
# Zalith looks for liblinkerhook.so next to the driver, so the plugin has to carry it (GPL-3.0, built from this version of Zalith's source).
ZALITH=be191e5d7c318ce0d8bb99ece44e6d91d7dadd79
if [ ! -d ../launcher ]; then git init -q ../launcher; git -C ../launcher fetch -q --depth 1 https://github.com/ZalithLauncher/ZalithLauncher2 $ZALITH; git -C ../launcher checkout -q FETCH_HEAD; fi
H=../launcher/ZalithLauncher/src/main/jni/linkerhook
$CXX --target=aarch64-linux-android30 -O2 -fPIC -fno-exceptions -fno-rtti -c $H/linkerhook.cpp -o out/a.o
$CC --target=aarch64-linux-android30 -O2 -fPIC -c $H/linkerns.c -o out/b.o
$CC --target=aarch64-linux-android30 -shared -Wl,-z,global -Wl,-z,defs -Wl,-soname,liblinkerhook.so out/a.o out/b.o -o out/lib/arm64-v8a/liblinkerhook.so -ldl
$STRIP out/lib/arm64-v8a/liblinkerhook.so
$STRIP out/lib/arm64-v8a/libvulkan_duchampvk.so
mkdir out/m; sed "s/@CODE@/$CODE/; s/@VERSION@/$VERSION/g" AndroidManifest.xml > out/m/AndroidManifest.xml
aapt package -f -M out/m/AndroidManifest.xml -I "$ANDROID_JAR" -F out/raw.apk
(cd out && aapt add raw.apk lib/arm64-v8a/*.so >/dev/null); zipalign -f -p 4 out/raw.apk out/aligned.apk
if [ ! -f signing.p12 ]; then (umask 077; head -c 24 /dev/urandom | base64 > signing.pass
  keytool -genkeypair -keystore signing.p12 -alias duchampvk -storepass:file signing.pass -keyalg RSA -keysize 3072 -validity 9999 -dname CN=duchampvk 2>/dev/null); fi
apksigner sign --ks signing.p12 --ks-pass file:signing.pass --out duchampvk-plugin.apk out/aligned.apk; apksigner verify duchampvk-plugin.apk
echo "$VERSION" > out/version; echo "$ZALITH" > out/zalith; echo "built duchampvk-plugin.apk $VERSION"
