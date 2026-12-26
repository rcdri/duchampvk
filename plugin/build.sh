#!/data/data/com.termux/files/usr/bin/bash
# Builds duchampvk-plugin.apk. The signing key is created once and must be kept for updates.
set -eu; cd "$(dirname "$0")"; ../driver/build.sh
rm -rf out; mkdir -p out/lib/arm64-v8a; cp ../driver/out/libvulkan_duchampvk.so out/lib/arm64-v8a/
# Zalith looks for liblinkerhook.so next to the driver, so the plugin has to carry it (GPL-3.0, built from Zalith's source).
H=../launcher/ZalithLauncher/src/main/jni/linkerhook
clang++ --target=aarch64-linux-android30 -O2 -fPIC -fno-exceptions -fno-rtti -c $H/linkerhook.cpp -o out/a.o
clang --target=aarch64-linux-android30 -O2 -fPIC -c $H/linkerns.c -o out/b.o
clang --target=aarch64-linux-android30 -shared -Wl,-z,global -Wl,-z,defs -Wl,-soname,liblinkerhook.so out/a.o out/b.o -o out/lib/arm64-v8a/liblinkerhook.so -ldl
llvm-strip out/lib/arm64-v8a/liblinkerhook.so
llvm-strip out/lib/arm64-v8a/libvulkan_duchampvk.so
aapt package -f -M AndroidManifest.xml -I "$HOME/Android/Sdk/platforms/android-36/android.jar" -F out/raw.apk
(cd out && aapt add raw.apk lib/arm64-v8a/*.so >/dev/null); zipalign -f -p 4 out/raw.apk out/aligned.apk
if [ ! -f signing.p12 ]; then (umask 077; head -c 24 /dev/urandom | base64 > signing.pass
  keytool -genkeypair -keystore signing.p12 -alias duchampvk -storepass:file signing.pass -keyalg RSA -keysize 3072 -validity 9999 -dname CN=duchampvk 2>/dev/null); fi
apksigner sign --ks signing.p12 --ks-pass file:signing.pass --out duchampvk-plugin.apk out/aligned.apk; apksigner verify duchampvk-plugin.apk && ls -la duchampvk-plugin.apk
