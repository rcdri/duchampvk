#!/data/data/com.termux/files/usr/bin/bash
# Builds the driver layer and the benchmark into out/.
set -eu; cd "$(dirname "$0")"; mkdir -p out
F="-O2 -Iinclude -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Wno-sign-compare"
${CC:-clang} $F --target=aarch64-linux-android30 -fno-emulated-tls -mcpu=cortex-a715 -fPIC -shared -fvisibility=hidden -Wl,-z,defs -Wl,-soname,libvulkan_duchampvk.so src/duchampvk.c -o out/libvulkan_duchampvk.so -ldl -llog &
if [ -f bench/gen/mc_vs.h ]; then clang $F -std=gnu2x bench/bench.c -o out/bench -ldl -lm & else echo "no benchmark: bench/gen is missing, see mkshaders.py"; fi
for j in $(jobs -p); do wait "$j"; done
