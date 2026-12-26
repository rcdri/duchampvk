# DuchampVK

A Vulkan driver layer that makes Minecraft Java 26.4+ run faster, and at all, on the native Vulkan renderer of the POCO X6 Pro (`duchamp`: Dimensity 8300 Ultra, Mali-G615 MC6). It wraps ARM's own driver and is packaged as a driver plugin for [Zalith Launcher 2](https://github.com/ZalithLauncher/ZalithLauncher2).

Made for and tested on exactly one phone: ARM driver r44p1, Android 17 custom ROM, Minecraft 26.4.1. Other devices are untested. Not affiliated with ARM, Mojang, Xiaomi or Zalith. Called MaliVK until 2026-12-26; [nanofuxion/malivk](https://github.com/nanofuxion/malivk) is an unrelated project.

## Use
Install the APK from the [latest release](https://github.com/rcdri/duchampvk/releases/latest), restart Zalith, then select DuchampVK as the driver and Vulkan as the graphics API, both in the general settings and in each game version that has its own.

## What the layer does (`driver/src/duchampvk.c`, `pull.h`)
- Provides `VK_EXT_vertex_attribute_divisor`, the only thing Minecraft 26.4.1 requires that ARM's r44p1 driver lacks. Only divisor 1 works; vanilla uses nothing else.
- Replaces the game's full barrier after every pass and copy with the narrowest one the next command needs. Falls back to full barriers if compute or storage resources appear (some mods).
- Rewrites the terrain vertex shader's SPIR-V to read vertices from a storage buffer instead of a texel buffer. Matches only a shader with one `usamplerBuffer TerrainVertexBuffer`; anything else is left alone.
- Renames small uniform buffers (camera, projection, lighting; at most 1 KB, usage exactly UNIFORM | TRANSFER_DST). The game overwrites them with GPU copies every frame; each write now gets a fresh slot in mapped memory and later descriptors point there, so there is no copy and no wait. Slots are recycled through our own timeline semaphore.
- Skips the zero-weight samples in RGSS texture filtering, which the Fancy preset turns on (`src/rgss.h`). Not bit-exact: 3 of 72.8 million pixels differ, by 1/255.
- Raises the render thread's priority and keeps it on the big cores (`boost()`). While terrain loads, chunk builders fill every core; the render thread then queues for a core or gets stuck on an A510. Children are reset to normal priority and all cores.
- Buffer copies that share no bytes do not wait for each other (`before_copy()`): 100 uploads of 32 KB per frame cost 2.7 ms less; no clear change at the game's usual 17.
- Shades the blur behind menus in blocks of 2x2 pixels (`VK_KHR_fragment_shading_rate`, only `post/box_blur`): its six passes take 3.5 instead of 10.6 ms (`driver/bench/blur.c`). Not exact: 0.9/255 average difference, 42 dB PSNR.
- Overlaps frames: the geometry of the next frame starts while the pixels of this one are still being drawn. In the test frame at 542 MHz: 14.4 instead of 19.2 ms (22.0 with ARM's driver alone). It needs three things:
  - Uploads into buffers that no fragment shader can read (the usage flags and descriptor layouts say which) do not wait for pixels.
  - The finished picture is drawn to the screen instead of copied. ARM's driver treats all transfers alike, so a barrier in front of a copy also holds back the uploads of the next frame. Leaving that barrier out gives wrong pictures (`BENCH_SCREEN=1` shows it).
  - The clear of the water mask, which waits for the previous frame's pixels, is skipped while the mask still holds that value.
- Full-screen depth clears (two per frame, more in menus, about 1.5 ms each in the test) are merged into the next render pass or dropped. `driver/bench/clears.c` compares random command sequences with ARM's driver.
- Works with Iris: it puts a barrier with exact stages in front of every step, on top of the game's own. Those are tracked as well instead of being passed on. Test frame with such barriers (`BENCH_IRIS=1`): 13.0 ms, 20.7 with 1.5.4, 27.2 with ARM's driver alone.
- Saves shaders between starts for Iris too, which brings an empty pipeline cache and never stores it.
- Lets only the final copy wait for a swapchain image (the game makes all GPU work wait).
- Keeps a pipeline cache on disk (the game does not).

Benchmark with the game's own terrain shaders and upload pattern (`BENCH_UNI=1,BENCH_DYN=1`), locked 542 MHz, median undisturbed frame, v1.3 against stock: 17.8 / 24.0 ms without filtering, 21.7 / 33.6 ms with RGSS (`BENCH_RGSS=1`; v1.2 28.1). Render scale 75% without filtering: 14.1 ms.

In the game, flying at render distance 4: v1.3 30-40 FPS with stutter (reported by the player). v1.4, recorded 2026-12-26 with a 120 FPS cap: 93-119 FPS from 10 s after joining, 95% of frames under 12-18 ms. Simulated here with `BENCH_LOAD=10,BENCH_WORK=4,BENCH_SCALE=30`: median 24.7-48.6 / 8.6-9.5 ms, 95th percentile 59-120 / 13-18 ms.

What is left, from that recording (`tools/record.sh`, read-only, needs root):
- Hitches of about 37 ms (at most 90) roughly every 6 s: G1 collections. The render thread slept over 25 ms in 22 of 25 two-second intervals with a collection and in 3 of 44 without.
- Java warm-up: optimised (C2) code grows from 19% to 68% of the render thread's time over about two minutes.
- The big cores drop from 1.7 GHz to 0.9-1.3 GHz after two minutes (thermal limits).

`debug.duchampvk.stats 1` logs every 300 frames where the render thread's time went, for all frames and for those over 25 ms: run (high run time for little work means a slow core), core (waiting for a core), gpu, alloc, other (GC, locks, display).

CPU cost of the layer: about 110 ns per draw on top of ARM's 730 ns, about 230 ns for terrain draws.

## Target
Tuned for a power-saving thermal profile: GPU at most 582 MHz, CPU 1.7-1.9 GHz, sometimes a big core switched off. The project never changes the thermal profile, and should not.

## Commands
- `plugin/build.sh` builds the driver and the APK, in Termux. It needs git, clang, aapt, apksigner, zipalign, a JDK and `android.jar` (API 36) under `~/Android/Sdk`; it downloads Zalith's source into `launcher/` by itself. The first build creates a signing key, `plugin/signing.p12` and `signing.pass`. Keep both, updates need the same key, and never commit them.
- Every merge to `main` builds and publishes a release (`.github/workflows/release.yml`), signed with the repository secrets `SIGNING_P12_BASE64` and `SIGNING_PASS`. The version is `plugin/version` plus the number of merges on `main`. GitHub has no Mali GPU: run the tests below on the phone before merging driver changes.
- `driver/build.sh` builds only the driver, plus the benchmark if its shaders exist (next line).
- `driver/bench/mkshaders.py <assets/minecraft/shaders from the client jar> driver/bench/gen` regenerates the benchmark shaders (Mojang's files, local use only).
- `driver/bench/compare.sh 50 3 1 -- stock=DUCHAMPVK_SYNC=full,DUCHAMPVK_PULL=texel:./libvulkan_duchampvk.so new=A=1:./libvulkan_duchampvk.so` compares at a locked GPU clock (root), then unlocks it. It reports the 20th percentile frame, because whatever is on screen shares the GPU; use 6 or more rounds.
- `BENCH_VERIFY=90 driver/out/bench <driver.so>` hashes every frame of a changing scene; `DUCHAMPVK_SYNC=broken` must give a different hash.
- `driver/out/chain <plugin libs> <cache> <dir with Zalith's libdriver_helper.so>` tests the real loading path with a swapchain, submitting like the game. It checks output, but cannot detect a missing wait: ARM runs those copies in order anyway.
- `driver/out/pulltest in.spv out.spv` runs the shader rewrite alone; check the result with `spirv-val`.

## Switches (root; reset on reboot)
`setprop debug.duchampvk.sync full` turns barrier narrowing off (try this first if something renders wrong), `debug.duchampvk.prio 0` (or `nice`: priority only), `debug.duchampvk.copies 0`, `debug.duchampvk.overlap 0` and `debug.duchampvk.clears 0` (try these if the picture flickers), `debug.duchampvk.blur 0` (try this if the background of menus looks wrong), `debug.duchampvk.rgss 0` (try this if textures look wrong with RGSS), `debug.duchampvk.rename 0` (try this if camera or menus jitter), `debug.duchampvk.pull texel` (try this if terrain looks wrong), `debug.duchampvk.cache 0`, `debug.duchampvk.stats 1`. Output: `logcat -s duchampvk`.

## Tried and rejected (measured 2026-12-25)
- Mesa PanVK 26.3.1: 3.6x slower than ARM's driver on the first benchmark.
- 16-bit shader math: no gain; 16-bit varyings: slower. Other terrain pixel shader variants: 3% at most, and the image changes.
- Merging render passes: about 1%. Lossy framebuffer compression: no gain (lossless is already on).
- Large pages for Java: no gain, memory is too fragmented. GC thread counts, compact object headers: no consistent gain.
- ZGC and Shenandoah need `-XX:-UseNUMA` (Android blocks syscall 236). ZGC: worst hitch 10-21 ms against G1's 32-63 ms in calm play, but about 45% more CPU, 220 MB more RAM and 300-860 ms stalls under heavy allocation. Shenandoah was worse than G1 throughout. G1 stays.
- Skipping waits for copies into idle vertex buffers: 18.0 against 17.8 ms over 12 rounds, not worth the code.
- Class archives for faster startup: a base CDS archive gives no measurable gain on 5,300 game classes, and creating the dynamic or AOT archive hangs on Zalith's Java 25.
- Shorter G1 pauses (`MaxGCPauseMillis` 8 or 20, 4 GC threads, GC threads on big cores): one hitch every few seconds becomes several small dips per second. ZGC at the game's real allocation rate: same worst frame, worse 99th percentile, 160 MB more memory. AOT cache: not possible, the launcher uses Java agents.
- Raising the priority of Java's compiler threads: slower. Minecraft's own data generator with busy threads beside it: 42.0 s normal against 44.4 s raised (6 busy threads), 35.6 against 43.8 s (4 busy threads). `-XX:-UseDynamicNumberOfCompilerThreads`: 40.5 s, also slower.
- Android performance hints: not supported by this ROM.
- Forking Zalith: Microsoft login needs the project's own approved client ID. Zalith draws through a TextureView, which costs an extra copy; a plugin cannot change that.

## Mods
Fabulously Optimized 16.1.0-alpha.2 ran on Vulkan with DuchampVK 1.5 on 2026-12-26, Iris included (no shader pack), without errors from the driver. One recording each, flying at render distance 4, by time since joining; vanilla was capped at 120 FPS, the pack was not:
- 10-35 s: vanilla 93-104 FPS, 95% of frames under 15-18 ms; pack 58-101 FPS, 17-27 ms.
- 35-60 s: vanilla 96-108 FPS, 8 ms of render thread work per frame; pack 98-125 FPS, 6 ms.
- 60-85 s: vanilla 96-109 FPS; pack 104-129 FPS, but its big cores ran at 1.5-1.6 GHz against 1.3-1.4 GHz.
- Hitches are about the same. The pack needs 236 pipelines (vanilla 118) and swapped far more while loading.

Read from the jars:
- Sodium 0.9.4 has an experimental Vulkan path and would use indirect draws here (no VK_EXT_multi_draw on this GPU). It closes the game unless LWJGL is 3.4.3; Zalith 2.9.3 uses 3.4.1. Its own switch: `-Dsodium.checks.issue2561=false`. Its Android check only runs on OpenGL. Our terrain fetch and RGSS rewrites do not apply to its shaders.
- Iris 1.12.5 (part of Fabulously Optimized 16.1.0-alpha.2) makes `vertexPipelineStoresAndAtomics` a requirement for Vulkan. ARM's driver reports it as missing, but it works: `driver/bench/vstore.c` (with `vstore.vert` and `vstore.frag`) gets exact buffer, image and atomic results on screen, off screen and with shared vertices. v1.5 reports it and leaves it out of the device creation request (`debug.duchampvk.vstore 0` turns that off). Works with Iris 1.12.5 without a shader pack. Shader packs that use storage or compute make the layer keep full barriers.
- A new Zalith version has no driver selected and then falls back to ARM's: pick DuchampVK in that version's settings. Zalith's Vulkan Check tests the driver selected there.

## Third-party parts
- `driver/include`: Khronos Vulkan headers, under the licenses stated in the files.
- The APK also contains `liblinkerhook.so`, built from Zalith Launcher 2's source (GPL-3.0). That source is not in this repository, see the build step.
- The benchmark uses Minecraft's own terrain shaders. They belong to Mojang and are not included; `mkshaders.py` makes them from your own copy of the game.
