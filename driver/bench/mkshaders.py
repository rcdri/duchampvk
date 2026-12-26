#!/usr/bin/env python3
"""Turn Minecraft's own terrain shaders (unzipped from the client jar) into SPIR-V headers for the benchmark.
usage: mkshaders.py <assets/minecraft/shaders> <outdir>    The output is derived from Mojang's files: local use only."""
import re, subprocess, sys, pathlib
src, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(exist_ok=True)
BIND = {'Globals': 0, 'Projection': 1, 'TerrainUniform': 2, 'Fog': 3, 'Sampler0': 4, 'Sampler2': 5, 'TerrainVertexBuffer': 6, 'ChunkSection': 7}  # 7 is compiled out
def inline(name, seen):
    t = (src / name).read_text()
    def inc(m):
        f = 'include/' + m[1]
        if f in seen: return ''
        seen.add(f); return inline(f, seen)
    return re.sub(r'^\s*#include <minecraft:([^>]+)>', inc, t, flags=re.M)
def fp16(t):
    """Color math in 16 bit; texture coordinates, distances and positions stay 32 bit."""
    t = re.sub(r'uniform sampler2D Sampler0', 'uniform mediump sampler2D Sampler0', t)
    t = re.sub(r'in (vec4 vertexColor|float chunkVisibility)', r'in mediump \1', t)
    t = t.replace('out vec4 fragColor', 'out mediump vec4 fragColor')
    t = re.sub(r'vec4 (sampleNearest|sampleRGSS)\(sampler2D', r'mediump vec4 \1(mediump sampler2D', t)
    t = t.replace('vec4 calculateFinalColor(vec4 color)', 'mediump vec4 calculateFinalColor(mediump vec4 color)')
    t = re.sub(r'\b(vec[34]) (backgroundColor|targetColor|foggedColor|foggedFadedColor|color|rgssColorLow|rgssColorHigh|rgssColor|nearestColor) =', r'mediump \1 \2 =', t)
    t = re.sub(r'\bfloat (environmentalBackgroundValue|fogValue|backgroundFogValue|environmentalValue|renderDistanceValue) =', r'mediump float \1 =', t)
    return t
def build(sym, name, stage, defs, conv=lambda t: t):
    t = inline(name, set())
    t = re.sub(r'#version 330.*', '#version 450\n' + ''.join(f'#define {k} {v}\n' for k, v in defs.items()), t, count=1)
    t = re.sub(r'#extension GL_ARB_separate.*', '', t)
    t = re.sub(r'layout\(std140\) uniform (\w+)', lambda m: f'layout(std140,set=0,binding={BIND[m[1]]}) uniform {m[1]}', t)
    t = re.sub(r'^uniform (\w+) (\w+);', lambda m: f'layout(set=0,binding={BIND.get(m[2], 8)}) uniform {m[1]} {m[2]};', t, flags=re.M)
    f = out / f'{sym}.{stage}'; f.write_text(conv(t))
    r = subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.2', '-g', '--vn', 'spv_' + sym, '-o', str(out / f'{sym}.h'), str(f)], capture_output=True, text=True)
    if r.returncode: sys.exit(r.stdout)
T = {'MULTIDRAW_TERRAIN': '', 'PER_FACE_INCREMENT': 2, 'PER_BAKED_FACE_INCREMENT': 8, 'PER_BAKED_FACE_VERTEX_INCREMENT': 2, 'RENDERPEARL_DEPTH_IS_ZERO_TO_ONE': ''}
C = dict(T, ALPHA_CUTOUT='0.5')
build('mc_vs', 'core/terrain.vsh', 'vert', T)
for s, d in (('solid', T), ('cutout', C)):
    build(f'mc_{s}', 'core/terrain.fsh', 'frag', d); build(f'mc_{s}16', 'core/terrain.fsh', 'frag', d, fp16)
# The menu background blur, with its uniforms as push constants, for blur.c
t = (src / 'post/box_blur.fsh').read_text().lstrip()
t = re.sub(r'#version 330\n#extension.*\n', '#version 450\n', t).replace('#include <minecraft:globals.glsl>', 'layout(push_constant) uniform BlurConfig { vec2 BlurDir; float Radius; int MenuBlurRadius; vec2 InSize; };')
t = re.sub(r'layout\(std140\) uniform (SamplerInfo|BlurConfig) \{.*?\};', '', t.replace('uniform sampler2D InSampler;', 'layout(set=0,binding=0) uniform sampler2D InSampler;'), flags=re.S)
(out / 'box_blur.frag').write_text(t)
