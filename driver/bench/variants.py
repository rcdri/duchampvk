#!/usr/bin/env python3
"""Compile experimental variants of gen/*.vert|frag into var/<name>/{vs,solid,cutout}.spv for BENCH_SPV."""
import pathlib, subprocess, sys, re
here = pathlib.Path(__file__).parent
G = {k: (here / 'gen' / f).read_text() for k, f in dict(vs='mc_vs.vert', solid='mc_solid.frag', cutout='mc_cutout.frag').items()}
def emit(name, vs=lambda t: t, fs=lambda t: t):
    d = here / 'var' / name; d.mkdir(parents=True, exist_ok=True)
    for k, t in G.items():
        f = d / (k + ('.vert' if k == 'vs' else '.frag')); f.write_text((vs if k == 'vs' else fs)(t))
        r = subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.2', '-g', '-o', str(d / (k + '.spv')), str(f)], capture_output=True, text=True)
        if r.returncode: sys.exit(name + r.stdout)
def cheap(t):   # ceiling: what would a nearly free fragment shader give?
    return re.sub(r'vec4 color = \(UseRgss.*?;', 'vec4 color = texture(Sampler0, texCoord0) * vertexColor;', t).replace('fragColor = calculateFinalColor(color);', 'fragColor = color;')
def lod(t):     # explicit LOD instead of explicit gradients (same isotropic LOD formula)
    return t.replace('return textureGrad(source, uv, du, dv);', 'vec2 s_ = vec2(textureSize(source, 0)); vec2 a_ = du * s_, b_ = dv * s_; return textureLod(source, uv, 0.5 * log2(max(dot(a_, a_), dot(b_, b_))));')
emit('base'); emit('cheap', fs=cheap); emit('lod', fs=lod)

def ssbo(t):    # vertex pulling through a storage buffer instead of a texel buffer
    t = re.sub(r'layout\(set=0,binding=6\) uniform usamplerBuffer TerrainVertexBuffer;', 'layout(std430,set=0,binding=7) readonly buffer TVB { uvec4 tvb[]; };', t)
    t = t.replace('usamplerBuffer vertexBuffer, ', '').replace('decodeVertex(TerrainVertexBuffer, ', 'decodeVertex(')
    return re.sub(r'texelFetch\(vertexBuffer, ([^;]*?)\)(\)?;|\.r\);)', r'tvb[\1]\2', t)
def vmin(t):    # ceiling: one fetch, almost no work
    return re.sub(r'VertexData vertexData = .*?;', 'uvec4 q_ = texelFetch(TerrainVertexBuffer, BufferStartOffsets.x + (gl_VertexIndex >> 2) * 2); VertexData vertexData = VertexData(unpackPosition(int(q_.x)) + vec3(gl_VertexIndex & 1, 1, (gl_VertexIndex >> 1) & 1), unpackUnorm(q_.y), vec2(0.1), vec2(0.5));', t)
def med(t):     # 16-bit color varyings
    return t.replace('out vec4 vertexColor', 'out mediump vec4 vertexColor').replace('in vec4 vertexColor', 'in mediump vec4 vertexColor').replace('out float chunkVisibility', 'out mediump float chunkVisibility').replace('in float chunkVisibility', 'in mediump float chunkVisibility')
emit('ssbo', vs=ssbo); emit('vmin', vs=vmin); emit('med', vs=med, fs=med); emit('ssbomed', vs=lambda t: med(ssbo(t)), fs=med)
def ssbou(t):   # storage buffer of scalars: load only the words that are used
    t = ssbo(t).replace('uvec4 tvb[];', 'uint tvb[];')
    t = t.replace('uvec4 packedData1 = tvb[startOffset];', 'uint o_ = uint(startOffset) * 4u; uvec4 packedData1 = uvec4(tvb[o_], tvb[o_ + 1u], tvb[o_ + 2u], tvb[o_ + 3u]);')
    t = t.replace('uvec4 packedData2 = tvb[startOffset + 1];', 'uvec4 packedData2 = uvec4(tvb[o_ + 4u], tvb[o_ + 5u], 0u, 0u);')
    t = t.replace('uintBitsToFloat(tvb[bakedQuadBufferIndex]);', 'uintBitsToFloat(uvec4(tvb[bakedQuadBufferIndex * 4], tvb[bakedQuadBufferIndex * 4 + 1], tvb[bakedQuadBufferIndex * 4 + 2], tvb[bakedQuadBufferIndex * 4 + 3]));')
    return t.replace('uintBitsToFloat(tvb[bakedQuadBufferIndex + 1].r);', 'uintBitsToFloat(tvb[bakedQuadBufferIndex * 4 + 4]);')
def fog(t):     # same fog, no branches for the common case
    t = t.replace('if (vertexDistance <= fogStart) {\n        return 0.0;\n    } else if (vertexDistance >= fogEnd) {\n        return 1.0;\n    }\n\n    return (vertexDistance - fogStart) / (fogEnd - fogStart);', 'return clamp((vertexDistance - fogStart) / (fogEnd - fogStart), 0.0, 1.0);')
    assert 'return clamp((vertexDistance' in t; return t
def near(t):    # when a texel covers more than ~1.5 pixels mip 0 is always chosen, so skip the gradient sample
    return t.replace('return textureGrad(source, uv, du, dv);', 'vec2 s_ = vec2(textureSize(source, 0)); vec2 a_ = du * s_, b_ = dv * s_; float m_ = max(dot(a_, a_), dot(b_, b_)); return textureLod(source, uv, m_ <= 1.0 ? 0.0 : 0.5 * log2(m_));')
emit('ssbou', vs=ssbou); emit('fog', fs=fog); emit('near', fs=near); emit('fogLod', fs=lambda t: fog(lod(t)))
def rgss(t):    # RGSS with the reads that are multiplied by exactly zero skipped (a few pixels round differently by 1/255)
    a = 'float duLength = length(du);'; assert a in t
    t = t.replace(a, 'if (blendFactor <= 0.0) return sampleNearest(source, uv, pixelSize, du, dv, texelScreenSize);\n    ' + a)
    a = 'vec4 nearestColor = sampleNearest(source, uv, pixelSize, du, dv, texelScreenSize);'; assert a in t
    return t.replace(a, 'if (blendFactor >= 1.0) return rgssColor;\n    ' + a)
def rgss2(t):   # also skip the second mip level where its weight is zero
    t = rgss(t); a = 'rgssColorHigh += textureLod(source, sampleUV, mipLevelHigh);'; assert a in t
    return t.replace(a, 'if (mipBlend > 0.0) ' + a)
emit('rgss', fs=rgss); emit('rgss2', fs=rgss2)
def early0(t):  # only the first early return of rgss()
    a = 'float duLength = length(du);'; assert a in t
    return t.replace(a, 'if (blendFactor <= 0.0) return sampleNearest(source, uv, pixelSize, du, dv, texelScreenSize);\n    ' + a)
def early1(t):  # only the second
    a = 'vec4 nearestColor = sampleNearest(source, uv, pixelSize, du, dv, texelScreenSize);'; assert a in t
    return t.replace(a, 'if (blendFactor >= 1.0) return rgssColor;\n    ' + a)
emit('early0', fs=early0); emit('early1', fs=early1)
