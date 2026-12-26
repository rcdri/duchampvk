#version 450
layout(std430, binding = 0) buffer B { uint count, off; uint data[]; };
layout(binding = 1, r32ui) uniform writeonly uimage2D im;
layout(location = 0) out vec4 col;
void main() {
    uint i = gl_VertexIndex, v = i * 3u + 7u;
    data[i] = v; atomicAdd(count, 1u); imageStore(im, ivec2(i % 64u, i / 64u), uvec4(v));
    vec2 p = vec2(float((i * 37u) % 101u), float((i * 53u) % 97u)) / 50.0 - 1.0;
    gl_Position = vec4(p + (off != 0u ? 50.0 : 0.0), 0.5, 1); col = vec4(fract(float(v) * 0.01));
}
