#version 450
// A big triangle whose depth runs from left to right, cut off at an angle, so that depth tests give a picture.
layout(push_constant) uniform PC { vec4 color; float z0, z1, cut, pad; };
layout(location = 0) out vec2 t;
void main() { vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2); t = p; vec2 q = p * 2.0 - 1.0; gl_Position = vec4(q.x + cut * p.y * 0.5, q.y, mix(z0, z1, p.x * 0.5), 1.0); }
