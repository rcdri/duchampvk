#version 450
layout(push_constant) uniform PC { vec4 color; float z0, z1, cut, pad; };
layout(location = 0) in vec2 t;
layout(location = 0) out vec4 o;
#ifdef SAMPLE
layout(set = 0, binding = 0) uniform sampler2D depth;
void main() { o = vec4(fract(texture(depth, t).r * vec3(1.0, 16.0, 256.0)), 1.0); }
#else
void main() { o = color; }
#endif
