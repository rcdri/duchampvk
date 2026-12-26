#version 450
// One triangle that covers the screen. Build: glslangValidator -V --vn screen_vert -o screen_vert.h screen.vert (same for .frag)
void main() { gl_Position = vec4(vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0, 0.0, 1.0); }
