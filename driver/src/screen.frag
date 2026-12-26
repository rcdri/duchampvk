#version 450
#extension GL_EXT_samplerless_texture_functions : require
// Copies texel by texel, upside down if flip is the height of the picture.
layout(set = 0, binding = 0) uniform texture2D picture;
layout(push_constant) uniform PC { int flip; };
layout(location = 0) out vec4 o;
void main() { ivec2 p = ivec2(gl_FragCoord.xy); if (flip > 0) p.y = flip - 1 - p.y; o = texelFetch(picture, p, 0); }
