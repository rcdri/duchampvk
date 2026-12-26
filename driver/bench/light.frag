#version 450
layout(location=0) in vec2 t; layout(std140,set=0,binding=3) uniform Fog { vec4 FogColor; }; layout(location=0) out vec4 o;
void main(){ o=vec4(0.35+0.65*t.x,0.35+0.65*t.y,0.5+0.5*fract(FogColor.r*3.0),1); }
