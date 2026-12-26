#version 450
layout(location=0) in vec2 t; layout(set=0,binding=4) uniform sampler2D src; layout(location=0) out vec4 o;
void main(){ o=texture(src,t)*vec4(0.98,1.0,0.97,1)+vec4(0.004); }
