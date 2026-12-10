#version 450

layout(location = 0) out vec4 out_color;
layout(set = 0, binding = 0) uniform sampler2D bg_texture;
layout(location = 0) in vec2 uv;

layout(push_constant) uniform UBO {
    vec2 halfpixel;
    float offset;
} data;

void main() {
    vec4 sum = texture(bg_texture, uv + vec2(-data.halfpixel.x * 2.0, 0.0) * data.offset);
    sum += texture(bg_texture, uv + vec2(-data.halfpixel.x, data.halfpixel.y) * data.offset) * 2.0;
    sum += texture(bg_texture, uv + vec2(0.0, data.halfpixel.y * 2.0) * data.offset);
    sum += texture(bg_texture, uv + vec2(data.halfpixel.x, data.halfpixel.y) * data.offset) * 2.0;
    sum += texture(bg_texture, uv + vec2(data.halfpixel.x * 2.0, 0.0) * data.offset);
    sum += texture(bg_texture, uv + vec2(data.halfpixel.x, -data.halfpixel.y) * data.offset) * 2.0;
    sum += texture(bg_texture, uv + vec2(0.0, -data.halfpixel.y * 2.0) * data.offset);
    sum += texture(bg_texture, uv + vec2(-data.halfpixel.x, -data.halfpixel.y) * data.offset) * 2.0;
    out_color = sum / 12.0;
}
