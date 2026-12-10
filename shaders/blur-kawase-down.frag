#version 450

layout(location = 0) out vec4 out_color;
layout(set = 0, binding = 0) uniform sampler2D bg_texture;
layout(location = 0) in vec2 uv;

layout(push_constant) uniform UBO {
    vec2 halfpixel;
    float offset;
} data;

void main() {
    vec4 sum = texture(bg_texture, uv) * 4.0;
    sum += texture(bg_texture, uv - data.halfpixel * data.offset);
    sum += texture(bg_texture, uv + data.halfpixel * data.offset);
    sum += texture(bg_texture, uv + vec2(data.halfpixel.x, -data.halfpixel.y) * data.offset);
    sum += texture(bg_texture, uv - vec2(data.halfpixel.x, -data.halfpixel.y) * data.offset);
    out_color = sum / 8.0;
}
