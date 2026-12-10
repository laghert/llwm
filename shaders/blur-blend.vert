#version 450
#extension GL_ARB_shading_language_include : require

layout(push_constant, column_major) uniform UBO {
    mat4 mvp;
    vec4 bg_box;
    vec2 uv_scale;
    vec2 uv_offset;
    vec2 target_size;
    float sat;
    float alpha_threshold;
    float alpha_exponent;
    float luminance_multiplier;
} data;

#include "texture-transform.vert"

layout(location = 0) out vec2 uv_src;
layout(location = 1) out vec2 uv_bg;

vec2 positions[4] = vec2[](
    vec2(0.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 1.0),
    vec2(1.0, 0.0)
);

void main() {
    vec2 pos = positions[gl_VertexIndex];
    uv_src = transform_texture_uv(pos, data.uv_scale, data.uv_offset);
    vec4 clip = data.mvp * vec4(pos, 0.0, 1.0);
    gl_Position = clip;
    vec2 fb_px = (clip.xy / max(clip.w, 1e-6) * 0.5 + 0.5) * data.target_size;
    uv_bg = (fb_px - data.bg_box.xy) / max(data.bg_box.zw, vec2(1.0));
}
