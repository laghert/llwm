#version 450
#extension GL_ARB_shading_language_include : require

layout(location = 0) out vec4 out_color;
layout(set = 0, binding = 0) uniform sampler2D src_tex;
layout(set = 1, binding = 0) uniform sampler2D bg_tex;

layout(location = 0) in vec2 uv_src;
layout(location = 1) in vec2 uv_bg;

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

#include "color-transform.frag"

vec3 saturation(vec3 rgb, float adjustment) {
    const vec3 w = vec3(0.2125, 0.7154, 0.0721);
    vec3 intensity = vec3(dot(rgb, w));
    return mix(intensity, rgb, adjustment);
}

void main() {
    vec4 bp = texture(bg_tex, clamp(uv_bg, vec2(0.0), vec2(1.0)));
    bp.rgb = max(saturation(bp.rgb, data.sat), vec3(0.0));

    vec4 wp = texture(src_tex, uv_src);
    wp.rgb = transform_color(wp.rgb) * data.luminance_multiplier;

    float blur_alpha = clamp(wp.a / max(data.alpha_threshold, 1e-4), 0.0, 1.0);
    vec4 c = pow(blur_alpha, data.alpha_exponent) * bp;
    out_color = wp + (1.0 - wp.a) * c;
}
