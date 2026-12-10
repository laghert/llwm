#include "blur.hpp"
#include "wayfire/core.hpp"
#include "wayfire/debug.hpp"
#include "wayfire/geometry.hpp"
#include "wayfire/region.hpp"
#include "wayfire/scene-render.hpp"
#include <glm/ext/matrix_transform.hpp>
#include <wayfire/output.hpp>
#include <wayfire/workspace-set.hpp>
#include <wayfire/util/log.hpp>

#if WF_HAS_VULKANFX
    #include "shaders/blur-pass.vert.h"
    #include "shaders/blur-kawase-down.frag.h"
    #include "shaders/blur-kawase-up.frag.h"
    #include "shaders/blur-blend.vert.h"
    #include "shaders/blur-blend.frag.h"
#endif

static const char *blur_blend_vertex_shader =
    R"(
#version 100

attribute highp vec2 position;
attribute highp vec2 uv_in;

varying highp vec2 uvpos[2];

uniform mat4 mvp;
uniform mat4 background_uv_matrix;

void main() {

    gl_Position = mvp * vec4(position, 0.0, 1.0);
    uvpos[0] = uv_in;
    uvpos[1] = vec4(background_uv_matrix * vec4(uv_in - 0.5, 0.0, 1.0)).xy + 0.5;
})";

static const char *blur_blend_fragment_shader =
    R"(
#version 100
@builtin_ext@
precision highp float;

@builtin@
uniform float sat;
uniform float alpha_threshold;
uniform float alpha_exponent;
uniform sampler2D bg_texture;

varying highp vec2 uvpos[2];

vec3 saturation(vec3 rgb, float adjustment)
{
    // Algorithm from Chapter 16 of OpenGL Shading Language
    const vec3 w = vec3(0.2125, 0.7154, 0.0721);
    vec3 intensity = vec3(dot(rgb, w));
    return mix(intensity, rgb, adjustment);
}

void main()
{
    vec4 bp = texture2D(bg_texture, uvpos[1]);
    bp = vec4(saturation(bp.rgb, sat), bp.a);
    vec4 wp = get_pixel(uvpos[0]);
    float blur_alpha = clamp(wp.a / alpha_threshold, 0.0, 1.0);
    vec4 c = pow(blur_alpha, alpha_exponent) * bp;
    gl_FragColor = wp + (1.0 - wp.a) * c;
})";

wf_blur_base::wf_blur_base(std::string name)
{
    this->algorithm_name = name;

    this->saturation_opt.load_option("blur/saturation");
    this->alpha_threshold_opt.load_option("blur/alpha_threshold");
    this->alpha_exponent_opt.load_option("blur/alpha_exponent");
    this->offset_opt.load_option("blur/" + algorithm_name + "_offset");
    this->degrade_opt.load_option("blur/" + algorithm_name + "_degrade");
    this->iterations_opt.load_option("blur/" + algorithm_name + "_iterations");

    this->options_changed = [=] ()
    {
        wf::scene::damage_node(wf::get_core().scene(), wf::get_core().scene()->get_bounding_box());
    };
    this->saturation_opt.set_callback(options_changed);
    this->alpha_threshold_opt.set_callback(options_changed);
    this->alpha_exponent_opt.set_callback(options_changed);
    this->offset_opt.set_callback(options_changed);
    this->degrade_opt.set_callback(options_changed);
    this->iterations_opt.set_callback(options_changed);

    wf::gles::run_in_context_if_gles([&]
    {
        blend_program.compile(blur_blend_vertex_shader, blur_blend_fragment_shader);
    });
}

wf_blur_base::~wf_blur_base()
{
    wf::gles::run_in_context_if_gles([&]
    {
        program[0].free_resources();
        program[1].free_resources();
        blend_program.free_resources();
    });
}

int wf_blur_base::calculate_blur_radius()
{
    return offset_opt * degrade_opt * std::max(1, (int)iterations_opt);
}

void wf_blur_base::render_iteration(wf::region_t blur_region,
    wf::auxilliary_buffer_t& in, wf::auxilliary_buffer_t& out,
    int width, int height)
{
    /* Special case for small regions where we can't really blur, because we
     * simply have too few pixels */
    width  = std::max(width, 1);
    height = std::max(height, 1);

    out.allocate({width, height});

    GLuint tex_id = wf::gles_texture_t::from_aux(in).tex_id;

    wf::gles::bind_render_buffer(out.get_renderbuffer());
    GL_CALL(glActiveTexture(GL_TEXTURE0));
    GL_CALL(glBindTexture(GL_TEXTURE_2D, tex_id));
    for (auto& b : blur_region)
    {
        wf::gles::scissor_render_buffer(out.get_renderbuffer(), wlr_box_from_pixman_box(b));
        GL_CALL(glDrawArrays(GL_TRIANGLE_FAN, 0, 4));
    }
}

/** @return Smallest integer >= x which is divisible by mod */
static int round_up(int x, int mod)
{
    return mod * int((x + mod - 1) / mod);
}

/**
 * Calculate the smallest box which contains @box and whose x, y, width, height
 * are divisible by @degrade, and clamp that box to @bounds.
 */
static wlr_box sanitize(wlr_box box, int degrade, wlr_box bounds)
{
    wlr_box out_box;
    out_box.x     = degrade * int(box.x / degrade);
    out_box.y     = degrade * int(box.y / degrade);
    out_box.width = round_up(box.width, degrade);
    out_box.height = round_up(box.height, degrade);

    if (out_box.x + out_box.width < box.x + box.width)
    {
        out_box.width += degrade;
    }

    if (out_box.y + out_box.height < box.y + box.height)
    {
        out_box.height += degrade;
    }

    return wf::clamp(out_box, bounds);
}

wlr_box wf_blur_base::copy_region(wf::auxilliary_buffer_t& result,
    const wf::render_target_t& source, const wf::regionf_t& region)
{
    auto subbox = source.framebuffer_box_from_geometry_box(
        geometry_from_pixman_box(region.get_extents()));

    auto source_box =
        source.framebuffer_box_from_geometry_box(source.geometry);

    // Make sure that the box is aligned properly for degrading, otherwise,
    // we get a flickering
    subbox = sanitize(subbox, degrade_opt, source_box);
    int degraded_width  = subbox.width / degrade_opt;
    int degraded_height = subbox.height / degrade_opt;
    result.allocate({degraded_width, degraded_height});

    GLuint src_fb = wf::gles::ensure_render_buffer_fb_id(source);
    GLuint dst_fb = wf::gles::ensure_render_buffer_fb_id(result.get_renderbuffer());
    GL_CALL(glBindFramebuffer(GL_READ_FRAMEBUFFER, src_fb));
    GL_CALL(glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst_fb));

    GL_CALL(glBlitFramebuffer(
        subbox.x, subbox.y,
        subbox.x + subbox.width, subbox.y + subbox.height,
        0, 0, degraded_width, degraded_height,
        GL_COLOR_BUFFER_BIT, GL_NEAREST));

    return subbox;
}

void wf_blur_base::prepare_blur(const wf::render_target_t& target_fb, const wf::regionf_t& damage)
{
    if (damage.empty())
    {
        return;
    }

#if WF_HAS_VULKANFX
    if (wf::get_core().is_vulkan())
    {
        auto subbox = target_fb.framebuffer_box_from_geometry_box(
            geometry_from_pixman_box(damage.get_extents()));
        auto source_box = target_fb.framebuffer_box_from_geometry_box(target_fb.geometry);
        int degrade = std::max(1, (int)degrade_opt);
        subbox = sanitize(subbox, degrade, source_box);
        if (subbox.width < 1 || subbox.height < 1)
        {
            return;
        }

        int degraded_w = std::max(1, subbox.width / degrade);
        int degraded_h = std::max(1, subbox.height / degrade);
        int iterations = std::clamp((int)iterations_opt, 1, 8);
        if ((int)vk_mip_fbs.size() < iterations + 1)
        {
            vk_mip_fbs.resize(iterations + 1);
        }

        const wf::buffer_allocation_hints_t hdr_hints{.needs_alpha = true, .hdr_linear = true};
        vk_mip_fbs[0].allocate({degraded_w, degraded_h}, 1.0, hdr_hints);

        wlr_texture *raw_tex = wlr_texture_from_buffer(wf::get_core().renderer, target_fb.get_buffer());
        if (!raw_tex)
        {
            return;
        }
        auto src_tex = wf::texture_t::from_texture(raw_tex);
        src_tex->set_source_box(wlr_fbox{
            static_cast<double>(subbox.x),
            static_cast<double>(subbox.y),
            static_cast<double>(subbox.width),
            static_cast<double>(subbox.height),
        });
        src_tex->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);
        src_tex->set_transform(WL_OUTPUT_TRANSFORM_NORMAL);
        src_tex->set_color_transform(wf::color_transform_t{
            .transfer_function = target_fb.get_output_transfer_function(),
        });

        wf::render_target_t dst_target{vk_mip_fbs[0]};
        dst_target.geometry = {0, 0, static_cast<double>(degraded_w), static_cast<double>(degraded_h)};
        dst_target.scale = 1.0;

        wf::render_pass_params_t copy_params{};
        copy_params.target = dst_target;
        copy_params.damage = wf::regionf_t{dst_target.geometry};
        copy_params.flags = 0;
        {
            wf::render_pass_t copy_pass{copy_params};
            copy_pass.run_partial();
            copy_pass.add_texture(src_tex, dst_target, dst_target.geometry, copy_params.damage, 1.0f);
            copy_pass.submit();
        }

        blur_vk_mips(degraded_w, degraded_h, iterations);
        prepared_geometry = wf::from_integer_box(subbox);
        return;
    }
#endif

    int degrade     = degrade_opt;
    auto damage_box = copy_region(fb[0], target_fb, damage);

    /* As an optimization, we create a region that blur can use
     * to perform minimal rendering required to blur. We start
     * by translating the input damage region */
    wf::region_t blur_damage = target_fb.framebuffer_region_from_geometry_region(damage);

    /* Scale and translate the region */
    blur_damage += -wf::point_t{damage_box.x, damage_box.y};
    blur_damage *= 1.0 / degrade;

    int r = blur_fb0(blur_damage, fb[0].get_size().width, fb[0].get_size().height);
    /* Make sure the result is always fb[0], because that's what is used in render()
     * */
    if (r != 0)
    {
        std::swap(fb[0], fb[1]);
    }

    prepared_geometry = wf::from_integer_box(damage_box);
}

static wf::pointf_t get_center(wf::geometry_t g)
{
    return {g.x + g.width / 2.0, g.y + g.height / 2.0};
}

void wf_blur_base::render(wf::gles_texture_t src_tex, wf::geometry_t src_box, const wf::regionf_t& damage,
    const wf::render_target_t& background_source_fb, const wf::render_target_t& target_fb)
{
    wf::gles_texture_t blurred_background = wf::gles_texture_t::from_aux(fb[0]);
    wf::gles::ensure_render_buffer_fb_id(target_fb);
    blend_program.use(src_tex.type);

    /* Use shader and enable vertex and texcoord data */
    static const float vertex_data_uv[] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        1.0f, 1.0f,
        0.0f, 1.0f,
    };

    const float vertex_data_pos[] = {
        static_cast<float>(src_box.x), static_cast<float>(src_box.y + src_box.height),
        static_cast<float>(src_box.x + src_box.width),
        static_cast<float>(src_box.y + src_box.height),
        static_cast<float>(src_box.x + src_box.width), static_cast<float>(src_box.y),
        static_cast<float>(src_box.x), static_cast<float>(src_box.y),
    };

    blend_program.attrib_pointer("position", 2, 0, vertex_data_pos);
    blend_program.attrib_pointer("uv_in", 2, 0, vertex_data_uv);

    // The blurred background is contained in a framebuffer with dimensions equal to the projected damage.
    // We need to calculate a mapping between the uv coordinates of the view (which may be bigger than the
    // damage) and the uv coordinates used for sampling the blurred background.

    // How it works:
    // 1. translate UV coordinates to (-0.5, -0.5) ~ (0.5, 0.5) range
    // 2. apply inverse framebuffer transform (needed because on rotated outputs, the framebuffer box includes
    // rotation).
    // 3. Scale to match the view size
    // 4. Translate to match the view
    auto view_box    = background_source_fb.framebuffer_box_from_geometry_box(src_box); // Projected view
    auto blurred_box = prepared_geometry;
    // prepared_geometry is the projected damage bounding box

    glm::mat4 fb_fix   = wf::gles::output_transform(target_fb);
    const auto scale_x = 1.0 * view_box.width / blurred_box.width;
    const auto scale_y = 1.0 * view_box.height / blurred_box.height;
    glm::mat4 scale    = glm::scale(glm::mat4(1.0), glm::vec3{scale_x, scale_y, 1.0});

    const wf::pointf_t center_view     = get_center(wf::from_integer_box(view_box));
    const wf::pointf_t center_prepared = get_center(blurred_box);
    const auto translate_x = 1.0 * (center_view.x - center_prepared.x) / view_box.width;
    const auto translate_y = 1.0 * (center_view.y - center_prepared.y) / view_box.height;
    glm::mat4 fix_center   = glm::translate(glm::mat4(1.0), glm::vec3{translate_x, translate_y, 0.0});
    glm::mat4 composite    = scale * fix_center * fb_fix;
    blend_program.uniformMatrix4f("background_uv_matrix", composite);

    /* Blend blurred background with window texture src_tex */
    blend_program.uniformMatrix4f("mvp", wf::gles::render_target_aligned_orthographic_projection(target_fb));
    /* XXX: core should give us the number of texture units used */
    blend_program.uniform1i("bg_texture", 1);
    blend_program.uniform1f("sat", saturation_opt);
    blend_program.uniform1f("alpha_threshold", alpha_threshold_opt);
    blend_program.uniform1f("alpha_exponent", alpha_exponent_opt);

    blend_program.set_active_texture(src_tex);
    GL_CALL(glActiveTexture(GL_TEXTURE0 + 1));
    GL_CALL(glBindTexture(GL_TEXTURE_2D, blurred_background.tex_id));

    /* Render it to target_fb */
    wf::gles::bind_render_buffer(target_fb);

    wf::gles::for_each_scissor_rect(target_fb, damage, [&]
    {
        GL_CALL(glDrawArrays(GL_TRIANGLE_FAN, 0, 4));
    });

    /*
     * Disable stuff
     * GL_CALL(glActiveTexture(GL_TEXTURE0 + 1));
     */
    GL_CALL(glBindTexture(GL_TEXTURE_2D, 0));
    GL_CALL(glActiveTexture(GL_TEXTURE0));
    GL_CALL(glBindTexture(GL_TEXTURE_2D, 0));
    blend_program.deactivate();
}

#if WF_HAS_VULKANFX
namespace
{
class blur_vk_state_t : public wf::custom_data_t
{
  public:
    std::shared_ptr<wf::vk::graphics_pipeline_t> down_pipeline;
    std::shared_ptr<wf::vk::graphics_pipeline_t> up_pipeline;
    std::shared_ptr<wf::vk::graphics_pipeline_t> blend_pipeline;
};

struct blur_pass_push_t
{
    glm::vec2 halfpixel;
    float offset;
};

struct blur_blend_push_t
{
    glm::mat4 mvp;
    glm::vec4 bg_box;
    glm::vec2 uv_scale;
    glm::vec2 uv_offset;
    glm::vec2 target_size;
    float sat;
    float alpha_threshold;
    float alpha_exponent;
    float luminance_multiplier;
};

blur_vk_state_t& ensure_blur_vk(wf::vulkan_render_state_t& state)
{
    if (auto data = state.get_data<blur_vk_state_t>())
    {
        return *data;
    }

    auto ctx = state.get_context();
    auto make_pass_pipe = [&](const uint32_t *frag_data, size_t frag_size)
    {
        auto vs = ctx->load_shader_module(blur_pass_vert_data, sizeof(blur_pass_vert_data));
        auto fs = ctx->load_shader_module(frag_data, frag_size);
        wf::vk::pipeline_params_t params{};
        params.shaders = {
            {.stage = VK_SHADER_STAGE_VERTEX_BIT, .shader = vs},
            {.stage = VK_SHADER_STAGE_FRAGMENT_BIT, .shader = fs},
        };
        params.descriptor_set_layouts = {wf::vk::pipeline_params_t::texture_descriptor_set_t{}};
        params.push_constants = {
            VkPushConstantRange{
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                .offset = 0,
                .size = sizeof(blur_pass_push_t),
            },
        };
        params.blending.blend_op = std::nullopt;
        return std::make_shared<wf::vk::graphics_pipeline_t>(ctx, params);
    };

    auto vs_blend = ctx->load_shader_module(blur_blend_vert_data, sizeof(blur_blend_vert_data));
    auto fs_blend = ctx->load_shader_module(blur_blend_frag_data, sizeof(blur_blend_frag_data));
    wf::vk::pipeline_params_t blend_params{};
    blend_params.shaders = {
        {.stage = VK_SHADER_STAGE_VERTEX_BIT, .shader = vs_blend},
        {.stage = VK_SHADER_STAGE_FRAGMENT_BIT, .shader = fs_blend},
    };
    blend_params.descriptor_set_layouts = {
        wf::vk::pipeline_params_t::texture_descriptor_set_t{},
        wf::vk::pipeline_params_t::texture_descriptor_set_t{},
    };
    blend_params.push_constants = {
        VkPushConstantRange{
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            .offset = 0,
            .size = sizeof(blur_blend_push_t),
        },
    };

    auto data = std::make_unique<blur_vk_state_t>();
    data->down_pipeline = make_pass_pipe(blur_kawase_down_frag_data, sizeof(blur_kawase_down_frag_data));
    data->up_pipeline = make_pass_pipe(blur_kawase_up_frag_data, sizeof(blur_kawase_up_frag_data));
    data->blend_pipeline = std::make_shared<wf::vk::graphics_pipeline_t>(ctx, blend_params);
    auto ptr = data.get();
    state.store_data<blur_vk_state_t>(std::move(data));
    return *ptr;
}
}

int wf_blur_base::blur_vk_mips(int width, int height, int iterations)
{
    const float offset = static_cast<float>(offset_opt);
    const wf::buffer_allocation_hints_t hdr_hints{.needs_alpha = true, .hdr_linear = true};

    auto run_step = [&](wf::auxilliary_buffer_t& src, wf::auxilliary_buffer_t& dst,
                        int dst_w, int dst_h, bool is_down)
    {
        dst_w = std::max(1, dst_w);
        dst_h = std::max(1, dst_h);
        dst.allocate({dst_w, dst_h}, 1.0, hdr_hints);

        wf::render_target_t dst_target{dst};
        dst_target.geometry = {0, 0, static_cast<double>(dst_w), static_cast<double>(dst_h)};
        dst_target.scale = 1.0;

        wf::render_pass_params_t params{};
        params.target = dst_target;
        params.damage = wf::regionf_t{dst_target.geometry};
        params.flags = 0;

        wf::render_pass_t pass{params};
        pass.run_partial();
        pass.custom_vulkan_subpass([&](wf::vulkan_render_state_t& state, wf::vk::command_buffer_t& cmd_buf)
        {
            auto& vk_state = ensure_blur_vk(state);
            auto in_tex = wf::texture_t::from_aux(src);
            in_tex->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);

            auto tex_dset = state.get_descriptor_pool()->get_descriptor_set(cmd_buf, in_tex);
            wf::vk::pipeline_specialization_t spec{};
            spec.add_specialization_for_texture(in_tex);

            auto& pipe = is_down ? vk_state.down_pipeline : vk_state.up_pipeline;
            auto [layout, _] = cmd_buf.bind_pipeline(pipe, dst_target, spec);
            cmd_buf.set_full_viewport(dst_target);
            cmd_buf.bind_texture(in_tex);

            vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                0, 1, &tex_dset, 0, nullptr);

            const auto src_sz = src.get_size();
            blur_pass_push_t push{
                .halfpixel = glm::vec2{
                    0.5f / static_cast<float>(std::max(1, src_sz.width)),
                    0.5f / static_cast<float>(std::max(1, src_sz.height)),
                },
                .offset = offset,
            };
            vkCmdPushConstants(cmd_buf, layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(blur_pass_push_t), &push);

            cmd_buf.for_each_scissor_rect(dst_target, params.damage, [&]
            {
                vkCmdDraw(cmd_buf, 4, 1, 0, 0);
            });
        });
        pass.submit();
    };

    for (int i = 0; i < iterations; ++i)
    {
        run_step(vk_mip_fbs[i], vk_mip_fbs[i + 1], width >> (i + 1), height >> (i + 1), true);
    }
    for (int i = iterations - 1; i >= 0; --i)
    {
        run_step(vk_mip_fbs[i + 1], vk_mip_fbs[i], width >> i, height >> i, false);
    }
    return 0;
}

void wf_blur_base::render_vulkan(wf::render_pass_t& pass, std::shared_ptr<wf::texture_t> src_tex,
    wf::geometry_t src_box, const wf::regionf_t& damage,
    const wf::render_target_t& background_source_fb, const wf::render_target_t& target_fb)
{
    if (vk_mip_fbs.empty() || !vk_mip_fbs[0].get_buffer() || !src_tex)
    {
        return;
    }

    pass.custom_vulkan_subpass([&](wf::vulkan_render_state_t& state, wf::vk::command_buffer_t& cmd_buf)
    {
        auto& vk_state = ensure_blur_vk(state);
        auto bg_tex = wf::texture_t::from_aux(vk_mip_fbs[0]);
        bg_tex->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);

        auto src_dset = state.get_descriptor_pool()->get_descriptor_set(cmd_buf, src_tex);
        auto bg_dset = state.get_descriptor_pool()->get_descriptor_set(cmd_buf, bg_tex);
        wf::vk::texture_sampling_params_t sampling{src_tex};

        wf::vk::pipeline_specialization_t spec{};
        spec.add_specialization_for_texture(src_tex, 0, 0);
        spec.add_specialization_for_texture(bg_tex, 2, 2 * sizeof(uint32_t));

        auto [layout, _] = cmd_buf.bind_pipeline(vk_state.blend_pipeline, target_fb, spec);
        cmd_buf.set_full_viewport(target_fb);
        cmd_buf.bind_texture(src_tex);
        cmd_buf.bind_texture(bg_tex);

        VkDescriptorSet sets[2] = {src_dset, bg_dset};
        vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
            0, 2, sets, 0, nullptr);

        glm::mat4 scale = glm::scale(glm::mat4(1.0f),
            glm::vec3{static_cast<float>(src_box.width), -static_cast<float>(src_box.height), 1.0f});
        glm::mat4 translate = glm::translate(glm::mat4(1.0f),
            glm::vec3{static_cast<float>(src_box.x), static_cast<float>(src_box.y + src_box.height), 0.0f});

        blur_blend_push_t push{};
        push.mvp = wf::vk::render_target_transform(target_fb) * translate * scale;
        push.bg_box = glm::vec4{
            static_cast<float>(prepared_geometry.x),
            static_cast<float>(prepared_geometry.y),
            static_cast<float>(std::max(1.0, prepared_geometry.width)),
            static_cast<float>(std::max(1.0, prepared_geometry.height)),
        };
        push.uv_scale = sampling.get_uv_scale();
        push.uv_offset = sampling.get_uv_offset();
        push.target_size = glm::vec2{
            static_cast<float>(std::max(1, target_fb.get_size().width)),
            static_cast<float>(std::max(1, target_fb.get_size().height)),
        };
        push.sat = static_cast<float>(saturation_opt);
        push.alpha_threshold = static_cast<float>(alpha_threshold_opt);
        push.alpha_exponent = static_cast<float>(alpha_exponent_opt);
        push.luminance_multiplier = wf::compute_luminance_multiplier(
            src_tex->get_color_transform().transfer_function,
            target_fb.get_output_transfer_function());

        vkCmdPushConstants(cmd_buf, layout,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(blur_blend_push_t), &push);

        cmd_buf.for_each_scissor_rect(target_fb, (damage & target_fb.geometry), [&]
        {
            vkCmdDraw(cmd_buf, 4, 1, 0, 0);
        });
    });
}
#endif

std::unique_ptr<wf_blur_base> create_blur_from_name(std::string algorithm_name)
{
    if (algorithm_name == "box")
    {
        return create_box_blur();
    }

    if (algorithm_name == "bokeh")
    {
        return create_bokeh_blur();
    }

    if (algorithm_name == "kawase")
    {
        return create_kawase_blur();
    }

    if (algorithm_name == "gaussian")
    {
        return create_gaussian_blur();
    }

    LOGE("Unrecognized blur algorithm %s. Using default kawase blur.", algorithm_name.c_str());
    return create_kawase_blur();
}
