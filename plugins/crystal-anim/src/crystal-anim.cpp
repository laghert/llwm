#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <drm_fourcc.h>
#include <gdk-pixbuf/gdk-pixbuf.h>
#include <gio/gdesktopappinfo.h>
#include <gio/gio.h>
#include <linux/input-event-codes.h>

#include <wayfire/core.hpp>
#include <wayfire/opengl.hpp>
#include <wayfire/option-wrapper.hpp>
#include <wayfire/output-layout.hpp>
#include <wayfire/output.hpp>
#include <wayfire/plugin.hpp>
#include <wayfire/plugins/common/shared-core-data.hpp>
#include <wayfire/plugins/ipc/ipc-helpers.hpp>
#include <wayfire/plugins/ipc/ipc-method-repository.hpp>
#include <wayfire/plugins/scale-signal.hpp>
#include <wayfire/render-manager.hpp>
#include <wayfire/scene-operations.hpp>
#include <wayfire/seat.hpp>
#include <wayfire/signal-definitions.hpp>
#include <wayfire/toplevel-view.hpp>
#include <wayfire/toplevel.hpp>
#include <wayfire/util.hpp>
#include <wayfire/view-transform.hpp>
#include <wayfire/view.hpp>

#if WF_HAS_VULKANFX
    #include <wayfire/vulkan.hpp>
    #include "shaders/wobbly.vert.h"
    #include "shaders/wobbly.frag.h"
#endif

extern "C" {
#include <wlr/types/wlr_xcursor_manager.h>
#include <wlr/xcursor.h>
}

namespace
{
constexpr const char *TRANSFORMER_NAME = "crystal-anim";
constexpr int TRANSFORMER_Z_ORDER = 50; // above normal view, below system overlays

struct transform_state_t
{
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float translation_x = 0.0f;
    float translation_y = 0.0f;
    float angle = 0.0f;
    float alpha = 1.0f;

    bool is_identity() const
    {
        constexpr float eps = 1e-3f;
        return std::fabs(scale_x - 1.0f) < eps &&
               std::fabs(scale_y - 1.0f) < eps &&
               std::fabs(translation_x) < eps &&
               std::fabs(translation_y) < eps &&
               std::fabs(angle) < eps &&
               std::fabs(alpha - 1.0f) < eps;
    }
};

constexpr float SPRING_OMEGA_NORM = 9.5f;
constexpr float SPRING_ZETA_DEFAULT = 0.78f;

float omega0_for_duration(int duration_ms)
{
    const float secs = std::max(0.05f, static_cast<float>(duration_ms) / 1000.0f);
    return SPRING_OMEGA_NORM / secs;
}

struct spring_1d_t
{
    using clock = std::chrono::steady_clock;

    float origin = 0.0f;
    float velocity0 = 0.0f;
    float target = 0.0f;
    float omega0 = 28.0f;
    float zeta = SPRING_ZETA_DEFAULT;
    clock::time_point t0{};

    explicit spring_1d_t(float initial = 0.0f) : target(initial) {}

    void snap_to(float value)
    {
        target = value;
        origin = 0.0f;
        velocity0 = 0.0f;
    }

    std::pair<float, float> sample(clock::time_point now) const
    {
        if (origin == 0.0f && velocity0 == 0.0f)
        {
            return {target, 0.0f};
        }
        const float t = std::max(0.0f, std::chrono::duration<float>(now - t0).count());
        if (t > 10.0f)
        {
            return {target, 0.0f};
        }

        const float d0 = origin;
        const float v0 = velocity0;
        float d = 0.0f;
        float v = 0.0f;

        if (std::fabs(zeta - 1.0f) <= 1e-5f)
        {
            const float b = v0 + omega0 * d0;
            const float e = std::exp(-omega0 * t);
            d = e * (d0 + b * t);
            v = e * (v0 - omega0 * t * b);
        } else if (zeta < 1.0f)
        {
            const float a = zeta * omega0;
            const float wd = omega0 * std::sqrt(1.0f - zeta * zeta);
            const float s = (v0 + a * d0) / wd;
            const float e = std::exp(-a * t);
            const float cs = std::cos(wd * t);
            const float sn = std::sin(wd * t);
            d = e * (d0 * cs + s * sn);
            v = e * ((s * wd - a * d0) * cs - (a * s + d0 * wd) * sn);
        } else
        {
            const float root = std::sqrt(zeta * zeta - 1.0f);
            const float r1 = -omega0 * (zeta - root);
            const float r2 = -omega0 * (zeta + root);
            const float b = (v0 - r1 * d0) / (r2 - r1);
            const float a = d0 - b;
            const float e1 = std::exp(r1 * t);
            const float e2 = std::exp(r2 * t);
            d = a * e1 + b * e2;
            v = a * r1 * e1 + b * r2 * e2;
        }

        return {target + d, v};
    }

    void set_target(float new_target, clock::time_point now, float new_omega0,
        float new_zeta = SPRING_ZETA_DEFAULT)
    {
        const auto [x, v] = sample(now);
        target = new_target;
        origin = x - new_target;
        velocity0 = v;
        omega0 = std::max(1.0f, new_omega0);
        zeta = std::clamp(new_zeta, 0.1f, 2.0f);
        t0 = now;
    }

    bool is_settled(clock::time_point now, float pos_eps, float vel_eps) const
    {
        if (origin == 0.0f && velocity0 == 0.0f)
        {
            return true;
        }
        const auto [x, v] = sample(now);
        return std::fabs(x - target) <= pos_eps && std::fabs(v) <= vel_eps;
    }
};

struct spring_transform_t
{
    using clock = spring_1d_t::clock;

    spring_1d_t scale_x{1.0f};
    spring_1d_t scale_y{1.0f};
    spring_1d_t translation_x{0.0f};
    spring_1d_t translation_y{0.0f};
    spring_1d_t angle{0.0f};
    spring_1d_t alpha{1.0f};

    void snap_to(const transform_state_t& s)
    {
        scale_x.snap_to(s.scale_x);
        scale_y.snap_to(s.scale_y);
        translation_x.snap_to(s.translation_x);
        translation_y.snap_to(s.translation_y);
        angle.snap_to(s.angle);
        alpha.snap_to(s.alpha);
    }

    void snap_geometry(const transform_state_t& s)
    {
        scale_x.snap_to(s.scale_x);
        scale_y.snap_to(s.scale_y);
        translation_x.snap_to(s.translation_x);
        translation_y.snap_to(s.translation_y);
    }

    void rebase_geometry(float sx, float vsx, float sy, float vsy,
        float tx, float vtx, float ty, float vty, clock::time_point now)
    {
        auto rebase_1d = [now] (spring_1d_t& ch, float val, float vel)
        {
            ch.target = val;
            ch.origin = 0.0f;
            ch.velocity0 = vel;
            ch.t0 = now;
        };
        rebase_1d(scale_x, sx, vsx);
        rebase_1d(scale_y, sy, vsy);
        rebase_1d(translation_x, tx, vtx);
        rebase_1d(translation_y, ty, vty);
    }

    void set_target(const transform_state_t& s, clock::time_point now, float omega0,
        float zeta = SPRING_ZETA_DEFAULT)
    {
        auto update_if_changed = [&] (spring_1d_t& ch, float next_val)
        {
            if (std::fabs(ch.target - next_val) > 1e-5f ||
                (ch.origin == 0.0f && ch.velocity0 != 0.0f))
            {
                ch.set_target(next_val, now, omega0, zeta);
            }
        };
        update_if_changed(scale_x, s.scale_x);
        update_if_changed(scale_y, s.scale_y);
        update_if_changed(translation_x, s.translation_x);
        update_if_changed(translation_y, s.translation_y);
        update_if_changed(angle, s.angle);
        update_if_changed(alpha, s.alpha);
    }

    transform_state_t sample(clock::time_point now) const
    {
        return transform_state_t{
            .scale_x = scale_x.sample(now).first,
            .scale_y = scale_y.sample(now).first,
            .translation_x = translation_x.sample(now).first,
            .translation_y = translation_y.sample(now).first,
            .angle = angle.sample(now).first,
            .alpha = alpha.sample(now).first,
        };
    }

    bool is_settled(clock::time_point now) const
    {
        return scale_x.is_settled(now, 1e-3f, 1e-2f) &&
               scale_y.is_settled(now, 1e-3f, 1e-2f) &&
               translation_x.is_settled(now, 0.25f, 2.0f) &&
               translation_y.is_settled(now, 0.25f, 2.0f) &&
               angle.is_settled(now, 1e-3f, 1e-2f) &&
               alpha.is_settled(now, 1e-3f, 1e-2f);
    }
};

#if WF_HAS_VULKANFX
class genie_vk_state_t : public wf::custom_data_t
{
  public:
    std::shared_ptr<wf::vk::graphics_pipeline_t> pipeline;
};

struct genie_vk_push_t
{
    glm::mat4 mvp;
    glm::vec2 tex_scale;
    glm::vec2 tex_offset;
};

static genie_vk_state_t& ensure_genie_vk(wf::vulkan_render_state_t& state)
{
    if (auto data = state.get_data<genie_vk_state_t>())
    {
        return *data;
    }

    auto vs = state.get_context()->load_shader_module(wobbly_vert_data, sizeof(wobbly_vert_data));
    auto fs = state.get_context()->load_shader_module(wobbly_frag_data, sizeof(wobbly_frag_data));

    wf::vk::pipeline_params_t params{};
    params.shaders = {
        {.stage = VK_SHADER_STAGE_VERTEX_BIT, .shader = vs},
        {.stage = VK_SHADER_STAGE_FRAGMENT_BIT, .shader = fs},
    };
    params.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    params.vertex_input_description = {{
        .binding = 0,
        .stride = sizeof(float) * 4,
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    }};
    params.vertex_attribute_description = {
        {
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32_SFLOAT,
            .offset = 0,
        },
        {
            .location = 1,
            .binding = 0,
            .format = VK_FORMAT_R32G32_SFLOAT,
            .offset = sizeof(float) * 2,
        },
    };
    params.descriptor_set_layouts = {wf::vk::pipeline_params_t::texture_descriptor_set_t{}};
    params.push_constants = {
        VkPushConstantRange{
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
            .offset = 0,
            .size = sizeof(genie_vk_push_t),
        },
    };

    auto data = std::make_unique<genie_vk_state_t>();
    data->pipeline = std::make_shared<wf::vk::graphics_pipeline_t>(state.get_context(), params);
    auto ptr = data.get();
    state.store_data<genie_vk_state_t>(std::move(data));
    return *ptr;
}
#endif

static void build_genie_mesh(const wf::geometry_t& base, const wf::geometry_t& target,
    float progress, std::vector<float>& out_interleaved, wf::geometry_t *out_bounds = nullptr)
{
    constexpr int SLICES = 16;
    const float p = std::clamp(progress, 0.0f, 1.0f);
    const float p_slide = std::clamp((p - 0.10f) / 0.90f, 0.0f, 1.0f);
    const float ease_slide = p_slide * p_slide * (3.0f - 2.0f * p_slide);
    const float pinch_base = std::clamp(p / 0.42f, 0.0f, 1.0f);

    const float bx0 = static_cast<float>(base.x);
    const float bx1 = static_cast<float>(base.x + base.width);
    const float by0 = static_cast<float>(base.y);
    const float bh  = static_cast<float>(base.height);

    const float tx0 = static_cast<float>(target.x);
    const float tx1 = static_cast<float>(target.x + target.width);
    const float ty0 = static_cast<float>(target.y);
    const float th  = static_cast<float>(target.height);

    float min_x = std::min(bx0, tx0);
    float max_x = std::max(bx1, tx1);
    float min_y = std::min(by0, ty0);
    float max_y = std::max(by0 + bh, ty0 + th);

    struct row_t { float xl, xr, y, v; };
    std::array<row_t, SLICES + 1> rows{};
    min_x = 1e9f; max_x = -1e9f; min_y = 1e9f; max_y = -1e9f;
    for (int i = 0; i <= SLICES; ++i)
    {
        const float v = static_cast<float>(i) / static_cast<float>(SLICES);
        const float s_curve = v * v * (3.0f - 2.0f * v);
        const float y_start = by0 + v * bh;
        const float y_end = ty0 + v * th;
        const float y = y_start + (y_end - y_start) * ease_slide;

        const float wt_raw = ease_slide + (pinch_base - ease_slide) * s_curve;
        const float wt = wt_raw * wt_raw * (3.0f - 2.0f * wt_raw);
        const float xl = bx0 + (tx0 - bx0) * wt;
        const float xr = bx1 + (tx1 - bx1) * wt;
        rows[i] = {xl, xr, y, v};
        min_x = std::min(min_x, xl);
        max_x = std::max(max_x, xr);
        min_y = std::min(min_y, y);
        max_y = std::max(max_y, y);
    }

    if (out_bounds)
    {
        *out_bounds = wf::geometry_t{
            std::floor(static_cast<double>(min_x)) - 2.0,
            std::floor(static_cast<double>(min_y)) - 2.0,
            std::max(1.0, std::ceil(static_cast<double>(max_x - min_x)) + 4.0),
            std::max(1.0, std::ceil(static_cast<double>(max_y - min_y)) + 4.0),
        };
    }

    out_interleaved.clear();
    out_interleaved.reserve(SLICES * 6 * 4);
    auto push_v = [&](float x, float y, float u, float v)
    {
        out_interleaved.push_back(x);
        out_interleaved.push_back(y);
        out_interleaved.push_back(u);
        out_interleaved.push_back(v);
    };
    for (int i = 0; i < SLICES; ++i)
    {
        const auto& a = rows[i];
        const auto& b = rows[i + 1];
        push_v(a.xl, a.y, 0.0f, a.v);
        push_v(b.xl, b.y, 0.0f, b.v);
        push_v(b.xr, b.y, 1.0f, b.v);
        push_v(a.xl, a.y, 0.0f, a.v);
        push_v(b.xr, b.y, 1.0f, b.v);
        push_v(a.xr, a.y, 1.0f, a.v);
    }
}

class closing_view_node_t : public wf::scene::node_t
{
  public:
    wf::auxilliary_buffer_t buffer;
    std::shared_ptr<wf::texture_t> texture;
    wf::geometry_t base_geometry{0, 0, 0, 0};
    wf::geometry_t target_rect{0, 0, 0, 0};
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float translation_x = 0.0f;
    float translation_y = 0.0f;
    float alpha = 1.0f;
    bool is_genie = false;
    float genie_progress = 0.0f;
#if WF_HAS_VULKANFX
    std::array<std::shared_ptr<wf::vk::gpu_buffer_t>, 2> vk_vertex_bufs;
#endif

    closing_view_node_t() : wf::scene::node_t(false) {}

    wf::geometry_t get_bounding_box() override
    {
        if (base_geometry.width <= 0 || base_geometry.height <= 0)
        {
            return {0, 0, 0, 0};
        }
        if (is_genie)
        {
            std::vector<float> tmp;
            wf::geometry_t bounds{};
            build_genie_mesh(base_geometry, target_rect, genie_progress, tmp, &bounds);
            return bounds;
        }
        const double cx = base_geometry.x + base_geometry.width * 0.5 +
                          static_cast<double>(translation_x);
        const double cy = base_geometry.y + base_geometry.height * 0.5 +
                          static_cast<double>(translation_y);
        const double sw = std::max(1.0, base_geometry.width * static_cast<double>(scale_x));
        const double sh = std::max(1.0, base_geometry.height * static_cast<double>(scale_y));
        return wf::geometry_t{
            std::floor(cx - sw * 0.5),
            std::floor(cy - sh * 0.5),
            std::ceil(sw),
            std::ceil(sh),
        };
    }

    void gen_render_instances(std::vector<wf::scene::render_instance_uptr>& instances,
        wf::scene::damage_callback damage, wf::output_t *output) override;

    std::string stringify() const override
    {
        return "crystal-anim-closing";
    }
};

class closing_render_instance_t :
    public wf::scene::simple_render_instance_t<closing_view_node_t>
{
  public:
    using wf::scene::simple_render_instance_t<closing_view_node_t>::simple_render_instance_t;

    void schedule_instructions(std::vector<wf::scene::render_instruction_t>& instructions,
        const wf::render_target_t& target, wf::regionf_t& damage) override
    {
        auto bbox = self->get_bounding_box();
        auto our_damage = damage & bbox;
        if (our_damage.empty())
        {
            return;
        }
        instructions.push_back(wf::scene::render_instruction_t{
            .instance = this,
            .target = target,
            .damage = std::move(our_damage),
        });
    }

    void render(const wf::scene::render_instruction_t& data) override
    {
        if (!self->texture || data.damage.empty() || self->alpha <= 1e-3f)
        {
            return;
        }
        self->texture->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);

#if WF_HAS_VULKANFX
        if (self->is_genie && wf::get_core().is_vulkan())
        {
            std::vector<float> verts;
            build_genie_mesh(self->base_geometry, self->target_rect, self->genie_progress, verts);
            const VkDeviceSize total_size = verts.size() * sizeof(float);
            const uint32_t vert_count = static_cast<uint32_t>(verts.size() / 4);

            data.pass->custom_vulkan_subpass([&](wf::vulkan_render_state_t& state,
                                                 wf::vk::command_buffer_t& cmd_buf)
            {
                auto& vk_state = ensure_genie_vk(state);
                std::shared_ptr<wf::vk::gpu_buffer_t> vbuf;
                for (auto& candidate : self->vk_vertex_bufs)
                {
                    if (candidate && candidate->get_size() >= total_size && candidate.use_count() == 1)
                    {
                        vbuf = candidate;
                        break;
                    }
                }
                if (!vbuf)
                {
                    vbuf = state.get_context()->create_buffer(total_size,
                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
                    self->vk_vertex_bufs[0] = vbuf;
                }
                if (!vbuf)
                {
                    return;
                }
                vbuf->write(verts.data(), total_size);

                auto tex_dset = state.get_descriptor_pool()->get_descriptor_set(cmd_buf, self->texture);
                wf::vk::texture_sampling_params_t sampling{self->texture};
                wf::vk::pipeline_specialization_t spec{};
                spec.add_specialization_for_texture(self->texture);

                auto [layout, _] = cmd_buf.bind_pipeline(vk_state.pipeline, data.target, spec);
                cmd_buf.set_full_viewport(data.target);
                cmd_buf.bind_texture(self->texture);
                vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                    0, 1, &tex_dset, 0, nullptr);

                genie_vk_push_t push{
                    .mvp = wf::vk::render_target_transform(data.target),
                    .tex_scale = sampling.get_uv_scale(),
                    .tex_offset = sampling.get_uv_offset(),
                };
                vkCmdPushConstants(cmd_buf, layout, VK_SHADER_STAGE_VERTEX_BIT,
                    0, sizeof(genie_vk_push_t), &push);

                cmd_buf.bind_buffer(vbuf);
                VkDeviceSize offset = 0;
                vkCmdBindVertexBuffers(cmd_buf, 0, 1, &vbuf->get_buffer(), &offset);
                cmd_buf.for_each_scissor_rect(data.target, (data.damage & data.target.geometry), [&]
                {
                    vkCmdDraw(cmd_buf, vert_count, 1, 0, 0);
                });
            });
            return;
        }
#endif

        if (self->is_genie)
        {
            const float p = self->genie_progress;
            const float ease = p * p * (3.0f - 2.0f * p);
            const wf::geometry_t g{
                self->base_geometry.x + (self->target_rect.x - self->base_geometry.x) * ease,
                self->base_geometry.y + (self->target_rect.y - self->base_geometry.y) * ease,
                std::max(1.0, self->base_geometry.width +
                    (self->target_rect.width - self->base_geometry.width) * ease),
                std::max(1.0, self->base_geometry.height +
                    (self->target_rect.height - self->base_geometry.height) * ease),
            };
            data.pass->add_texture(self->texture, data.target, g, data.damage, self->alpha);
            return;
        }

        data.pass->add_texture(self->texture, data.target, self->get_bounding_box(),
            data.damage, self->alpha);
    }
};

void closing_view_node_t::gen_render_instances(
    std::vector<wf::scene::render_instance_uptr>& instances,
    wf::scene::damage_callback damage, wf::output_t *output)
{
    instances.push_back(std::make_unique<closing_render_instance_t>(this, damage, output));
}

class crystal_anim_t : public wf::plugin_interface_t
{
    using clock = std::chrono::steady_clock;

    struct view_anim_t
    {
        wayfire_view view = nullptr;
        wf::output_t *output = nullptr;
        spring_transform_t springs;
        transform_state_t current;
        transform_state_t target;
        bool animating = false;
        bool remove_on_finish = false;
        wf::geometry_t last_geometry{0, 0, 0, 0};

        // Kniże wpis do życia widoku: unmapped przychodzi ZAWSZE przed
        // destrukcją (także dla XWayland) — bez tego entry może przeżyć
        // widok i tick rysuje na wiszącym observer_ptr (segfault).
        wf::signal::connection_t<wf::view_unmapped_signal> on_view_unmapped;

        // Re-synchronizacja wpisu po przeniesieniu widoku na inne wyjście:
        // animacja ma być dalej napędzana hookiem NOWEGO wyjścia.
        wf::signal::connection_t<wf::view_set_output_signal> on_view_set_output;
    };

    wf::option_wrapper_t<double> inactive_dim{"crystal-anim/inactive_dim"};
    wf::option_wrapper_t<int> dim_duration{"crystal-anim/dim_duration"};
    wf::option_wrapper_t<bool> fullscreen_morph{"crystal-anim/fullscreen_morph"};
    wf::option_wrapper_t<int> morph_duration{"crystal-anim/morph_duration"};
    wf::option_wrapper_t<bool> shake_cursor_enabled{"crystal-anim/shake_cursor"};
    wf::option_wrapper_t<double> shake_cursor_scale{"crystal-anim/shake_cursor_scale"};
    wf::option_wrapper_t<double> shake_cursor_sensitivity{"crystal-anim/shake_cursor_sensitivity"};
    wf::option_wrapper_t<bool> overview_close_button{"crystal-anim/overview_close_button"};
    wf::option_wrapper_t<std::string> cursor_theme_opt{"input/cursor_theme"};
    wf::option_wrapper_t<int> cursor_size_opt{"input/cursor_size"};

    wf::shared_data::ref_ptr_t<wf::ipc::method_repository_t> ipc_repo;
    std::map<uint32_t, view_anim_t> views;
    std::map<wf::output_t*, std::unique_ptr<wf::effect_hook_t>> output_hooks;

    // Odroczone usunięcia wpisów: erase(views) w trakcie emisji unmapped
    // niszczyłby wywoływany właśnie callable (UAF) — stąd timery 0 ms.
    std::vector<std::unique_ptr<wf::wl_timer<false>>> deferred_removals;

    // --- Shake Cursor (KDE Plasma style) state ---
    struct cursor_sample_t
    {
        wf::pointf_t pos;
        clock::time_point t;
    };

    struct cursor_output_hooks_t
    {
        std::unique_ptr<wf::effect_hook_t> pre;
        std::unique_ptr<wf::effect_hook_t> damage;
        std::unique_ptr<wf::effect_hook_t> overlay;
        wf::geometry_t last_box{0, 0, 0, 0};
    };

    std::deque<cursor_sample_t> cursor_samples;
    std::map<wf::output_t*, cursor_output_hooks_t> cursor_hooks;
    bool cursor_hidden = false;
    bool capture_cursor_hidden = false;
    wf::wl_timer<false> capture_cursor_timer;
    bool shake_active = false;
    spring_1d_t cursor_scale_spring{1.0f};
    float cursor_scale_current = 1.0f;
    float cursor_scale_target = 1.0f;

    // --- Dock Pressure Barrier (raw libinput delta_y/delta_x) ---
    struct dock_pressure_state_t
    {
        double pressure = 0.0;
        clock::time_point last_event{};
        clock::time_point last_trigger{};
        std::string position = "bottom";
        double threshold = 85.0;
        int buttons_held = 0;
    };

    dock_pressure_state_t dock_pressure;
    std::set<wf::ipc::client_interface_t*> dock_pressure_clients;

    wf::signal::connection_t<wf::ipc::client_disconnected_signal> on_ipc_client_disconnected =
        [this] (wf::ipc::client_disconnected_signal *ev)
    {
        if (ev && ev->client)
        {
            dock_pressure_clients.erase(ev->client);
        }
    };
    clock::time_point shake_last_triggered;

    struct cursor_pixel_data_t
    {
        std::vector<uint8_t> rgba;
        int w = 0;
        int h = 0;
        float hot_x = 0.05f;
        float hot_y = 0.05f;
        bool dirty_gl = false;
    };

    cursor_pixel_data_t cursor_pixels;
    std::shared_ptr<wf::texture_t> cursor_tex;
    int cursor_tex_w = 0;
    int cursor_tex_h = 0;
    float cursor_hot_x = 0.05f;
    float cursor_hot_y = 0.05f;
    int cursor_base_size = 24;
    std::string loaded_cursor_theme;
    int loaded_cursor_size = 0;

    // --- GNOME-style Overview (scale) close button & app icon state ---
    static constexpr int CLOSE_BTN_SIZE = 32;
    static constexpr int CLOSE_TEX_SIZE = 64;
    static constexpr int ICON_SIZE = 46;
    static constexpr int ICON_TEX_SIZE = 96;

    struct overview_output_t
    {
        wf::output_t *output = nullptr;
        std::vector<wayfire_toplevel_view> views;
        std::unique_ptr<wf::effect_hook_t> damage_hook;
        std::unique_ptr<wf::effect_hook_t> overlay_hook;
        std::vector<wf::geometry_t> last_boxes;
        wf::signal::connection_t<scale_transformer_added_signal> on_added;
        wf::signal::connection_t<scale_transformer_removed_signal> on_removed;
        wf::signal::connection_t<scale_end_signal> on_end;
    };

    struct closing_anim_t
    {
        wf::output_t *output = nullptr;
        uint32_t view_id = 0;
        std::shared_ptr<closing_view_node_t> node;
        spring_1d_t scale_x_spring{1.0f};
        spring_1d_t scale_y_spring{1.0f};
        spring_1d_t tx_spring{0.0f};
        spring_1d_t ty_spring{0.0f};
        spring_1d_t alpha_spring{1.0f};
        bool is_minimize = false;
        clock::time_point start_time{};
        float duration_sec = 0.26f;
    };

    std::vector<closing_anim_t> closing_anims;

    std::map<wf::output_t*, std::unique_ptr<overview_output_t>> overview_outputs;
    uint32_t hovered_window_view_id = 0;
    uint32_t hovered_close_view_id = 0;
    uint32_t pressed_close_view_id = 0;
    std::shared_ptr<wf::texture_t> close_tex_normal;
    std::shared_ptr<wf::texture_t> close_tex_hover;
    std::shared_ptr<wf::texture_t> close_tex_pressed;
    std::shared_ptr<wf::texture_t> fallback_app_icon_tex;
    std::unordered_map<std::string, std::shared_ptr<wf::texture_t>> app_icon_textures;

    wf::signal::connection_t<wf::keyboard_focus_changed_signal> on_focus_changed =
        [this] (wf::keyboard_focus_changed_signal *ev)
    {
        update_focus_dim(wf::node_to_view(ev->new_focus));
    };

    wf::signal::connection_t<wf::output_plugin_activated_changed_signal> on_plugin_activated =
        [this] (wf::output_plugin_activated_changed_signal *ev)
    {
        if (!ev->activated &&
            (ev->plugin_name == "crystal-overview" || ev->plugin_name == "scale"))
        {
            update_focus_dim(wf::get_core().seat->get_active_view());
        }
    };

    wf::signal::connection_t<wf::view_mapped_signal> on_view_mapped =
        [this] (wf::view_mapped_signal *ev)
    {
        if (auto tv = wf::toplevel_cast(ev->view); tv && tv->role == wf::VIEW_ROLE_TOPLEVEL)
        {
            auto& entry = ensure_entry(ev->view);
            entry.last_geometry = tv->get_geometry();
            // macOS Pop-In: scale 0.90 -> 1.0, alpha 0.0 -> 1.0, ty +8 px -> 0 (~220 ms, zeta = 1.0)
            transform_state_t start_state{};
            start_state.scale_x = 0.90f;
            start_state.scale_y = 0.90f;
            start_state.translation_y = 8.0f;
            start_state.alpha = 0.0f;
            apply_transformer(ev->view, start_state);
            entry.springs.snap_to(start_state);
            entry.current = start_state;

            transform_state_t target{};
            target.alpha = (ev->view != wf::get_core().seat->get_active_view() && inactive_dim < 0.999)
                ? static_cast<float>(inactive_dim)
                : 1.0f;
            animate_view(ev->view, target, 220, target.is_identity(), 1.0f);
        }
    };

    wf::signal::connection_t<wf::view_pre_unmap_signal> on_view_pre_unmap =
        [this] (wf::view_pre_unmap_signal *ev)
    {
        auto tv = wf::toplevel_cast(ev->view);
        if (!tv || !tv->is_mapped() || tv->role != wf::VIEW_ROLE_TOPLEVEL || tv->minimized)
        {
            return;
        }
        auto *wo = tv->get_output();
        if (!wo || is_overview_active_on(wo))
        {
            return;
        }
        wf::geometry_t bbox = tv->get_transformed_node()->get_bounding_box();
        if (bbox.width < 1 || bbox.height < 1)
        {
            return;
        }

        auto node = std::make_shared<closing_view_node_t>();
        tv->take_snapshot(node->buffer);
        if (!node->buffer.get_buffer())
        {
            return;
        }
        node->texture = wf::texture_t::from_aux(node->buffer);
        if (!node->texture)
        {
            return;
        }
        node->base_geometry = bbox;
        node->scale_x = 1.0f;
        node->scale_y = 1.0f;
        node->translation_x = 0.0f;
        node->translation_y = 0.0f;
        node->alpha = 1.0f;

        wf::scene::add_front(wo->node_for_layer(wf::scene::layer::WORKSPACE), node);
        wf::scene::damage_node(node, bbox);

        const auto now = clock::now();
        const float omega0 = omega0_for_duration(190);
        closing_anim_t anim;
        anim.output = wo;
        anim.view_id = tv->get_id();
        anim.node = std::move(node);
        anim.scale_x_spring.set_target(0.88f, now, omega0, 1.0f);
        anim.scale_y_spring.set_target(0.88f, now, omega0, 1.0f);
        anim.alpha_spring.set_target(0.0f, now, omega0, 1.0f);
        anim.start_time = now;
        closing_anims.push_back(std::move(anim));
        ensure_hook(wo);
    };

    static wlr_box minimize_target_rect(wayfire_toplevel_view tv, wf::output_t *wo)
    {
        wlr_box hint = tv->get_minimize_hint();
        if (hint.width > 0 && hint.height > 0)
        {
            return hint;
        }
        const auto lg = wo->get_layout_geometry();
        return wlr_box{
            static_cast<int>(lg.width * 0.5) - 24,
            static_cast<int>(lg.height) - 48,
            48,
            48,
        };
    }

#ifdef WF_HAS_PRE_MINIMIZE
    wf::signal::connection_t<wf::view_pre_minimize_signal> on_view_pre_minimize =
        [this] (wf::view_pre_minimize_signal *ev)
    {
        if (!ev->state)
        {
            return;
        }
        auto tv = wf::toplevel_cast(ev->view);
        if (!tv || tv->role != wf::VIEW_ROLE_TOPLEVEL || !tv->is_mapped())
        {
            return;
        }
        auto *wo = tv->get_output();
        if (!wo || is_overview_active_on(wo))
        {
            return;
        }

        const uint32_t vid = tv->get_id();
        for (auto it = closing_anims.begin(); it != closing_anims.end();)
        {
            if (it->view_id == vid)
            {
                if (it->node)
                {
                    wf::scene::damage_node(it->node, it->node->get_bounding_box());
                    wf::scene::remove_child(it->node);
                }
                it = closing_anims.erase(it);
            } else
            {
                ++it;
            }
        }

        if (auto it = views.find(vid); it != views.end())
        {
            it->second.animating = false;
        }

        wf::geometry_t bbox = tv->get_transformed_node()->get_bounding_box();
        if (bbox.width < 1 || bbox.height < 1)
        {
            bbox = tv->get_geometry();
        }
        if (bbox.width < 1 || bbox.height < 1)
        {
            return;
        }

        auto node = std::make_shared<closing_view_node_t>();
        tv->take_snapshot(node->buffer);
        if (!node->buffer.get_buffer())
        {
            return;
        }
        node->texture = wf::texture_t::from_aux(node->buffer);
        if (!node->texture)
        {
            return;
        }

        const wlr_box hint = minimize_target_rect(tv, wo);
        node->base_geometry = bbox;
        node->target_rect = wf::geometry_t{
            static_cast<double>(hint.x),
            static_cast<double>(hint.y),
            static_cast<double>(std::max(16, hint.width)),
            static_cast<double>(std::max(16, hint.height)),
        };
        node->is_genie = true;
        node->genie_progress = 0.0f;
        node->alpha = 1.0f;

        wf::scene::add_front(wo->node_for_layer(wf::scene::layer::UNMANAGED), node);
        wf::scene::damage_node(node, node->get_bounding_box());

        const auto now = clock::now();
        constexpr int MINIMIZE_DURATION_MS = 280;
        const float omega0 = omega0_for_duration(MINIMIZE_DURATION_MS);

        closing_anim_t anim;
        anim.output = wo;
        anim.view_id = vid;
        anim.node = std::move(node);
        anim.scale_x_spring.set_target(1.0f, now, omega0, 1.0f);
        anim.scale_y_spring.set_target(1.0f, now, omega0, 1.0f);
        anim.tx_spring.set_target(0.0f, now, omega0, 1.0f);
        anim.ty_spring.set_target(0.0f, now, omega0, 1.0f);
        anim.is_minimize = true;
        anim.start_time = now;
        anim.duration_sec = static_cast<float>(MINIMIZE_DURATION_MS) / 1000.0f;
        closing_anims.push_back(std::move(anim));
        ensure_hook(wo);
    };
#endif

    wf::signal::connection_t<wf::view_minimized_signal> on_view_minimized =
        [this] (wf::view_minimized_signal *ev)
    {
        auto tv = wf::toplevel_cast(ev->view);
        if (!tv || tv->role != wf::VIEW_ROLE_TOPLEVEL || tv->minimized)
        {
            return;
        }
        auto *wo = tv->get_output();
        if (!wo || is_overview_active_on(wo))
        {
            return;
        }

        const uint32_t vid = tv->get_id();
        for (auto it = closing_anims.begin(); it != closing_anims.end();)
        {
            if (it->view_id == vid)
            {
                if (it->node)
                {
                    wf::scene::damage_node(it->node, it->node->get_bounding_box());
                    wf::scene::remove_child(it->node);
                }
                it = closing_anims.erase(it);
            } else
            {
                ++it;
            }
        }

        const wlr_box hint = minimize_target_rect(tv, wo);

        // Unminimize: Genie-Slide from minimize_hint back to restored geometry (~260 ms, zeta = 1.0)
        const wf::geometry_t bbox = tv->get_geometry();
        if (bbox.width < 1 || bbox.height < 1)
        {
            return;
        }

        auto& entry = ensure_entry(ev->view);
        entry.last_geometry = bbox;

        transform_state_t start_state{};
        start_state.scale_x = std::clamp(
            static_cast<float>(hint.width) / static_cast<float>(bbox.width), 0.08f, 1.0f);
        start_state.scale_y = std::clamp(
            static_cast<float>(hint.height) / static_cast<float>(bbox.height), 0.08f, 1.0f);
        start_state.translation_x = (hint.x + hint.width * 0.5f) - (bbox.x + bbox.width * 0.5f);
        start_state.translation_y = (hint.y + hint.height * 0.5f) - (bbox.y + bbox.height * 0.5f);
        start_state.alpha = 0.0f;
        apply_transformer(ev->view, start_state);
        entry.springs.snap_to(start_state);
        entry.current = start_state;

        transform_state_t target{};
        target.alpha = (ev->view != wf::get_core().seat->get_active_view() && inactive_dim < 0.999)
            ? static_cast<float>(inactive_dim)
            : 1.0f;
        animate_view(ev->view, target, 260, target.is_identity(), 1.0f);
    };

    wf::signal::connection_t<wf::view_disappeared_signal> on_view_disappeared =
        [this] (wf::view_disappeared_signal *ev)
    {
        if (ev->view)
        {
            remove_view_entry(ev->view->get_id());
            remove_overview_view_everywhere(ev->view->get_id());
        }
    };

    wf::signal::connection_t<wf::view_fullscreen_request_signal> on_fullscreen_req =
        [this] (wf::view_fullscreen_request_signal *ev)
    {
        if (!fullscreen_morph || !ev->view)
        {
            return;
        }
        auto& entry = ensure_entry(ev->view);
        if (entry.last_geometry.width <= 0 || entry.last_geometry.height <= 0)
        {
            entry.last_geometry = ev->view->get_geometry();
        }
    };

    void morph_from_last_geometry(wayfire_toplevel_view view,
        std::optional<wf::geometry_t> fallback_old = std::nullopt)
    {
        if (!fullscreen_morph || !view || !view->is_mapped() || view->minimized ||
            view->role != wf::VIEW_ROLE_TOPLEVEL)
        {
            return;
        }
        auto *wo = view->get_output();
        if (wo && is_overview_active_on(wo))
        {
            return;
        }
        auto& entry = ensure_entry(view);
        wf::geometry_t old_g = entry.last_geometry;
        if ((old_g.width <= 0 || old_g.height <= 0) && fallback_old.has_value())
        {
            old_g = *fallback_old;
        }
        wf::geometry_t new_g = view->get_geometry();
        if (old_g.width <= 0 || old_g.height <= 0 || new_g.width <= 0 || new_g.height <= 0)
        {
            entry.last_geometry = new_g;
            return;
        }
        if (old_g.width == new_g.width && old_g.height == new_g.height &&
            old_g.x == new_g.x && old_g.y == new_g.y)
        {
            return;
        }

        const auto now = clock::now();
        const auto [cur_sx, cur_vsx] = entry.springs.scale_x.sample(now);
        const auto [cur_sy, cur_vsy] = entry.springs.scale_y.sample(now);
        const auto [cur_tx, cur_vtx] = entry.springs.translation_x.sample(now);
        const auto [cur_ty, cur_vty] = entry.springs.translation_y.sample(now);

        const float w_ratio = static_cast<float>(old_g.width) / static_cast<float>(new_g.width);
        const float h_ratio = static_cast<float>(old_g.height) / static_cast<float>(new_g.height);
        const float sx = std::clamp(cur_sx * w_ratio, 0.25f, 4.0f);
        const float sy = std::clamp(cur_sy * h_ratio, 0.25f, 4.0f);
        const float vsx = cur_vsx * w_ratio;
        const float vsy = cur_vsy * h_ratio;

        const float old_cx = old_g.x + old_g.width * 0.5f;
        const float old_cy = old_g.y + old_g.height * 0.5f;
        const float new_cx = new_g.x + new_g.width * 0.5f;
        const float new_cy = new_g.y + new_g.height * 0.5f;
        const float tx = (old_cx + cur_tx) - new_cx;
        const float ty = (old_cy + cur_ty) - new_cy;

        const float cur_alpha = entry.springs.alpha.sample(now).first;
        const float cur_angle = entry.springs.angle.sample(now).first;

        transform_state_t start_state = entry.current;
        start_state.scale_x = sx;
        start_state.scale_y = sy;
        start_state.translation_x = tx;
        start_state.translation_y = ty;
        start_state.alpha = cur_alpha;
        start_state.angle = cur_angle;
        apply_transformer(view, start_state);
        entry.springs.rebase_geometry(sx, vsx, sy, vsy, tx, cur_vtx, ty, cur_vty, now);
        entry.current = start_state;

        transform_state_t target_state = entry.target;
        target_state.scale_x = 1.0f;
        target_state.scale_y = 1.0f;
        target_state.translation_x = 0.0f;
        target_state.translation_y = 0.0f;
        target_state.alpha = (wayfire_view{view} != wf::get_core().seat->get_active_view() && inactive_dim < 0.999)
            ? static_cast<float>(inactive_dim)
            : 1.0f;
        animate_view(view, target_state, morph_duration, target_state.is_identity());
        entry.last_geometry = new_g;
    }

    wf::signal::connection_t<wf::view_fullscreen_signal> on_fullscreen =
        [this] (wf::view_fullscreen_signal *ev)
    {
        morph_from_last_geometry(ev->view);
    };

    wf::signal::connection_t<wf::view_tile_request_signal> on_tile_req =
        [this] (wf::view_tile_request_signal *ev)
    {
        if (!fullscreen_morph || !ev->view)
        {
            return;
        }
        auto& entry = ensure_entry(ev->view);
        if (entry.last_geometry.width <= 0 || entry.last_geometry.height <= 0)
        {
            entry.last_geometry = ev->view->get_geometry();
        }
    };

    wf::signal::connection_t<wf::view_tiled_signal> on_tiled =
        [this] (wf::view_tiled_signal *ev)
    {
        morph_from_last_geometry(ev->view);
    };

    wf::signal::connection_t<wf::view_geometry_changed_signal> on_geometry_changed =
        [this] (wf::view_geometry_changed_signal *ev)
    {
        auto tv = ev->view;
        if (!fullscreen_morph || !tv || !tv->is_mapped() || tv->minimized ||
            tv->role != wf::VIEW_ROLE_TOPLEVEL)
        {
            return;
        }
        auto *wo = tv->get_output();
        if (wo && (wo->is_plugin_active("move") || wo->is_plugin_active("resize") ||
                   is_overview_active_on(wo)))
        {
            auto& entry = ensure_entry(tv);
            entry.last_geometry = tv->get_geometry();
            return;
        }

        const wf::geometry_t new_g = tv->get_geometry();
        const wf::geometry_t old_g = ev->old_geometry;
        auto it = views.find(tv->get_id());
        if (it != views.end() &&
            it->second.last_geometry.x == new_g.x &&
            it->second.last_geometry.y == new_g.y &&
            it->second.last_geometry.width == new_g.width &&
            it->second.last_geometry.height == new_g.height)
        {
            return;
        }

        const int dx = std::abs(new_g.x - old_g.x);
        const int dy = std::abs(new_g.y - old_g.y);
        const int dw = std::abs(new_g.width - old_g.width);
        const int dh = std::abs(new_g.height - old_g.height);
        if (dx < 16 && dy < 16 && dw < 16 && dh < 16)
        {
            auto& entry = ensure_entry(tv);
            entry.last_geometry = new_g;
            return;
        }

        morph_from_last_geometry(tv, old_g);
    };

    wf::signal::connection_t<wf::output_added_signal> on_output_added =
        [this] (wf::output_added_signal *ev)
    {
        setup_overview_output(ev->output);
    };

    wf::signal::connection_t<wf::output_removed_signal> on_output_removed =
        [this] (wf::output_removed_signal *ev)
    {
        detach_hook(ev->output);
        detach_cursor_hooks(ev->output);
        teardown_overview_output(ev->output);
        closing_anims.erase(
            std::remove_if(closing_anims.begin(), closing_anims.end(),
                [ev] (const closing_anim_t& c)
            {
                if (c.output == ev->output)
                {
                    if (c.node)
                    {
                        wf::scene::remove_child(c.node);
                    }
                    return true;
                }
                return false;
            }),
            closing_anims.end());
        for (auto& [id, entry] : views)
        {
            if (entry.output == ev->output)
            {
                entry.output = nullptr;
                entry.animating = false;
                if (entry.view)
                {
                    // Samo wyzerowanie flagi zostawia skalę/dim na oknie —
                    // zdejmij transformer.
                    remove_transformer(entry.view);
                }
            }
        }
    };

    wf::signal::connection_t<wf::post_input_event_signal<wlr_pointer_motion_event>> on_pointer_motion =
        [this] (wf::post_input_event_signal<wlr_pointer_motion_event> *ev)
    {
        handle_pointer_moved();
        update_overview_hover();
        if (ev && ev->event)
        {
            handle_dock_pressure(ev->event->delta_x, ev->event->delta_y);
        }
    };

    wf::signal::connection_t<wf::post_input_event_signal<wlr_pointer_motion_absolute_event>> on_pointer_motion_abs =
        [this] (wf::post_input_event_signal<wlr_pointer_motion_absolute_event> *)
    {
        handle_pointer_moved();
        update_overview_hover();
    };

    wf::signal::connection_t<wf::input_event_signal<wlr_pointer_button_event>> on_pointer_button =
        [this] (wf::input_event_signal<wlr_pointer_button_event> *ev)
    {
        if (ev && ev->event)
        {
            if (ev->event->state == WL_POINTER_BUTTON_STATE_PRESSED)
            {
                dock_pressure.buttons_held++;
                dock_pressure.pressure = 0.0;
            } else if (ev->event->state == WL_POINTER_BUTTON_STATE_RELEASED && dock_pressure.buttons_held > 0)
            {
                dock_pressure.buttons_held--;
            }
        }
        handle_overview_pointer_button(ev);
    };

  public:
    void init() override
    {
        wf::get_core().connect(&on_focus_changed);
        wf::get_core().connect(&on_plugin_activated);
        wf::get_core().connect(&on_view_mapped);
        wf::get_core().connect(&on_view_pre_unmap);
#ifdef WF_HAS_PRE_MINIMIZE
        wf::get_core().connect(&on_view_pre_minimize);
#endif
        wf::get_core().connect(&on_view_minimized);
        wf::get_core().connect(&on_view_disappeared);
        wf::get_core().connect(&on_fullscreen_req);
        wf::get_core().connect(&on_fullscreen);
        wf::get_core().connect(&on_tile_req);
        wf::get_core().connect(&on_tiled);
        wf::get_core().connect(&on_geometry_changed);
        wf::get_core().connect(&on_pointer_motion);
        wf::get_core().connect(&on_pointer_motion_abs);
        wf::get_core().connect(&on_pointer_button);
        wf::get_core().output_layout->connect(&on_output_added);
        wf::get_core().output_layout->connect(&on_output_removed);

        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            setup_overview_output(wo);
        }

        prepare_cursor_pixels();
        cursor_theme_opt.set_callback([this] () { prepare_cursor_pixels(); });
        cursor_size_opt.set_callback([this] () { prepare_cursor_pixels(); });

        ipc_repo->register_method("anim/set-window-transform",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                return ipc_set_window_transform(data);
            });
        ipc_repo->register_method("anim/clear-window-transform",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                return ipc_clear_window_transform(data);
            });
        ipc_repo->register_method("anim/set-minimize-targets",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                return ipc_set_minimize_targets(data);
            });
        ipc_repo->register_method("anim/set-cursor-hidden",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                return ipc_set_cursor_hidden(data);
            });
        ipc_repo->register_method("anim/watch-dock-pressure",
            [this] (const wf::json_t& data, wf::ipc::client_interface_t *client) -> wf::json_t
            {
                return ipc_watch_dock_pressure(data, client);
            });
        ipc_repo->register_method("anim/set-dock-pressure-config",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                return ipc_set_dock_pressure_config(data);
            });
        ipc_repo->connect(&on_ipc_client_disconnected);
    }

    void fini() override
    {
        on_ipc_client_disconnected.disconnect();
        dock_pressure_clients.clear();
        ipc_repo->unregister_method("anim/set-window-transform");
        ipc_repo->unregister_method("anim/clear-window-transform");
        ipc_repo->unregister_method("anim/set-minimize-targets");
        ipc_repo->unregister_method("anim/set-cursor-hidden");
        ipc_repo->unregister_method("anim/watch-dock-pressure");
        ipc_repo->unregister_method("anim/set-dock-pressure-config");
        capture_cursor_timer.disconnect();
        if (capture_cursor_hidden)
        {
            if (!cursor_hidden)
            {
                wf::get_core().unhide_cursor();
            }
            capture_cursor_hidden = false;
        }

        on_focus_changed.disconnect();
        on_plugin_activated.disconnect();
        on_view_mapped.disconnect();
        on_view_pre_unmap.disconnect();
#ifdef WF_HAS_PRE_MINIMIZE
        on_view_pre_minimize.disconnect();
#endif
        on_view_minimized.disconnect();
        on_view_disappeared.disconnect();
        on_fullscreen_req.disconnect();
        on_fullscreen.disconnect();
        on_tile_req.disconnect();
        on_tiled.disconnect();
        on_geometry_changed.disconnect();
        on_pointer_motion.disconnect();
        on_pointer_motion_abs.disconnect();
        on_pointer_button.disconnect();
        on_output_added.disconnect();
        on_output_removed.disconnect();
        cursor_theme_opt.set_callback(nullptr);
        cursor_size_opt.set_callback(nullptr);

        for (auto& [output, hook] : output_hooks)
        {
            if (output && hook)
            {
                output->render->rem_effect(hook.get());
            }
        }
        output_hooks.clear();

        detach_all_cursor_hooks();
        if (cursor_hidden)
        {
            wf::get_core().unhide_cursor();
            cursor_hidden = false;
        }
        destroy_cursor_texture();

        teardown_all_overview_outputs();
        destroy_close_textures();
        destroy_app_icon_textures();

        for (auto& c : closing_anims)
        {
            if (c.node)
            {
                wf::scene::remove_child(c.node);
            }
        }
        closing_anims.clear();

        for (auto& [id, entry] : views)
        {
            if (entry.view)
            {
                remove_transformer(entry.view);
            }
        }
        // Najpierw wyłącz odroczone usunięcia — inaczej odpaliłyby się
        // po unload i dotykały zniszczonego pluginu.
        deferred_removals.clear();
        views.clear();
    }

  private:
    view_anim_t& ensure_entry(wayfire_view view)
    {
        uint32_t id = view->get_id();
        auto& entry = views[id];
        entry.view = view;
        entry.output = view->get_output();
        if (!entry.on_view_unmapped.is_connected())
        {
            entry.on_view_unmapped = [this, id] (wf::view_unmapped_signal *)
            {
                // Najpierw odłącz — erase wpisu w trakcie emisji zniszczyłby
                // wywoływany właśnie callable (UAF). Samego erase odrocz:
                deferred_remove_view_entry(id);
            };
            view->connect(&entry.on_view_unmapped);
        }
        if (!entry.on_view_set_output.is_connected())
        {
            entry.on_view_set_output = [this, id] (wf::view_set_output_signal *)
            {
                resync_view_output(id);
            };
            view->connect(&entry.on_view_set_output);
        }
        return entry;
    }

    // Usunięcie wpisu odroczone na najbliższy przebieg pętli zdarzeń:
    // nie niszczymy połączenia w trakcie jego własnej emisji.
    void deferred_remove_view_entry(uint32_t id)
    {
        auto it = views.find(id);
        if (it == views.end())
        {
            return;
        }
        // Połączenie już niepotrzebne — odłącz teraz, zniszczy erase.
        it->second.on_view_unmapped.disconnect();

        // Sprzątnij timery, które już odpaliły (nie niszcząc aktywnego).
        deferred_removals.erase(
            std::remove_if(deferred_removals.begin(), deferred_removals.end(),
                [] (const std::unique_ptr<wf::wl_timer<false>>& t)
            {
                return !t->is_connected();
            }),
            deferred_removals.end());

        deferred_removals.push_back(std::make_unique<wf::wl_timer<false>>());
        deferred_removals.back()->set_timeout(0, [this, id] ()
        {
            remove_view_entry(id);
        });
    }

    // Widok przeniesiony na inne wyjście (albo stracił wyjście): przepnij
    // wpis, żeby animacja nie wisi na hookzie starego wyjścia.
    void resync_view_output(uint32_t id)
    {
        auto it = views.find(id);
        if (it == views.end() || !it->second.view)
        {
            return;
        }
        auto& entry = it->second;
        wf::output_t *old = entry.output;
        wf::output_t *now = entry.view->get_output();
        if (now == old)
        {
            return;
        }
        entry.output = now;

        if (!now)
        {
            // Wyjście zniknęło: zdejmij transformer — bez tego okno mogłoby
            // zostać trwale przeskalowane/przyciemnione.
            entry.animating = false;
            remove_transformer(entry.view);
            if (old)
            {
                maybe_detach_hook(old);
            }
            return;
        }

        if (entry.animating)
        {
            // Animacja w toku: od teraz napędza ją hook nowego wyjścia.
            ensure_hook(now);
        }
        if (old)
        {
            maybe_detach_hook(old);
        }
    }

    void remove_view_entry(uint32_t id)
    {
        auto it = views.find(id);
        if (it != views.end())
        {
            wf::output_t *out = it->second.output;
            if (it->second.view)
            {
                remove_transformer(it->second.view);
            }
            views.erase(it);
            maybe_detach_hook(out);
        }
    }

    static std::shared_ptr<wf::scene::view_2d_transformer_t> get_or_add_transformer(wayfire_view view)
    {
        auto tm = view->get_transformed_node();
        auto tr = tm->get_transformer<wf::scene::view_2d_transformer_t>(TRANSFORMER_NAME);
        if (!tr)
        {
            tr = std::make_shared<wf::scene::view_2d_transformer_t>(view);
            tm->add_transformer(tr, TRANSFORMER_Z_ORDER, TRANSFORMER_NAME);
        }
        return tr;
    }

    static void remove_transformer(wayfire_view view)
    {
        auto tm = view->get_transformed_node();
        if (tm->get_transformer<wf::scene::view_2d_transformer_t>(TRANSFORMER_NAME))
        {
            tm->begin_transform_update();
            tm->rem_transformer<wf::scene::view_2d_transformer_t>(TRANSFORMER_NAME);
            tm->end_transform_update();
        }
    }

    static void apply_transformer(wayfire_view view, const transform_state_t& s)
    {
        auto tm = view->get_transformed_node();
        auto tr = get_or_add_transformer(view);
        tm->begin_transform_update();
        tr->scale_x = s.scale_x;
        tr->scale_y = s.scale_y;
        tr->translation_x = s.translation_x;
        tr->translation_y = s.translation_y;
        tr->angle = s.angle;
        tr->alpha = s.alpha;
        tm->end_transform_update();
    }

    void animate_view(wayfire_view view, const transform_state_t& target, int duration_ms,
        bool remove_when_done, float zeta = SPRING_ZETA_DEFAULT)
    {
        if (!view)
        {
            return;
        }

        auto& entry = ensure_entry(view);
        entry.target = target;
        entry.remove_on_finish = remove_when_done;

        if (duration_ms <= 0 || !entry.output)
        {
            entry.springs.snap_to(target);
            entry.current = target;
            entry.animating = false;
            if (remove_when_done && target.is_identity())
            {
                remove_transformer(view);
            } else
            {
                apply_transformer(view, target);
            }
            maybe_detach_hook(entry.output);
            return;
        }

        const auto now = clock::now();
        entry.springs.set_target(target, now, omega0_for_duration(duration_ms), zeta);
        entry.current = entry.springs.sample(now);
        if (entry.springs.is_settled(now))
        {
            entry.springs.snap_to(target);
            entry.current = target;
            entry.animating = false;
            if (remove_when_done && target.is_identity())
            {
                remove_transformer(view);
            } else
            {
                apply_transformer(view, target);
            }
            maybe_detach_hook(entry.output);
            return;
        }
        entry.animating = true;
        ensure_hook(entry.output);
    }

    void ensure_hook(wf::output_t *output)
    {
        if (!output)
        {
            return;
        }
        if (output_hooks.find(output) == output_hooks.end())
        {
            auto hook = std::make_unique<wf::effect_hook_t>([this, output] ()
            {
                tick_output(output);
            });
            output->render->add_effect(hook.get(), wf::OUTPUT_EFFECT_PRE);
            output_hooks.emplace(output, std::move(hook));
        }
        output->render->schedule_redraw();
    }

    void detach_hook(wf::output_t *output)
    {
        auto it = output_hooks.find(output);
        if (it != output_hooks.end())
        {
            if (output && it->second)
            {
                output->render->rem_effect(it->second.get());
            }
            output_hooks.erase(it);
        }
    }

    void maybe_detach_hook(wf::output_t *output)
    {
        if (!output)
        {
            return;
        }
        for (const auto& [id, entry] : views)
        {
            if (entry.output == output && entry.animating)
            {
                return;
            }
        }
        for (const auto& c : closing_anims)
        {
            if (c.output == output)
            {
                return;
            }
        }
        detach_hook(output);
    }

    void tick_output(wf::output_t *output)
    {
        const auto now = clock::now();
        bool any_active = false;

        for (auto& [id, entry] : views)
        {
            if (!entry.animating || entry.output != output || !entry.view)
            {
                continue;
            }

            if (entry.springs.is_settled(now))
            {
                entry.springs.snap_to(entry.target);
                entry.current = entry.target;
                entry.animating = false;
                if (entry.remove_on_finish && entry.target.is_identity())
                {
                    remove_transformer(entry.view);
                } else
                {
                    apply_transformer(entry.view, entry.current);
                }
            } else
            {
                entry.current = entry.springs.sample(now);
                apply_transformer(entry.view, entry.current);
                any_active = true;
            }
        }

        for (auto it = closing_anims.begin(); it != closing_anims.end();)
        {
            if (it->output != output || !it->node)
            {
                ++it;
                continue;
            }
            const wf::geometry_t old_bbox = it->node->get_bounding_box();
            const float elapsed = std::max(0.0f,
                std::chrono::duration<float>(now - it->start_time).count());
            const float progress = it->duration_sec > 0.0f
                ? std::clamp(elapsed / it->duration_sec, 0.0f, 1.0f)
                : 1.0f;

            const bool geom_settled =
                it->scale_x_spring.is_settled(now, 1e-3f, 1e-2f) &&
                it->scale_y_spring.is_settled(now, 1e-3f, 1e-2f) &&
                it->tx_spring.is_settled(now, 0.25f, 2.0f) &&
                it->ty_spring.is_settled(now, 0.25f, 2.0f);
            const bool alpha_settled = it->is_minimize
                ? (progress >= 1.0f)
                : it->alpha_spring.is_settled(now, 1e-3f, 1e-2f);

            if (geom_settled && alpha_settled)
            {
                wf::scene::damage_node(it->node, old_bbox);
                wf::scene::remove_child(it->node);
                it = closing_anims.erase(it);
            } else
            {
                it->node->scale_x = it->scale_x_spring.sample(now).first;
                it->node->scale_y = it->scale_y_spring.sample(now).first;
                it->node->translation_x = it->tx_spring.sample(now).first;
                it->node->translation_y = it->ty_spring.sample(now).first;
                if (it->is_minimize)
                {
                    it->node->genie_progress = progress;
                    if (progress < 0.72f)
                    {
                        it->node->alpha = 1.0f;
                    } else
                    {
                        const float u = std::clamp((progress - 0.72f) / 0.28f, 0.0f, 1.0f);
                        const float ease = u * u * (3.0f - 2.0f * u);
                        it->node->alpha = 1.0f - ease;
                    }
                } else
                {
                    it->node->alpha = std::clamp(it->alpha_spring.sample(now).first, 0.0f, 1.0f);
                }
                wf::scene::damage_node(it->node, old_bbox);
                wf::scene::damage_node(it->node, it->node->get_bounding_box());
                any_active = true;
                ++it;
            }
        }

        if (any_active)
        {
            output->render->schedule_redraw();
        } else
        {
            detach_hook(output);
        }
    }

    bool is_overview_active_on(wf::output_t *wo) const
    {
        if (!wo)
        {
            return false;
        }
        if (wo->is_plugin_active("crystal-overview") || wo->is_plugin_active("scale"))
        {
            return true;
        }
        auto it = overview_outputs.find(wo);
        return it != overview_outputs.end() && it->second && !it->second->views.empty();
    }

    void update_focus_dim(wayfire_view active_view)
    {
        const float dim = static_cast<float>(inactive_dim);
        for (auto view : wf::get_core().get_all_views())
        {
            if (!wf::toplevel_cast(view) || !view->is_mapped())
            {
                continue;
            }
            if (is_overview_active_on(view->get_output()))
            {
                continue;
            }
            const bool is_active = (view == active_view);
            const float target_alpha = (is_active || dim >= 0.999f) ? 1.0f : dim;

            auto it = views.find(view->get_id());
            if (it == views.end() && target_alpha >= 0.999f)
            {
                continue;
            }

            auto& entry = ensure_entry(view);
            if (std::fabs(entry.target.alpha - target_alpha) < 1e-3f)
            {
                continue;
            }
            transform_state_t target = entry.target;
            target.alpha = target_alpha;
            animate_view(view, target, dim_duration, target.is_identity());
        }
    }

    static float read_float(const wf::json_t& data, const char *key, float fallback)
    {
        if (!data.has_member(key))
        {
            return fallback;
        }
        const auto& v = data[key];
        if (v.is_double())
        {
            return static_cast<float>(v.as_double());
        }
        if (v.is_int())
        {
            return static_cast<float>(v.as_int());
        }
        return fallback;
    }

    wf::json_t ipc_set_window_transform(const wf::json_t& data)
    {
        auto view = wf::ipc::json_find_view_or_throw(data);
        auto& entry = ensure_entry(view);

        bool reset = data.has_member("reset") && data["reset"].is_bool() && data["reset"].as_bool();
        int dur = data.has_member("duration_ms") && data["duration_ms"].is_int()
            ? std::clamp<int>(data["duration_ms"].as_int(), 0, 5000)
            : 0;

        transform_state_t target = reset ? transform_state_t{} : entry.target;
        if (!reset)
        {
            target.scale_x = std::clamp(read_float(data, "scale_x", target.scale_x), 0.05f, 8.0f);
            target.scale_y = std::clamp(read_float(data, "scale_y", target.scale_y), 0.05f, 8.0f);
            target.translation_x = read_float(data, "translation_x", target.translation_x);
            target.translation_y = read_float(data, "translation_y", target.translation_y);
            target.angle = read_float(data, "angle", target.angle);
            target.alpha = std::clamp(read_float(data, "alpha", target.alpha), 0.0f, 1.0f);
        }

        animate_view(view, target, dur, reset || target.is_identity());
        return wf::ipc::json_ok();
    }

    wf::json_t ipc_clear_window_transform(const wf::json_t& data)
    {
        auto view = wf::ipc::json_find_view_or_throw(data);
        remove_view_entry(view->get_id());
        return wf::ipc::json_ok();
    }

    static wf::output_t *find_output_by_name(const std::string& name)
    {
        if (name.empty())
        {
            return nullptr;
        }
        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            if (wo->to_string() == name)
            {
                return wo;
            }
        }
        return nullptr;
    }

    void set_capture_cursor_hidden(bool hidden)
    {
        if (hidden == capture_cursor_hidden)
        {
            if (hidden)
            {
                capture_cursor_timer.disconnect();
                capture_cursor_timer.set_timeout(3000, [this] ()
                {
                    set_capture_cursor_hidden(false);
                    return false;
                });
            }
            return;
        }
        capture_cursor_hidden = hidden;
        if (hidden)
        {
            if (!cursor_hidden)
            {
                wf::get_core().hide_cursor();
            }
            for (auto *wo : wf::get_core().output_layout->get_outputs())
            {
                wo->render->damage_whole();
            }
            capture_cursor_timer.disconnect();
            capture_cursor_timer.set_timeout(3000, [this] ()
            {
                set_capture_cursor_hidden(false);
                return false;
            });
        } else
        {
            capture_cursor_timer.disconnect();
            if (!cursor_hidden)
            {
                wf::get_core().unhide_cursor();
            }
            for (auto *wo : wf::get_core().output_layout->get_outputs())
            {
                wo->render->damage_whole();
            }
        }
    }

    wf::json_t ipc_set_cursor_hidden(const wf::json_t& data)
    {
        bool hidden = false;
        if (data.has_member("hidden") && data["hidden"].is_bool())
        {
            hidden = data["hidden"].as_bool();
        }
        set_capture_cursor_hidden(hidden);
        wf::json_t resp;
        resp["ok"] = true;
        resp["hidden"] = capture_cursor_hidden;
        return resp;
    }

    void apply_dock_pressure_config(const wf::json_t& data)
    {
        if (data.has_member("position") && data["position"].is_string())
        {
            auto p = data["position"].as_string();
            if (p == "bottom" || p == "left" || p == "right")
            {
                dock_pressure.position = p;
                dock_pressure.pressure = 0.0;
            }
        }
        if (data.has_member("threshold") && data["threshold"].is_double())
        {
            dock_pressure.threshold = std::clamp(data["threshold"].as_double(), 20.0, 400.0);
        } else if (data.has_member("threshold") && data["threshold"].is_int())
        {
            dock_pressure.threshold = std::clamp(static_cast<double>(data["threshold"].as_int()), 20.0, 400.0);
        }
    }

    wf::json_t ipc_watch_dock_pressure(const wf::json_t& data, wf::ipc::client_interface_t *client)
    {
        apply_dock_pressure_config(data);
        if (client)
        {
            dock_pressure_clients.insert(client);
        }
        return wf::ipc::json_ok();
    }

    wf::json_t ipc_set_dock_pressure_config(const wf::json_t& data)
    {
        apply_dock_pressure_config(data);
        return wf::ipc::json_ok();
    }

    void handle_dock_pressure(double dx, double dy)
    {
        if (dock_pressure_clients.empty() || dock_pressure.buttons_held > 0)
        {
            dock_pressure.pressure = 0.0;
            return;
        }

        const auto now = clock::now();
        if (dock_pressure.last_trigger != clock::time_point{} &&
            std::chrono::duration<double, std::milli>(now - dock_pressure.last_trigger).count() < 350.0)
        {
            return;
        }

        const auto pos = wf::get_core().get_cursor_position();
        auto *wo = find_output_at(pos);
        if (!wo)
        {
            dock_pressure.pressure = 0.0;
            return;
        }

        const auto og = wo->get_layout_geometry();
        bool at_edge = false;
        double push_delta = 0.0;
        double cross_delta = 0.0;

        if (dock_pressure.position == "left")
        {
            at_edge = (pos.x <= og.x + 2.0);
            push_delta = -dx;
            cross_delta = std::abs(dy);
        } else if (dock_pressure.position == "right")
        {
            at_edge = (pos.x >= og.x + og.width - 2.0);
            push_delta = dx;
            cross_delta = std::abs(dy);
        } else
        {
            at_edge = (pos.y >= og.y + og.height - 2.0);
            push_delta = dy;
            cross_delta = std::abs(dx);
        }

        if (!at_edge)
        {
            dock_pressure.pressure = 0.0;
            return;
        }

        if (dock_pressure.last_event != clock::time_point{})
        {
            const double dt_ms = std::chrono::duration<double, std::milli>(now - dock_pressure.last_event).count();
            if (dt_ms > 500.0)
            {
                dock_pressure.pressure = 0.0;
            } else if (dt_ms > 0.0)
            {
                dock_pressure.pressure *= std::exp(-dt_ms / 250.0);
            }
        }
        dock_pressure.last_event = now;

        if (push_delta < -2.0)
        {
            dock_pressure.pressure = 0.0;
            return;
        }

        if (push_delta > 0.0 && cross_delta <= push_delta * 2.5 + 2.0)
        {
            dock_pressure.pressure += push_delta;
        }

        if (dock_pressure.pressure >= dock_pressure.threshold)
        {
            dock_pressure.pressure = 0.0;
            dock_pressure.last_trigger = now;

            wf::json_t msg;
            msg["event"] = "dock-pressure";
            msg["output"] = wo->to_string();
            msg["x"] = pos.x - og.x;
            msg["y"] = pos.y - og.y;
            for (auto it = dock_pressure_clients.begin(); it != dock_pressure_clients.end(); )
            {
                if (!(*it)->send_json(msg))
                {
                    it = dock_pressure_clients.erase(it);
                } else
                {
                    ++it;
                }
            }
        }
    }

    wf::json_t ipc_set_minimize_targets(const wf::json_t& data)
    {
        wf::output_t *src_out = nullptr;
        if (data.has_member("output") && data["output"].is_string())
        {
            src_out = find_output_by_name(data["output"].as_string());
        }
        if (!data.has_member("targets") || !data["targets"].is_array())
        {
            throw wf::ipc::ipc_method_exception_t("Missing targets array");
        }

        const auto& arr = data["targets"];
        for (size_t i = 0; i < arr.size(); ++i)
        {
            const auto& item = arr[i];
            if (!item.is_object())
            {
                continue;
            }
            auto vid = wf::ipc::json_get_optional_view_id(item);
            if (!vid.has_value())
            {
                continue;
            }
            auto view = wf::ipc::find_view_by_id(static_cast<uint32_t>(vid.value()));
            auto tv = wf::toplevel_cast(view);
            if (!tv)
            {
                continue;
            }

            int x = item.has_member("x") && item["x"].is_int() ? static_cast<int>(item["x"].as_int()) : 0;
            int y = item.has_member("y") && item["y"].is_int() ? static_cast<int>(item["y"].as_int()) : 0;
            int w = item.has_member("width") && item["width"].is_int() ? static_cast<int>(item["width"].as_int()) : 48;
            int h = item.has_member("height") && item["height"].is_int() ? static_cast<int>(item["height"].as_int()) : 48;

            wf::output_t *dst_out = tv->get_output();
            if (src_out && dst_out && src_out != dst_out)
            {
                auto sg = src_out->get_layout_geometry();
                auto dg = dst_out->get_layout_geometry();
                x = (sg.x + x) - dg.x;
                y = (sg.y + y) - dg.y;
            }

            tv->set_minimize_hint(wlr_box{x, y, std::max(1, w), std::max(1, h)});
        }

        return wf::ipc::json_ok();
    }

    // -----------------------------------------------------------------------
    // Shake Cursor (KDE Plasma style)
    // -----------------------------------------------------------------------

    void handle_pointer_moved()
    {
        if (!shake_cursor_enabled)
        {
            return;
        }

        const auto pos = wf::get_core().get_cursor_position();
        if (std::isnan(pos.x) || std::isnan(pos.y))
        {
            return;
        }

        const auto now = clock::now();
        // Throttle shake-cursor sampling to ~125 Hz so 8 kHz mice do not flood
        // cursor_samples (thousands of entries) and stall libinput event processing.
        if (!cursor_samples.empty() &&
            std::chrono::duration_cast<std::chrono::milliseconds>(
                now - cursor_samples.back().t).count() < 8)
        {
            if (cursor_scale_current > 1.02f || shake_active)
            {
                schedule_cursor_redraw();
            }
            return;
        }
        cursor_samples.push_back(cursor_sample_t{pos, now});

        // Keep 380ms sliding window
        while (!cursor_samples.empty())
        {
            const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(
                now - cursor_samples.front().t).count();
            if (age > 380)
            {
                cursor_samples.pop_front();
            } else
            {
                break;
            }
        }

        if (cursor_samples.size() >= 4)
        {
            double total_dist = 0.0;
            int reversals = 0;
            wf::pointf_t prev_dir{0.0, 0.0};
            bool has_prev_dir = false;
            wf::pointf_t anchor = cursor_samples.front().pos;

            for (size_t i = 1; i < cursor_samples.size(); ++i)
            {
                const double dx = cursor_samples[i].pos.x - anchor.x;
                const double dy = cursor_samples[i].pos.y - anchor.y;
                const double seg = std::hypot(dx, dy);
                if (seg < 10.0)
                {
                    continue;
                }
                total_dist += seg;
                wf::pointf_t dir{dx / seg, dy / seg};
                if (has_prev_dir)
                {
                    const double dot = prev_dir.x * dir.x + prev_dir.y * dir.y;
                    if (dot < -0.25)
                    {
                        ++reversals;
                    }
                }
                prev_dir = dir;
                has_prev_dir = true;
                anchor = cursor_samples[i].pos;
            }

            const double sens = std::clamp(static_cast<double>(shake_cursor_sensitivity), 0.4, 2.5);
            const double dist_threshold = 240.0 / sens;
            const int rev_threshold = sens >= 1.5 ? 2 : 3;

            if (reversals >= rev_threshold && total_dist >= dist_threshold)
            {
                trigger_shake_cursor(now);
            }
        }

        if (cursor_scale_current > 1.02f || shake_active)
        {
            schedule_cursor_redraw();
        }
    }

    void trigger_shake_cursor(clock::time_point now)
    {
        shake_last_triggered = now;
        shake_active = true;
        const float max_s = std::clamp(static_cast<float>(shake_cursor_scale), 1.5f, 6.0f);
        if (std::fabs(cursor_scale_target - max_s) > 0.05f)
        {
            cursor_scale_target = max_s;
            cursor_scale_spring.set_target(max_s, now, omega0_for_duration(220));
        }
        if (!cursor_hidden)
        {
            wf::get_core().hide_cursor();
            cursor_hidden = true;
        }
        ensure_cursor_hooks_all_outputs();
        schedule_cursor_redraw();
    }

    void ensure_cursor_hooks_all_outputs()
    {
        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            if (cursor_hooks.find(wo) != cursor_hooks.end())
            {
                continue;
            }
            cursor_output_hooks_t h;
            h.pre = std::make_unique<wf::effect_hook_t>([this, wo] ()
            {
                tick_cursor_anim(wo);
            });
            h.damage = std::make_unique<wf::effect_hook_t>([this, wo] ()
            {
                damage_cursor_output(wo);
            });
            h.overlay = std::make_unique<wf::effect_hook_t>([this, wo] ()
            {
                render_cursor_overlay(wo);
            });
            wo->render->add_effect(h.pre.get(), wf::OUTPUT_EFFECT_PRE);
            wo->render->add_effect(h.damage.get(), wf::OUTPUT_EFFECT_DAMAGE);
            wo->render->add_effect(h.overlay.get(), wf::OUTPUT_EFFECT_OVERLAY);
            cursor_hooks.emplace(wo, std::move(h));
        }
    }

    void detach_cursor_hooks(wf::output_t *wo)
    {
        auto it = cursor_hooks.find(wo);
        if (it == cursor_hooks.end())
        {
            return;
        }
        if (wo)
        {
            if (it->second.pre)
            {
                wo->render->rem_effect(it->second.pre.get());
            }
            if (it->second.damage)
            {
                wo->render->rem_effect(it->second.damage.get());
            }
            if (it->second.overlay)
            {
                wo->render->rem_effect(it->second.overlay.get());
            }
        }
        cursor_hooks.erase(it);
    }

    void detach_all_cursor_hooks()
    {
        std::vector<wf::output_t*> outs;
        outs.reserve(cursor_hooks.size());
        for (auto& [wo, _] : cursor_hooks)
        {
            outs.push_back(wo);
        }
        for (auto *wo : outs)
        {
            detach_cursor_hooks(wo);
        }
    }

    void schedule_cursor_redraw()
    {
        for (auto& [wo, _] : cursor_hooks)
        {
            if (wo)
            {
                wo->render->schedule_redraw();
            }
        }
    }

    void tick_cursor_anim(wf::output_t *wo)
    {
        const auto now = clock::now();
        if (shake_active)
        {
            const auto since_trigger = std::chrono::duration_cast<std::chrono::milliseconds>(
                now - shake_last_triggered).count();
            if (since_trigger > 550)
            {
                shake_active = false;
                cursor_scale_target = 1.0f;
                cursor_scale_spring.set_target(1.0f, now, omega0_for_duration(260));
            }
        }

        cursor_scale_current = cursor_scale_spring.sample(now).first;

        if (!shake_active && cursor_scale_target <= 1.01f &&
            cursor_scale_spring.is_settled(now, 0.01f, 0.05f))
        {
            cursor_scale_spring.snap_to(1.0f);
            cursor_scale_current = 1.0f;
            if (cursor_hidden)
            {
                wf::get_core().unhide_cursor();
                cursor_hidden = false;
            }
            // Damage last box one final time before detaching
            if (auto it = cursor_hooks.find(wo); it != cursor_hooks.end() && it->second.last_box.width > 0)
            {
                wo->render->damage(it->second.last_box);
                it->second.last_box = wf::geometry_t{0, 0, 0, 0};
            }
            detach_cursor_hooks(wo);
            return;
        }

        if (wo)
        {
            wo->render->schedule_redraw();
        }
    }

    wf::geometry_t compute_cursor_local_box(wf::output_t *wo) const
    {
        const auto pos = wf::get_core().get_cursor_position();
        const auto og = wo->get_layout_geometry();
        const float lx = static_cast<float>(pos.x - og.x);
        const float ly = static_cast<float>(pos.y - og.y);

        const float aspect = (cursor_tex_w > 0 && cursor_tex_h > 0)
            ? static_cast<float>(cursor_tex_h) / static_cast<float>(cursor_tex_w)
            : 1.0f;
        const float base = static_cast<float>(std::max(16, cursor_base_size));
        const float draw_w = base * cursor_scale_current;
        const float draw_h = draw_w * aspect;
        const float hx = cursor_hot_x * draw_w;
        const float hy = cursor_hot_y * draw_h;

        return wf::geometry_t{
            std::floor(static_cast<double>(lx - hx)) - 4.0,
            std::floor(static_cast<double>(ly - hy)) - 4.0,
            std::ceil(static_cast<double>(draw_w)) + 8.0,
            std::ceil(static_cast<double>(draw_h)) + 8.0,
        };
    }

    void damage_cursor_output(wf::output_t *wo)
    {
        auto it = cursor_hooks.find(wo);
        if (it == cursor_hooks.end())
        {
            return;
        }
        if (it->second.last_box.width > 0 && it->second.last_box.height > 0)
        {
            wo->render->damage(it->second.last_box);
        }
        auto box = compute_cursor_local_box(wo);
        wo->render->damage(box);
        it->second.last_box = box;
    }

    static std::shared_ptr<wf::texture_t> upload_rgba_texture(
        int w, int h, const std::vector<uint8_t>& rgba)
    {
        if (w <= 0 || h <= 0 || rgba.size() < static_cast<size_t>(w) * static_cast<size_t>(h) * 4)
        {
            return nullptr;
        }
        auto *wtex = wlr_texture_from_pixels(wf::get_core().renderer, DRM_FORMAT_ABGR8888,
            w * 4, w, h, rgba.data());
        if (!wtex)
        {
            return nullptr;
        }
        auto tex = wf::texture_t::from_texture(wtex);
        tex->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);
        return tex;
    }

    void destroy_cursor_texture()
    {
        cursor_tex.reset();
        cursor_tex_w = 0;
        cursor_tex_h = 0;
    }

    void prepare_cursor_pixels()
    {
        const std::string theme = cursor_theme_opt;
        const int base_size = std::clamp(static_cast<int>(cursor_size_opt), 16, 128);
        cursor_base_size = base_size;

        if (!cursor_pixels.rgba.empty() && loaded_cursor_theme == theme &&
            loaded_cursor_size == base_size)
        {
            return;
        }

        loaded_cursor_theme = theme;
        loaded_cursor_size = base_size;

        std::vector<uint8_t> rgba;
        int w = 0;
        int h = 0;
        float hx_norm = 0.05f;
        float hy_norm = 0.05f;

        const char *theme_name = theme.empty() ? nullptr : theme.c_str();
        const uint32_t mgr_size = static_cast<uint32_t>(std::max(64, base_size));
        if (auto *mgr = wlr_xcursor_manager_create(theme_name, mgr_size))
        {
            if (wlr_xcursor_manager_load(mgr, 2.0f))
            {
                wlr_xcursor *xc = wlr_xcursor_manager_get_xcursor(mgr, "left_ptr", 2.0f);
                if (!xc)
                {
                    xc = wlr_xcursor_manager_get_xcursor(mgr, "default", 2.0f);
                }
                if (xc && xc->image_count > 0 && xc->images[0] && xc->images[0]->buffer)
                {
                    wlr_xcursor_image *img = xc->images[0];
                    w = static_cast<int>(img->width);
                    h = static_cast<int>(img->height);
                    if (w > 0 && h > 0)
                    {
                        hx_norm = static_cast<float>(img->hotspot_x) / static_cast<float>(w);
                        hy_norm = static_cast<float>(img->hotspot_y) / static_cast<float>(h);
                        rgba.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
                        const uint8_t *src = img->buffer;
                        for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i)
                        {
                            // wlr_xcursor_image buffer is BGRA (ARGB8888 LE)
                            rgba[i * 4 + 0] = src[i * 4 + 2];
                            rgba[i * 4 + 1] = src[i * 4 + 1];
                            rgba[i * 4 + 2] = src[i * 4 + 0];
                            rgba[i * 4 + 3] = src[i * 4 + 3];
                        }
                    }
                }
            }
            wlr_xcursor_manager_destroy(mgr);
        }

        if (rgba.empty())
        {
            // Fallback: crisp 64x64 arrow cursor with dark outline
            w = 64;
            h = 64;
            hx_norm = 6.0f / 64.0f;
            hy_norm = 6.0f / 64.0f;
            rgba.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4, 0);
            auto set_px = [&] (int px, int py, uint8_t r, uint8_t g, uint8_t b, uint8_t a)
            {
                if (px < 0 || px >= w || py < 0 || py >= h)
                {
                    return;
                }
                size_t idx = (static_cast<size_t>(py) * w + px) * 4;
                rgba[idx + 0] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = a;
            };
            for (int y = 6; y < 52; ++y)
            {
                int max_x = 6 + (y - 6) * 26 / 46;
                if (y > 38)
                {
                    max_x = std::min(max_x, 22);
                }
                for (int x = 6; x <= max_x; ++x)
                {
                    bool border = (x == 6 || x == max_x || y == 51 || (y == 38 && x > 18));
                    if (border)
                    {
                        set_px(x, y, 20, 20, 24, 255);
                    } else
                    {
                        set_px(x, y, 255, 255, 255, 255);
                    }
                }
            }
        }

        cursor_pixels.rgba = std::move(rgba);
        cursor_pixels.w = w;
        cursor_pixels.h = h;
        cursor_pixels.hot_x = hx_norm;
        cursor_pixels.hot_y = hy_norm;
        cursor_pixels.dirty_gl = true;

        cursor_tex_w = w;
        cursor_tex_h = h;
        cursor_hot_x = hx_norm;
        cursor_hot_y = hy_norm;
    }

    void ensure_cursor_texture()
    {
        if (cursor_pixels.rgba.empty())
        {
            prepare_cursor_pixels();
        }
        if (cursor_tex && !cursor_pixels.dirty_gl)
        {
            return;
        }
        destroy_cursor_texture();
        if (cursor_pixels.rgba.empty() || cursor_pixels.w <= 0 || cursor_pixels.h <= 0)
        {
            return;
        }

        cursor_tex = upload_rgba_texture(cursor_pixels.w, cursor_pixels.h, cursor_pixels.rgba);
        cursor_tex_w = cursor_pixels.w;
        cursor_tex_h = cursor_pixels.h;
        cursor_hot_x = cursor_pixels.hot_x;
        cursor_hot_y = cursor_pixels.hot_y;
        cursor_pixels.dirty_gl = false;
    }

    void render_cursor_overlay(wf::output_t *wo)
    {
        if (!wo || cursor_scale_current <= 1.01f)
        {
            return;
        }
        const auto pos = wf::get_core().get_cursor_position();
        const auto og = wo->get_layout_geometry();
        const int margin = 256;
        if (pos.x < og.x - margin || pos.x > og.x + og.width + margin ||
            pos.y < og.y - margin || pos.y > og.y + og.height + margin)
        {
            return;
        }

        ensure_cursor_texture();
        if (!cursor_tex)
        {
            return;
        }

        auto *pass = wo->render->get_current_pass();
        if (!pass)
        {
            return;
        }

        const float lx = static_cast<float>(pos.x - og.x);
        const float ly = static_cast<float>(pos.y - og.y);
        const float aspect = static_cast<float>(cursor_tex_h) / static_cast<float>(std::max(1, cursor_tex_w));
        const float base = static_cast<float>(std::max(16, cursor_base_size));
        const float draw_w = base * cursor_scale_current;
        const float draw_h = draw_w * aspect;
        const float hx = cursor_hot_x * draw_w;
        const float hy = cursor_hot_y * draw_h;

        wf::geometry_t geom{
            std::round(static_cast<double>(lx - hx)),
            std::round(static_cast<double>(ly - hy)),
            std::round(static_cast<double>(draw_w)),
            std::round(static_cast<double>(draw_h)),
        };

        auto fb = pass->get_target().translated(-wf::origin(og));
        pass->add_texture(cursor_tex, fb, geom, wf::regionf_t{geom}, 1.0f);
    }

    // -----------------------------------------------------------------------
    // GNOME-style Overview (scale) close button
    // -----------------------------------------------------------------------

    bool has_active_overview() const
    {
        for (const auto& [_, ov] : overview_outputs)
        {
            if (ov && !ov->views.empty())
            {
                return true;
            }
        }
        return false;
    }

    wf::output_t *find_output_at(wf::pointf_t pos) const
    {
        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            const auto og = wo->get_layout_geometry();
            if (pos.x >= og.x && pos.x < og.x + og.width &&
                pos.y >= og.y && pos.y < og.y + og.height)
            {
                return wo;
            }
        }
        return nullptr;
    }

    wf::geometry_t get_scaled_window_rect(wayfire_toplevel_view tv) const
    {
        if (!tv || !tv->is_mapped())
        {
            return {0, 0, 0, 0};
        }
        const auto g = tv->get_geometry();
        if (g.width <= 0 || g.height <= 0)
        {
            return tv->get_transformed_node()->get_bounding_box();
        }
        const auto& tnode = tv->get_transformed_node();
        const wf::pointf_t tl = tnode->to_global(wf::pointf_t{
            static_cast<double>(g.x), static_cast<double>(g.y)});
        const wf::pointf_t br = tnode->to_global(wf::pointf_t{
            static_cast<double>(g.x + g.width), static_cast<double>(g.y + g.height)});
        const double x = std::min(tl.x, br.x);
        const double y = std::min(tl.y, br.y);
        const double w = std::fabs(br.x - tl.x);
        const double h = std::fabs(br.y - tl.y);
        if (w < 8.0 || h < 8.0)
        {
            return tv->get_transformed_node()->get_bounding_box();
        }
        return wf::geometry_t{x, y, w, h};
    }

    wf::geometry_t compute_close_button_box(wf::output_t *wo, wayfire_toplevel_view tv) const
    {
        if (!wo || !tv || !tv->is_mapped())
        {
            return {0, 0, 0, 0};
        }
        const auto bbox = get_scaled_window_rect(tv);
        if (bbox.width < 24 || bbox.height < 24)
        {
            return {0, 0, 0, 0};
        }
        const auto og = wo->get_layout_geometry();
        constexpr double btn_size = static_cast<double>(CLOSE_BTN_SIZE);
        double x = bbox.x - btn_size * 0.32;
        double y = bbox.y - btn_size * 0.32;
        x = std::clamp(x, 4.0, std::max(4.0, og.width - btn_size - 4.0));
        y = std::clamp(y, 4.0, std::max(4.0, og.height - btn_size - 4.0));
        return wf::geometry_t{x, y, btn_size, btn_size};
    }

    wf::geometry_t compute_app_icon_box(wf::output_t *wo, wayfire_toplevel_view tv) const
    {
        if (!wo || !tv || !tv->is_mapped())
        {
            return {0, 0, 0, 0};
        }
        const auto bbox = get_scaled_window_rect(tv);
        if (bbox.width < 24 || bbox.height < 24)
        {
            return {0, 0, 0, 0};
        }
        const auto og = wo->get_layout_geometry();
        constexpr double icon_size = static_cast<double>(ICON_SIZE);
        double x = bbox.x + (bbox.width - icon_size) * 0.5;
        double y = bbox.y + bbox.height - icon_size * 0.55;
        x = std::clamp(x, 4.0, std::max(4.0, og.width - icon_size - 4.0));
        y = std::clamp(y, 4.0, std::max(4.0, og.height - icon_size - 4.0));
        return wf::geometry_t{x, y, icon_size, icon_size};
    }

    wayfire_toplevel_view hit_test_overview_window(wf::output_t *wo, wf::pointf_t global_pos) const
    {
        if (!wo)
        {
            return nullptr;
        }
        auto it = overview_outputs.find(wo);
        if (it == overview_outputs.end() || !it->second || it->second->views.empty())
        {
            return nullptr;
        }
        const auto og = wo->get_layout_geometry();
        const double lx = global_pos.x - og.x;
        const double ly = global_pos.y - og.y;
        const float hit_r = CLOSE_BTN_SIZE * 0.5f + 3.0f;

        const auto& list = it->second->views;
        for (auto rit = list.rbegin(); rit != list.rend(); ++rit)
        {
            auto tv = *rit;
            if (!tv || !tv->is_mapped())
            {
                continue;
            }
            const auto close_box = compute_close_button_box(wo, tv);
            if (close_box.width > 0 && close_box.height > 0)
            {
                const float cx = static_cast<float>(close_box.x + close_box.width * 0.5);
                const float cy = static_cast<float>(close_box.y + close_box.height * 0.5);
                if (std::hypot(static_cast<float>(lx) - cx, static_cast<float>(ly) - cy) <= hit_r)
                {
                    return tv;
                }
            }
            const auto bbox = get_scaled_window_rect(tv);
            if (lx >= bbox.x && lx <= bbox.x + bbox.width &&
                ly >= bbox.y && ly <= bbox.y + bbox.height)
            {
                return tv;
            }
        }
        return nullptr;
    }

    wayfire_toplevel_view hit_test_overview_close(wf::output_t *wo, wf::pointf_t global_pos) const
    {
        if (!wo)
        {
            return nullptr;
        }
        auto it = overview_outputs.find(wo);
        if (it == overview_outputs.end() || !it->second || it->second->views.empty())
        {
            return nullptr;
        }
        const auto og = wo->get_layout_geometry();
        const float lx = static_cast<float>(global_pos.x - og.x);
        const float ly = static_cast<float>(global_pos.y - og.y);
        const float hit_r = CLOSE_BTN_SIZE * 0.5f + 3.0f;

        const auto& list = it->second->views;
        for (auto rit = list.rbegin(); rit != list.rend(); ++rit)
        {
            auto tv = *rit;
            const auto box = compute_close_button_box(wo, tv);
            if (box.width <= 0 || box.height <= 0)
            {
                continue;
            }
            const float cx = box.x + box.width * 0.5f;
            const float cy = box.y + box.height * 0.5f;
            if (std::hypot(lx - cx, ly - cy) <= hit_r)
            {
                return tv;
            }
        }
        return nullptr;
    }

    void setup_overview_output(wf::output_t *wo)
    {
        if (!wo || overview_outputs.find(wo) != overview_outputs.end())
        {
            return;
        }

        auto ov = std::make_unique<overview_output_t>();
        ov->output = wo;
        overview_output_t *ov_ptr = ov.get();

        ov->on_added = [this, ov_ptr] (scale_transformer_added_signal *ev)
        {
            if (!overview_close_button || !ev || !ev->view)
            {
                return;
            }
            auto& list = ov_ptr->views;
            if (std::find(list.begin(), list.end(), ev->view) == list.end())
            {
                list.push_back(ev->view);
            }
            attach_overview_hooks(ov_ptr);
            update_overview_hover();
            ov_ptr->output->render->schedule_redraw();
        };

        ov->on_removed = [this, ov_ptr] (scale_transformer_removed_signal *ev)
        {
            if (!ev || !ev->view)
            {
                return;
            }
            remove_view_from_overview(ov_ptr, ev->view->get_id());
        };

        ov->on_end = [this, ov_ptr] (scale_end_signal *)
        {
            ov_ptr->views.clear();
            hovered_window_view_id = 0;
            hovered_close_view_id = 0;
            pressed_close_view_id = 0;
            damage_last_overview_boxes(ov_ptr);
            detach_overview_hooks(ov_ptr);
        };

        wo->connect(&ov->on_added);
        wo->connect(&ov->on_removed);
        wo->connect(&ov->on_end);
        overview_outputs.emplace(wo, std::move(ov));
    }

    void teardown_overview_output(wf::output_t *wo)
    {
        auto it = overview_outputs.find(wo);
        if (it == overview_outputs.end())
        {
            return;
        }
        if (it->second)
        {
            detach_overview_hooks(it->second.get());
        }
        overview_outputs.erase(it);
    }

    void teardown_all_overview_outputs()
    {
        for (auto& [wo, ov] : overview_outputs)
        {
            if (ov)
            {
                detach_overview_hooks(ov.get());
            }
        }
        overview_outputs.clear();
        hovered_window_view_id = 0;
        hovered_close_view_id = 0;
        pressed_close_view_id = 0;
    }

    void remove_view_from_overview(overview_output_t *ov, uint32_t view_id)
    {
        if (!ov)
        {
            return;
        }
        auto& list = ov->views;
        const size_t before = list.size();
        list.erase(
            std::remove_if(list.begin(), list.end(), [view_id] (const wayfire_toplevel_view& tv)
            {
                return !tv || tv->get_id() == view_id;
            }),
            list.end());

        if (hovered_window_view_id == view_id)
        {
            hovered_window_view_id = 0;
        }
        if (hovered_close_view_id == view_id)
        {
            hovered_close_view_id = 0;
        }
        if (pressed_close_view_id == view_id)
        {
            pressed_close_view_id = 0;
        }

        if (list.empty())
        {
            damage_last_overview_boxes(ov);
            detach_overview_hooks(ov);
        } else if (list.size() != before && ov->output)
        {
            ov->output->render->schedule_redraw();
        }
    }

    void remove_overview_view_everywhere(uint32_t view_id)
    {
        for (auto& [_, ov] : overview_outputs)
        {
            if (ov && !ov->views.empty())
            {
                remove_view_from_overview(ov.get(), view_id);
            }
        }
    }

    void attach_overview_hooks(overview_output_t *ov)
    {
        if (!ov || !ov->output || ov->overlay_hook)
        {
            return;
        }
        wf::output_t *wo = ov->output;
        ov->damage_hook = std::make_unique<wf::effect_hook_t>([this, ov] ()
        {
            damage_overview_output(ov);
        });
        ov->overlay_hook = std::make_unique<wf::effect_hook_t>([this, ov] ()
        {
            render_overview_overlay(ov);
        });
        wo->render->add_effect(ov->damage_hook.get(), wf::OUTPUT_EFFECT_DAMAGE);
        wo->render->add_effect(ov->overlay_hook.get(), wf::OUTPUT_EFFECT_OVERLAY);
    }

    void detach_overview_hooks(overview_output_t *ov)
    {
        if (!ov || !ov->output)
        {
            return;
        }
        if (ov->damage_hook)
        {
            ov->output->render->rem_effect(ov->damage_hook.get());
            ov->damage_hook.reset();
        }
        if (ov->overlay_hook)
        {
            ov->output->render->rem_effect(ov->overlay_hook.get());
            ov->overlay_hook.reset();
        }
    }

    void damage_last_overview_boxes(overview_output_t *ov)
    {
        if (!ov || !ov->output)
        {
            return;
        }
        for (const auto& box : ov->last_boxes)
        {
            if (box.width > 0 && box.height > 0)
            {
                ov->output->render->damage(box);
            }
        }
        ov->last_boxes.clear();
    }

    void damage_overview_output(overview_output_t *ov)
    {
        if (!ov || !ov->output)
        {
            return;
        }
        damage_last_overview_boxes(ov);
        for (const auto& tv : ov->views)
        {
            auto icon_box = compute_app_icon_box(ov->output, tv);
            if (icon_box.width > 0 && icon_box.height > 0)
            {
                wf::geometry_t padded{icon_box.x - 4, icon_box.y - 4, icon_box.width + 8, icon_box.height + 8};
                ov->output->render->damage(padded);
                ov->last_boxes.push_back(padded);
            }
            const uint32_t vid = tv ? tv->get_id() : 0;
            if (vid != 0 && (vid == hovered_window_view_id || vid == pressed_close_view_id))
            {
                auto close_box = compute_close_button_box(ov->output, tv);
                if (close_box.width > 0 && close_box.height > 0)
                {
                    wf::geometry_t padded{close_box.x - 4, close_box.y - 4, close_box.width + 8, close_box.height + 8};
                    ov->output->render->damage(padded);
                    ov->last_boxes.push_back(padded);
                }
            }
        }
    }

    void update_overview_hover()
    {
        if (!overview_close_button || !has_active_overview())
        {
            return;
        }
        const auto pos = wf::get_core().get_cursor_position();
        auto *wo = find_output_at(pos);
        auto win_tv = hit_test_overview_window(wo, pos);
        auto close_tv = hit_test_overview_close(wo, pos);
        const uint32_t new_win_id = win_tv ? win_tv->get_id() : 0;
        const uint32_t new_close_id = close_tv ? close_tv->get_id() : 0;
        if (new_win_id != hovered_window_view_id || new_close_id != hovered_close_view_id)
        {
            hovered_window_view_id = new_win_id;
            hovered_close_view_id = new_close_id;
            if (wo)
            {
                wo->render->schedule_redraw();
            }
        }
    }

    void handle_overview_pointer_button(wf::input_event_signal<wlr_pointer_button_event> *ev)
    {
        if (!overview_close_button || !ev || !ev->event || ev->event->button != BTN_LEFT)
        {
            return;
        }
        if (!has_active_overview())
        {
            pressed_close_view_id = 0;
            return;
        }
        const auto pos = wf::get_core().get_cursor_position();
        auto *wo = find_output_at(pos);

        if (ev->event->state == WL_POINTER_BUTTON_STATE_PRESSED)
        {
            if (auto tv = hit_test_overview_close(wo, pos))
            {
                pressed_close_view_id = tv->get_id();
                hovered_close_view_id = pressed_close_view_id;
                ev->mode = wf::input_event_processing_mode_t::IGNORE;
                if (wo)
                {
                    wo->render->schedule_redraw();
                }
            }
        } else if (ev->event->state == WL_POINTER_BUTTON_STATE_RELEASED)
        {
            if (pressed_close_view_id != 0)
            {
                const uint32_t target_id = pressed_close_view_id;
                pressed_close_view_id = 0;
                ev->mode = wf::input_event_processing_mode_t::IGNORE;
                if (auto tv = hit_test_overview_close(wo, pos))
                {
                    if (tv->get_id() == target_id)
                    {
                        tv->close();
                    }
                }
                if (wo)
                {
                    wo->render->schedule_redraw();
                }
            }
        }
    }

    static std::shared_ptr<wf::texture_t> build_close_button_texture(
        float bg_r, float bg_g, float bg_b, float bg_a,
        float border_a)
    {
        constexpr int S = CLOSE_TEX_SIZE;
        constexpr float center = (S - 1) * 0.5f;
        constexpr float radius = 24.5f;
        constexpr float arm = 7.2f;
        constexpr float thick = 1.75f;

        std::vector<uint8_t> rgba(static_cast<size_t>(S) * static_cast<size_t>(S) * 4, 0);

        for (int py = 0; py < S; ++py)
        {
            for (int px = 0; px < S; ++px)
            {
                const float dx = static_cast<float>(px) - center;
                const float dy = static_cast<float>(py) - center;
                const float dist = std::hypot(dx, dy);

                // Soft GNOME-style drop shadow
                const float sdist = std::hypot(dx, dy - 2.2f) - radius;
                const float shadow_a = 0.44f * std::clamp(1.0f - (sdist + 0.5f) / 5.5f, 0.0f, 1.0f);

                // Circle coverage + 1px light border
                const float cdist = dist - radius;
                const float circle_cov = std::clamp(0.5f - cdist, 0.0f, 1.0f);
                const float border_cov = std::clamp(1.0f - std::fabs(cdist + 1.0f) / 1.3f, 0.0f, 1.0f);

                // 'X' glyph SDF
                const float t1 = std::clamp((dx + dy) / (2.0f * arm), -1.0f, 1.0f);
                const float d1 = std::hypot(dx - t1 * arm, dy - t1 * arm);
                const float t2 = std::clamp((dx - dy) / (2.0f * arm), -1.0f, 1.0f);
                const float d2 = std::hypot(dx - t2 * arm, dy + t2 * arm);
                const float dx_glyph = std::min(d1, d2) - thick;
                const float x_cov = std::clamp(0.5f - dx_glyph, 0.0f, 1.0f);

                // Composite in premultiplied RGBA
                float r = 0.0f;
                float g = 0.0f;
                float b = 0.0f;
                float a = shadow_a;

                auto over = [&] (float sr, float sg, float sb, float sa)
                {
                    r = sr * sa + r * (1.0f - sa);
                    g = sg * sa + g * (1.0f - sa);
                    b = sb * sa + b * (1.0f - sa);
                    a = sa + a * (1.0f - sa);
                };

                if (circle_cov > 0.0f)
                {
                    over(bg_r, bg_g, bg_b, bg_a * circle_cov);
                }
                if (border_cov > 0.0f && circle_cov > 0.0f)
                {
                    over(1.0f, 1.0f, 1.0f, border_a * border_cov * circle_cov);
                }
                if (x_cov > 0.0f)
                {
                    over(0.98f, 0.98f, 1.0f, 0.96f * x_cov);
                }

                const size_t idx = (static_cast<size_t>(py) * S + px) * 4;
                rgba[idx + 0] = static_cast<uint8_t>(std::clamp(r * 255.0f, 0.0f, 255.0f));
                rgba[idx + 1] = static_cast<uint8_t>(std::clamp(g * 255.0f, 0.0f, 255.0f));
                rgba[idx + 2] = static_cast<uint8_t>(std::clamp(b * 255.0f, 0.0f, 255.0f));
                rgba[idx + 3] = static_cast<uint8_t>(std::clamp(a * 255.0f, 0.0f, 255.0f));
            }
        }

        return upload_rgba_texture(S, S, rgba);
    }

    void ensure_close_textures()
    {
        if (close_tex_normal)
        {
            return;
        }
        close_tex_normal = build_close_button_texture(0.11f, 0.11f, 0.14f, 0.94f, 0.28f);
        close_tex_hover = build_close_button_texture(0.88f, 0.11f, 0.14f, 0.97f, 0.45f);
        close_tex_pressed = build_close_button_texture(0.68f, 0.08f, 0.11f, 0.99f, 0.35f);
    }

    void destroy_close_textures()
    {
        close_tex_normal.reset();
        close_tex_hover.reset();
        close_tex_pressed.reset();
    }

    static std::string to_lower_ascii(std::string s)
    {
        for (char& c : s)
        {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        return s;
    }

    static std::string find_icon_in_themes(const std::string& icon_name)
    {
        if (icon_name.empty())
        {
            return {};
        }
        namespace fs = std::filesystem;
        std::error_code ec;
        if (icon_name.front() == '/' && fs::exists(icon_name, ec))
        {
            return icon_name;
        }

        std::vector<fs::path> icon_roots;
        if (const char *home = std::getenv("HOME"))
        {
            icon_roots.emplace_back(fs::path(home) / ".local/share/icons");
            icon_roots.emplace_back(fs::path(home) / ".icons");
        }
        icon_roots.emplace_back("/usr/local/share/icons");
        icon_roots.emplace_back("/usr/share/icons");

        static const char *const themes[] = {"Papirus", "Papirus-Dark", "Adwaita", "breeze", "hicolor"};
        static const char *const subdirs[] = {
            "scalable/apps", "128x128/apps", "96x96/apps", "64x64/apps", "48x48/apps",
            "scalable", "128x128", "64x64", "48x48"
        };
        static const char *const exts[] = {".svg", ".png"};

        for (const auto& root : icon_roots)
        {
            for (const char *theme : themes)
            {
                fs::path theme_dir = root / theme;
                if (!fs::exists(theme_dir, ec))
                {
                    continue;
                }
                for (const char *sub : subdirs)
                {
                    for (const char *ext : exts)
                    {
                        fs::path candidate = theme_dir / sub / (icon_name + ext);
                        if (fs::exists(candidate, ec))
                        {
                            return candidate.string();
                        }
                    }
                }
            }
        }

        for (const char *ext : {".svg", ".png", ".xpm"})
        {
            fs::path pix = fs::path("/usr/share/pixmaps") / (icon_name + ext);
            if (fs::exists(pix, ec))
            {
                return pix.string();
            }
        }
        return {};
    }

    static std::string resolve_app_icon_path(const std::string& app_id)
    {
        if (app_id.empty())
        {
            return {};
        }
        const std::string needle = to_lower_ascii(app_id);
        std::vector<std::string> icon_names;

        GList *apps = g_app_info_get_all();
        for (GList *l = apps; l != nullptr; l = l->next)
        {
            auto *info = G_APP_INFO(l->data);
            if (!G_IS_DESKTOP_APP_INFO(info))
            {
                continue;
            }
            auto *dinfo = G_DESKTOP_APP_INFO(info);
            const char *raw_id = g_app_info_get_id(info);
            const char *raw_wm = g_desktop_app_info_get_startup_wm_class(dinfo);

            std::string did = raw_id ? to_lower_ascii(raw_id) : "";
            if (did.size() > 8 && did.substr(did.size() - 8) == ".desktop")
            {
                did.resize(did.size() - 8);
            }
            std::string wm = raw_wm ? to_lower_ascii(raw_wm) : "";

            bool matched = (did == needle) || (!wm.empty() && wm == needle);
            if (!matched && !did.empty())
            {
                auto dot = did.rfind('.');
                if (dot != std::string::npos && did.substr(dot + 1) == needle)
                {
                    matched = true;
                }
            }
            if (matched)
            {
                if (GIcon *gicon = g_app_info_get_icon(info))
                {
                    if (G_IS_FILE_ICON(gicon))
                    {
                        if (GFile *f = g_file_icon_get_file(G_FILE_ICON(gicon)))
                        {
                            if (char *p = g_file_get_path(f))
                            {
                                std::string res(p);
                                g_free(p);
                                g_list_free_full(apps, g_object_unref);
                                return res;
                            }
                        }
                    } else if (G_IS_THEMED_ICON(gicon))
                    {
                        const char *const *names = g_themed_icon_get_names(G_THEMED_ICON(gicon));
                        for (int i = 0; names && names[i]; ++i)
                        {
                            icon_names.emplace_back(names[i]);
                        }
                    }
                }
                break;
            }
        }
        g_list_free_full(apps, g_object_unref);

        icon_names.push_back(app_id);
        if (needle != app_id)
        {
            icon_names.push_back(needle);
        }

        for (const auto& name : icon_names)
        {
            std::string found = find_icon_in_themes(name);
            if (!found.empty())
            {
                return found;
            }
        }
        return {};
    }

    static std::shared_ptr<wf::texture_t> load_pixbuf_as_texture(const std::string& path)
    {
        if (path.empty())
        {
            return nullptr;
        }
        GError *err = nullptr;
        GdkPixbuf *pb = gdk_pixbuf_new_from_file_at_scale(
            path.c_str(), ICON_TEX_SIZE, ICON_TEX_SIZE, TRUE, &err);
        if (err)
        {
            g_error_free(err);
        }
        if (!pb)
        {
            return nullptr;
        }

        const int pw = gdk_pixbuf_get_width(pb);
        const int ph = gdk_pixbuf_get_height(pb);
        const int n_ch = gdk_pixbuf_get_n_channels(pb);
        const int rowstride = gdk_pixbuf_get_rowstride(pb);
        const guchar *pixels = gdk_pixbuf_get_pixels(pb);
        const bool has_alpha = gdk_pixbuf_get_has_alpha(pb);

        constexpr int S = ICON_TEX_SIZE;
        std::vector<uint8_t> rgba(static_cast<size_t>(S) * static_cast<size_t>(S) * 4, 0);
        const int ox = (S - pw) / 2;
        const int oy = (S - ph) / 2;

        for (int y = 0; y < ph; ++y)
        {
            const int dy = oy + y;
            if (dy < 0 || dy >= S)
            {
                continue;
            }
            const guchar *row = pixels + y * rowstride;
            for (int x = 0; x < pw; ++x)
            {
                const int dx = ox + x;
                if (dx < 0 || dx >= S)
                {
                    continue;
                }
                const guchar *p = row + x * n_ch;
                const uint8_t a = (has_alpha && n_ch >= 4) ? p[3] : 255;
                const size_t idx = (static_cast<size_t>(dy) * S + dx) * 4;
                rgba[idx + 0] = static_cast<uint8_t>((static_cast<uint16_t>(p[0]) * a) / 255);
                rgba[idx + 1] = static_cast<uint8_t>((static_cast<uint16_t>(p[1]) * a) / 255);
                rgba[idx + 2] = static_cast<uint8_t>((static_cast<uint16_t>(p[2]) * a) / 255);
                rgba[idx + 3] = a;
            }
        }

        g_object_unref(pb);
        return upload_rgba_texture(S, S, rgba);
    }

    static std::shared_ptr<wf::texture_t> build_fallback_app_icon_texture()
    {
        constexpr int S = ICON_TEX_SIZE;
        constexpr float center = (S - 1) * 0.5f;
        constexpr float half = 36.0f;
        constexpr float corner = 10.0f;

        std::vector<uint8_t> rgba(static_cast<size_t>(S) * static_cast<size_t>(S) * 4, 0);
        for (int py = 0; py < S; ++py)
        {
            for (int px = 0; px < S; ++px)
            {
                const float dx = std::fabs(static_cast<float>(px) - center) - (half - corner);
                const float dy = std::fabs(static_cast<float>(py) - center) - (half - corner);
                const float sdf = std::hypot(std::max(dx, 0.0f), std::max(dy, 0.0f))
                    + std::min(std::max(dx, dy), 0.0f) - corner;
                const float cov = std::clamp(0.5f - sdf, 0.0f, 1.0f);
                const float border = std::clamp(1.0f - std::fabs(sdf + 1.0f) / 1.4f, 0.0f, 1.0f);

                float r = 0.22f;
                float g = 0.24f;
                float b = 0.30f;
                float a = 0.92f * cov;
                if (border > 0.0f && cov > 0.0f)
                {
                    const float ba = 0.30f * border * cov;
                    r = 1.0f * ba + r * a * (1.0f - ba);
                    g = 1.0f * ba + g * a * (1.0f - ba);
                    b = 1.0f * ba + b * a * (1.0f - ba);
                    a = ba + a * (1.0f - ba);
                } else
                {
                    r *= a;
                    g *= a;
                    b *= a;
                }
                const size_t idx = (static_cast<size_t>(py) * S + px) * 4;
                rgba[idx + 0] = static_cast<uint8_t>(std::clamp(r * 255.0f, 0.0f, 255.0f));
                rgba[idx + 1] = static_cast<uint8_t>(std::clamp(g * 255.0f, 0.0f, 255.0f));
                rgba[idx + 2] = static_cast<uint8_t>(std::clamp(b * 255.0f, 0.0f, 255.0f));
                rgba[idx + 3] = static_cast<uint8_t>(std::clamp(a * 255.0f, 0.0f, 255.0f));
            }
        }
        return upload_rgba_texture(S, S, rgba);
    }

    std::shared_ptr<wf::texture_t> ensure_app_icon_texture(const std::string& app_id)
    {
        if (!fallback_app_icon_tex)
        {
            fallback_app_icon_tex = build_fallback_app_icon_texture();
        }
        if (app_id.empty())
        {
            return fallback_app_icon_tex;
        }
        if (auto it = app_icon_textures.find(app_id); it != app_icon_textures.end())
        {
            return it->second ? it->second : fallback_app_icon_tex;
        }
        auto tex = load_pixbuf_as_texture(resolve_app_icon_path(app_id));
        app_icon_textures.emplace(app_id, tex);
        return tex ? tex : fallback_app_icon_tex;
    }

    void destroy_app_icon_textures()
    {
        fallback_app_icon_tex.reset();
        app_icon_textures.clear();
    }

    void render_overview_overlay(overview_output_t *ov)
    {
        if (!overview_close_button || !ov || !ov->output || ov->views.empty())
        {
            return;
        }
        auto *pass = ov->output->render->get_current_pass();
        if (!pass)
        {
            return;
        }
        ensure_close_textures();
        auto fb = pass->get_target().translated(-wf::origin(ov->output->get_layout_geometry()));

        for (const auto& tv : ov->views)
        {
            if (!tv || !tv->is_mapped())
            {
                continue;
            }
            const uint32_t vid = tv->get_id();

            // 1. App icon overlapping bottom-center of the window preview (GNOME style)
            auto icon_geom = compute_app_icon_box(ov->output, tv);
            if (icon_geom.width > 0 && icon_geom.height > 0)
            {
                if (auto icon_tex = ensure_app_icon_texture(tv->get_app_id()))
                {
                    pass->add_texture(icon_tex, fb, icon_geom, wf::regionf_t{icon_geom}, 1.0f);
                }
            }

            // 2. Top-left (X) close button — visible only when hovering the window (GNOME style)
            if (vid != hovered_window_view_id && vid != pressed_close_view_id)
            {
                continue;
            }
            auto geom = compute_close_button_box(ov->output, tv);
            if (geom.width <= 0 || geom.height <= 0)
            {
                continue;
            }
            auto tex = close_tex_normal;
            if (vid == pressed_close_view_id)
            {
                tex = close_tex_pressed;
                geom.x += 1;
                geom.y += 1;
                geom.width -= 2;
                geom.height -= 2;
            } else if (vid == hovered_close_view_id)
            {
                tex = close_tex_hover;
                geom.x -= 1;
                geom.y -= 1;
                geom.width += 2;
                geom.height += 2;
            }
            if (tex)
            {
                pass->add_texture(tex, fb, geom, wf::regionf_t{geom}, 1.0f);
            }
        }
    }
};
} // namespace

DECLARE_WAYFIRE_PLUGIN(crystal_anim_t)
