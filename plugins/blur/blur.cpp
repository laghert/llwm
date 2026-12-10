#include <wayfire/per-output-plugin.hpp>
#include <memory>
#include <list>
#include <wayfire/config/types.hpp>
#include <wayfire/plugin.hpp>
#include <wayfire/view.hpp>
#include <wayfire/matcher.hpp>
#include <wayfire/output.hpp>
#include <wayfire/view-transform.hpp>
#include <wayfire/workspace-stream.hpp>
#include <wayfire/workspace-set.hpp>
#include <wayfire/signal-definitions.hpp>
#include <wayfire/bindings-repository.hpp>

#include "blur.hpp"
#include "wayfire/core.hpp"
#include "wayfire/debug.hpp"
#include "wayfire/geometry.hpp"
#include "wayfire/opengl.hpp"
#include "wayfire/region.hpp"
#include "wayfire/scene-render.hpp"
#include "wayfire/scene.hpp"
#include "wayfire/signal-provider.hpp"
#include <algorithm>
#include <list>
#include <vector>

using blur_algorithm_provider =
    std::function<nonstd::observer_ptr<wf_blur_base>()>;

static int calculate_damage_padding(const wf::render_target_t& target, int blur_radius)
{
    float scale = target.scale;
    if (target.subbuffer)
    {
        const float subbox_scale_x = 1.0 * target.subbuffer->width / target.geometry.width;
        const float subbox_scale_y = 1.0 * target.subbuffer->height / target.geometry.height;
        scale *= std::max(subbox_scale_x, subbox_scale_y);
    }

    return std::ceil(blur_radius / scale);
}

namespace wf
{
namespace scene
{
class blur_node_t : public transformer_base_node_t
{
  public:
    static std::vector<blur_node_t*>& active_nodes()
    {
        static std::vector<blur_node_t*> nodes;
        return nodes;
    }

    blur_algorithm_provider provider;
    blur_node_t(blur_algorithm_provider provider) : transformer_base_node_t(false)
    {
        this->provider = provider;
        active_nodes().push_back(this);
    }

    ~blur_node_t() override
    {
        auto& nodes = active_nodes();
        nodes.erase(std::remove(nodes.begin(), nodes.end(), this), nodes.end());
    }

    std::string stringify() const override
    {
        return "blur";
    }

    void gen_render_instances(std::vector<render_instance_uptr>& instances,
        damage_callback push_damage, wf::output_t *shown_on) override;

    struct saved_pixels_t
    {
        wf::auxilliary_buffer_t pixels;
        wf::region_t region;
        bool taken = false;
    };

    std::list<saved_pixels_t> saved_pixels;
    saved_pixels_t *acquire_saved_pixel_buffer()
    {
        auto it = std::find_if(saved_pixels.begin(), saved_pixels.end(),
            [] (const saved_pixels_t& buffer) { return !buffer.taken; });

        if (it != saved_pixels.end())
        {
            it->taken = true;
            return &(*it);
        }

        saved_pixels.emplace_back();
        saved_pixels.back().taken = true;
        return &saved_pixels.back();
    }

    void release_saved_pixel_buffer(saved_pixels_t *buffer)
    {
        buffer->taken = false;
    }
};

class blur_render_instance_t : public transformer_render_instance_t<blur_node_t>
{
    blur_node_t::saved_pixels_t *saved_pixels = nullptr;

  public:
    using transformer_render_instance_t::transformer_render_instance_t;
    bool is_fully_opaque(wf::regionf_t damage)
    {
        if (self->get_children().size() == 1)
        {
            if (auto opaque = dynamic_cast<opaque_region_node_t*>(self->get_children().front().get()))
            {
                return (damage ^ opaque->get_opaque_region()).empty();
            }
        }

        return false;
    }

    wf::regionf_t calculate_translucent_damage(const wf::render_target_t& target, wf::regionf_t damage)
    {
        if (self->get_children().size() == 1)
        {
            if (auto opaque = dynamic_cast<opaque_region_node_t*>(self->get_children().front().get()))
            {
                const int padding =
                    calculate_damage_padding(target, self->provider()->calculate_blur_radius());
                auto opaque_region = opaque->get_opaque_region();
                opaque_region.expand_edges(-padding);

                wf::regionf_t translucent_region = damage ^ opaque_region;
                return translucent_region;
            }
        }

        return damage;
    }

    void schedule_instructions(std::vector<render_instruction_t>& instructions,
        const wf::render_target_t& target, wf::regionf_t& damage) override
    {
        const int padding = calculate_damage_padding(target, self->provider()->calculate_blur_radius());
        auto bbox = self->get_bounding_box();

        // In order to render a part of the blurred background, we need to sample
        // from area which is larger than the damaged area. However, the edges
        // of the expanded area suffer from the same problem (e.g. the blurred
        // background has artifacts). The solution to this is to expand the
        // damage and keep a copy of the pixels where we redraw, but wouldn't
        // have redrawn if not for blur. After that, we copy those old areas
        // back to the destination framebuffer, giving the illusion that they
        // were never damaged.
        auto padded_region = damage & bbox;

        if (is_fully_opaque(padded_region & target.geometry) && target.is_integer_scale())
        {
            // If there are no regions to blur, we can directly render them.
            // However, on non-integer scale, rendering with a transformer vs rendering without one may
            // align subsurfaces in a different way due to rounding.
            //
            // As a result, we can apply this optimization only when the target is integer scaled.
            for (auto& ch : this->children)
            {
                ch->schedule_instructions(instructions, target, damage);
            }

            return;
        }

        padded_region.expand_edges(padding);
        padded_region &= bbox;

        // Don't forget to keep expanded damage within the bounds of the render
        // target, otherwise we may be sampling from outside of it (undefined
        // contents).
        padded_region &= target.geometry;

        // Actual region which will be repainted by this render instance.
        wf::regionf_t we_repaint = padded_region;

        this->saved_pixels   = self->acquire_saved_pixel_buffer();
        saved_pixels->region =
            target.framebuffer_region_from_geometry_region(padded_region) ^
            target.framebuffer_region_from_geometry_region(damage);

        // Nodes below should re-render the padded areas so that we can sample from them
        damage |= padded_region;

#if WF_HAS_VULKANFX
        if (wf::get_core().is_vulkan())
        {
            saved_pixels->pixels.allocate(target.get_size(), 1.0,
                wf::buffer_allocation_hints_t{.needs_alpha = true, .hdr_linear = true});
            if (!saved_pixels->region.empty())
            {
                if (wlr_texture *raw_tex = wlr_texture_from_buffer(wf::get_core().renderer, target.get_buffer()))
                {
                    auto src_tex = wf::texture_t::from_texture(raw_tex);
                    src_tex->set_filter_mode(WLR_SCALE_FILTER_NEAREST);
                    src_tex->set_transform(WL_OUTPUT_TRANSFORM_NORMAL);
                    src_tex->set_color_transform(wf::color_transform_t{
                        .transfer_function = target.get_output_transfer_function(),
                    });

                    wf::render_target_t dst_target{saved_pixels->pixels};
                    dst_target.geometry = {
                        0, 0,
                        static_cast<double>(target.get_size().width),
                        static_cast<double>(target.get_size().height),
                    };
                    dst_target.scale = 1.0;

                    wf::render_pass_params_t copy_params{};
                    copy_params.target = dst_target;
                    copy_params.damage = wf::regionf_t{saved_pixels->region};
                    copy_params.flags = 0;
                    wf::render_pass_t copy_pass{copy_params};
                    copy_pass.run_partial();
                    copy_pass.add_texture(src_tex, dst_target, dst_target.geometry, copy_params.damage, 1.0f);
                    copy_pass.submit();
                }
            }

            instructions.push_back(render_instruction_t{
                        .instance = this,
                        .target   = target,
                        .damage   = we_repaint,
                    });
            return;
        }
#endif

        saved_pixels->pixels.allocate(target.get_size());

        wf::gles::run_in_context_if_gles([&]
        {
            GLuint target_fb = wf::gles::ensure_render_buffer_fb_id(target);

            wf::gles::bind_render_buffer(saved_pixels->pixels.get_renderbuffer());
            GL_CALL(glBindFramebuffer(GL_READ_FRAMEBUFFER, target_fb));

            /* Copy pixels in padded_region from target_fb to saved_pixels. */
            for (const auto& box : saved_pixels->region)
            {
                GL_CALL(glBlitFramebuffer(
                    box.x1, box.y1,
                    box.x2, box.y2,
                    box.x1, box.y1,
                    box.x2, box.y2,
                    GL_COLOR_BUFFER_BIT, GL_LINEAR));
            }
        });

        instructions.push_back(render_instruction_t{
                    .instance = this,
                    .target   = target,
                    .damage   = we_repaint,
                });
    }

    void render(const wf::scene::render_instruction_t& data) override
    {
        auto bounding_box = self->get_bounding_box();
#if WF_HAS_VULKANFX
        if (wf::get_core().is_vulkan())
        {
            wf::dimensionsf_t render_size;
            auto contents = get_texture(data.target.scale, &render_size);
            if (!data.damage.empty() && contents)
            {
                data.pass->submit();
                auto translucent_damage = calculate_translucent_damage(data.target, data.damage);
                self->provider()->prepare_blur(data.target, translucent_damage);

                wf::geometry_t render_geometry = wf::construct_box(wf::origin(bounding_box), render_size);
                render_geometry = data.target.aligned_geometry_from_geometry_box(render_geometry);
                self->provider()->render_vulkan(*data.pass, contents, render_geometry,
                    data.damage, data.target, data.target);
            }

            if (!saved_pixels->region.empty() && saved_pixels->pixels.get_buffer())
            {
                auto saved_tex = wf::texture_t::from_aux(saved_pixels->pixels);
                saved_tex->set_filter_mode(WLR_SCALE_FILTER_NEAREST);
                saved_tex->set_transform(data.target.wl_transform);
                if (data.target.subbuffer)
                {
                    auto sb = *data.target.subbuffer;
                    saved_tex->set_source_box(wlr_fbox{
                        static_cast<double>(sb.x), static_cast<double>(sb.y),
                        static_cast<double>(sb.width), static_cast<double>(sb.height),
                    });
                }
                auto geom_reg = data.target.geometry_region_from_framebuffer_region(saved_pixels->region);
                data.pass->add_texture(saved_tex, data.target, data.target.geometry, geom_reg, 1.0f);
            }

            saved_pixels->region.clear();
            self->release_saved_pixel_buffer(saved_pixels);
            saved_pixels = NULL;
            return;
        }
#endif
        data.pass->custom_gles_subpass([&]
        {
            wf::dimensionsf_t render_size;
            auto contents = get_texture(data.target.scale, &render_size);

            auto tex = wf::gles_texture_t{contents};
            if (!data.damage.empty())
            {
                auto translucent_damage = calculate_translucent_damage(data.target, data.damage);
                self->provider()->prepare_blur(data.target, translucent_damage);

                wf::geometry_t render_geometry = wf::construct_box(wf::origin(bounding_box), render_size);
                render_geometry = data.target.aligned_geometry_from_geometry_box(render_geometry);
                self->provider()->render(tex, render_geometry, data.damage, data.target, data.target);
            }

            GL_CALL(glDisable(GL_SCISSOR_TEST));

            GLuint saved_fb = wf::gles::ensure_render_buffer_fb_id(saved_pixels->pixels.get_renderbuffer());
            wf::gles::bind_render_buffer(data.target);
            // Setup framebuffer I/O. target_fb contains the frame
            // rendered with expanded damage and artifacts on the edges.
            // saved_pixels has the the padded region of pixels to overwrite the
            // artifacts that blurring has left behind.
            GL_CALL(glBindFramebuffer(GL_READ_FRAMEBUFFER, saved_fb));

            /* Copy pixels back from saved_pixels to target_fb. */
            for (const auto& box : saved_pixels->region)
            {
                GL_CALL(glBlitFramebuffer(
                    box.x1, box.y1,
                    box.x2, box.y2,
                    box.x1, box.y1,
                    box.x2, box.y2,
                    GL_COLOR_BUFFER_BIT, GL_LINEAR));
            }

            /* Reset stuff */
            saved_pixels->region.clear();
            self->release_saved_pixel_buffer(saved_pixels);
            saved_pixels = NULL;
        });
    }

    direct_scanout try_scanout(wf::output_t *output) override
    {
        // Enable direct scanout if it is possible
        return scene::try_scanout_from_list(children, output);
    }
};

void blur_node_t::gen_render_instances(std::vector<render_instance_uptr>& instances,
    damage_callback push_damage, wf::output_t *shown_on)
{
    auto uptr =
        std::make_unique<blur_render_instance_t>(this, push_damage, shown_on);
    if (uptr->has_instances())
    {
        instances.push_back(std::move(uptr));
    }
}
}
}

class wayfire_blur : public wf::plugin_interface_t
{
    // Before doing a render pass, expand the damage by the blur radius.
    // This is needed, because when blurring, the pixels that changed
    // affect a larger area than the really damaged region, e.g. the region
    // that comes from client damage.
    wf::signal::connection_t<wf::render_pass_begin_signal>
    on_render_pass_begin = [=] (wf::render_pass_begin_signal *ev)
    {
        if (!provider)
        {
            return;
        }

        const int padding =
            calculate_damage_padding(ev->pass.get_target(), provider()->calculate_blur_radius());
        const auto target_geom = ev->pass.get_target().geometry;
        wf::regionf_t extra_damage;
        for (auto *node : wf::scene::blur_node_t::active_nodes())
        {
            if (!node->is_enabled())
            {
                continue;
            }
            auto bbox = node->get_bounding_box();
            if (bbox.width <= 0 || bbox.height <= 0 || !(bbox & target_geom))
            {
                continue;
            }
            auto padded_bbox = bbox;
            padded_bbox.x -= padding;
            padded_bbox.y -= padding;
            padded_bbox.width += padding * 2;
            padded_bbox.height += padding * 2;
            auto hit = ev->damage & padded_bbox;
            if (!hit.empty())
            {
                hit.expand_edges(padding);
                extra_damage |= (hit & bbox);
            }
        }
        ev->damage |= (extra_damage & target_geom);
    };

  public:
    blur_algorithm_provider provider;
    wf::button_callback button_toggle;
    wf::signal::connection_t<wf::view_mapped_signal> on_view_mapped = [=] (wf::view_mapped_signal *ev)
    {
        if (blur_by_default.matches(ev->view))
        {
            add_transformer(ev->view);
        }
    };

    wf::view_matcher_t blur_by_default{"blur/blur_by_default"};
    wf::option_wrapper_t<std::string> method_opt{"blur/method"};
    wf::option_wrapper_t<wf::buttonbinding_t> toggle_button{"blur/toggle"};
    wf::config::option_base_t::updated_callback_t blur_method_changed;
    std::unique_ptr<wf_blur_base> blur_algorithm;

    void add_transformer(wayfire_view view)
    {
        auto tmanager = view->get_transformed_node();
        if (tmanager->get_transformer<wf::scene::blur_node_t>())
        {
            return;
        }

        auto provider = [=] ()
        {
            return blur_algorithm.get();
        };

        auto node = std::make_shared<wf::scene::blur_node_t>(provider);
        tmanager->add_transformer(node, wf::TRANSFORMER_BLUR);
    }

    void pop_transformer(wayfire_view view)
    {
        auto tmanager = view->get_transformed_node();
        tmanager->rem_transformer<wf::scene::blur_node_t>();
    }

    void remove_transformers()
    {
        for (auto& view : wf::get_core().get_all_views())
        {
            pop_transformer(view);
        }
    }

  public:
    void init() override
    {
        const bool vulkan_ok =
#if WF_HAS_VULKANFX
            wf::get_core().is_vulkan();
#else
            false;
#endif
        if (!wf::get_core().is_gles2() && !vulkan_ok)
        {
            const char *render_type =
                wf::get_core().is_vulkan() ? "vulkan" : (wf::get_core().is_pixman() ? "pixman" : "unknown");
            LOGE("blur: requires GLES2 or VulkanFX support, but current renderer is ", render_type);
            return;
        }

        wf::get_core().connect(&on_render_pass_begin);
        blur_method_changed = [=] ()
        {
            blur_algorithm = create_blur_from_name(method_opt);
            wf::scene::damage_node(wf::get_core().scene(), wf::get_core().scene()->get_bounding_box());
        };

        /* Create initial blur algorithm */
        blur_method_changed();
        method_opt.set_callback(blur_method_changed);

        /* Toggles the blur state of the view the user clicked on */
        button_toggle = [=] (auto)
        {
            auto view = wf::get_core().get_cursor_focus_view();
            if (!view)
            {
                return false;
            }

            if (view->get_transformed_node()->get_transformer<wf::scene::blur_node_t>())
            {
                pop_transformer(view);
            } else
            {
                add_transformer(view);
            }

            return true;
        };

        wf::get_core().bindings->add_button(toggle_button, &button_toggle);
        provider = [=] () { return this->blur_algorithm.get(); };
        wf::get_core().connect(&on_view_mapped);

        for (auto& view : wf::get_core().get_all_views())
        {
            if (blur_by_default.matches(view))
            {
                add_transformer(view);
            }
        }
    }

    void fini() override
    {
        remove_transformers();
        wf::get_core().bindings->rem_binding(&button_toggle);

        /* Call blur algorithm destructor */
        blur_algorithm = nullptr;
    }
};

DECLARE_WAYFIRE_PLUGIN(wayfire_blur);
