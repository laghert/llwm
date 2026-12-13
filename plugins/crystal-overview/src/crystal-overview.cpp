#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cairo/cairo.h>
#include <drm_fourcc.h>
#include <gdk-pixbuf/gdk-pixbuf.h>
#include <gio/gdesktopappinfo.h>
#include <gio/gio.h>
#include <linux/input-event-codes.h>
#include <pixman.h>
#include <wayfire/nonstd/wlroots-full.hpp>
#include <pango/pangocairo.h>
#include <xkbcommon/xkbcommon.h>

#include <wayfire/core.hpp>
#include <wayland-server-core.h>
#include <wayfire/opengl.hpp>
#include <wayfire/option-wrapper.hpp>
#include <wayfire/output-layout.hpp>
#include <wayfire/output.hpp>
#include <wayfire/plugin.hpp>
#include <wayfire/plugins/common/cairo-util.hpp>
#include <wayfire/plugins/common/shared-core-data.hpp>
#include <wayfire/plugins/ipc/ipc-helpers.hpp>
#include <wayfire/plugins/ipc/ipc-method-repository.hpp>
#include <wayfire/render-manager.hpp>
#include <wayfire/scene-operations.hpp>
#include <wayfire/scene-render.hpp>
#include <wayfire/scene.hpp>
#include <wayfire/seat.hpp>
#include <wayfire/unstable/wlr-surface-node.hpp>
#include <wayfire/signal-definitions.hpp>
#include <wayfire/toplevel-view.hpp>
#include <wayfire/view-transform.hpp>
#include <wayfire/view.hpp>
#include <wayfire/window-manager.hpp>
#include <wayfire/workspace-set.hpp>

namespace
{
constexpr const char *TRANSFORMER_NAME = "crystal-overview-snapshot";
constexpr int TRANSFORMER_Z_ORDER   = 80;
constexpr int CLOSE_BTN_SIZE        = 32;
constexpr int CLOSE_TEX_SIZE        = 64;
constexpr int ICON_SIZE             = 46;
constexpr int ICON_TEX_SIZE         = 96;

enum class overview_mode_t
{
    WINDOWS,
    WORKSPACES,
};

float spring_eval(float t)
{
    t = std::clamp(t, 0.0f, 1.0f);
    if (t >= 0.999f)
    {
        return 1.0f;
    }
    constexpr float zeta  = 0.84f;
    constexpr float omega = 10.5f;
    const float wd  = omega * std::sqrt(1.0f - zeta * zeta);
    const float env = std::exp(-zeta * omega * t);
    return 1.0f - env * (std::cos(wd * t) + (zeta / std::sqrt(1.0f - zeta * zeta)) * std::sin(wd * t));
}

float spring_eval_vel(float t)
{
    t = std::clamp(t, 0.0f, 1.0f);
    if (t >= 0.999f)
    {
        return 0.0f;
    }
    constexpr float zeta  = 0.84f;
    constexpr float omega = 10.5f;
    const float sq  = std::sqrt(1.0f - zeta * zeta);
    const float wd  = omega * sq;
    const float env = std::exp(-zeta * omega * t);
    return (omega / sq) * env * std::sin(wd * t);
}

/* Critically damped spring (zeta = 1.0, zero overshoot) for normalized t in [0, 1]. */
float spring_crit_eval(float t)
{
    t = std::clamp(t, 0.0f, 1.0f);
    if (t >= 0.999f)
    {
        return 1.0f;
    }
    constexpr float omega = 10.5f;
    const float env = std::exp(-omega * t);
    return 1.0f - env * (1.0f + omega * t);
}

/* Analytical 1D critically damped spring (zeta = 1.0) with velocity carry-over. */
double spring_crit_1d(double start, double target, double vel_per_unit_t, float t)
{
    t = std::clamp(t, 0.0f, 1.0f);
    if (t >= 0.999f)
    {
        return target;
    }
    constexpr double omega = 10.5;
    const double u0  = start - target;
    const double env = std::exp(-omega * static_cast<double>(t));
    const double u   = env * (u0 + (vel_per_unit_t + omega * u0) * static_cast<double>(t));
    return target + u;
}

double lerpd(double a, double b, double t)
{
    return a + (b - a) * t;
}

wf::geometry_t lerp_geom(const wf::geometry_t& a, const wf::geometry_t& b, double t)
{
    return wf::geometry_t{
        lerpd(a.x, b.x, t),
        lerpd(a.y, b.y, t),
        lerpd(a.width, b.width, t),
        lerpd(a.height, b.height, t),
    };
}

bool box_contains(const wf::geometry_t& r, const wf::pointf_t& p)
{
    return p.x >= r.x && p.x < r.x + r.width && p.y >= r.y && p.y < r.y + r.height;
}

bool box_intersects(const wf::geometry_t& a, const wf::geometry_t& b)
{
    return a.width > 0 && a.height > 0 && b.width > 0 && b.height > 0 &&
           a.x < b.x + b.width && b.x < a.x + a.width &&
           a.y < b.y + b.height && b.y < a.y + a.height;
}


bool box_within(const wf::geometry_t& inner, const wf::geometry_t& outer)
{
    return inner.x >= outer.x && inner.y >= outer.y &&
           inner.x + inner.width <= outer.x + outer.width &&
           inner.y + inner.height <= outer.y + outer.height;
}

bool is_shell_app_id(const std::string& id)
{
    return id == "crystal-bar" || id.rfind("crystal-bar", 0) == 0 ||
           id == "crystal-dock" || id.rfind("crystal-dock", 0) == 0 ||
           id == "crystal-spotlight" || id.rfind("crystal-spotlight", 0) == 0;
}

wf::geometry_t box_intersection(const wf::geometry_t& a, const wf::geometry_t& b)
{
    const double x1 = std::max(a.x, b.x);
    const double y1 = std::max(a.y, b.y);
    const double x2 = std::min(a.x + a.width, b.x + b.width);
    const double y2 = std::min(a.y + a.height, b.y + b.height);
    return wf::geometry_t{x1, y1, std::max(0.0, x2 - x1), std::max(0.0, y2 - y1)};
}

/*
 * Snapshot transformer.
 *
 * The card is drawn from a texture captured once, so it can be painted on any
 * output. The live window is disabled while the overview is open.
 */
class snapshot_node_t : public wf::scene::transformer_base_node_t
{
  public:
    std::weak_ptr<wf::view_interface_t> view;
    std::shared_ptr<wf::texture_t> snapshot;
    wf::dimensionsf_t capture_size{0, 0};
    wf::geometry_t capture_bbox{0, 0, 0, 0};
    float capture_scale = 1.0f;
    bool live_hidden = false;
    bool live_dirty = false;
    std::function<void()> damage_cb;
    wf::signal::connection_t<wf::scene::node_damage_signal> on_damage;

    explicit snapshot_node_t(wayfire_view v) : wf::scene::transformer_base_node_t(false)
    {
        view = v->weak_from_this();
        on_damage = [this] (wf::scene::node_damage_signal *)
        {
            live_dirty = true;
            if (damage_cb)
            {
                damage_cb();
            }
        };
        this->connect(&on_damage);
    }

    wf::pointf_t to_local(const wf::pointf_t& p) override
    {
        return p;
    }

    wf::pointf_t to_global(const wf::pointf_t& p) override
    {
        return p;
    }

    wf::geometry_t get_bounding_box() override
    {
        return get_children_bounding_box();
    }

    void gen_render_instances(std::vector<wf::scene::render_instance_uptr>& instances,
        wf::scene::damage_callback damage, wf::output_t *output) override;

    std::string stringify() const override
    {
        return "crystal-overview-snapshot";
    }
};

class snapshot_render_instance_t :
    public wf::scene::transformer_render_instance_t<snapshot_node_t>
{
  public:
    snapshot_render_instance_t(snapshot_node_t *node, wf::scene::damage_callback damage,
        wf::output_t *output) :
        wf::scene::transformer_render_instance_t<snapshot_node_t>(node, damage, output)
    {}

    /* Composites the view into an offscreen buffer. Works even if the view is
     * currently outside the visible output area (other workspace). */
    std::shared_ptr<wf::texture_t> capture(float scale)
    {
        auto bbox = self->get_children_bounding_box();
        if (bbox.width < 1 || bbox.height < 1)
        {
            return nullptr;
        }

        self->capture_bbox = bbox;
        self->capture_size = {bbox.width, bbox.height};
        auto tex = self->get_updated_contents(bbox, scale, children, _shown_on);
        if (tex)
        {
            self->snapshot = tex;
        }
        return tex;
    }

    void render(const wf::scene::render_instruction_t& data) override
    {
        if (self->live_hidden || !self->snapshot)
        {
            return;
        }

        if (self->capture_bbox.width < 1)
        {
            return;
        }

        self->snapshot->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);
        data.pass->add_texture(self->snapshot, data.target, self->capture_bbox,
            data.damage, 1.0f);
    }
};

void snapshot_node_t::gen_render_instances(
    std::vector<wf::scene::render_instance_uptr>& instances,
    wf::scene::damage_callback damage, wf::output_t *output)
{
    instances.push_back(std::make_unique<snapshot_render_instance_t>(this, damage, output));
}

class crystal_overview_t : public wf::plugin_interface_t
{
    using clock = std::chrono::steady_clock;

    struct card_t
    {
        wayfire_toplevel_view view;
        uint32_t view_id = 0;
        std::string app_id;
        std::string title;
        wf::output_t *output = nullptr;
        wf::point_t ws{0, 0};
        double win_w = 1.0;
        double win_h = 1.0;
        wf::geometry_t orig_rect{0, 0, 0, 0};
        wf::geometry_t start_rect{0, 0, 0, 0};
        wf::geometry_t current_rect{0, 0, 0, 0};
        wf::geometry_t target_rect{0, 0, 0, 0};
        float start_alpha = 1.0f;
        float current_alpha = 1.0f;
        float target_alpha = 1.0f;
        wf::geometry_t close_vel_rect{0, 0, 0, 0};
        float close_vel_alpha = 0.0f;
        int anim_delay_ms = 0;
        float lift_scale = 1.0f;
        float lift_vel = 0.0f;
        std::shared_ptr<snapshot_node_t> snap;
        float capture_scale = 1.0f;
        int capture_attempts = 0;
        bool was_enabled = true;
        clock::time_point last_refresh_time{};
    };

    struct ws_slot_t
    {
        wf::output_t *output = nullptr;
        wf::point_t ws{0, 0};
        wf::geometry_t rect{0, 0, 0, 0};
        wf::geometry_t start_rect{0, 0, 0, 0};
        wf::geometry_t current_rect{0, 0, 0, 0};
        float start_alpha = 0.0f;
        float current_alpha = 1.0f;
        int anim_delay_ms = 0;
        bool is_current = false;
    };

    struct output_state_t
    {
        wf::output_t *output = nullptr;
        bool plugin_activated = false;
        std::unique_ptr<wf::effect_hook_t> pre_hook;
        std::unique_ptr<wf::effect_hook_t> damage_hook;
        std::unique_ptr<wf::effect_hook_t> overlay_hook;
        std::vector<wf::geometry_t> last_damage_boxes;
        wf::signal::connection_t<wf::workspace_changed_signal> on_ws_changed;
    };

    wf::option_wrapper_t<int> duration_opt{"crystal-overview/duration"};
    wf::option_wrapper_t<int> top_margin_opt{"crystal-overview/top_margin"};
    wf::option_wrapper_t<int> bottom_margin_opt{"crystal-overview/bottom_margin"};
    wf::option_wrapper_t<int> spacing_opt{"crystal-overview/spacing"};

    wf::plugin_activation_data_t grab_interface{
        .name = "crystal-overview",
        .capabilities = 0,
    };

    wf::shared_data::ref_ptr_t<wf::ipc::method_repository_t> ipc_repo;
    std::map<wf::output_t*, std::unique_ptr<output_state_t>> outputs;

    /* All cards in global (output-layout) coordinates. */
    std::vector<card_t> cards;
    std::vector<ws_slot_t> ws_slots;

    bool active = false;
    bool closing = false;
    overview_mode_t mode = overview_mode_t::WINDOWS;
    clock::time_point anim_started;
    clock::time_point last_tick_time;
    int anim_duration_ms = 260;

    uint32_t hovered_card_id = 0;
    uint32_t hovered_close_id = 0;
    uint32_t pressed_close_id = 0;
    uint32_t selected_card_id = 0;
    std::string filter_query;

    uint32_t drag_view_id = 0;
    bool drag_active = false;
    wf::pointf_t drag_start_pos{0.0, 0.0};
    wf::pointf_t drag_grab{0.0, 0.0};
    wf::geometry_t drag_start_rect{0, 0, 0, 0};

    static constexpr int DRAG_WS_HOVER_MS = 350;
    wf::output_t *drag_hover_ws_output = nullptr;
    wf::point_t drag_hover_ws{0, 0};
    bool drag_hover_ws_active = false;
    clock::time_point drag_ws_hover_since{};
    wl_event_source *drag_ws_hover_timer = nullptr;

    uint32_t keep_visible_id = 0;
    clock::time_point last_capture_try{};
    wl_event_source *live_refresh_timer = nullptr;

    std::shared_ptr<wf::texture_t> close_tex_normal;
    std::shared_ptr<wf::texture_t> close_tex_hover;
    std::shared_ptr<wf::texture_t> close_tex_pressed;
    std::shared_ptr<wf::texture_t> fallback_icon_tex;
    std::shared_ptr<wf::texture_t> icon_shadow_tex;
    static constexpr size_t MAX_APP_ICON_TEXTURES = 128;
    using app_icon_lru_t = std::list<std::pair<std::string, std::shared_ptr<wf::texture_t>>>;
    app_icon_lru_t app_icon_lru;
    std::unordered_map<std::string, app_icon_lru_t::iterator> app_icon_textures;

    struct border_tex_t
    {
        std::shared_ptr<wf::texture_t> tex;
        int w = 0;
        int h = 0;
    };
    border_tex_t cached_card_border;
    border_tex_t cached_card_shadow;

    struct title_tex_t
    {
        std::shared_ptr<wf::texture_t> tex;
        int w = 0;
        int h = 0;
        std::string text;
    };
    title_tex_t cached_title;
    title_tex_t cached_filter;

    struct ws_label_tex_t
    {
        std::shared_ptr<wf::texture_t> tex;
        int w = 0;
        int h = 0;
    };
    std::map<std::pair<int, int>, ws_label_tex_t> ws_label_textures;
    std::vector<std::string> ws_names;

    wf::signal::connection_t<wf::output_added_signal> on_output_added =
        [this] (wf::output_added_signal *ev)
    {
        if (!ev || !ev->output)
        {
            return;
        }
        setup_output(ev->output);
        if (active && !closing)
        {
            activate_on_output(ev->output);
            rebuild_cards();
            relayout(true);
        }
    };

    wf::signal::connection_t<wf::output_removed_signal> on_output_removed =
        [this] (wf::output_removed_signal *ev)
    {
        if (ev && ev->output)
        {
            teardown_output(ev->output);
            if (active && !closing)
            {
                relayout(true);
            }
        }
    };

    void handle_view_removed(wayfire_view view)
    {
        const uint32_t vid = view ? view->get_id() : 0;
        if (vid != 0)
        {
            if (drag_view_id == vid)
            {
                drag_view_id = 0;
                drag_active = false;
                reset_drag_ws_hover();
            }
            if (hovered_card_id == vid)
            {
                hovered_card_id = 0;
            }
            if (hovered_close_id == vid)
            {
                hovered_close_id = 0;
            }
            if (pressed_close_id == vid)
            {
                pressed_close_id = 0;
            }
            if (selected_card_id == vid)
            {
                selected_card_id = 0;
            }
            if (keep_visible_id == vid)
            {
                keep_visible_id = 0;
            }
        }

        bool removed = false;
        for (auto it = cards.begin(); it != cards.end();)
        {
            if (!it->view || (vid != 0 && (it->view_id == vid || it->view->get_id() == vid)))
            {
                restore_card(*it);
                it = cards.erase(it);
                removed = true;
            } else
            {
                ++it;
            }
        }

        if (removed && active && !closing)
        {
            relayout(true);
            update_hover();
            for (auto& [wo, st] : outputs)
            {
                if (wo)
                {
                    wo->render->schedule_redraw();
                }
            }
        }
    }

    wf::signal::connection_t<wf::view_disappeared_signal> on_view_disappeared =
        [this] (wf::view_disappeared_signal *ev)
    {
        handle_view_removed(ev ? ev->view : nullptr);
    };

    wf::signal::connection_t<wf::view_unmapped_signal> on_view_unmapped =
        [this] (wf::view_unmapped_signal *ev)
    {
        handle_view_removed(ev ? ev->view : nullptr);
    };

    wf::signal::connection_t<wf::view_title_changed_signal> on_view_title_changed =
        [this] (wf::view_title_changed_signal *ev)
    {
        if (!ev || !ev->view || !active)
        {
            return;
        }
        if (auto *c = find_card(ev->view->get_id()))
        {
            c->title = ev->view->get_title();
            for (auto& [wo, st] : outputs)
            {
                if (wo)
                {
                    wo->render->schedule_redraw();
                }
            }
        }
    };

    wf::signal::connection_t<wf::view_app_id_changed_signal> on_view_app_id_changed =
        [this] (wf::view_app_id_changed_signal *ev)
    {
        if (!ev || !ev->view || !active)
        {
            return;
        }
        if (auto *c = find_card(ev->view->get_id()))
        {
            c->app_id = ev->view->get_app_id();
            for (auto& [wo, st] : outputs)
            {
                if (wo)
                {
                    wo->render->schedule_redraw();
                }
            }
        }
    };

    // Nowe okno podczas otwartego overview musi dostać kartę; inaczej żyle
    // na wierzchu, a nieaktualne karty rysują się po nim (błąd „ucina dolną
    // część" i nakładające się miniatury).
    wf::signal::connection_t<wf::view_mapped_signal> on_view_mapped =
        [this] (wf::view_mapped_signal *ev)
    {
        if (!ev || !ev->view || !active || closing)
        {
            return;
        }

        auto tv = wf::toplevel_cast(ev->view.get());
        if (!tv || tv->role != wf::VIEW_ROLE_TOPLEVEL ||
            is_shell_app_id(tv->get_app_id()) || tv->parent)
        {
            return;
        }

        // view_mapped przylatuje, zanim wset zdąży zarejestrować view w get_views();
        // rebuild wykonujemy na idle pętli, gdy widok już tam będzie.
        auto *loop = wl_display_get_event_loop(wf::get_core().display);
        wl_event_loop_add_idle(loop,
            [] (void *data)
        {
            static_cast<crystal_overview_t*>(data)->refresh_cards_after_map();
        }, this);
    };

    void refresh_cards_after_map()
    {
        if (!active || closing)
        {
            return;
        }

        rebuild_cards();
        relayout(true);
        update_hover();
        for (auto& [wo, st] : outputs)
        {
            if (wo)
            {
                wo->render->schedule_redraw();
            }
        }
    }

    // Geometria okna potrafi się zmienić tuż po mapowaniu (klient się rozrasta);
    // karta musiała wtedy zostać z antenatowym, miniaturowym rozmiarem.
    wf::signal::connection_t<wf::view_geometry_changed_signal> on_view_geometry =
        [this] (wf::view_geometry_changed_signal *ev)
    {
        if (!ev || !ev->view || !active || closing)
        {
            return;
        }

        auto tv = wf::toplevel_cast(ev->view.get());
        if (!tv || tv->role != wf::VIEW_ROLE_TOPLEVEL ||
            is_shell_app_id(tv->get_app_id()) || tv->parent)
        {
            return;
        }

        auto *card = find_card(tv->get_id());
        if (!card)
        {
            // View może jeszcze nie być w wsecie — odłóż jak w on_view_mapped.
            auto *loop = wl_display_get_event_loop(wf::get_core().display);
            wl_event_loop_add_idle(loop,
                [] (void *data)
            {
                static_cast<crystal_overview_t*>(data)->refresh_cards_after_map();
            }, this);
            return;
        } else
        {
            const auto g = tv->get_geometry();
            card->win_w  = std::max(1.0, static_cast<double>(g.width));
            card->win_h  = std::max(1.0, static_cast<double>(g.height));
            card->orig_rect = visible_rect(card->output, tv);
            if (card->snap && card->snap->snapshot)
            {
                // Ponowny capture musi widzieć żywy widok: odkryj go, zanim
                // unieważnimy snapshot (inaczej was_enabled=fałszywe).
                if (card->snap->live_hidden)
                {
                    wf::scene::set_node_enabled(tv->get_root_node(), card->was_enabled);
                    card->snap->live_hidden = false;
                }
                card->snap->snapshot = nullptr;
            }
            card->capture_attempts = 0;
        }

        relayout(true);
        update_hover();
        for (auto& [wo, st] : outputs)
        {
            if (wo)
            {
                wo->render->schedule_redraw();
            }
        }
    };

    wf::signal::connection_t<wf::post_input_event_signal<wlr_pointer_motion_event>> on_pointer_motion =
        [this] (wf::post_input_event_signal<wlr_pointer_motion_event> *)
    {
        handle_pointer_move();
    };

    wf::signal::connection_t<wf::post_input_event_signal<wlr_pointer_motion_absolute_event>>
    on_pointer_motion_abs =
        [this] (wf::post_input_event_signal<wlr_pointer_motion_absolute_event> *)
    {
        handle_pointer_move();
    };

    wf::signal::connection_t<wf::input_event_signal<wlr_pointer_button_event>> on_pointer_button =
        [this] (wf::input_event_signal<wlr_pointer_button_event> *ev)
    {
        handle_pointer_button(ev);
    };

    wf::signal::connection_t<wf::input_event_signal<wlr_pointer_axis_event>> on_pointer_axis =
        [this] (wf::input_event_signal<wlr_pointer_axis_event> *ev)
    {
        if (!active || closing || !ev || !ev->event || std::fabs(ev->event->delta) < 0.01)
        {
            return;
        }
        const auto pos = wf::get_core().get_cursor_position();
        if (point_over_dock(pos) || point_over_search_bar(pos))
        {
            return;
        }
        auto *wo = find_output_at(pos);
        if (!wo || !wo->wset())
        {
            return;
        }
        const auto grid = wo->wset()->get_workspace_grid_size();
        if (grid.width <= 1)
        {
            return;
        }
        const int step = (ev->event->delta > 0.0) ? 1 : -1;
        auto cur = wo->wset()->get_current_workspace();
        const int nx = std::clamp(cur.x + step, 0, grid.width - 1);
        if (nx != cur.x)
        {
            wo->wset()->request_workspace({nx, cur.y});
            schedule_all_redraws();
        }
    };

    wf::signal::connection_t<wf::input_event_signal<wlr_keyboard_key_event>> on_keyboard_key =
        [this] (wf::input_event_signal<wlr_keyboard_key_event> *ev)
    {
        handle_keyboard_key(ev);
    };

  public:
    void init() override
    {
        wf::get_core().connect(&on_view_disappeared);
        wf::get_core().connect(&on_view_unmapped);
        wf::get_core().connect(&on_view_mapped);
        wf::get_core().connect(&on_view_geometry);
        wf::get_core().connect(&on_view_title_changed);
        wf::get_core().connect(&on_view_app_id_changed);
        wf::get_core().connect(&on_pointer_motion);
        wf::get_core().connect(&on_pointer_motion_abs);
        wf::get_core().connect(&on_pointer_button);
        wf::get_core().connect(&on_pointer_axis);
        wf::get_core().connect(&on_keyboard_key);
        wf::get_core().output_layout->connect(&on_output_added);
        wf::get_core().output_layout->connect(&on_output_removed);

        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            setup_output(wo);
        }

        ipc_repo->register_method("overview/open",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                overview_mode_t m = parse_mode(data, overview_mode_t::WINDOWS);
                open_overview(m);
                return status_json();
            });
        ipc_repo->register_method("overview/close",
            [this] (const wf::json_t&) -> wf::json_t
            {
                close_overview();
                return status_json();
            });
        ipc_repo->register_method("overview/toggle",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                overview_mode_t m = parse_mode(data, overview_mode_t::WINDOWS);
                if (active && !closing)
                {
                    if (data.has_member("mode") && m != mode)
                    {
                        set_mode(m);
                    } else
                    {
                        close_overview();
                    }
                } else
                {
                    open_overview(m);
                }
                return status_json();
            });
        ipc_repo->register_method("overview/set-mode",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                overview_mode_t m = parse_mode(data, mode);
                if (!active || closing)
                {
                    open_overview(m);
                } else
                {
                    set_mode(m);
                }
                return status_json();
            });
        ipc_repo->register_method("overview/status",
            [this] (const wf::json_t&) -> wf::json_t
            {
                return status_json();
            });
    }

    void fini() override
    {
        ipc_repo->unregister_method("overview/open");
        ipc_repo->unregister_method("overview/close");
        ipc_repo->unregister_method("overview/toggle");
        ipc_repo->unregister_method("overview/set-mode");
        ipc_repo->unregister_method("overview/status");

        on_view_disappeared.disconnect();
        on_view_unmapped.disconnect();
        on_view_mapped.disconnect();
        on_view_geometry.disconnect();
        on_view_title_changed.disconnect();
        on_view_app_id_changed.disconnect();
        on_pointer_motion.disconnect();
        on_pointer_motion_abs.disconnect();
        on_pointer_button.disconnect();
        on_keyboard_key.disconnect();
        on_output_added.disconnect();
        on_output_removed.disconnect();

        force_finish_close();
        cancel_live_refresh_timer();
        reset_drag_ws_hover();
        for (auto& [wo, st] : outputs)
        {
            if (wo && st)
            {
                detach_hooks(st.get());
            }
        }
        outputs.clear();
        destroy_all_textures();
    }

  private:
    static overview_mode_t parse_mode(const wf::json_t& data, overview_mode_t fallback)
    {
        if (data.has_member("mode") && data["mode"].is_string())
        {
            const std::string s = data["mode"].as_string();
            if (s == "workspaces" || s == "expo")
            {
                return overview_mode_t::WORKSPACES;
            }
            if (s == "windows")
            {
                return overview_mode_t::WINDOWS;
            }
        }
        return fallback;
    }

    wf::json_t status_json() const
    {
        wf::json_t res;
        res["ok"] = true;
        res["active"] = active && !closing;
        res["mode"] = (mode == overview_mode_t::WORKSPACES) ? "workspaces" : "windows";
        return res;
    }

    // -----------------------------------------------------------------------
    // Lifecycle of the snapshot transformer
    // -----------------------------------------------------------------------

    void attach_snapshot(card_t& c)
    {
        if (!c.view)
        {
            return;
        }

        auto tm = c.view->get_transformed_node();
        auto tr = tm->get_transformer<snapshot_node_t>(TRANSFORMER_NAME);
        if (!tr)
        {
            tr = std::make_shared<snapshot_node_t>(c.view);
            tm->add_transformer(tr, TRANSFORMER_Z_ORDER, TRANSFORMER_NAME);
        }
        tr->damage_cb = [this, vid = c.view_id] ()
        {
            on_card_damage(vid);
        };
        c.snap = tr;
    }

    static void restore_card(card_t& c)
    {
        if (!c.view)
        {
            if (c.snap)
            {
                c.snap->damage_cb = nullptr;
            }
            c.snap.reset();
            return;
        }

        if (c.was_enabled)
        {
            wf::scene::set_node_enabled(c.view->get_root_node(), true);
        }

        if (c.snap)
        {
            c.snap->damage_cb = nullptr;
            c.snap->live_hidden = true;
            c.snap->snapshot.reset();
        }

        auto tm = c.view->get_transformed_node();
        if (tm && tm->get_transformer<snapshot_node_t>(TRANSFORMER_NAME))
        {
            tm->begin_transform_update();
            tm->rem_transformer<snapshot_node_t>(TRANSFORMER_NAME);
            tm->end_transform_update();
        }
        c.snap.reset();
    }

    // -----------------------------------------------------------------------
    // Outputs & hooks
    // -----------------------------------------------------------------------

    void setup_output(wf::output_t *wo)
    {
        if (!wo || outputs.find(wo) != outputs.end())
        {
            return;
        }
        auto st = std::make_unique<output_state_t>();
        st->output = wo;
        st->on_ws_changed = [this] (wf::workspace_changed_signal *)
        {
            if (active && !closing && !drag_active)
            {
                rebuild_cards();
                relayout(true);
                update_hover();
            }
        };
        wo->wset()->connect(&st->on_ws_changed);
        outputs.emplace(wo, std::move(st));
    }

    void teardown_output(wf::output_t *wo)
    {
        auto it = outputs.find(wo);
        if (it == outputs.end())
        {
            return;
        }

        if (it->second)
        {
            if (it->second->plugin_activated && wo)
            {
                wo->deactivate_plugin(&grab_interface);
                it->second->plugin_activated = false;
            }
            wo->wset()->disconnect(&it->second->on_ws_changed);
            detach_hooks(it->second.get());
        }
        outputs.erase(it);

        for (auto cit = cards.begin(); cit != cards.end();)
        {
            if (cit->output == wo)
            {
                restore_card(*cit);
                cit = cards.erase(cit);
            } else
            {
                ++cit;
            }
        }
    }

    void activate_on_output(wf::output_t *wo)
    {
        auto it = outputs.find(wo);
        if (it == outputs.end() || !it->second)
        {
            return;
        }
        auto *st = it->second.get();
        if (!st->plugin_activated)
        {
            st->plugin_activated = wo->activate_plugin(&grab_interface);
        }
        attach_hooks(st);
    }

    void attach_hooks(output_state_t *st)
    {
        if (!st || !st->output || st->pre_hook)
        {
            return;
        }
        wf::output_t *wo = st->output;
        st->pre_hook = std::make_unique<wf::effect_hook_t>([this, wo] ()
        {
            tick_output(wo);
        });
        st->damage_hook = std::make_unique<wf::effect_hook_t>([this, wo] ()
        {
            damage_output(wo);
        });
        st->overlay_hook = std::make_unique<wf::effect_hook_t>([this, wo] ()
        {
            render_overlay(wo);
        });
        wo->render->add_effect(st->pre_hook.get(), wf::OUTPUT_EFFECT_PRE);
        wo->render->add_effect(st->damage_hook.get(), wf::OUTPUT_EFFECT_DAMAGE);
        wo->render->add_effect(st->overlay_hook.get(), wf::OUTPUT_EFFECT_OVERLAY);
    }

    void detach_hooks(output_state_t *st)
    {
        if (!st || !st->output)
        {
            return;
        }
        if (st->pre_hook)
        {
            st->output->render->rem_effect(st->pre_hook.get());
            st->pre_hook.reset();
        }
        if (st->damage_hook)
        {
            st->output->render->rem_effect(st->damage_hook.get());
            st->damage_hook.reset();
        }
        if (st->overlay_hook)
        {
            st->output->render->rem_effect(st->overlay_hook.get());
            st->overlay_hook.reset();
        }
    }

    // -----------------------------------------------------------------------
    // Opening / closing
    // -----------------------------------------------------------------------

    void open_overview(overview_mode_t m)
    {
        if (active)
        {
            if (closing)
            {
                force_finish_close();
            } else
            {
                if (mode != m)
                {
                    set_mode(m);
                }
                return;
            }
        }

        active = true;
        closing = false;
        mode = m;
        reload_workspace_names();
        hovered_card_id = 0;
        hovered_close_id = 0;
        pressed_close_id = 0;
        selected_card_id = 0;
        filter_query.clear();
        drag_view_id = 0;
        drag_active = false;
        keep_visible_id = 0;
        last_capture_try = clock::time_point{};

        anim_started = clock::now();
        last_tick_time = anim_started;
        anim_duration_ms = std::clamp(static_cast<int>(duration_opt), 0, 1000);

        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            setup_output(wo);
            activate_on_output(wo);
        }

        rebuild_cards();
        relayout(false);
        update_hover();

        for (auto& [wo, st] : outputs)
        {
            if (wo)
            {
                wo->render->schedule_redraw();
            }
        }
    }

    void set_mode(overview_mode_t m)
    {
        if (!active || closing || mode == m)
        {
            return;
        }
        mode = m;
        filter_query.clear();
        relayout(true);
        update_hover();
    }

    void close_overview()
    {
        if (!active || closing)
        {
            return;
        }

        const auto now = clock::now();
        const auto prev_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - anim_started).count();
        const int prev_duration_ms = anim_duration_ms;
        const int new_duration_ms = std::clamp(static_cast<int>(duration_opt), 0, 1000);
        const float duration_ratio = (prev_duration_ms > 0 && new_duration_ms > 0)
            ? static_cast<float>(new_duration_ms) / static_cast<float>(prev_duration_ms)
            : 1.0f;
        const uint32_t was_drag_id = drag_active ? drag_view_id : 0;

        closing = true;
        drag_view_id = 0;
        drag_active = false;
        reset_drag_ws_hover();
        cancel_live_refresh_timer();
        hovered_card_id = 0;
        hovered_close_id = 0;
        pressed_close_id = 0;
        selected_card_id = 0;
        filter_query.clear();

        anim_started = now;
        last_tick_time = now;
        anim_duration_ms = new_duration_ms;

        for (auto& c : cards)
        {
            const long card_prev_elapsed = std::max<long>(0, prev_elapsed - c.anim_delay_ms);
            const float card_prev_raw_t = prev_duration_ms > 0
                ? static_cast<float>(card_prev_elapsed) / static_cast<float>(prev_duration_ms)
                : 1.0f;
            const float prev_vel = (c.view_id != was_drag_id &&
                                    card_prev_raw_t > 0.0f && card_prev_raw_t < 1.0f)
                ? spring_eval_vel(card_prev_raw_t) * duration_ratio
                : 0.0f;

            c.close_vel_rect = wf::geometry_t{
                (c.target_rect.x - c.start_rect.x) * prev_vel,
                (c.target_rect.y - c.start_rect.y) * prev_vel,
                (c.target_rect.width - c.start_rect.width) * prev_vel,
                (c.target_rect.height - c.start_rect.height) * prev_vel,
            };
            c.close_vel_alpha = (c.target_alpha - c.start_alpha) * prev_vel;
            c.anim_delay_ms = 0;

            c.start_rect  = c.current_rect;
            c.start_alpha = c.current_alpha;
            c.target_rect = c.orig_rect;

            bool visible = true;
            if (c.output && c.view)
            {
                visible = (c.ws == c.output->wset()->get_current_workspace());
            }
            if (c.view && c.view_id == keep_visible_id)
            {
                visible = true;
            }
            c.target_alpha = visible ? 1.0f : 0.0f;
        }

        for (auto& slot : ws_slots)
        {
            slot.start_rect = slot.current_rect;
            slot.start_alpha = slot.current_alpha;
            slot.anim_delay_ms = 0;
        }

        for (auto& [wo, st] : outputs)
        {
            if (wo)
            {
                wo->render->schedule_redraw();
            }
        }
    }

    void force_finish_close()
    {
        for (auto& c : cards)
        {
            restore_card(c);
        }
        cards.clear();
        ws_slots.clear();

        for (auto& [wo, st] : outputs)
        {
            if (!st)
            {
                continue;
            }
            damage_last_boxes(st.get());
            detach_hooks(st.get());
            if (wo)
            {
                wo->render->damage_whole();
            }
            if (st->plugin_activated && wo)
            {
                wo->deactivate_plugin(&grab_interface);
                st->plugin_activated = false;
            }
        }

        active = false;
        closing = false;
        drag_view_id = 0;
        drag_active = false;
        reset_drag_ws_hover();
        cancel_live_refresh_timer();
        hovered_card_id = 0;
        hovered_close_id = 0;
        pressed_close_id = 0;
        selected_card_id = 0;
        filter_query.clear();
        keep_visible_id = 0;
    }

    // -----------------------------------------------------------------------
    // Collecting windows and layout
    // -----------------------------------------------------------------------

    card_t *find_card(uint32_t id)
    {
        if (id == 0)
        {
            return nullptr;
        }
        for (auto& c : cards)
        {
            if (c.view && c.view_id == id)
            {
                return &c;
            }
        }
        return nullptr;
    }

    static wf::geometry_t visible_rect(wf::output_t *wo, wayfire_toplevel_view tv)
    {
        const auto og  = wo->get_layout_geometry();
        const auto cur = wo->wset()->get_current_workspace();
        const auto g   = tv->get_geometry();
        return wf::geometry_t{
            og.x + g.x - cur.x * og.width,
            og.y + g.y - cur.y * og.height,
            g.width,
            g.height,
        };
    }

    void rebuild_cards()
    {
        std::vector<card_t> next;
        std::vector<uint32_t> seen;

        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            if (!wo || outputs.find(wo) == outputs.end())
            {
                continue;
            }

            for (auto tv : wo->wset()->get_views())
            {
                if (!tv || !tv->is_mapped() || tv->minimized || tv->parent)
                {
                    continue;
                }
                if (tv->role != wf::VIEW_ROLE_TOPLEVEL)
                {
                    continue;
                }
                if (is_shell_app_id(tv->get_app_id()))
                {
                    continue;
                }

                const auto g = tv->get_geometry();
                if (g.width <= 1 || g.height <= 1)
                {
                    continue;
                }

                const uint32_t vid = tv->get_id();
                auto *old = find_card(vid);
                card_t c = old ? *old : card_t{};
                c.view   = tv;
                c.view_id = vid;
                c.app_id = tv->get_app_id();
                c.title  = tv->get_title();
                c.output = wo;
                c.ws     = wo->wset()->get_view_main_workspace(tv);
                c.win_w  = std::max(1.0, static_cast<double>(g.width));
                c.win_h  = std::max(1.0, static_cast<double>(g.height));
                c.orig_rect = visible_rect(wo, tv);

                if (!old)
                {
                    c.start_rect = c.current_rect = c.target_rect = c.orig_rect;
                    c.start_alpha = c.current_alpha = c.target_alpha = 1.0f;
                    attach_snapshot(c);
                } else if (!c.snap)
                {
                    attach_snapshot(c);
                }

                next.push_back(c);
                seen.push_back(vid);
            }
        }

        for (auto& c : cards)
        {
            if (!c.view)
            {
                continue;
            }
            if (std::find(seen.begin(), seen.end(), c.view_id) == seen.end())
            {
                restore_card(c);
            }
        }

        cards = std::move(next);
    }

    static void layout_cards_in_rect(
        std::vector<card_t*>& group,
        const wf::geometry_t& area,
        double spacing,
        double max_scale)
    {
        const size_t n = group.size();
        if (n == 0 || area.width <= 16.0 || area.height <= 16.0)
        {
            return;
        }

        size_t cols = 1;
        size_t rows = 1;
        if (n == 1)
        {
            cols = 1;
            rows = 1;
        } else if (n == 2)
        {
            cols = 2;
            rows = 1;
        } else if (n <= 4)
        {
            cols = 2;
            rows = 2;
        } else if (n <= 6)
        {
            cols = 3;
            rows = 2;
        } else if (n <= 9)
        {
            cols = 3;
            rows = 3;
        } else
        {
            cols = static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(n) * 1.35)));
            rows = (n + cols - 1) / cols;
        }

        const double cell_w =
            (area.width - spacing * static_cast<double>(cols - 1)) / static_cast<double>(cols);
        const double cell_h =
            (area.height - spacing * static_cast<double>(rows - 1)) / static_cast<double>(rows);
        if (cell_w <= 16.0 || cell_h <= 16.0)
        {
            return;
        }

        for (size_t i = 0; i < n; ++i)
        {
            const size_t r = i / cols;
            const size_t c = i % cols;
            const size_t items_in_row = (r == rows - 1) ? (n - r * cols) : cols;
            const double row_total_w = static_cast<double>(items_in_row) * cell_w +
                                       static_cast<double>(items_in_row > 0 ? items_in_row - 1 : 0) * spacing;
            const double row_x0  = area.x + (area.width - row_total_w) * 0.5;
            const double cell_x  = row_x0 + static_cast<double>(c) * (cell_w + spacing);
            const double cell_y  = area.y + static_cast<double>(r) * (cell_h + spacing);

            const double gw = std::max(1.0, group[i]->win_w);
            const double gh = std::max(1.0, group[i]->win_h);
            const double s  = std::min({cell_w / gw, cell_h / gh, max_scale});
            const double cw = gw * s;
            const double ch = gh * s;

            group[i]->target_rect = wf::geometry_t{
                cell_x + (cell_w - cw) * 0.5,
                cell_y + (cell_h - ch) * 0.5,
                cw,
                ch,
            };
        }
    }

    static float compute_capture_scale(const card_t& c)
    {
        double ref_w = c.win_w;
        double ref_h = c.win_h;
        if (c.target_alpha > 0.01f)
        {
            ref_w = std::min(ref_w, c.target_rect.width);
            ref_h = std::min(ref_h, c.target_rect.height);
        }

        float s = 1.0f;
        if (c.win_w > 1.0)
        {
            s = std::min(s, static_cast<float>(ref_w / c.win_w));
        }
        if (c.win_h > 1.0)
        {
            s = std::min(s, static_cast<float>(ref_h / c.win_h));
        }
        return std::clamp(s * 1.15f, 0.2f, 1.0f);
    }

    void relayout(bool keep_current)
    {
        for (auto& c : cards)
        {
            if (keep_current)
            {
                c.start_rect  = c.current_rect;
                c.start_alpha = c.current_alpha;
            } else
            {
                c.start_rect = c.current_rect = c.orig_rect;
                bool on_current = true;
                if (c.output)
                {
                    on_current = (c.ws == c.output->wset()->get_current_workspace());
                }
                c.start_alpha = c.current_alpha =
                    (mode == overview_mode_t::WINDOWS && !on_current) ? 0.0f : 1.0f;
            }

            c.target_rect  = c.orig_rect;
            c.target_alpha = 1.0f;
            c.anim_delay_ms = 0;
        }

        std::vector<ws_slot_t> prev_slots = std::move(ws_slots);
        ws_slots.clear();

        const double spacing = static_cast<double>(spacing_opt);

        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            if (!wo || outputs.find(wo) == outputs.end())
            {
                continue;
            }

            const auto og  = wo->get_layout_geometry();
            const auto cur = wo->wset()->get_current_workspace();
            const double top_m = std::min(static_cast<double>(top_margin_opt), og.height * 0.35);
            const double bot_m = std::min(static_cast<double>(bottom_margin_opt), og.height * 0.20);

            if (mode == overview_mode_t::WINDOWS)
            {
                const double side_m = 44.0;
                const wf::geometry_t main_area{
                    og.x + side_m,
                    og.y + top_m,
                    std::max(120.0, og.width - 2.0 * side_m),
                    std::max(140.0, og.height - top_m - bot_m),
                };

                std::vector<card_t*> group;
                const std::string needle = filter_query.empty() ? std::string{} : fold_utf8(filter_query);
                for (auto& c : cards)
                {
                    if (c.output != wo)
                    {
                        continue;
                    }
                    if (c.ws == cur)
                    {
                        c.target_alpha = card_matches_filter(c, needle) ? 1.0f : 0.22f;
                        group.push_back(&c);
                    } else
                    {
                        c.target_alpha = 0.0f;
                        c.target_rect  = c.orig_rect;
                    }
                }

                const double max_s = (group.size() == 1) ? 0.68 : 0.85;
                layout_cards_in_rect(group, main_area, spacing, max_s);
            } else
            {
                const auto grid = wo->wset()->get_workspace_grid_size();
                const double side_m = 44.0;
                const double top    = std::max(0.0, top_m - 20.0);
                const wf::geometry_t main_area{
                    og.x + side_m,
                    og.y + top,
                    std::max(160.0, og.width - 2.0 * side_m),
                    std::max(180.0, og.height - top - bot_m),
                };

                const int cols = std::max(1, grid.width);
                const int rows = std::max(1, grid.height);
                const double ws_gap = 22.0;
                const double cell_w = (main_area.width - ws_gap * (cols - 1)) / cols;
                const double cell_h = (main_area.height - ws_gap * (rows - 1)) / rows;
                const double aspect = og.width / std::max(1.0, og.height);

                double ws_w = cell_w;
                double ws_h = ws_w / aspect;
                if (ws_h > cell_h)
                {
                    ws_h = cell_h;
                    ws_w = ws_h * aspect;
                }

                const double total_w = cols * ws_w + (cols - 1) * ws_gap;
                const double total_h = rows * ws_h + (rows - 1) * ws_gap;
                const double x0 = main_area.x + (main_area.width - total_w) * 0.5;
                const double y0 = main_area.y + (main_area.height - total_h) * 0.5;

                for (int wy = 0; wy < rows; ++wy)
                {
                    for (int wx = 0; wx < cols; ++wx)
                    {
                        ws_slot_t slot;
                        slot.output = wo;
                        slot.ws = {wx, wy};
                        slot.rect = wf::geometry_t{
                            x0 + wx * (ws_w + ws_gap),
                            y0 + wy * (ws_h + ws_gap),
                            ws_w,
                            ws_h,
                        };
                        const double sw = slot.rect.width * 0.94;
                        const double sh = slot.rect.height * 0.94;
                        slot.start_rect = wf::geometry_t{
                            slot.rect.x + (slot.rect.width - sw) * 0.5,
                            slot.rect.y + (slot.rect.height - sh) * 0.5 + 10.0,
                            sw,
                            sh,
                        };
                        slot.current_rect = slot.start_rect;
                        slot.start_alpha = 0.0f;
                        slot.current_alpha = 0.0f;
                        slot.anim_delay_ms = wx * 20;
                        if (keep_current)
                        {
                            for (const auto& prev : prev_slots)
                            {
                                if (prev.output == wo && prev.ws == slot.ws)
                                {
                                    slot.start_rect = prev.current_rect;
                                    slot.current_rect = prev.current_rect;
                                    slot.start_alpha = prev.current_alpha;
                                    slot.current_alpha = prev.current_alpha;
                                    slot.anim_delay_ms = 0;
                                    break;
                                }
                            }
                        }
                        slot.is_current = (wx == cur.x && wy == cur.y);
                        ws_slots.push_back(slot);

                        std::vector<card_t*> ws_cards;
                        for (auto& c : cards)
                        {
                            if (c.output != wo)
                            {
                                continue;
                            }
                            if (c.ws.x == wx && c.ws.y == wy)
                            {
                                c.target_alpha = 1.0f;
                                c.anim_delay_ms = wx * 20;
                                ws_cards.push_back(&c);
                            }
                        }

                        const double pad = 14.0;
                        const wf::geometry_t inner{
                            slot.rect.x + pad,
                            slot.rect.y + pad,
                            std::max(40.0, slot.rect.width - 2.0 * pad),
                            std::max(40.0, slot.rect.height - 2.0 * pad - 24.0),
                        };
                        layout_cards_in_rect(ws_cards, inner, 12.0, 0.85);
                    }
                }
            }
        }

        for (auto& c : cards)
        {
            if (c.snap && !c.snap->snapshot)
            {
                c.capture_scale = compute_capture_scale(c);
                c.snap->capture_scale = c.capture_scale;
            }
        }

        if (keep_current)
        {
            anim_started = clock::now();
            anim_duration_ms = std::clamp(static_cast<int>(duration_opt), 0, 1000);
        }

        for (auto& [wo, st] : outputs)
        {
            if (wo)
            {
                wo->render->schedule_redraw();
            }
        }
    }

    // -----------------------------------------------------------------------
    // Snapshot capture (runs inside the output render loop, GL context ready)
    // -----------------------------------------------------------------------

    static constexpr int MAX_CAPTURES_PER_FRAME = 3;
    static constexpr int MAX_CAPTURE_ATTEMPTS   = 6;

    void schedule_outputs_for_cards(const std::vector<size_t>& indices)
    {
        std::vector<wf::output_t*> to_schedule;
        auto add_out = [&] (wf::output_t *wo)
        {
            if (wo && std::find(to_schedule.begin(), to_schedule.end(), wo) == to_schedule.end())
            {
                to_schedule.push_back(wo);
            }
        };
        for (size_t idx : indices)
        {
            if (idx < cards.size() && cards[idx].output)
            {
                add_out(cards[idx].output);
            } else
            {
                for (auto& [wo, _] : outputs)
                {
                    add_out(wo);
                }
            }
        }
        for (auto *wo : to_schedule)
        {
            wo->render->schedule_redraw();
        }
    }

    void capture_pending()
    {
        if (!active || closing)
        {
            return;
        }

        std::vector<size_t> pending_indices;
        pending_indices.reserve(cards.size());
        for (size_t i = 0; i < cards.size(); ++i)
        {
            const auto& c = cards[i];
            if (c.snap && !c.snap->snapshot && c.view && c.view->is_mapped() &&
                c.capture_attempts < MAX_CAPTURE_ATTEMPTS)
            {
                pending_indices.push_back(i);
            }
        }
        if (pending_indices.empty())
        {
            return;
        }

        // Capture visible/current-workspace cards first so on-screen thumbnails appear first.
        std::stable_partition(pending_indices.begin(), pending_indices.end(),
            [this] (size_t idx)
        {
            const auto& c = cards[idx];
            return !c.output || c.ws == c.output->wset()->get_current_workspace();
        });

        const auto now = clock::now();
        if (now - last_capture_try < std::chrono::milliseconds(2))
        {
            schedule_outputs_for_cards(pending_indices);
            return;
        }
        last_capture_try = now;

        std::vector<size_t> redraw_indices;
        int captured = 0;
        auto do_captures = [&] ()
        {
            for (size_t idx : pending_indices)
            {
                auto& c = cards[idx];
                if (!c.snap || c.snap->snapshot || !c.view || !c.view->is_mapped())
                {
                    continue;
                }
                if (captured >= MAX_CAPTURES_PER_FRAME)
                {
                    redraw_indices.push_back(idx);
                    continue;
                }

                ++c.capture_attempts;
                snapshot_render_instance_t inst(c.snap.get(),
                    [] (const wf::regionf_t&) {}, c.output);
                if (!inst.capture(std::clamp(c.snap->capture_scale, 0.2f, 1.0f)))
                {
                    if (c.capture_attempts < MAX_CAPTURE_ATTEMPTS)
                    {
                        redraw_indices.push_back(idx);
                    }
                    continue;
                }

                ++captured;
                c.last_refresh_time = now;
                c.snap->live_dirty = false;
                // Widok już ukryty przez wcześniejszy capture nie może nadpisać
                // was_enabled — inaczej restore_card nie włączy go z powrotem.
                if (!c.snap->live_hidden)
                {
                    c.was_enabled = c.view->get_root_node()->is_enabled();
                }
                c.snap->live_hidden = true;
                wf::scene::set_node_enabled(c.view->get_root_node(), false);
                redraw_indices.push_back(idx);
            }
        };
        if (wf::get_core().is_gles2())
        {
            wf::gles::run_in_context(do_captures);
        } else
        {
            do_captures();
        }

        schedule_outputs_for_cards(redraw_indices);
    }

    static constexpr int LIVE_REFRESH_INTERVAL_MS     = 160;
    static constexpr int MAX_LIVE_REFRESHES_PER_FRAME = 2;

    void cancel_live_refresh_timer()
    {
        if (live_refresh_timer)
        {
            wl_event_source_remove(live_refresh_timer);
            live_refresh_timer = nullptr;
        }
    }

    void arm_live_refresh_timer(int delay_ms)
    {
        if (!active || closing || drag_active)
        {
            return;
        }
        auto *loop = wl_display_get_event_loop(wf::get_core().display);
        if (!loop)
        {
            return;
        }
        if (!live_refresh_timer)
        {
            live_refresh_timer = wl_event_loop_add_timer(loop,
                [] (void *data) -> int
            {
                auto *self = static_cast<crystal_overview_t*>(data);
                self->cancel_live_refresh_timer();
                if (!self->active || self->closing || self->drag_active)
                {
                    return 0;
                }
                for (auto& [wo, st] : self->outputs)
                {
                    if (!wo)
                    {
                        continue;
                    }
                    const auto cur_ws = wo->wset()->get_current_workspace();
                    for (const auto& c : self->cards)
                    {
                        if (c.output == wo && c.ws == cur_ws &&
                            c.current_alpha > 0.01f &&
                            c.snap && c.snap->snapshot && c.snap->live_dirty &&
                            c.view && c.view->is_mapped())
                        {
                            wo->render->schedule_redraw();
                            break;
                        }
                    }
                }
                return 0;
            }, this);
        }
        if (live_refresh_timer)
        {
            wl_event_source_timer_update(live_refresh_timer, std::max(1, delay_ms));
        }
    }

    void on_card_damage(uint32_t vid)
    {
        if (!active || closing || drag_active)
        {
            return;
        }
        auto *c = find_card(vid);
        if (!c || !c->output || !c->snap || !c->snap->snapshot ||
            !c->view || !c->view->is_mapped())
        {
            return;
        }
        if (c->ws != c->output->wset()->get_current_workspace() ||
            c->current_alpha <= 0.01f)
        {
            return;
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            clock::now() - c->last_refresh_time).count();
        if (elapsed_ms >= LIVE_REFRESH_INTERVAL_MS)
        {
            c->output->render->schedule_redraw();
        } else if (!live_refresh_timer)
        {
            arm_live_refresh_timer(static_cast<int>(LIVE_REFRESH_INTERVAL_MS - elapsed_ms + 2));
        }
    }

    void refresh_live_previews(wf::output_t *wo)
    {
        if (!active || closing || drag_active || !wo)
        {
            return;
        }

        const auto cur_ws = wo->wset()->get_current_workspace();
        const auto now = clock::now();

        std::vector<size_t> dirty_indices;
        dirty_indices.reserve(cards.size());
        for (size_t i = 0; i < cards.size(); ++i)
        {
            const auto& c = cards[i];
            if (c.output == wo && c.ws == cur_ws && c.current_alpha > 0.01f &&
                c.snap && c.snap->snapshot && c.snap->live_dirty &&
                c.view && c.view->is_mapped())
            {
                dirty_indices.push_back(i);
            }
        }
        if (dirty_indices.empty())
        {
            return;
        }

        int refreshed = 0;
        bool need_next_frame = false;
        int min_remaining_ms = 0;

        auto do_refresh = [&] ()
        {
            for (size_t idx : dirty_indices)
            {
                auto& c = cards[idx];
                if (!c.snap || !c.snap->snapshot || !c.view || !c.view->is_mapped())
                {
                    continue;
                }
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - c.last_refresh_time).count();
                if (elapsed_ms < LIVE_REFRESH_INTERVAL_MS)
                {
                    const int rem = static_cast<int>(LIVE_REFRESH_INTERVAL_MS - elapsed_ms);
                    min_remaining_ms = (min_remaining_ms == 0) ? rem : std::min(min_remaining_ms, rem);
                    continue;
                }
                if (refreshed >= MAX_LIVE_REFRESHES_PER_FRAME)
                {
                    need_next_frame = true;
                    break;
                }

                c.snap->live_dirty = false;
                c.last_refresh_time = now;
                snapshot_render_instance_t inst(c.snap.get(),
                    [] (const wf::regionf_t&) {}, c.output);
                if (inst.capture(std::clamp(c.snap->capture_scale, 0.2f, 1.0f)))
                {
                    ++refreshed;
                }
            }
        };
        if (wf::get_core().is_gles2())
        {
            wf::gles::run_in_context(do_refresh);
        } else
        {
            do_refresh();
        }

        if (refreshed > 0 || need_next_frame)
        {
            wo->render->schedule_redraw();
        } else if (min_remaining_ms > 0 && !live_refresh_timer)
        {
            arm_live_refresh_timer(min_remaining_ms + 2);
        }
    }

    // -----------------------------------------------------------------------
    // Frame tick
    // -----------------------------------------------------------------------

    void tick_output(wf::output_t *wo)
    {
        auto it = outputs.find(wo);
        if (it == outputs.end() || !it->second || !active)
        {
            return;
        }

        capture_pending();
        refresh_live_previews(wo);

        if (drag_active && drag_hover_ws_active &&
            clock::now() - drag_ws_hover_since >= std::chrono::milliseconds(DRAG_WS_HOVER_MS))
        {
            trigger_drag_ws_switch();
        }

        const auto now = clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - anim_started).count();
        const float raw_dt = std::chrono::duration<float>(now - last_tick_time).count();
        const bool advance_physics = (raw_dt >= 0.002f);
        const float dt_sec = std::clamp(raw_dt, 0.001f, 0.05f);
        if (advance_physics)
        {
            last_tick_time = now;
        }

        bool any_animating = false;

        for (auto& slot : ws_slots)
        {
            if (closing)
            {
                const float slot_t = anim_duration_ms > 0
                    ? static_cast<float>(elapsed) / static_cast<float>(anim_duration_ms)
                    : 1.0f;
                if (slot_t < 1.0f)
                {
                    any_animating = true;
                }
                slot.current_alpha = (slot_t >= 1.0f)
                    ? 0.0f
                    : slot.start_alpha * (1.0f - spring_crit_eval(slot_t));
            } else
            {
                const long slot_elapsed = std::max<long>(0, elapsed - slot.anim_delay_ms);
                const float slot_t = anim_duration_ms > 0
                    ? static_cast<float>(slot_elapsed) / static_cast<float>(anim_duration_ms)
                    : 1.0f;
                if (slot_t < 1.0f)
                {
                    any_animating = true;
                }
                const float slot_eased = spring_eval(slot_t);
                slot.current_rect = (slot_t >= 1.0f)
                    ? slot.rect
                    : lerp_geom(slot.start_rect, slot.rect, slot_eased);
                slot.current_alpha = (slot_t >= 1.0f)
                    ? 1.0f
                    : static_cast<float>(lerpd(slot.start_alpha, 1.0, slot_eased));
            }
        }

        for (auto& c : cards)
        {
            if (!c.view)
            {
                continue;
            }

            const float target_lift = (drag_active && c.view_id == drag_view_id) ? 1.04f : 1.0f;
            const float diff = c.lift_scale - target_lift;
            if (std::abs(diff) > 0.0005f || std::abs(c.lift_vel) > 0.001f)
            {
                if (advance_physics)
                {
                    constexpr float omega = 20.0f;
                    const float env = std::exp(-omega * dt_sec);
                    const float new_diff = env * (diff + (c.lift_vel + omega * diff) * dt_sec);
                    const float new_vel  = env * (c.lift_vel - omega * (c.lift_vel + omega * diff) * dt_sec);
                    c.lift_scale = target_lift + new_diff;
                    c.lift_vel   = new_vel;
                }
                any_animating = true;
            } else
            {
                c.lift_scale = target_lift;
                c.lift_vel   = 0.0f;
            }

            if (drag_active && c.view_id == drag_view_id)
            {
                c.current_alpha = 0.95f;
                continue;
            }

            const long card_elapsed = std::max<long>(0, elapsed - c.anim_delay_ms);
            const float card_raw_t = anim_duration_ms > 0
                ? static_cast<float>(card_elapsed) / static_cast<float>(anim_duration_ms)
                : 1.0f;
            if (card_raw_t < 1.0f)
            {
                any_animating = true;
            }

            if (closing)
            {
                if (card_raw_t >= 1.0f)
                {
                    c.current_rect  = c.target_rect;
                    c.current_alpha = c.target_alpha;
                } else
                {
                    c.current_rect = wf::geometry_t{
                        spring_crit_1d(c.start_rect.x, c.target_rect.x, c.close_vel_rect.x, card_raw_t),
                        spring_crit_1d(c.start_rect.y, c.target_rect.y, c.close_vel_rect.y, card_raw_t),
                        spring_crit_1d(c.start_rect.width, c.target_rect.width, c.close_vel_rect.width, card_raw_t),
                        spring_crit_1d(c.start_rect.height, c.target_rect.height, c.close_vel_rect.height, card_raw_t),
                    };
                    c.current_alpha = std::clamp(
                        static_cast<float>(spring_crit_1d(
                            c.start_alpha, c.target_alpha, c.close_vel_alpha, card_raw_t)),
                        0.0f, 1.0f);
                }
            } else
            {
                const float card_eased = spring_eval(card_raw_t);
                c.current_rect = (card_raw_t >= 1.0f)
                    ? c.target_rect
                    : lerp_geom(c.start_rect, c.target_rect, card_eased);
                c.current_alpha = (card_raw_t >= 1.0f)
                    ? c.target_alpha
                    : static_cast<float>(lerpd(c.start_alpha, c.target_alpha, card_eased));
            }
        }

        if (any_animating)
        {
            wo->render->schedule_redraw();
        } else if (!closing && !drag_active)
        {
            update_hover();
        } else if (closing)
        {
            force_finish_close();
        }
    }

    // -----------------------------------------------------------------------
    // Geometry helpers for chrome
    // -----------------------------------------------------------------------

    static wf::geometry_t scaled_card_rect(const card_t& c)
    {
        if (std::abs(c.lift_scale - 1.0f) < 0.0005f)
        {
            return c.current_rect;
        }
        const double nw = c.current_rect.width * c.lift_scale;
        const double nh = c.current_rect.height * c.lift_scale;
        return wf::geometry_t{
            c.current_rect.x - (nw - c.current_rect.width) * 0.5,
            c.current_rect.y - (nh - c.current_rect.height) * 0.5,
            nw,
            nh,
        };
    }

    static wf::geometry_t close_box(const card_t& c)
    {
        constexpr double s = static_cast<double>(CLOSE_BTN_SIZE);
        const auto r = scaled_card_rect(c);
        return wf::geometry_t{r.x - s * 0.34, r.y - s * 0.34, s, s};
    }

    static wf::geometry_t icon_box(const card_t& c)
    {
        constexpr double s = static_cast<double>(ICON_SIZE);
        const auto r = scaled_card_rect(c);
        return wf::geometry_t{
            r.x + (r.width - s) * 0.5,
            r.y + r.height - s * 0.52,
            s,
            s,
        };
    }

    static wf::geometry_t localize(const wf::output_t *wo, const wf::geometry_t& g)
    {
        const auto og = wo->get_layout_geometry();
        return wf::geometry_t{g.x - og.x, g.y - og.y, g.width, g.height};
    }

    // Area not covered by the top bar / dock. Those are layer-shell surfaces,
    // so overview drawing is clipped to keep them visible and clickable.
    wf::geometry_t content_clip(wf::output_t *wo) const
    {
        const auto og = wo->get_layout_geometry();
        double top = 0.0;
        double bottom = 0.0;

        for (auto v : wf::get_core().get_all_views())
        {
            if (!v || !v->is_mapped() || v->get_output() != wo)
            {
                continue;
            }
            const auto id = v->get_app_id();
            const auto local_g = localize(wo, v->get_root_node()->get_bounding_box());
            if (id == "crystal-bar" && local_g.y <= 1.0 && local_g.height > 0)
            {
                top = std::max(top, local_g.y + local_g.height + 2.0);
            }
        }

        if (top + bottom >= og.height)
        {
            top    = std::min(top, og.height * 0.5);
            bottom = std::min(bottom, og.height - top);
        }
        return wf::geometry_t{0, top, og.width, og.height - top - bottom};
    }

    bool point_in_content(wf::output_t *wo, const wf::pointf_t& global_pos) const
    {
        if (!wo)
        {
            return false;
        }
        if (point_over_dock(global_pos))
        {
            return false;
        }
        const auto og = wo->get_layout_geometry();
        const auto clip = content_clip(wo);
        return box_contains(clip, wf::pointf_t{global_pos.x - og.x, global_pos.y - og.y});
    }

    // The CrystalDrawer search bar and CrystalDock are layer-shell surfaces.
    // Wayfire draws them below the overview overlay effect, so re-draw them on
    // top and keep their input regions clickable instead of clipping cards.
    static bool is_search_bar(wf::view_interface_t *view)
    {
        return view && view->get_app_id() == "crystal-spotlight";
    }

    static bool is_dock_view(wf::view_interface_t *view)
    {
        return view && view->get_app_id() == "crystal-dock";
    }

    // The view's surface root is a positioning wrapper: the wl_surface (and its
    // zero-copy texture) lives on the main surface leaf node below it. Looking
    // for the texture on the wrapper silently skips the redraw, which is why
    // the overview's cards used to cover the launcher.
    static wf::scene::wlr_surface_node_t *main_surface_node(wayfire_view view)
    {
        if (!view)
        {
            return nullptr;
        }
        auto *surface = view->get_wlr_surface();
        if (!surface)
        {
            return nullptr;
        }
        for (auto& child : view->get_surface_root_node()->get_children())
        {
            auto *node = dynamic_cast<wf::scene::wlr_surface_node_t*>(child.get());
            if (node && node->get_surface() == surface)
            {
                return node;
            }
        }
        return nullptr;
    }

    // Scene-node coordinates → global (output layout) coordinates. `to_global`
    // converts one level only, so walk up to the output node.
    static wf::pointf_t node_to_global(wf::scene::node_t *node, const wf::pointf_t& point)
    {
        wf::pointf_t pos = point;
        for (auto *n = node; n; n = n->parent())
        {
            pos = n->to_global(pos);
        }
        return pos;
    }

    struct search_bar_entry_t
    {
        wayfire_view view;
        wf::scene::wlr_surface_node_t *node;
        wf::geometry_t global_box;
    };

    std::vector<search_bar_entry_t> overlay_views_on_output(wf::output_t *wo, bool want_dock) const
    {
        std::vector<search_bar_entry_t> bars;
        if (!wo)
        {
            return bars;
        }
        for (auto v : wf::get_core().get_all_views())
        {
            const bool match = want_dock ? is_dock_view(v.get()) : is_search_bar(v.get());
            if (!v || !v->is_mapped() || v->get_output() != wo || !match)
            {
                continue;
            }
            auto *node = main_surface_node(v);
            if (!node)
            {
                continue;
            }
            const auto bbox = node->get_bounding_box();
            const auto origin = node_to_global(node, {0.0, 0.0});
            const wf::geometry_t global_box{
                origin.x,
                origin.y,
                bbox.width,
                bbox.height,
            };
            bars.push_back(search_bar_entry_t{v, node, global_box});
        }
        return bars;
    }

    std::vector<search_bar_entry_t> search_bars_on_output(wf::output_t *wo) const
    {
        return overlay_views_on_output(wo, false);
    }

    std::vector<search_bar_entry_t> dock_views_on_output(wf::output_t *wo) const
    {
        return overlay_views_on_output(wo, true);
    }

    bool point_over_overlay_list(const wf::pointf_t& global_pos,
        const std::vector<search_bar_entry_t>& list, bool empty_means_hit) const
    {
        for (const auto& bar : list)
        {
            const double lx = global_pos.x - bar.global_box.x;
            const double ly = global_pos.y - bar.global_box.y;
            if (lx < 0 || ly < 0 || lx >= bar.global_box.width || ly >= bar.global_box.height)
            {
                continue;
            }

            auto surf = bar.view ? bar.view->get_wlr_surface() : nullptr;
            if (!surf || !pixman_region32_not_empty(&surf->input_region))
            {
                if (empty_means_hit)
                {
                    return true;
                }
                continue;
            }
            if (pixman_region32_contains_point(&surf->input_region, (int)lx, (int)ly, nullptr))
            {
                return true;
            }
        }
        return false;
    }

    bool point_over_dock(const wf::pointf_t& global_pos) const
    {
        auto *wo = find_output_at(global_pos);
        return wo && point_over_overlay_list(global_pos, dock_views_on_output(wo), false);
    }

    bool point_over_search_bar(const wf::pointf_t& global_pos) const
    {
        auto *wo = find_output_at(global_pos);
        return wo && point_over_overlay_list(global_pos, search_bars_on_output(wo), true);
    }

    // Focus cooperation with CrystalDrawer (`crystal-spotlight`):
    // CrystalDrawer is a layer-shell surface that sets KeyboardMode::Exclusive
    // when open and KeyboardMode::None when closed. Because crystal-overview
    // does NOT claim a Wayfire keyboard grab (grab_interface.capabilities == 0),
    // Wayfire routes keyboard focus to the exclusive layer-shell surface.
    // Whenever a crystal-spotlight view is the seat's active view or its
    // wlr_surface holds keyboard_state.focused_surface, overview must NOT
    // consume typing/navigation keys (1-9, Tab, Enter, BackSpace, arrows, etc.).
    bool is_search_bar_focused() const
    {
        auto *seat = wf::get_core().seat.get();
        if (!seat)
        {
            return false;
        }
        if (auto active_view = seat->get_active_view())
        {
            if (is_search_bar(active_view.get()))
            {
                return true;
            }
        }
        if (seat->seat && seat->seat->keyboard_state.focused_surface)
        {
            wlr_surface *focused = seat->seat->keyboard_state.focused_surface;
            for (auto v : wf::get_core().get_all_views())
            {
                if (v && v->is_mapped() && is_search_bar(v.get()) &&
                    v->get_wlr_surface() == focused)
                {
                    return true;
                }
            }
        }
        return false;
    }

    // -----------------------------------------------------------------------
    // Input
    // -----------------------------------------------------------------------

    wf::output_t *find_output_at(const wf::pointf_t& pos) const
    {
        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            if (box_contains(wo->get_layout_geometry(), pos))
            {
                return wo;
            }
        }
        return nullptr;
    }

    card_t *hit_test_card(const wf::pointf_t& global_pos)
    {
        auto *cursor_output = find_output_at(global_pos);
        if (cursor_output && !point_in_content(cursor_output, global_pos))
        {
            return nullptr;
        }
        if (point_over_search_bar(global_pos))
        {
            return nullptr;
        }
        for (auto it = cards.rbegin(); it != cards.rend(); ++it)
        {
            if (it->current_alpha < 0.2f || !it->view || !it->view->is_mapped())
            {
                continue;
            }
            if (box_contains(it->current_rect, global_pos))
            {
                return &*it;
            }
        }
        return nullptr;
    }

    card_t *hit_test_close(const wf::pointf_t& global_pos)
    {
        auto *cursor_output = find_output_at(global_pos);
        if (cursor_output && !point_in_content(cursor_output, global_pos))
        {
            return nullptr;
        }
        if (point_over_search_bar(global_pos))
        {
            return nullptr;
        }
        for (auto it = cards.rbegin(); it != cards.rend(); ++it)
        {
            if (it->current_alpha < 0.2f || !it->view || !it->view->is_mapped())
            {
                continue;
            }
            const auto cb = close_box(*it);
            const double cx = cb.x + cb.width * 0.5;
            const double cy = cb.y + cb.height * 0.5;
            if (std::hypot(global_pos.x - cx, global_pos.y - cy) <= CLOSE_BTN_SIZE * 0.5 + 4.0)
            {
                return &*it;
            }
        }
        return nullptr;
    }

    ws_slot_t *hit_test_workspace(const wf::pointf_t& global_pos)
    {
        if (point_over_search_bar(global_pos))
        {
            return nullptr;
        }
        for (auto& s : ws_slots)
        {
            if (box_contains(s.rect, global_pos))
            {
                return &s;
            }
        }
        return nullptr;
    }

    void update_hover()
    {
        if (!active || closing)
        {
            return;
        }

        const auto pos = wf::get_core().get_cursor_position();
        auto *card = hit_test_card(pos);
        auto *close_card = hit_test_close(pos);

        const uint32_t new_card = (card && card->view) ? card->view_id : 0;
        const uint32_t new_close = (close_card && close_card->view) ? close_card->view_id : 0;

        if (new_card != hovered_card_id || new_close != hovered_close_id)
        {
            hovered_card_id = new_card;
            hovered_close_id = new_close;
            for (auto& [wo, st] : outputs)
            {
                if (wo)
                {
                    wo->render->schedule_redraw();
                }
            }
        }
    }

    void reset_drag_ws_hover()
    {
        if (drag_ws_hover_timer)
        {
            wl_event_source_remove(drag_ws_hover_timer);
            drag_ws_hover_timer = nullptr;
        }
        drag_hover_ws_output = nullptr;
        drag_hover_ws = {0, 0};
        drag_hover_ws_active = false;
        drag_ws_hover_since = {};
    }

    void trigger_drag_ws_switch()
    {
        if (!active || closing || !drag_active || !drag_hover_ws_active || !drag_hover_ws_output)
        {
            reset_drag_ws_hover();
            return;
        }

        auto *wo = drag_hover_ws_output;
        const auto target_ws = drag_hover_ws;
        reset_drag_ws_hover();

        if (outputs.find(wo) == outputs.end())
        {
            return;
        }
        if (target_ws == wo->wset()->get_current_workspace())
        {
            return;
        }

        wo->wset()->set_workspace(target_ws);
        relayout(true);

        if (auto *c = find_card(drag_view_id))
        {
            const auto pos = wf::get_core().get_cursor_position();
            c->current_rect = wf::geometry_t{
                pos.x - drag_grab.x,
                pos.y - drag_grab.y,
                drag_start_rect.width,
                drag_start_rect.height,
            };
            c->current_alpha = 0.95f;
        }

        schedule_all_redraws();
    }

    void update_drag_ws_hover(const wf::pointf_t& pos)
    {
        if (!active || closing || !drag_active || ws_slots.empty())
        {
            reset_drag_ws_hover();
            return;
        }

        auto *slot = hit_test_workspace(pos);
        if (!slot || !slot->output ||
            slot->ws == slot->output->wset()->get_current_workspace())
        {
            reset_drag_ws_hover();
            return;
        }

        if (drag_hover_ws_active &&
            drag_hover_ws_output == slot->output &&
            drag_hover_ws == slot->ws)
        {
            return;
        }

        reset_drag_ws_hover();
        drag_hover_ws_output = slot->output;
        drag_hover_ws = slot->ws;
        drag_hover_ws_active = true;
        drag_ws_hover_since = clock::now();

        auto *loop = wl_display_get_event_loop(wf::get_core().display);
        if (loop)
        {
            drag_ws_hover_timer = wl_event_loop_add_timer(loop,
                [] (void *data) -> int
            {
                static_cast<crystal_overview_t*>(data)->trigger_drag_ws_switch();
                return 0;
            }, this);
            if (drag_ws_hover_timer)
            {
                wl_event_source_timer_update(drag_ws_hover_timer, DRAG_WS_HOVER_MS);
            }
        }
    }

    void handle_pointer_move()
    {
        if (!active || closing)
        {
            return;
        }

        const auto pos = wf::get_core().get_cursor_position();

        if (drag_view_id != 0)
        {
            auto *c = find_card(drag_view_id);
            if (!c)
            {
                drag_view_id = 0;
                drag_active = false;
                reset_drag_ws_hover();
                update_hover();
                return;
            }

            if (!drag_active &&
                std::hypot(pos.x - drag_start_pos.x, pos.y - drag_start_pos.y) > 6.0)
            {
                drag_active = true;
                cancel_live_refresh_timer();
            }

            if (drag_active)
            {
                c->current_rect = wf::geometry_t{
                    pos.x - drag_grab.x,
                    pos.y - drag_grab.y,
                    drag_start_rect.width,
                    drag_start_rect.height,
                };
                c->current_alpha = 0.95f;
                update_drag_ws_hover(pos);

                for (auto& [wo, st] : outputs)
                {
                    if (wo)
                    {
                        wo->render->schedule_redraw();
                    }
                }
                return;
            }
        }

        update_hover();
    }

    void handle_pointer_button(wf::input_event_signal<wlr_pointer_button_event> *ev)
    {
        if (!active || closing || !ev || !ev->event || ev->event->button != BTN_LEFT)
        {
            return;
        }

        const auto pos = wf::get_core().get_cursor_position();
        auto *wo = find_output_at(pos);
        if (!wo)
        {
            return;
        }

        if (ev->event->state == WL_POINTER_BUTTON_STATE_PRESSED)
        {
            if (auto *cc = hit_test_close(pos))
            {
                pressed_close_id = cc->view_id;
                hovered_close_id = pressed_close_id;
                ev->mode = wf::input_event_processing_mode_t::IGNORE;
                wo->render->schedule_redraw();
                return;
            }

            if (auto *card = hit_test_card(pos))
            {
                drag_view_id   = card->view_id;
                drag_active    = false;
                drag_start_pos = pos;
                drag_grab = wf::pointf_t{
                    pos.x - card->current_rect.x,
                    pos.y - card->current_rect.y,
                };
                drag_start_rect = card->current_rect;
                ev->mode = wf::input_event_processing_mode_t::IGNORE;
                return;
            }

            if (auto *slot = hit_test_workspace(pos))
            {
                ev->mode = wf::input_event_processing_mode_t::IGNORE;
                slot->output->wset()->request_workspace(slot->ws);
                if (mode == overview_mode_t::WORKSPACES)
                {
                    set_mode(overview_mode_t::WINDOWS);
                }
                return;
            }
        } else if (ev->event->state == WL_POINTER_BUTTON_STATE_RELEASED)
        {
            if (pressed_close_id != 0)
            {
                const uint32_t target = pressed_close_id;
                pressed_close_id = 0;
                ev->mode = wf::input_event_processing_mode_t::IGNORE;
                auto *cc = hit_test_close(pos);
                if (cc && cc->view && cc->view_id == target)
                {
                    cc->view->close();
                }
                wo->render->schedule_redraw();
                return;
            }

            if (drag_view_id != 0)
            {
                const uint32_t target = drag_view_id;
                const bool was_drag = drag_active;
                drag_view_id = 0;
                drag_active  = false;
                reset_drag_ws_hover();
                ev->mode = wf::input_event_processing_mode_t::IGNORE;

                auto *c = find_card(target);
                if (!c || !c->view || !c->view->is_mapped())
                {
                    update_hover();
                    return;
                }

                if (was_drag)
                {
                    finish_drop(*c, pos);
                } else
                {
                    focus_and_raise_card(c);
                }
                return;
            }
        }
    }

    void schedule_all_redraws()
    {
        for (auto& [wo, st] : outputs)
        {
            if (wo)
            {
                wo->render->schedule_redraw();
            }
        }
    }

    static std::string fold_utf8(const std::string& s)
    {
        if (s.empty())
        {
            return {};
        }
        gchar *folded = g_utf8_casefold(s.c_str(), static_cast<gssize>(s.size()));
        if (!folded)
        {
            return s;
        }
        std::string res(folded);
        g_free(folded);
        return res;
    }

    static bool contains_icase(const std::string& haystack, const std::string& needle_folded)
    {
        if (needle_folded.empty())
        {
            return true;
        }
        if (haystack.empty())
        {
            return false;
        }
        return fold_utf8(haystack).find(needle_folded) != std::string::npos;
    }

    static bool card_matches_filter(const card_t& c, const std::string& needle_folded)
    {
        if (needle_folded.empty())
        {
            return true;
        }
        return contains_icase(c.title, needle_folded) ||
               contains_icase(c.app_id, needle_folded);
    }

    void apply_filter()
    {
        if (!active || closing)
        {
            return;
        }

        const std::string needle = fold_utf8(filter_query);
        for (auto& c : cards)
        {
            c.start_rect = c.current_rect;
            c.start_alpha = c.current_alpha;
            c.anim_delay_ms = 0;

            if (mode == overview_mode_t::WINDOWS)
            {
                const bool on_current = !c.output ||
                    (c.ws == c.output->wset()->get_current_workspace());
                if (!on_current)
                {
                    c.target_alpha = 0.0f;
                } else
                {
                    c.target_alpha = card_matches_filter(c, needle) ? 1.0f : 0.22f;
                }
            }
        }

        anim_started = clock::now();
        anim_duration_ms = std::min(160, std::clamp(static_cast<int>(duration_opt), 0, 1000));

        if (mode == overview_mode_t::WINDOWS && !filter_query.empty())
        {
            auto vis = visible_cards_sorted();
            selected_card_id = vis.empty() ? 0 : vis.front()->view_id;
        } else
        {
            selected_card_id = 0;
        }

        schedule_all_redraws();
    }

    std::vector<card_t*> visible_cards_sorted()
    {
        std::vector<card_t*> vis;
        vis.reserve(cards.size());
        const bool filtering = (mode == overview_mode_t::WINDOWS && !filter_query.empty());
        const std::string needle = filtering ? fold_utf8(filter_query) : std::string{};
        for (auto& c : cards)
        {
            if (!c.view || !c.view->is_mapped())
            {
                continue;
            }
            if (filtering)
            {
                const bool on_current = !c.output ||
                    (c.ws == c.output->wset()->get_current_workspace());
                if (!on_current || !card_matches_filter(c, needle))
                {
                    continue;
                }
            } else if (c.current_alpha < 0.2f)
            {
                continue;
            }
            vis.push_back(&c);
        }
        std::sort(vis.begin(), vis.end(), [] (const card_t *a, const card_t *b)
        {
            const double ay = a->current_rect.y + a->current_rect.height * 0.5;
            const double by = b->current_rect.y + b->current_rect.height * 0.5;
            const int row_a = static_cast<int>(std::floor(ay / 64.0));
            const int row_b = static_cast<int>(std::floor(by / 64.0));
            if (row_a != row_b)
            {
                return row_a < row_b;
            }
            const double ax = a->current_rect.x + a->current_rect.width * 0.5;
            const double bx = b->current_rect.x + b->current_rect.width * 0.5;
            if (std::abs(ax - bx) > 1.0)
            {
                return ax < bx;
            }
            return a->view_id < b->view_id;
        });
        return vis;
    }

    void move_selection_tab(bool reverse)
    {
        auto vis = visible_cards_sorted();
        if (vis.empty())
        {
            selected_card_id = 0;
            return;
        }

        const uint32_t anchor = selected_card_id != 0 ? selected_card_id : hovered_card_id;
        auto it = std::find_if(vis.begin(), vis.end(),
            [anchor] (const card_t *c) { return c->view_id == anchor; });

        if (it == vis.end())
        {
            selected_card_id = reverse ? vis.back()->view_id : vis.front()->view_id;
        } else
        {
            const size_t idx = static_cast<size_t>(std::distance(vis.begin(), it));
            const size_t next_idx = reverse
                ? (idx + vis.size() - 1) % vis.size()
                : (idx + 1) % vis.size();
            selected_card_id = vis[next_idx]->view_id;
        }
        schedule_all_redraws();
    }

    void move_selection_dir(int dx, int dy)
    {
        auto vis = visible_cards_sorted();
        if (vis.empty())
        {
            selected_card_id = 0;
            return;
        }

        const uint32_t anchor = selected_card_id != 0 ? selected_card_id : hovered_card_id;
        card_t *cur = nullptr;
        for (auto *c : vis)
        {
            if (c->view_id == anchor)
            {
                cur = c;
                break;
            }
        }
        if (!cur)
        {
            selected_card_id = vis.front()->view_id;
            schedule_all_redraws();
            return;
        }

        const double cx = cur->current_rect.x + cur->current_rect.width * 0.5;
        const double cy = cur->current_rect.y + cur->current_rect.height * 0.5;

        card_t *best = nullptr;
        double best_score = 1e18;
        for (auto *cand : vis)
        {
            if (cand == cur)
            {
                continue;
            }
            const double vx = (cand->current_rect.x + cand->current_rect.width * 0.5) - cx;
            const double vy = (cand->current_rect.y + cand->current_rect.height * 0.5) - cy;
            const double primary = vx * dx + vy * dy;
            if (primary <= 1.0)
            {
                continue;
            }
            const double perp = std::abs(vx * dy + vy * dx);
            const double score = primary + 2.5 * perp;
            if (score < best_score)
            {
                best_score = score;
                best = cand;
            }
        }

        if (best)
        {
            selected_card_id = best->view_id;
            schedule_all_redraws();
        }
    }

    void focus_and_raise_card(card_t *c)
    {
        if (!c || !c->view || !c->view->is_mapped())
        {
            return;
        }
        auto target_view = c->view;
        if (c->output && c->output->wset() && c->ws != c->output->wset()->get_current_workspace())
        {
            c->output->wset()->request_workspace(c->ws);
        }
        if (target_view->minimized)
        {
            wf::get_core().default_wm->minimize_request(target_view, false);
        }
        keep_visible_id = c->view_id;
        close_overview();
        wf::get_core().default_wm->focus_raise_view(target_view);
    }

    void activate_selected_card()
    {
        const uint32_t target = selected_card_id != 0 ? selected_card_id : hovered_card_id;
        auto *c = find_card(target);
        focus_and_raise_card(c);
    }

    void close_selected_card()
    {
        const uint32_t target = selected_card_id != 0 ? selected_card_id : hovered_card_id;
        auto *c = find_card(target);
        if (!c || !c->view || !c->view->is_mapped())
        {
            return;
        }
        c->view->close();
        schedule_all_redraws();
    }

    void jump_to_workspace(int ws_index_1based)
    {
        auto *wo = find_output_at(wf::get_core().get_cursor_position());
        if (!wo && wf::get_core().seat)
        {
            wo = wf::get_core().seat->get_active_output();
        }
        if (!wo || !wo->wset())
        {
            return;
        }

        const auto grid = wo->wset()->get_workspace_grid_size();
        const int gw = std::max(1, grid.width);
        const int gh = std::max(1, grid.height);
        const int idx = ws_index_1based - 1;
        if (idx < 0 || idx >= gw * gh)
        {
            return;
        }

        const wf::point_t target_ws{idx % gw, idx / gw};
        wo->wset()->request_workspace(target_ws);
        if (mode == overview_mode_t::WORKSPACES)
        {
            set_mode(overview_mode_t::WINDOWS);
        }
        schedule_all_redraws();
    }

    void handle_keyboard_key(wf::input_event_signal<wlr_keyboard_key_event> *ev)
    {
        if (!active || closing || !ev || !ev->event ||
            ev->event->state != WL_KEYBOARD_KEY_STATE_PRESSED)
        {
            return;
        }

        // Do not steal typing or navigation keys when CrystalDrawer search bar
        // holds keyboard focus (KeyboardMode::Exclusive).
        if (is_search_bar_focused())
        {
            return;
        }

        auto *seat = wf::get_core().seat.get();
        const uint32_t mods = seat ? seat->get_keyboard_modifiers() : 0;
        const bool shift = (mods & WLR_MODIFIER_SHIFT) != 0;
        const bool ctrl  = (mods & WLR_MODIFIER_CTRL) != 0;
        const bool other_mods = (mods & (WLR_MODIFIER_ALT | WLR_MODIFIER_LOGO)) != 0;

        xkb_keysym_t sym = XKB_KEY_NoSymbol;
        if (seat)
        {
            if (auto *xkb = seat->get_xkb_state())
            {
                sym = xkb_state_key_get_one_sym(xkb, ev->event->keycode + 8);
            }
        }

        const uint32_t kc = ev->event->keycode;
        if (kc == KEY_LEFT || sym == XKB_KEY_Left)
        {
            move_selection_dir(-1, 0);
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (kc == KEY_RIGHT || sym == XKB_KEY_Right)
        {
            move_selection_dir(1, 0);
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (kc == KEY_UP || sym == XKB_KEY_Up)
        {
            move_selection_dir(0, -1);
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (kc == KEY_DOWN || sym == XKB_KEY_Down)
        {
            move_selection_dir(0, 1);
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (kc == KEY_TAB || sym == XKB_KEY_Tab || sym == XKB_KEY_ISO_Left_Tab)
        {
            move_selection_tab(shift || sym == XKB_KEY_ISO_Left_Tab);
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (kc == KEY_ENTER || kc == KEY_KPENTER ||
                   sym == XKB_KEY_Return || sym == XKB_KEY_KP_Enter)
        {
            activate_selected_card();
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (kc == KEY_DELETE || sym == XKB_KEY_Delete ||
                   (ctrl && !other_mods &&
                    (kc == KEY_W || sym == XKB_KEY_w || sym == XKB_KEY_W)))
        {
            close_selected_card();
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (kc == KEY_ESC || sym == XKB_KEY_Escape)
        {
            if (mode == overview_mode_t::WINDOWS && !filter_query.empty())
            {
                filter_query.clear();
                apply_filter();
            } else
            {
                close_overview();
            }
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (mode == overview_mode_t::WINDOWS &&
                   (kc == KEY_BACKSPACE || sym == XKB_KEY_BackSpace))
        {
            if (!filter_query.empty())
            {
                while (!filter_query.empty() &&
                       (static_cast<unsigned char>(filter_query.back()) & 0xC0) == 0x80)
                {
                    filter_query.pop_back();
                }
                if (!filter_query.empty())
                {
                    filter_query.pop_back();
                }
                apply_filter();
            }
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (!ctrl && !other_mods && !shift && filter_query.empty() &&
                   kc >= KEY_1 && kc <= KEY_9)
        {
            jump_to_workspace(static_cast<int>(kc - KEY_1) + 1);
            ev->mode = wf::input_event_processing_mode_t::IGNORE;
        } else if (mode == overview_mode_t::WINDOWS && !ctrl && !other_mods && seat)
        {
            if (auto *xkb = seat->get_xkb_state())
            {
                char utf8[32]{};
                const int len = xkb_state_key_get_utf8(xkb, kc + 8, utf8, sizeof(utf8));
                if (len > 0)
                {
                    const unsigned char b0 = static_cast<unsigned char>(utf8[0]);
                    if ((b0 >= 0x20 && b0 != 0x7F) || b0 >= 0x80)
                    {
                        filter_query.append(utf8, static_cast<size_t>(len));
                        apply_filter();
                        ev->mode = wf::input_event_processing_mode_t::IGNORE;
                    }
                }
            }
        }
    }

    void finish_drop(card_t& c, const wf::pointf_t& pos)
    {
        if (!c.view)
        {
            return;
        }

        auto *dst = find_output_at(pos);
        if (!dst)
        {
            dst = c.output;
        }
        if (!dst)
        {
            close_overview();
            return;
        }

        auto *slot = hit_test_workspace(pos);
        wf::point_t target_ws = dst->wset()->get_current_workspace();
        if (slot && slot->output == dst)
        {
            target_ws = slot->ws;
        }

        const auto src_og = c.output ? c.output->get_layout_geometry() : dst->get_layout_geometry();
        const auto dst_og = dst->get_layout_geometry();
        const auto g = c.view->get_geometry();

        double local_x = g.x - c.ws.x * src_og.width;
        double local_y = g.y - c.ws.y * src_og.height;
        local_x = std::clamp(local_x, 0.0, std::max(0.0, dst_og.width - c.win_w));
        local_y = std::clamp(local_y, 0.0, std::max(0.0, dst_og.height - c.win_h));

        const bool fullscreen = c.view->pending_fullscreen();
        const auto edges = c.view->pending_tiled_edges();

        if (dst != c.output)
        {
            wf::move_view_to_output(c.view, dst, static_cast<uint32_t>(0));
        }

        if (target_ws != dst->wset()->get_current_workspace())
        {
            dst->wset()->request_workspace(target_ws);
        }
        dst->wset()->move_to_workspace(c.view, target_ws);

        if (fullscreen)
        {
            wf::get_core().default_wm->fullscreen_request(c.view, dst, true, target_ws);
        } else if (edges)
        {
            wf::get_core().default_wm->tile_request(c.view, edges, target_ws);
        } else
        {
            c.view->set_geometry(wf::geometry_t{
                target_ws.x * dst_og.width + local_x,
                target_ws.y * dst_og.height + local_y,
                c.win_w,
                c.win_h,
            });
        }

        c.output = dst;
        c.ws     = target_ws;
        c.orig_rect = wf::geometry_t{
            dst_og.x + local_x,
            dst_og.y + local_y,
            c.win_w,
            c.win_h,
        };
        if (fullscreen || edges)
        {
            c.orig_rect = dst_og;
        }

        keep_visible_id = c.view->get_id();
        // Fokus upuszczonemu widokowi przed zamknięciem overview — jak w
        // ścieżce kliknięcia; bez tego klawiatura zostaje gdzie indziej.
        wf::get_core().seat->focus_view(c.view);
        close_overview();
    }

    // -----------------------------------------------------------------------
    // Damage
    // -----------------------------------------------------------------------

    void damage_last_boxes(output_state_t *st)
    {
        if (!st || !st->output)
        {
            return;
        }
        for (const auto& b : st->last_damage_boxes)
        {
            if (b.width > 0 && b.height > 0)
            {
                st->output->render->damage(b);
            }
        }
        st->last_damage_boxes.clear();
    }

    void push_damage(output_state_t *st, const wf::geometry_t& global_box, double pad)
    {
        if (!st || !st->output)
        {
            return;
        }
        const auto og = st->output->get_layout_geometry();
        wf::geometry_t local = localize(st->output, global_box);
        local = wf::geometry_t{local.x - pad, local.y - pad, local.width + 2 * pad, local.height + 2 * pad};
        const wf::geometry_t clipped = box_intersection(local, wf::geometry_t{0, 0, og.width, og.height});
        if (clipped.width <= 0 || clipped.height <= 0)
        {
            return;
        }
        st->output->render->damage(clipped);
        st->last_damage_boxes.push_back(clipped);
    }

    void damage_output(wf::output_t *wo)
    {
        auto it = outputs.find(wo);
        if (it == outputs.end() || !it->second || !active)
        {
            return;
        }

        auto *st = it->second.get();
        damage_last_boxes(st);
        auto *cursor_output = find_output_at(wf::get_core().get_cursor_position());
        const bool hover_here = (cursor_output == wo);

        for (const auto& s : ws_slots)
        {
            if (s.output == wo && s.current_alpha >= 0.01f)
            {
                push_damage(st, s.current_rect, 4.0);
            }
        }

        for (const auto& c : cards)
        {
            if (c.current_alpha < 0.05f || !c.view)
            {
                continue;
            }
            const auto rect = scaled_card_rect(c);
            const double card_pad = (c.lift_scale > 1.001f) ? 30.0 : 6.0;
            push_damage(st, rect, card_pad);
            push_damage(st, icon_box(c), 6.0);
            const uint32_t vid = c.view_id;
            if ((hover_here && (vid == hovered_card_id || vid == hovered_close_id || vid == pressed_close_id)) ||
                (vid != 0 && vid == selected_card_id))
            {
                push_damage(st, close_box(c), 6.0);
            }
        }

        const uint32_t title_target_id =
            (hover_here && hovered_card_id != 0) ? hovered_card_id : selected_card_id;
        if (title_target_id != 0)
        {
            for (const auto& c : cards)
            {
                if (c.view && c.view_id == title_target_id)
                {
                    const auto t = wf::geometry_t{
                        icon_box(c).x,
                        icon_box(c).y + ICON_SIZE + 4.0,
                        280,
                        28,
                    };
                    push_damage(st, t, 4.0);
                    break;
                }
            }
        }

        for (const auto& dock : dock_views_on_output(wo))
        {
            auto *surf = dock.view ? dock.view->get_wlr_surface() : nullptr;
            if (surf && pixman_region32_not_empty(&surf->input_region))
            {
                const pixman_box32_t *ext = pixman_region32_extents(&surf->input_region);
                if (ext && ext->y2 > ext->y1 && ext->x2 > ext->x1)
                {
                    push_damage(st, wf::geometry_t{
                        dock.global_box.x + ext->x1,
                        dock.global_box.y + ext->y1,
                        static_cast<double>(ext->x2 - ext->x1),
                        static_cast<double>(ext->y2 - ext->y1),
                    }, 24.0);
                }
            }
        }

        for (const auto& bar : search_bars_on_output(wo))
        {
            push_damage(st, bar.global_box, 2.0);
        }
    }

    // -----------------------------------------------------------------------
    // Texture generation & rendering (Cairo + GdkPixbuf + OpenGL)
    // -----------------------------------------------------------------------

    static std::shared_ptr<wf::texture_t> upload_rgba(int w, int h, const std::vector<uint8_t>& rgba)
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

    static std::shared_ptr<wf::texture_t> upload_cairo_surface(cairo_surface_t *surf)
    {
        if (!surf)
        {
            return nullptr;
        }
        cairo_surface_flush(surf);
        wf::owned_texture_t owned{surf};
        auto tex = owned.get_texture();
        if (tex)
        {
            tex->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);
        }
        return tex;
    }

    static std::shared_ptr<wf::texture_t> build_close_texture(float bg_r, float bg_g, float bg_b, float bg_a, float border_a)
    {
        constexpr int S = CLOSE_TEX_SIZE;
        constexpr float center = (S - 1) * 0.5f;
        constexpr float radius = 24.5f;
        constexpr float arm    = 7.2f;
        constexpr float thick  = 1.75f;
        std::vector<uint8_t> rgba(static_cast<size_t>(S) * static_cast<size_t>(S) * 4, 0);

        for (int py = 0; py < S; ++py)
        {
            for (int px = 0; px < S; ++px)
            {
                const float dx = static_cast<float>(px) - center;
                const float dy = static_cast<float>(py) - center;
                const float dist = std::hypot(dx, dy);
                const float sdist = std::hypot(dx, dy - 2.2f) - radius;
                const float shadow_a = 0.44f * std::clamp(1.0f - (sdist + 0.5f) / 5.5f, 0.0f, 1.0f);
                const float cdist = dist - radius;
                const float circle_cov = std::clamp(0.5f - cdist, 0.0f, 1.0f);
                const float border_cov = std::clamp(1.0f - std::fabs(cdist + 1.0f) / 1.3f, 0.0f, 1.0f);

                const float t1 = std::clamp((dx + dy) / (2.0f * arm), -1.0f, 1.0f);
                const float d1 = std::hypot(dx - t1 * arm, dy - t1 * arm);
                const float t2 = std::clamp((dx - dy) / (2.0f * arm), -1.0f, 1.0f);
                const float d2 = std::hypot(dx - t2 * arm, dy + t2 * arm);
                const float x_cov = std::clamp(0.5f - (std::min(d1, d2) - thick), 0.0f, 1.0f);

                float r = 0.0f, g = 0.0f, b = 0.0f, a = shadow_a;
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
        return upload_rgba(S, S, rgba);
    }

    static std::shared_ptr<wf::texture_t> build_icon_shadow_texture()
    {
        constexpr int S = 64;
        constexpr float c = (S - 1) * 0.5f;
        std::vector<uint8_t> rgba(S * S * 4, 0);
        for (int y = 0; y < S; ++y)
        {
            for (int x = 0; x < S; ++x)
            {
                const float d = std::hypot(x - c, y - c) / (S * 0.48f);
                const float t = std::clamp(1.0f - d, 0.0f, 1.0f);
                const float a = t * t * t * 0.16f;
                const size_t idx = (static_cast<size_t>(y) * S + x) * 4;
                rgba[idx + 3] = static_cast<uint8_t>(a * 255.0f);
            }
        }
        return upload_rgba(S, S, rgba);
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
        std::vector<fs::path> roots;
        if (const char *home = std::getenv("HOME"))
        {
            roots.emplace_back(fs::path(home) / ".local/share/icons");
            roots.emplace_back(fs::path(home) / ".icons");
        }
        roots.emplace_back("/usr/local/share/icons");
        roots.emplace_back("/usr/share/icons");
        static const char *const themes[] = {"Papirus", "Papirus-Dark", "Adwaita", "breeze", "hicolor"};
        static const char *const subs[] = {
            "scalable/apps", "128x128/apps", "96x96/apps", "64x64/apps", "48x48/apps",
            "scalable", "64x64", "48x48",
        };
        for (const auto& root : roots)
        {
            for (const char *t : themes)
            {
                fs::path td = root / t;
                if (!fs::exists(td, ec))
                {
                    continue;
                }
                for (const char *sub : subs)
                {
                    for (const char *ext : {".svg", ".png"})
                    {
                        fs::path cand = td / sub / (icon_name + ext);
                        if (fs::exists(cand, ec))
                        {
                            return cand.string();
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
        std::vector<std::string> names;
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
                        const char *const *tn = g_themed_icon_get_names(G_THEMED_ICON(gicon));
                        for (int i = 0; tn && tn[i]; ++i)
                        {
                            names.emplace_back(tn[i]);
                        }
                    }
                }
                break;
            }
        }
        g_list_free_full(apps, g_object_unref);
        names.push_back(app_id);
        if (needle != app_id)
        {
            names.push_back(needle);
        }
        for (const auto& n : names)
        {
            std::string found = find_icon_in_themes(n);
            if (!found.empty())
            {
                return found;
            }
        }
        return {};
    }

    static std::shared_ptr<wf::texture_t> load_pixbuf_texture(const std::string& path)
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
        const int stride = gdk_pixbuf_get_rowstride(pb);
        const guchar *px = gdk_pixbuf_get_pixels(pb);
        const bool has_a = gdk_pixbuf_get_has_alpha(pb);
        constexpr int S = ICON_TEX_SIZE;
        std::vector<uint8_t> rgba(S * S * 4, 0);
        const int ox = (S - pw) / 2;
        const int oy = (S - ph) / 2;
        for (int y = 0; y < ph; ++y)
        {
            const int dy = oy + y;
            if (dy < 0 || dy >= S)
            {
                continue;
            }
            const guchar *row = px + y * stride;
            for (int x = 0; x < pw; ++x)
            {
                const int dx = ox + x;
                if (dx < 0 || dx >= S)
                {
                    continue;
                }
                const guchar *p = row + x * n_ch;
                const uint8_t a = (has_a && n_ch >= 4) ? p[3] : 255;
                const size_t idx = (static_cast<size_t>(dy) * S + dx) * 4;
                rgba[idx + 0] = static_cast<uint8_t>((static_cast<uint16_t>(p[0]) * a) / 255);
                rgba[idx + 1] = static_cast<uint8_t>((static_cast<uint16_t>(p[1]) * a) / 255);
                rgba[idx + 2] = static_cast<uint8_t>((static_cast<uint16_t>(p[2]) * a) / 255);
                rgba[idx + 3] = a;
            }
        }
        g_object_unref(pb);
        return upload_rgba(S, S, rgba);
    }

    static std::shared_ptr<wf::texture_t> build_fallback_icon()
    {
        constexpr int S = ICON_TEX_SIZE;
        constexpr float c = (S - 1) * 0.5f;
        constexpr float half   = 36.0f;
        constexpr float corner = 11.0f;
        std::vector<uint8_t> rgba(S * S * 4, 0);
        for (int py = 0; py < S; ++py)
        {
            for (int px = 0; px < S; ++px)
            {
                const float dx = std::fabs(px - c) - (half - corner);
                const float dy = std::fabs(py - c) - (half - corner);
                const float sdf = std::hypot(std::max(dx, 0.0f), std::max(dy, 0.0f)) +
                                  std::min(std::max(dx, dy), 0.0f) - corner;
                const float cov = std::clamp(0.5f - sdf, 0.0f, 1.0f);
                const size_t idx = (static_cast<size_t>(py) * S + px) * 4;
                const float a = 0.92f * cov;
                rgba[idx + 0] = static_cast<uint8_t>(0.22f * a * 255.0f);
                rgba[idx + 1] = static_cast<uint8_t>(0.25f * a * 255.0f);
                rgba[idx + 2] = static_cast<uint8_t>(0.32f * a * 255.0f);
                rgba[idx + 3] = static_cast<uint8_t>(a * 255.0f);
            }
        }
        return upload_rgba(S, S, rgba);
    }

    void ensure_base_textures()
    {
        if (!close_tex_normal)
        {
            close_tex_normal  = build_close_texture(0.11f, 0.11f, 0.14f, 0.94f, 0.28f);
            close_tex_hover   = build_close_texture(0.88f, 0.11f, 0.14f, 0.97f, 0.45f);
            close_tex_pressed = build_close_texture(0.68f, 0.08f, 0.11f, 0.99f, 0.35f);
        }
        if (!fallback_icon_tex)
        {
            fallback_icon_tex = build_fallback_icon();
        }
        if (!icon_shadow_tex)
        {
            icon_shadow_tex = build_icon_shadow_texture();
        }
    }

    std::shared_ptr<wf::texture_t> ensure_app_icon(const std::string& app_id)
    {
        ensure_base_textures();
        if (app_id.empty())
        {
            return fallback_icon_tex;
        }
        if (auto it = app_icon_textures.find(app_id); it != app_icon_textures.end())
        {
            app_icon_lru.splice(app_icon_lru.begin(), app_icon_lru, it->second);
            return it->second->second ? it->second->second : fallback_icon_tex;
        }
        auto tex = load_pixbuf_texture(resolve_app_icon_path(app_id));
        while (app_icon_textures.size() >= MAX_APP_ICON_TEXTURES && !app_icon_lru.empty())
        {
            auto victim = app_icon_lru.back();
            app_icon_textures.erase(victim.first);
            app_icon_lru.pop_back();
        }
        app_icon_lru.emplace_front(app_id, tex);
        app_icon_textures.emplace(app_id, app_icon_lru.begin());
        return tex ? tex : fallback_icon_tex;
    }

    static std::shared_ptr<wf::texture_t> render_pill_text(const std::string& text, int max_w, int& out_w, int& out_h,
        bool dark_bg)
    {
        cairo_surface_t *tmp = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, 1, 1);
        cairo_t *cr_tmp = cairo_create(tmp);
        PangoLayout *layout = pango_cairo_create_layout(cr_tmp);
        PangoFontDescription *desc = pango_font_description_from_string("Sans Bold 10");
        pango_layout_set_font_description(layout, desc);
        pango_layout_set_ellipsize(layout, PANGO_ELLIPSIZE_END);
        pango_layout_set_width(layout, (max_w - 24) * PANGO_SCALE);
        pango_layout_set_text(layout, text.c_str(), -1);
        int tw = 0, th = 0;
        pango_layout_get_pixel_size(layout, &tw, &th);
        g_object_unref(layout);
        cairo_destroy(cr_tmp);
        cairo_surface_destroy(tmp);

        out_w = std::min(max_w, tw + 24);
        out_h = th + 12;

        cairo_surface_t *surf = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, out_w, out_h);
        cairo_t *cr = cairo_create(surf);
        const double r = out_h * 0.5;
        cairo_new_sub_path(cr);
        cairo_arc(cr, out_w - r, r, r - 0.5, -M_PI * 0.5, M_PI * 0.5);
        cairo_arc(cr, r, r, r - 0.5, M_PI * 0.5, M_PI * 1.5);
        cairo_close_path(cr);
        if (dark_bg)
        {
            cairo_set_source_rgba(cr, 0.08, 0.09, 0.12, 0.88);
            cairo_fill_preserve(cr);
            cairo_set_source_rgba(cr, 1.0, 1.0, 1.0, 0.18);
            cairo_set_line_width(cr, 1.0);
            cairo_stroke(cr);
        } else
        {
            cairo_set_source_rgba(cr, 1.0, 1.0, 1.0, 0.16);
            cairo_fill(cr);
        }

        PangoLayout *l2 = pango_cairo_create_layout(cr);
        pango_layout_set_font_description(l2, desc);
        pango_layout_set_ellipsize(l2, PANGO_ELLIPSIZE_END);
        pango_layout_set_width(l2, (out_w - 20) * PANGO_SCALE);
        pango_layout_set_text(l2, text.c_str(), -1);
        cairo_set_source_rgba(cr, 0.96, 0.97, 1.0, 0.96);
        cairo_move_to(cr, (out_w - std::min(tw, out_w - 20)) * 0.5, (out_h - th) * 0.5);
        pango_cairo_show_layout(cr, l2);

        g_object_unref(l2);
        pango_font_description_free(desc);
        cairo_destroy(cr);

        auto tex = upload_cairo_surface(surf);
        cairo_surface_destroy(surf);
        return tex;
    }

    const title_tex_t& ensure_title_tex(const std::string& title)
    {
        if (cached_title.tex && cached_title.text == title)
        {
            return cached_title;
        }
        cached_title.tex.reset();
        cached_title.text = title;
        if (!title.empty())
        {
            cached_title.tex = render_pill_text(title, 260, cached_title.w, cached_title.h, true);
        }
        return cached_title;
    }

    const title_tex_t& ensure_filter_tex(const std::string& query)
    {
        const std::string label = "Filtr: " + query;
        if (cached_filter.tex && cached_filter.text == label)
        {
            return cached_filter;
        }
        cached_filter.tex.reset();
        cached_filter.text = label;
        if (!query.empty())
        {
            cached_filter.tex = render_pill_text(label, 420, cached_filter.w, cached_filter.h, true);
        }
        return cached_filter;
    }

    void reload_workspace_names()
    {
        std::vector<std::string> next;
        const char *xdg = std::getenv("XDG_CONFIG_HOME");
        const char *home = std::getenv("HOME");
        std::string path;
        if (xdg && xdg[0] == '/')
        {
            path = std::string(xdg) + "/crystalde/config.toml";
        } else if (home)
        {
            path = std::string(home) + "/.config/crystalde/config.toml";
        }
        if (!path.empty())
        {
            std::ifstream in(path);
            if (in.is_open())
            {
                std::string line;
                bool in_wm = false;
                bool collecting_array = false;
                std::string arr_buf;
                while (std::getline(in, line))
                {
                    auto pos = line.find_first_not_of(" \t\r");
                    if (pos == std::string::npos) continue;
                    std::string trimmed = line.substr(pos);
                    if (trimmed[0] == '#') continue;
                    if (trimmed[0] == '[')
                    {
                        in_wm = (trimmed.rfind("[wm]", 0) == 0);
                        collecting_array = false;
                        continue;
                    }
                    if (!in_wm) continue;
                    if (!collecting_array && trimmed.rfind("workspace_names", 0) == 0)
                    {
                        auto eq = trimmed.find('=');
                        if (eq != std::string::npos)
                        {
                            arr_buf = trimmed.substr(eq + 1);
                            collecting_array = (arr_buf.find(']') == std::string::npos);
                            if (!collecting_array) break;
                        }
                    } else if (collecting_array)
                    {
                        arr_buf += " " + trimmed;
                        if (trimmed.find(']') != std::string::npos)
                        {
                            collecting_array = false;
                            break;
                        }
                    }
                }
                size_t cur = 0;
                while ((cur = arr_buf.find('"', cur)) != std::string::npos)
                {
                    size_t end = arr_buf.find('"', cur + 1);
                    if (end == std::string::npos) break;
                    std::string item = arr_buf.substr(cur + 1, end - cur - 1);
                    if (!item.empty()) next.push_back(item);
                    cur = end + 1;
                }
            }
        }
        if (next != ws_names)
        {
            ws_names = std::move(next);
            ws_label_textures.clear();
        }
    }

    const ws_label_tex_t& ensure_ws_label(int num, int count)
    {
        const std::pair<int, int> key{num, count};
        auto it = ws_label_textures.find(key);
        if (it != ws_label_textures.end())
        {
            return it->second;
        }
        ws_label_tex_t lbl;
        std::string text;
        if (num >= 1 && static_cast<size_t>(num - 1) < ws_names.size() && !ws_names[num - 1].empty())
        {
            text = std::to_string(num) + ": " + ws_names[num - 1];
        } else
        {
            text = "Pulpit " + std::to_string(num);
        }
        if (count > 0)
        {
            text += " (" + std::to_string(count) + ")";
        }
        lbl.tex = render_pill_text(text, 180, lbl.w, lbl.h, false);
        auto [inserted, _] = ws_label_textures.emplace(key, lbl);
        return inserted->second;
    }

    void destroy_all_textures()
    {
        close_tex_normal.reset();
        close_tex_hover.reset();
        close_tex_pressed.reset();
        fallback_icon_tex.reset();
        icon_shadow_tex.reset();
        app_icon_textures.clear();
        app_icon_lru.clear();
        cached_title.tex.reset();
        cached_filter.tex.reset();
        cached_card_border.tex.reset();
        cached_card_shadow.tex.reset();
        ws_label_textures.clear();
    }

    std::shared_ptr<wf::texture_t> ensure_card_border_tex(int w, int h)
    {
        if (w <= 4 || h <= 4)
        {
            return nullptr;
        }
        if (cached_card_border.tex && cached_card_border.w == w && cached_card_border.h == h)
        {
            return cached_card_border.tex;
        }
        cached_card_border.tex.reset();
        cached_card_shadow.tex.reset();
        cached_card_border.w = w;
        cached_card_border.h = h;

        constexpr int pad = 6;
        const int sw = w + 2 * pad;
        const int sh = h + 2 * pad;
        cairo_surface_t *surf = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, sw, sh);
        cairo_t *cr = cairo_create(surf);

        const double x  = pad + 0.5;
        const double y  = pad + 0.5;
        const double rw = w - 1.0;
        const double rh = h - 1.0;
        const double r  = std::min({12.0, rw * 0.25, rh * 0.25});

        auto rounded_path = [&] (double px, double py, double pw, double ph, double rad)
        {
            cairo_new_sub_path(cr);
            cairo_arc(cr, px + pw - rad, py + rad, rad, -M_PI * 0.5, 0.0);
            cairo_arc(cr, px + pw - rad, py + ph - rad, rad, 0.0, M_PI * 0.5);
            cairo_arc(cr, px + rad, py + ph - rad, rad, M_PI * 0.5, M_PI);
            cairo_arc(cr, px + rad, py + rad, rad, M_PI, M_PI * 1.5);
            cairo_close_path(cr);
        };

        rounded_path(x - 1.5, y - 1.5, rw + 3.0, rh + 3.0, r + 1.5);
        cairo_set_source_rgba(cr, 0.45, 0.72, 1.0, 0.22);
        cairo_set_line_width(cr, 4.0);
        cairo_stroke(cr);

        rounded_path(x, y, rw, rh, r);
        cairo_set_source_rgba(cr, 1.0, 1.0, 1.0, 0.48);
        cairo_set_line_width(cr, 1.5);
        cairo_stroke(cr);

        cairo_destroy(cr);
        cached_card_border.tex = upload_cairo_surface(surf);
        cairo_surface_destroy(surf);
        return cached_card_border.tex;
    }

    static constexpr int CARD_SHADOW_PAD = 24;

    std::shared_ptr<wf::texture_t> ensure_card_shadow_tex(int w, int h)
    {
        if (w <= 4 || h <= 4)
        {
            return nullptr;
        }
        if (cached_card_shadow.tex && cached_card_shadow.w == w && cached_card_shadow.h == h)
        {
            return cached_card_shadow.tex;
        }
        cached_card_shadow.tex.reset();
        cached_card_shadow.w = w;
        cached_card_shadow.h = h;

        constexpr int pad = CARD_SHADOW_PAD;
        const int sw = w + 2 * pad;
        const int sh = h + 2 * pad;
        cairo_surface_t *surf = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, sw, sh);
        cairo_t *cr = cairo_create(surf);

        auto rounded_path = [&] (double px, double py, double pw, double ph, double rad)
        {
            cairo_new_sub_path(cr);
            cairo_arc(cr, px + pw - rad, py + rad, rad, -M_PI * 0.5, 0.0);
            cairo_arc(cr, px + pw - rad, py + ph - rad, rad, 0.0, M_PI * 0.5);
            cairo_arc(cr, px + rad, py + ph - rad, rad, M_PI * 0.5, M_PI);
            cairo_arc(cr, px + rad, py + rad, rad, M_PI, M_PI * 1.5);
            cairo_close_path(cr);
        };

        const double base_r = std::min({12.0, w * 0.25, h * 0.25});
        constexpr int steps = 7;
        for (int i = 0; i < steps; ++i)
        {
            const double t = static_cast<double>(i) / static_cast<double>(steps - 1);
            const double expand = 2.0 + t * 16.0;
            const double y_off  = 4.0 + t * 4.0;
            const double alpha  = 0.095 * (1.0 - t * 0.82);
            rounded_path(
                pad - expand,
                pad - expand + y_off,
                w + 2.0 * expand,
                h + 2.0 * expand,
                base_r + expand * 0.6);
            cairo_set_source_rgba(cr, 0.0, 0.0, 0.0, alpha);
            cairo_fill(cr);
        }

        cairo_destroy(cr);
        cached_card_shadow.tex = upload_cairo_surface(surf);
        cairo_surface_destroy(surf);
        return cached_card_shadow.tex;
    }

    static void render_rounded_border(
        wf::render_pass_t& pass,
        const wf::render_target_t& fb,
        const wf::geometry_t& r,
        const glm::vec4& color,
        float thickness)
    {
        const wf::color_t c{color};
        auto draw_bar = [&](wf::geometry_t rect)
        {
            if (rect.width > 0.0 && rect.height > 0.0)
            {
                pass.add_rect(c, fb, rect, wf::regionf_t{rect});
            }
        };
        draw_bar(wf::geometry_t{r.x, r.y, r.width, thickness});
        draw_bar(wf::geometry_t{r.x, r.y + r.height - thickness, r.width, thickness});
        draw_bar(wf::geometry_t{r.x, r.y, thickness, r.height});
        draw_bar(wf::geometry_t{r.x + r.width - thickness, r.y, thickness, r.height});
    }

    static void render_snapshot(wf::render_pass_t& pass,
        const std::shared_ptr<wf::texture_t>& tex,
        const wf::render_target_t& fb, const wf::geometry_t& dst,
        const wf::geometry_t& clip, float alpha)
    {
        if (!tex)
        {
            return;
        }
        const auto vis = box_intersection(dst, clip);
        if (vis.width < 1 || vis.height < 1)
        {
            return;
        }
        tex->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);
        pass.add_texture(tex, fb, dst, wf::regionf_t{vis}, alpha);
    }

    void draw_card(wf::output_t *wo, const card_t& c, wf::render_pass_t& pass,
        const wf::render_target_t& fb, bool hover_allowed, const wf::geometry_t& clip)
    {
        if (!c.view || !c.view->is_mapped() || c.current_alpha < 0.02f)
        {
            return;
        }

        const auto visual_rect = scaled_card_rect(c);
        const auto local = localize(wo, visual_rect);
        if (!box_intersects(local, clip))
        {
            return;
        }

        const uint32_t vid = c.view_id;
        const bool is_hovered = hover_allowed && !(drag_active && vid == drag_view_id) &&
            (vid == hovered_card_id || vid == hovered_close_id || vid == pressed_close_id);
        const bool is_selected = (selected_card_id != 0 && vid == selected_card_id) &&
            !(drag_active && vid == drag_view_id);
        const bool show_highlight = is_hovered || is_selected;

        if (c.lift_scale > 1.001f)
        {
            const int sw = static_cast<int>(std::round(visual_rect.width));
            const int sh = static_cast<int>(std::round(visual_rect.height));
            if (auto stex = ensure_card_shadow_tex(sw, sh))
            {
                const float lift_t = std::clamp((c.lift_scale - 1.0f) / 0.04f, 0.0f, 1.0f);
                constexpr double pad = static_cast<double>(CARD_SHADOW_PAD);
                const wf::geometry_t sgeom{
                    local.x - pad,
                    local.y - pad,
                    local.width + 2.0 * pad,
                    local.height + 2.0 * pad,
                };
                if (box_intersects(sgeom, clip))
                {
                    const auto svis = box_intersection(sgeom, clip);
                    pass.add_texture(stex, fb, sgeom, wf::regionf_t{svis}, lift_t * c.current_alpha);
                }
            }
        }

        if (c.snap && c.snap->snapshot)
        {
            render_snapshot(pass, c.snap->snapshot, fb, local, clip, c.current_alpha);
        } else
        {
            const auto vis = box_intersection(local, clip);
            if (vis.width >= 1 && vis.height >= 1)
            {
                pass.add_rect(wf::color_t{glm::vec4(0.11f, 0.13f, 0.17f, 0.84f * c.current_alpha)},
                    fb, vis, wf::regionf_t{vis});
                if (!show_highlight && box_within(local, clip) &&
                    local.width >= 4.0 && local.height >= 4.0)
                {
                    render_rounded_border(pass, fb, local,
                        glm::vec4(1.0f, 1.0f, 1.0f, 0.14f * c.current_alpha), 1.0f);
                }
                const double ph_sz = std::clamp(
                    std::min(local.width, local.height) * 0.28, 32.0, 72.0);
                const wf::geometry_t ph_geom{
                    local.x + (local.width - ph_sz) * 0.5,
                    local.y + (local.height - ph_sz) * 0.5,
                    ph_sz,
                    ph_sz,
                };
                if (auto ph_icon = ensure_app_icon(c.app_id); ph_icon && box_within(ph_geom, clip))
                {
                    pass.add_texture(ph_icon, fb, ph_geom, wf::regionf_t{ph_geom}, 0.92f * c.current_alpha);
                }
            }
        }

        if (show_highlight)
        {
            const int bw = static_cast<int>(std::round(c.current_rect.width));
            const int bh = static_cast<int>(std::round(c.current_rect.height));
            if (auto btex = ensure_card_border_tex(bw, bh))
            {
                constexpr double pad = 6.0;
                wf::geometry_t bgeom{
                    local.x - pad,
                    local.y - pad,
                    local.width + 2.0 * pad,
                    local.height + 2.0 * pad,
                };
                if (box_within(bgeom, clip))
                {
                    pass.add_texture(btex, fb, bgeom, wf::regionf_t{bgeom}, 1.0f);
                }
            }
        }

        const auto icon_global = icon_box(c);
        const auto icon_geom   = localize(wo, icon_global);
        if (icon_shadow_tex)
        {
            wf::geometry_t sh{icon_geom.x - 4, icon_geom.y - 2, icon_geom.width + 8, icon_geom.height + 8};
            if (box_within(sh, clip))
            {
                pass.add_texture(icon_shadow_tex, fb, sh, wf::regionf_t{sh}, 1.0f);
            }
        }
        if (auto icon_tex = ensure_app_icon(c.app_id); icon_tex && box_within(icon_geom, clip))
        {
            pass.add_texture(icon_tex, fb, icon_geom, wf::regionf_t{icon_geom}, 1.0f);
        }

        if (is_hovered)
        {
            auto cb = localize(wo, close_box(c));
            auto ctex = close_tex_normal;
            if (vid == pressed_close_id)
            {
                ctex = close_tex_pressed;
                cb.x += 1; cb.y += 1; cb.width -= 2; cb.height -= 2;
            } else if (vid == hovered_close_id)
            {
                ctex = close_tex_hover;
                cb.x -= 1; cb.y -= 1; cb.width += 2; cb.height += 2;
            }
            if (ctex && box_within(cb, clip))
            {
                pass.add_texture(ctex, fb, cb, wf::regionf_t{cb}, 1.0f);
            }
        }
    }

    void render_overlay(wf::output_t *wo)
    {
        auto it = outputs.find(wo);
        if (it == outputs.end() || !it->second || !active)
        {
            return;
        }
        auto *pass = wo->render->get_current_pass();
        if (!pass)
        {
            return;
        }

        ensure_base_textures();
        const auto og = wo->get_layout_geometry();
        auto fb = pass->get_target().translated(-wf::origin(og));
        auto *cursor_output = find_output_at(wf::get_core().get_cursor_position());
        const bool hover_here = (cursor_output == wo);
        const auto clip = content_clip(wo);

        // Workspace frames of this output.
        const auto grid = wo->wset()->get_workspace_grid_size();
        for (const auto& slot : ws_slots)
        {
            if (slot.output != wo || slot.current_alpha < 0.01f)
            {
                continue;
            }
            const bool is_hovered = box_contains(slot.rect, wf::get_core().get_cursor_position());
            glm::vec4 border = slot.is_current
                ? glm::vec4(0.45f, 0.72f, 1.0f, 0.90f)
                : (is_hovered ? glm::vec4(1.0f, 1.0f, 1.0f, 0.65f) : glm::vec4(1.0f, 1.0f, 1.0f, 0.22f));
            border.a *= slot.current_alpha;
            const auto sr = localize(wo, slot.current_rect);
            render_rounded_border(*pass, fb, sr, border, slot.is_current ? 2.5f : 1.5f);

            const int num = slot.ws.y * std::max(1, grid.width) + slot.ws.x + 1;
            int win_count = 0;
            for (const auto& c : cards)
            {
                if (c.view && c.view->is_mapped() && c.output == slot.output && c.ws == slot.ws)
                {
                    ++win_count;
                }
            }
            const auto& lbl = ensure_ws_label(num, win_count);
            if (lbl.tex)
            {
                const double lx = sr.x + (sr.width - lbl.w) * 0.5;
                const double ly = sr.y + sr.height - lbl.h - 6.0;
                const wf::geometry_t lgeom{lx, ly, static_cast<double>(lbl.w), static_cast<double>(lbl.h)};
                pass->add_texture(lbl.tex, fb, lgeom, wf::regionf_t{lgeom}, slot.current_alpha);
            }
        }

        // Cards visible on this output. The dragged card is painted on top.
        const uint32_t dragged_id = drag_active ? drag_view_id : 0;
        const card_t *hovered_card = nullptr;
        const card_t *selected_card = nullptr;

        for (const auto& c : cards)
        {
            if (!c.view || !c.view->is_mapped())
            {
                continue;
            }
            if (dragged_id != 0 && c.view_id == dragged_id)
            {
                continue;
            }
            draw_card(wo, c, *pass, fb, hover_here, clip);
            if (hover_here && c.view_id == hovered_card_id)
            {
                hovered_card = &c;
            }
            if (selected_card_id != 0 && c.view_id == selected_card_id)
            {
                selected_card = &c;
            }
        }

        if (dragged_id != 0)
        {
            for (const auto& c : cards)
            {
                if (c.view && c.view->is_mapped() && c.view_id == dragged_id)
                {
                    draw_card(wo, c, *pass, fb, hover_here, clip);
                    break;
                }
            }
        }

        const card_t *title_card = nullptr;
        if (hover_here && hovered_card && !drag_active &&
            box_contains(hovered_card->current_rect, wf::get_core().get_cursor_position()))
        {
            title_card = hovered_card;
        } else if (selected_card && !drag_active && selected_card->current_alpha >= 0.2f &&
                   selected_card->output == wo)
        {
            title_card = selected_card;
        }

        if (title_card && title_card->view)
        {
            const std::string& title = title_card->title;
            const auto& ttex = ensure_title_tex(title);
            if (ttex.tex)
            {
                const auto icon_geom = localize(wo, icon_box(*title_card));
                double tx = icon_geom.x + (icon_geom.width - ttex.w) * 0.5;
                double ty = icon_geom.y + icon_geom.height + 4.0;
                tx = std::clamp(tx, clip.x + 8.0, std::max(clip.x + 8.0, clip.x + clip.width - ttex.w - 8.0));
                ty = std::clamp(ty, clip.y + 8.0, std::max(clip.y + 8.0, clip.y + clip.height - ttex.h - 8.0));
                const wf::geometry_t pill{tx, ty, static_cast<double>(ttex.w), static_cast<double>(ttex.h)};
                if (box_within(pill, clip))
                {
                    pass->add_texture(ttex.tex, fb, pill, wf::regionf_t{pill}, 1.0f);
                }
            }
        }

        if (mode == overview_mode_t::WINDOWS && !filter_query.empty())
        {
            const auto& ftex = ensure_filter_tex(filter_query);
            if (ftex.tex)
            {
                double fy = clip.y + 14.0;
                for (const auto& bar : search_bars_on_output(wo))
                {
                    const double bar_bottom = (bar.global_box.y - og.y) + bar.global_box.height;
                    if (bar_bottom > fy && bar_bottom < og.height * 0.4)
                    {
                        fy = bar_bottom + 10.0;
                    }
                }
                double fx = clip.x + (clip.width - ftex.w) * 0.5;
                fx = std::clamp(fx, clip.x + 8.0, std::max(clip.x + 8.0, clip.x + clip.width - ftex.w - 8.0));
                fy = std::clamp(fy, clip.y + 8.0, std::max(clip.y + 8.0, clip.y + clip.height - ftex.h - 8.0));
                const wf::geometry_t pill{fx, fy, static_cast<double>(ftex.w), static_cast<double>(ftex.h)};
                if (box_within(pill, clip))
                {
                    pass->add_texture(ftex.tex, fb, pill, wf::regionf_t{pill}, 1.0f);
                }
            }
        }

        // Re-draw CrystalDock (including tooltips) and CrystalDrawer above the
        // overview so cards are never clipped and the dock/search bar stay visible.
        auto reblit_views = [&] (const std::vector<search_bar_entry_t>& views)
        {
            for (const auto& bar : views)
            {
                wf::dimensionsf_t logical{0, 0};
                auto tex = bar.node->to_texture(&logical);
                if (!tex || logical.width < 24.0 || logical.height < 24.0)
                {
                    continue;
                }

                const wf::geometry_t dst{
                    bar.global_box.x - og.x,
                    bar.global_box.y - og.y,
                    logical.width,
                    logical.height,
                };
                if (!box_intersects(dst, wf::geometry_t{0, 0, og.width, og.height}))
                {
                    continue;
                }
                tex->set_filter_mode(WLR_SCALE_FILTER_BILINEAR);
                pass->add_texture(tex, fb, dst, wf::regionf_t{dst}, 1.0f);
            }
        };
        reblit_views(dock_views_on_output(wo));
        reblit_views(search_bars_on_output(wo));
    }
};
} // namespace

DECLARE_WAYFIRE_PLUGIN(crystal_overview_t)
