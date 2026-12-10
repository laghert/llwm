#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <linux/input-event-codes.h>

#include <wayfire/bindings-repository.hpp>
#include <wayfire/core.hpp>
#include <wayfire/nonstd/wlroots-full.hpp>
#include <wayfire/option-wrapper.hpp>
#include <wayfire/output-layout.hpp>
#include <wayfire/output.hpp>
#include <wayfire/plugin.hpp>
#include <wayfire/plugins/common/shared-core-data.hpp>
#include <wayfire/plugins/ipc/ipc-helpers.hpp>
#include <wayfire/plugins/ipc/ipc-method-repository.hpp>
#include <wayfire/seat.hpp>
#include <wayfire/signal-definitions.hpp>
#include <wayfire/toplevel-view.hpp>
#include <wayfire/toplevel.hpp>
#include <wayfire/txn/transaction-manager.hpp>
#include <wayfire/workarea.hpp>
#include <wayfire/workspace-set.hpp>

namespace
{
enum class tile_layout_t
{
    FLOATING,
    MASTER_STACK,
    COLUMNS,
    BSP,
};

static const char *layout_to_string(tile_layout_t m)
{
    switch (m)
    {
      case tile_layout_t::FLOATING: return "floating";
      case tile_layout_t::MASTER_STACK: return "master_stack";
      case tile_layout_t::COLUMNS: return "columns";
      case tile_layout_t::BSP: return "bsp";
    }
    return "floating";
}

static tile_layout_t layout_from_string(const std::string& s)
{
    if (s == "master_stack" || s == "master") return tile_layout_t::MASTER_STACK;
    if (s == "columns" || s == "cols") return tile_layout_t::COLUMNS;
    if (s == "bsp" || s == "spiral") return tile_layout_t::BSP;
    return tile_layout_t::FLOATING;
}

class crystal_tile_t : public wf::plugin_interface_t
{
    struct ws_key_t
    {
        wf::output_t *output = nullptr;
        int x = 0;
        int y = 0;
        bool operator<(const ws_key_t& o) const
        {
            if (output != o.output) return output < o.output;
            if (x != o.x) return x < o.x;
            return y < o.y;
        }
    };

    struct ws_state_t
    {
        tile_layout_t mode = tile_layout_t::FLOATING;
        float master_ratio = 0.55f;
    };

    wf::option_wrapper_t<std::string> default_layout_opt{"crystal-tile/default_layout"};
    wf::option_wrapper_t<int> inner_gaps_opt{"crystal-tile/inner_gaps"};
    wf::option_wrapper_t<int> outer_gaps_opt{"crystal-tile/outer_gaps"};
    wf::option_wrapper_t<double> master_ratio_opt{"crystal-tile/master_ratio"};
    wf::option_wrapper_t<wf::activatorbinding_t> cycle_binding{"crystal-tile/cycle_layout"};
    wf::option_wrapper_t<wf::activatorbinding_t> float_binding{"crystal-tile/toggle_floating"};
    wf::option_wrapper_t<wf::activatorbinding_t> grow_binding{"crystal-tile/grow_master"};
    wf::option_wrapper_t<wf::activatorbinding_t> shrink_binding{"crystal-tile/shrink_master"};

    wf::shared_data::ref_ptr_t<wf::ipc::method_repository_t> ipc_repo;
    std::map<ws_key_t, ws_state_t> ws_states;
    std::set<uint32_t> floating_views;

    bool dragging_split = false;
    wf::output_t *drag_output = nullptr;
    wf::point_t drag_ws{0, 0};

    ws_state_t& get_ws_state(wf::output_t *wo, wf::point_t ws)
    {
        ws_key_t k{wo, ws.x, ws.y};
        auto it = ws_states.find(k);
        if (it == ws_states.end())
        {
            ws_state_t st;
            st.mode = layout_from_string(default_layout_opt);
            st.master_ratio = std::clamp(static_cast<float>(master_ratio_opt), 0.25f, 0.80f);
            it = ws_states.emplace(k, st).first;
        }
        return it->second;
    }

    static bool is_tileable(const wayfire_toplevel_view& tv)
    {
        if (!tv || !tv->is_mapped() || tv->role != wf::VIEW_ROLE_TOPLEVEL)
        {
            return false;
        }
        if (tv->minimized || tv->sticky || tv->pending_fullscreen() || tv->parent)
        {
            return false;
        }
        const auto min_sz = tv->toplevel()->get_min_size();
        const auto max_sz = tv->toplevel()->get_max_size();
        if (min_sz.width > 0 && min_sz.height > 0 && min_sz == max_sz)
        {
            return false;
        }
        return true;
    }

    std::vector<wayfire_toplevel_view> collect_views(wf::output_t *wo, wf::point_t ws) const
    {
        std::vector<wayfire_toplevel_view> out;
        if (!wo)
        {
            return out;
        }
        const auto all = wo->wset()->get_views(wf::WSET_SORT_STACKING);
        for (const auto& tv : all)
        {
            if (!is_tileable(tv))
            {
                continue;
            }
            if (floating_views.count(tv->get_id()) > 0)
            {
                continue;
            }
            if (wo->wset()->get_view_main_workspace(tv) == ws)
            {
                out.push_back(tv);
            }
        }
        return out;
    }

    static void apply_tile_rect(const wayfire_toplevel_view& tv, wf::geometry_t rect, uint32_t edges)
    {
        tv->toplevel()->pending().tiled_edges = edges;
        tv->set_geometry(rect);
    }

    static void apply_bsp_rect(const std::vector<wayfire_toplevel_view>& list, size_t idx,
        wf::geometry_t area, double inner, float split_ratio, bool split_horiz)
    {
        if (idx >= list.size() || area.width < 40.0 || area.height < 40.0)
        {
            return;
        }
        if (idx + 1 == list.size())
        {
            apply_tile_rect(list[idx], area, wf::TILED_EDGES_ALL);
            return;
        }

        wf::geometry_t first = area;
        wf::geometry_t rest = area;
        const float r = std::clamp(split_ratio, 0.25f, 0.80f);
        if (split_horiz)
        {
            const double w1 = std::max(80.0, std::round((area.width - inner) * r));
            first.width = w1;
            rest.x = area.x + w1 + inner;
            rest.width = std::max(80.0, area.width - w1 - inner);
        } else
        {
            const double h1 = std::max(80.0, std::round((area.height - inner) * r));
            first.height = h1;
            rest.y = area.y + h1 + inner;
            rest.height = std::max(80.0, area.height - h1 - inner);
        }

        apply_tile_rect(list[idx], first, wf::TILED_EDGES_ALL);
        apply_bsp_rect(list, idx + 1, rest, inner, 0.5f, !split_horiz);
    }

    void retile(wf::output_t *wo, wf::point_t ws)
    {
        if (!wo)
        {
            return;
        }
        const auto& st = get_ws_state(wo, ws);
        if (st.mode == tile_layout_t::FLOATING)
        {
            return;
        }
        auto list = collect_views(wo, ws);
        if (list.empty())
        {
            return;
        }

        const double outer = static_cast<double>(std::clamp(static_cast<int>(outer_gaps_opt), 0, 64));
        const double inner = static_cast<double>(std::clamp(static_cast<int>(inner_gaps_opt), 0, 48));
        wf::geometry_t wa = wo->workarea->get_workarea();
        wa.x += outer;
        wa.y += outer;
        wa.width = std::max(160.0, wa.width - 2.0 * outer);
        wa.height = std::max(160.0, wa.height - 2.0 * outer);

        if (list.size() == 1)
        {
            apply_tile_rect(list[0], wa, wf::TILED_EDGES_ALL);
            return;
        }

        if (st.mode == tile_layout_t::MASTER_STACK)
        {
            const double master_w = std::max(160.0,
                std::round((wa.width - inner) * st.master_ratio));
            const double stack_x = wa.x + master_w + inner;
            const double stack_w = std::max(120.0, wa.width - master_w - inner);

            apply_tile_rect(list[0], wf::geometry_t{wa.x, wa.y, master_w, wa.height}, wf::TILED_EDGES_ALL);

            const int n_stack = static_cast<int>(list.size() - 1);
            const double total_gaps = inner * (n_stack - 1);
            const double cell_h = std::max(80.0, std::floor((wa.height - total_gaps) / n_stack));
            double cur_y = wa.y;
            for (size_t i = 1; i < list.size(); ++i)
            {
                const double h = (i + 1 == list.size()) ? std::max(80.0, wa.y + wa.height - cur_y) : cell_h;
                apply_tile_rect(list[i], wf::geometry_t{stack_x, cur_y, stack_w, h}, wf::TILED_EDGES_ALL);
                cur_y += h + inner;
            }
        } else if (st.mode == tile_layout_t::COLUMNS)
        {
            const int n = static_cast<int>(list.size());
            const double total_gaps = inner * (n - 1);
            const double cell_w = std::max(100.0, std::floor((wa.width - total_gaps) / n));
            double cur_x = wa.x;
            for (size_t i = 0; i < list.size(); ++i)
            {
                const double w = (i + 1 == list.size()) ? std::max(100.0, wa.x + wa.width - cur_x) : cell_w;
                apply_tile_rect(list[i], wf::geometry_t{cur_x, wa.y, w, wa.height}, wf::TILED_EDGES_ALL);
                cur_x += w + inner;
            }
        } else if (st.mode == tile_layout_t::BSP)
        {
            apply_bsp_rect(list, 0, wa, inner, st.master_ratio, true);
        }
    }

    void retile_active_output()
    {
        auto *wo = wf::get_core().seat->get_active_output();
        if (wo)
        {
            retile(wo, wo->wset()->get_current_workspace());
        }
    }

    wf::signal::connection_t<wf::view_mapped_signal> on_mapped =
        [this] (wf::view_mapped_signal *ev)
    {
        if (auto tv = wf::toplevel_cast(ev->view))
        {
            if (auto *wo = tv->get_output())
            {
                retile(wo, wo->wset()->get_view_main_workspace(tv));
            }
        }
    };

    wf::signal::connection_t<wf::view_unmapped_signal> on_unmapped =
        [this] (wf::view_unmapped_signal *ev)
    {
        if (ev->view)
        {
            floating_views.erase(ev->view->get_id());
            if (auto *wo = ev->view->get_output())
            {
                retile(wo, wo->wset()->get_current_workspace());
            }
        }
    };

    wf::signal::connection_t<wf::view_minimized_signal> on_minimized =
        [this] (wf::view_minimized_signal *ev)
    {
        if (ev->view && ev->view->get_output())
        {
            auto *wo = ev->view->get_output();
            retile(wo, wo->wset()->get_current_workspace());
        }
    };

    wf::signal::connection_t<wf::workspace_changed_signal> on_ws_changed =
        [this] (wf::workspace_changed_signal *ev)
    {
        if (ev->output)
        {
            retile(ev->output, ev->new_viewport);
        }
    };

    wf::signal::connection_t<wf::workarea_changed_signal> on_workarea_changed =
        [this] (wf::workarea_changed_signal *ev)
    {
        for (auto *wo : wf::get_core().output_layout->get_outputs())
        {
            if (wo && wo->workarea->get_workarea() == ev->new_workarea)
            {
                retile(wo, wo->wset()->get_current_workspace());
            }
        }
    };

    // Shared-border drag resizing between master & stack
    wf::signal::connection_t<wf::input_event_signal<wlr_pointer_button_event>> on_pointer_button =
        [this] (wf::input_event_signal<wlr_pointer_button_event> *ev)
    {
        if (!ev->event || ev->event->button != BTN_LEFT)
        {
            return;
        }
        if (ev->event->state == WL_POINTER_BUTTON_STATE_RELEASED)
        {
            dragging_split = false;
            drag_output = nullptr;
            return;
        }
        auto *wo = wf::get_core().output_layout->find_closest_output(wf::get_core().get_cursor_position());
        if (!wo)
        {
            return;
        }
        const auto ws = wo->wset()->get_current_workspace();
        const auto& st = get_ws_state(wo, ws);
        if (st.mode != tile_layout_t::MASTER_STACK && st.mode != tile_layout_t::BSP)
        {
            return;
        }
        if (collect_views(wo, ws).size() < 2)
        {
            return;
        }
        const double outer = static_cast<double>(std::clamp(static_cast<int>(outer_gaps_opt), 0, 64));
        const double inner = static_cast<double>(std::clamp(static_cast<int>(inner_gaps_opt), 0, 48));
        wf::geometry_t wa = wo->workarea->get_workarea();
        wa.x += outer;
        wa.y += outer;
        wa.width = std::max(160.0, wa.width - 2.0 * outer);
        const auto og = wo->get_layout_geometry();
        const double local_x = wf::get_core().get_cursor_position().x - og.x;
        const double split_x = wa.x + (wa.width - inner) * st.master_ratio + inner * 0.5;
        const double hit_radius = std::max(8.0, inner * 0.5 + 4.0);
        if (std::fabs(local_x - split_x) <= hit_radius)
        {
            dragging_split = true;
            drag_output = wo;
            drag_ws = ws;
        }
    };

    wf::signal::connection_t<wf::input_event_signal<wlr_pointer_motion_absolute_event>> on_pointer_motion =
        [this] (wf::input_event_signal<wlr_pointer_motion_absolute_event> *)
    {
        if (!dragging_split || !drag_output)
        {
            return;
        }
        const double outer = static_cast<double>(std::clamp(static_cast<int>(outer_gaps_opt), 0, 64));
        const double inner = static_cast<double>(std::clamp(static_cast<int>(inner_gaps_opt), 0, 48));
        wf::geometry_t wa = drag_output->workarea->get_workarea();
        wa.x += outer;
        wa.width = std::max(160.0, wa.width - 2.0 * outer);
        const auto og = drag_output->get_layout_geometry();
        const double local_x = wf::get_core().get_cursor_position().x - og.x;
        const float ratio = static_cast<float>((local_x - wa.x - inner * 0.5) / std::max(1.0, wa.width - inner));
        auto& st = get_ws_state(drag_output, drag_ws);
        st.master_ratio = std::clamp(ratio, 0.25f, 0.80f);
        retile(drag_output, drag_ws);
    };

    wf::activator_callback on_cycle_layout = [this] (const wf::activator_data_t&)
    {
        auto *wo = wf::get_core().seat->get_active_output();
        if (!wo) return false;
        const auto ws = wo->wset()->get_current_workspace();
        auto& st = get_ws_state(wo, ws);
        switch (st.mode)
        {
          case tile_layout_t::FLOATING: st.mode = tile_layout_t::MASTER_STACK; break;
          case tile_layout_t::MASTER_STACK: st.mode = tile_layout_t::COLUMNS; break;
          case tile_layout_t::COLUMNS: st.mode = tile_layout_t::BSP; break;
          case tile_layout_t::BSP: st.mode = tile_layout_t::FLOATING; break;
        }
        retile(wo, ws);
        return true;
    };

    wf::activator_callback on_toggle_floating = [this] (const wf::activator_data_t&)
    {
        auto tv = wf::toplevel_cast(wf::get_core().seat->get_active_view());
        if (!tv) return false;
        const uint32_t vid = tv->get_id();
        if (floating_views.count(vid) > 0)
        {
            floating_views.erase(vid);
        } else
        {
            floating_views.insert(vid);
            tv->toplevel()->pending().tiled_edges = 0;
            wf::get_core().tx_manager->schedule_object(tv->toplevel());
        }
        if (auto *wo = tv->get_output())
        {
            retile(wo, wo->wset()->get_current_workspace());
        }
        return true;
    };

    wf::activator_callback on_grow_master = [this] (const wf::activator_data_t&)
    {
        auto *wo = wf::get_core().seat->get_active_output();
        if (!wo) return false;
        const auto ws = wo->wset()->get_current_workspace();
        auto& st = get_ws_state(wo, ws);
        st.master_ratio = std::clamp(st.master_ratio + 0.04f, 0.25f, 0.80f);
        retile(wo, ws);
        return true;
    };

    wf::activator_callback on_shrink_master = [this] (const wf::activator_data_t&)
    {
        auto *wo = wf::get_core().seat->get_active_output();
        if (!wo) return false;
        const auto ws = wo->wset()->get_current_workspace();
        auto& st = get_ws_state(wo, ws);
        st.master_ratio = std::clamp(st.master_ratio - 0.04f, 0.25f, 0.80f);
        retile(wo, ws);
        return true;
    };

  public:
    void init() override
    {
        wf::get_core().connect(&on_mapped);
        wf::get_core().connect(&on_unmapped);
        wf::get_core().connect(&on_minimized);
        wf::get_core().connect(&on_ws_changed);
        wf::get_core().connect(&on_workarea_changed);
        wf::get_core().connect(&on_pointer_button);
        wf::get_core().connect(&on_pointer_motion);

        wf::get_core().bindings->add_activator(cycle_binding, &on_cycle_layout);
        wf::get_core().bindings->add_activator(float_binding, &on_toggle_floating);
        wf::get_core().bindings->add_activator(grow_binding, &on_grow_master);
        wf::get_core().bindings->add_activator(shrink_binding, &on_shrink_master);

        ipc_repo->register_method("crystal-tile/set-layout",
            [this] (const wf::json_t& data) -> wf::json_t
            {
                auto *wo = wf::get_core().seat->get_active_output();
                if (!wo) return wf::ipc::json_error("no active output");
                if (!data.has_member("layout") || !data["layout"].is_string())
                {
                    return wf::ipc::json_error("missing layout");
                }
                const auto ws = wo->wset()->get_current_workspace();
                auto& st = get_ws_state(wo, ws);
                st.mode = layout_from_string(data["layout"].as_string());
                retile(wo, ws);
                wf::json_t res = wf::ipc::json_ok();
                res["layout"] = layout_to_string(st.mode);
                return res;
            });

        ipc_repo->register_method("crystal-tile/cycle-layout",
            [this] (const wf::json_t&) -> wf::json_t
            {
                on_cycle_layout(wf::activator_data_t{});
                auto *wo = wf::get_core().seat->get_active_output();
                const char *cur = wo ? layout_to_string(get_ws_state(wo, wo->wset()->get_current_workspace()).mode) : "floating";
                wf::json_t res = wf::ipc::json_ok();
                res["layout"] = cur;
                return res;
            });

        ipc_repo->register_method("crystal-tile/get-state",
            [this] (const wf::json_t&) -> wf::json_t
            {
                auto *wo = wf::get_core().seat->get_active_output();
                if (!wo) return wf::ipc::json_error("no active output");
                const auto& st = get_ws_state(wo, wo->wset()->get_current_workspace());
                wf::json_t res = wf::ipc::json_ok();
                res["layout"] = layout_to_string(st.mode);
                res["master_ratio"] = static_cast<double>(st.master_ratio);
                return res;
            });
    }

    void fini() override
    {
        ipc_repo->unregister_method("crystal-tile/set-layout");
        ipc_repo->unregister_method("crystal-tile/cycle-layout");
        ipc_repo->unregister_method("crystal-tile/get-state");
        wf::get_core().bindings->rem_binding(&on_cycle_layout);
        wf::get_core().bindings->rem_binding(&on_toggle_floating);
        wf::get_core().bindings->rem_binding(&on_grow_master);
        wf::get_core().bindings->rem_binding(&on_shrink_master);
        on_mapped.disconnect();
        on_unmapped.disconnect();
        on_minimized.disconnect();
        on_ws_changed.disconnect();
        on_workarea_changed.disconnect();
        on_pointer_button.disconnect();
        on_pointer_motion.disconnect();
    }
};
} // namespace

DECLARE_WAYFIRE_PLUGIN(crystal_tile_t)
