# CrystalDE Compositor Plugins & IPC Reference (`llwm`)

`llwm` includes custom C++20 Wayfire plugins and renderer enhancements tailored for **CrystalDE** on both **Vulkan (`HDR + ICC + Dual-Kawase FP16`)** and **GLES2**.

---

## 1. `plugins/blur` — Vulkan Dual-Kawase FP16 Linear Blur

- **Format**: 16-bit floating-point linear (`DRM_FORMAT_ABGR16161616F`) ping-pong mip chain (`auxilliary_buffer_t`) with zero per-frame Vulkan image allocations.
- **HDR + ICC Compatibility**: Preserves `ST2084_PQ` / wide-color HDR pipelines without banding and automatically applies SDR-over-HDR luminance scaling.
- **Damage Optimization**: Overlap-only damage expansion ensures typing or scrolling outside blurred panels does not trigger unnecessary blur passes at high refresh rates (250 Hz).

---

## 2. `plugins/crystal-anim` — Animations, Genie-Slide & Dock Pressure

Renderer-agnostic window animation and pointer-effect plugin (`wf::texture_t` + `wf::render_pass_t`).

### Key Features
- **Genie-Slide Minimize**: Captures snapshots via `view_pre_minimize_signal` (guarded by `WF_HAS_PRE_MINIMIZE`) before node disable and renders a 16-slice curved funnel mesh onto `layer::UNMANAGED`.
- **Spring Transitions**: Open/close springs, inactive view dimming, fullscreen morph, and cursor-shake magnification.
- **Dock Pressure Barrier**: Tracks raw `wlr_pointer_motion_event` `delta_x`/`delta_y` against screen edges (`bottom`, `left`, `right`) to wake `crystal-dock` reliably even at monitor boundaries.

### IPC Methods (`wayfire` IPC bus)
| Method | Description |
|---|---|
| `anim/set-window-transform` | Apply external transform / opacity override to a view |
| `anim/clear-window-transform` | Clear transform override |
| `anim/set-minimize-targets` | Register target dock icon bounding boxes per `app_id` / view |
| `anim/set-cursor-hidden` | Temporarily hide/unhide cursor during screen capture (auto-resets after 3000 ms) |
| `anim/watch-dock-pressure` | Subscribe an IPC client to edge-pressure wake notifications |
| `anim/set-dock-pressure-config` | Configure dock `position` (`bottom`/`left`/`right`) and `threshold` (`20.0`–`400.0`) |

---

## 3. `plugins/crystal-overview` — Workspace & Window Overview

- Live window thumbnails, workspace name pills, search-bar filtering, and multi-monitor card drag-and-drop.
- Mouse-wheel scrolling outside the dock/search bar switches workspaces (`on_pointer_axis`).
- Selecting a card (`focus_and_raise_card`) switches to its workspace, unminimizes it if minimized, closes overview, and raises focus.

---

## 4. `plugins/crystal-tile` — Dynamic Tiler

Per-workspace layout engine supporting **Floating**, **Master + Stack**, **Columns**, and **BSP Spiral** modes with configurable gaps, `crystal-tile/*` IPC commands, and live shared-border drag resizing.

---

## 5. `plugins/ipc-rules` & `plugins/grid`

- `ipc-rules` focus handler automatically unminimizes minimized toplevels and switches to the view's main workspace before calling `focus_raise_view`.
- `grid` skips `pending_fullscreen()` views when detecting external maximize transitions.
