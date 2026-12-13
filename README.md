<div align="center">

<img src="assets/llwm-logo.svg" width="128" height="128" alt="llwm logo"/>

# llwm — Laghert Labs Window Manager

**A fast, slim, Vulkan-first Wayland compositor built for 250 Hz HDR + Liquid Glass desktops.**

</div>

---

## Overview

**llwm** (Laghert Labs Window Manager) is a focused, performance-tuned fork of [Wayfire 0.11](https://wayfire.org) (`wlroots-vkfx 0.20`) designed specifically as the compositor engine for **CrystalDE** and high-refresh-rate Wayland workstations.

### Why `llwm` instead of stock Wayfire?

- **Vulkan Dual-Kawase FP16 Linear Blur (`plugins/blur`)**:
  - Simultaneous **HDR (`ST2084_PQ`) + ICC color management + Liquid Glass alpha-weighted blur** in 16-bit floating-point linear space (`DRM_FORMAT_ABGR16161616F`) with zero banding and automatic SDR-over-HDR luminance scaling.
  - Persistent per-mip `auxilliary_buffer_t` ping-pong chain (zero per-frame Vulkan image allocations) and overlap-only damage expansion so typing or scrolling outside blurred panels never triggers unnecessary blur passes at 250 Hz.
- **Fixed & Upgraded `crystal-anim` (Renderer-Agnostic + True Genie-Slide)**:
  - Captures live window snapshots via `view_pre_minimize_signal` *before* the view node is disabled, renders on `layer::UNMANAGED` (below dock/panels), and deforms the window through a **16-slice curved Genie-Slide funnel mesh** on Vulkan & GLES2.
  - Smooth spring open/close, inactive window dimming, fullscreen morph, cursor shake, capture cursor hiding (`anim/set-cursor-hidden`), and raw libinput dock pressure barrier (`anim/watch-dock-pressure`, `anim/set-dock-pressure-config`) — with zero raw OpenGL calls for overlays.
- **Renderer-Agnostic `crystal-overview`**:
  - GNOME-style workspace & window card overview with live previews, workspace name pills, mouse wheel workspace switching, multi-monitor drag & drop, unminimize-on-select (`focus_and_raise_card`), and smooth spring transitions — ported off raw `glGenTextures`/`OpenGL::render_texture` to `wf::texture_t` + `wf::render_pass_t`.
- **Native Dynamic Tiler (`crystal-tile`)**:
  - Per-workspace **Master + Stack**, **Columns**, **BSP Spiral**, and **Floating** layouts with configurable gaps, IPC control (`crystal-tile/*`), and **live shared-border drag resizing**.
- **Per-App & Per-Output VRR + XWayland Fractional Scaling**:
  - Fixed `apply_vrr` state commit in `output-layout.cpp` and added `set vrr` / `unset vrr` actions in `window-rules`.
  - Native `workarounds/force_xwayland_scaling` toggle for crisp vs compositor-scaled X11 apps.
- **Slim & Fast**:
  - Unused stock bloat plugins (`cube`, `wobbly`, `wrot`, `invert`, `zoom`, `vswipe`, `extra-gestures`) pruned from default build, keeping memory footprint and idle wakeups minimal.

---

## Building & Installing

Dependencies: `meson`, `ninja`, `c++` (GCC/Clang C++17), `glslang` / `glslangValidator`, `vulkan`, `wayland-server`, `wlroots` dependencies, `wf-config`, `cairo`, `pango`, `pangocairo`, `gdk-pixbuf-2.0`, `gio-unix-2.0`.

```bash
git clone --recursive https://github.com/laghert/llwm.git
cd llwm

meson setup build-vk \
  --buildtype=release \
  -Duse_system_wfconfig=enabled \
  -Duse_system_wlroots=disabled \
  -Dvulkan_effects=true

ninja -C build-vk
sudo ninja -C build-vk install
```

Running with Vulkan (recommended for simultaneous HDR + ICC + Liquid Glass blur):

```bash
WLR_RENDERER=vulkan llwm -c ~/.config/crystalde/wayfire.ini
```

---

## Documentation

- [CrystalDE Plugins & IPC Reference (`docs/CRYSTAL-PLUGINS.md`)](docs/CRYSTAL-PLUGINS.md)
- [Wayfire Plugin Overview (`docs/wayfire-plugin.md`)](docs/wayfire-plugin.md)
- [Plugin Authoring Guide (`docs/wayfire-plugin-author.md`)](docs/wayfire-plugin-author.md)

---

## License

`llwm` is derived from Wayfire and `wlroots`, licensed under the **MIT License** (see [LICENSE](LICENSE)).
