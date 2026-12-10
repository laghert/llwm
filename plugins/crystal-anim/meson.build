gio_unix = dependency('gio-unix-2.0')
gdk_pixbuf = dependency('gdk-pixbuf-2.0')

anim_sources = ['src/crystal-anim.cpp']
anim_deps = [wlroots, pixman, wfconfig, plugin_pch_dep, gio_unix, gdk_pixbuf]
if use_vulkan
  anim_sources += vulkan_shaders
  anim_deps += vulkan
endif

crystal_anim = shared_module(
    'crystal-anim',
    anim_sources,
    include_directories: [wayfire_api_inc, wayfire_conf_inc, plugins_common_inc, ipc_include_dirs],
    dependencies: anim_deps,
    install: true,
    install_dir: conf_data.get('PLUGIN_PATH'),
)
