gio_unix = dependency('gio-unix-2.0')
gdk_pixbuf = dependency('gdk-pixbuf-2.0')
pango_dep = dependency('pango')
pangocairo_dep = dependency('pangocairo')

crystal_overview = shared_module(
    'crystal-overview',
    ['src/crystal-overview.cpp'],
    include_directories: [wayfire_api_inc, wayfire_conf_inc, plugins_common_inc, ipc_include_dirs],
    dependencies: [wlroots, pixman, wfconfig, plugin_pch_dep, gio_unix, gdk_pixbuf, cairo, pango_dep, pangocairo_dep],
    install: true,
    install_dir: conf_data.get('PLUGIN_PATH'),
)
