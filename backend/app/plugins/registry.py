from app.plugins.base import AnalysisPlugin

_PLUGINS: dict[str, AnalysisPlugin] = {}


def register_plugin(plugin: AnalysisPlugin) -> AnalysisPlugin:
    _PLUGINS[plugin.name] = plugin
    return plugin


def get_plugin(name: str) -> AnalysisPlugin | None:
    return _PLUGINS.get(name)


def all_plugins() -> list[AnalysisPlugin]:
    return sorted(_PLUGINS.values(), key=lambda p: p.name)


def clear_plugin_registry() -> None:
    """Test-only: reset registrations between test cases."""
    _PLUGINS.clear()
