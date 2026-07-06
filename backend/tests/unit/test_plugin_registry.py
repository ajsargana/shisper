import pytest

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.bootstrap import load_all_plugins
from app.plugins.registry import all_plugins, clear_plugin_registry, get_plugin, register_plugin


@pytest.fixture(autouse=True)
def _reset():
    clear_plugin_registry()
    yield
    clear_plugin_registry()


class _FakePlugin(AnalysisPlugin):
    name = "fake_plugin"
    version = "1.0.0"
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        return PluginResult(status="success", outputs={"ok": True})


def test_register_and_get_plugin():
    register_plugin(_FakePlugin())
    plugin = get_plugin("fake_plugin")
    assert plugin is not None
    assert plugin.status == PluginStatus.IMPLEMENTED


def test_all_plugins_sorted_by_name():
    register_plugin(_FakePlugin())
    names = [p.name for p in all_plugins()]
    assert names == sorted(names)


@pytest.mark.asyncio
async def test_stub_plugin_never_fabricates_a_result():
    register_plugin(_FakePlugin())
    load_all_plugins()
    stub_names = [
        "glacier_velocity_estimation", "rockfall_detection", "landslide_detection",
        "moraine_stability_assessment", "ice_avalanche_detection", "infrastructure_object_detection",
    ]
    for name in stub_names:
        plugin = get_plugin(name)
        assert plugin is not None, f"{name} did not register"
        assert plugin.status == PluginStatus.STUB
        result = await plugin.run(PluginContext(db=None, aoi=None))
        assert result.status == "stub"
        assert result.outputs == {}
        assert result.message
