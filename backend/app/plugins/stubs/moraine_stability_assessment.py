"""Stub: moraine dam stability assessment (internal erosion/seepage, ice-core
degradation, geometric freeboard analysis) needs either ground-truth
geotechnical surveys or a validated proxy model correlating InSAR deformation
with dam condition — neither exists for Badsawat Lake's moraine in v1."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin


class MoraineStabilityAssessmentPlugin(AnalysisPlugin):
    name = "moraine_stability_assessment"
    version = "0.0.0-stub"
    status = PluginStatus.STUB

    async def run(self, ctx: PluginContext) -> PluginResult:
        return PluginResult(
            status="stub",
            message=(
                "Moraine stability assessment requires geotechnical survey data or a "
                "validated InSAR-deformation proxy model, not available in v1."
            ),
        )


register_plugin(MoraineStabilityAssessmentPlugin())
