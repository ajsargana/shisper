from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.glof_risk_engine.service import PLUGIN_VERSION, recalc_glof_risk
from app.plugins.registry import register_plugin


class GlofRiskEnginePlugin(AnalysisPlugin):
    name = "glof_risk_engine"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        assessment = await recalc_glof_risk(ctx.db, ctx.aoi)
        return PluginResult(
            status="success",
            outputs={
                "risk_assessment_id": str(assessment.id),
                "overall_score": assessment.overall_score,
                "risk_level": assessment.risk_level,
                "confidence_pct": assessment.confidence_pct,
            },
        )


register_plugin(GlofRiskEnginePlugin())
