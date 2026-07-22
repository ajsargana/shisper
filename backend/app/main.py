from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import admin, aoi, corridors, metrics, plugins, rasters, risk, terrain, ws
from app.config import get_settings
from app.core.logging import configure_logging
from app.plugins.bootstrap import load_all_plugins

settings = get_settings()
configure_logging(settings.log_level)
load_all_plugins()

app = FastAPI(
    title="Badsawat Lake Platform API",
    description="Event-driven digital twin and GLOF early-warning backend.",
    version="0.1.0",
)

# Debug viewer is served from a different origin/port (nginx:8080 vs this
# API's :8001) — wide open since this is a no-auth debug tool, not a
# production posture.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(aoi.router)
app.include_router(corridors.router)
app.include_router(admin.router)
app.include_router(plugins.router)
app.include_router(risk.router)
app.include_router(metrics.router)
app.include_router(rasters.router)
app.include_router(terrain.router)
app.include_router(ws.router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
