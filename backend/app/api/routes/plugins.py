from fastapi import APIRouter

from app.plugins.registry import all_plugins

router = APIRouter(tags=["plugins"])


@router.get("/plugins")
async def list_plugins() -> list[dict]:
    return [
        {"name": p.name, "version": p.version, "status": p.status.value}
        for p in all_plugins()
    ]
