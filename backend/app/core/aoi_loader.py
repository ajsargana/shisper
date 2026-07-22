"""Loads per-AOI YAML config + boundary GeoJSON from disk into pydantic models
and upserts the corresponding `aois` row. Badsawat Lake is loaded through this
exact path as the first configured AOI — nothing here is Badsawat-specific."""

import json
from pathlib import Path

import yaml
from geoalchemy2.shape import from_shape
from pydantic import BaseModel
from shapely.geometry import shape
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.aoi import AOI


class AOIConfig(BaseModel):
    code: str
    name: str
    active: bool = True
    boundary_geojson: str
    lake_seed_point: dict
    crs_projected: str
    data_sources: dict
    risk_thresholds: dict
    risk_weights: dict
    risk_level_cutoffs: dict


def load_aoi_config(config_dir: str | Path, code: str) -> tuple[AOIConfig, dict]:
    """Reads `{config_dir}/{code}.yaml` and its referenced boundary GeoJSON.
    Returns the parsed config plus the raw dict used for `config_snapshot`."""
    config_dir = Path(config_dir)
    yaml_path = config_dir / f"{code}.yaml"
    raw = yaml.safe_load(yaml_path.read_text())
    config = AOIConfig.model_validate(raw)

    boundary_path = config_dir / config.boundary_geojson
    geojson = json.loads(boundary_path.read_text())
    raw["_boundary_feature"] = geojson["features"][0]

    return config, raw


def discover_aoi_codes(config_dir: str | Path) -> list[str]:
    config_dir = Path(config_dir)
    return sorted(p.stem for p in config_dir.glob("*.yaml"))


async def upsert_aoi(session: AsyncSession, config_dir: str | Path, code: str) -> AOI:
    config, raw = load_aoi_config(config_dir, code)
    boundary_geom = shape(raw["_boundary_feature"]["geometry"])
    centroid_geom = boundary_geom.centroid

    result = await session.execute(select(AOI).where(AOI.code == config.code))
    existing = result.scalar_one_or_none()

    config_snapshot = {k: v for k, v in raw.items() if k != "_boundary_feature"}

    if existing is None:
        aoi = AOI(
            code=config.code,
            name=config.name,
            boundary=from_shape(boundary_geom, srid=4326),
            centroid=from_shape(centroid_geom, srid=4326),
            config_snapshot=config_snapshot,
            config_version=1,
            active=config.active,
        )
        session.add(aoi)
    else:
        existing.name = config.name
        existing.boundary = from_shape(boundary_geom, srid=4326)
        existing.centroid = from_shape(centroid_geom, srid=4326)
        existing.config_snapshot = config_snapshot
        existing.config_version += 1
        existing.active = config.active
        aoi = existing

    await session.commit()
    await session.refresh(aoi)
    return aoi


async def reload_all_aois(session: AsyncSession, config_dir: str | Path) -> list[AOI]:
    return [await upsert_aoi(session, config_dir, code) for code in discover_aoi_codes(config_dir)]
