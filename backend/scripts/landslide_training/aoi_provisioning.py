"""Ephemeral AOI + scaffolding-corridor provisioning for training points.

Each training sample point gets its own real `AOI` row (small polygon
around the point) so the real ingestion/plugin functions (DEM fetch,
terrain analysis, hydrology analysis, forest-loss, lithology) run against
it completely unmodified -- same code path as a real corridor segment or
lake, just a throwaway AOI. `active=False` after the run (default) and a
`training_<run_id>_...` code prefix keep these invisible to every
production loop: `_is_corridor_segment()` checks for `corridor_code` in
config (deliberately omitted here), and the nightly recalc / admin
run-all-active endpoints filter on `active.is_(True)`.

A single pseudo-`Corridor` ("kkh_training_region") plus two throwaway
`CorridorSegment` rows (NOT one per training point) exist purely so
`osm_rivers._corridor_bbox`/`gem_faults.fetch_faults_for_corridor` -- which
require at least one real segment to derive a bbox from -- have something
to work with. Fault/road proximity for training points is computed
corridor-agnostically in `feature_extraction.py` (queries all FaultTrace/
RoadFeature rows within the bbox, not filtered by corridor_id) specifically
because `RiverFeature`/`RoadFeature` upsert by a globally-unique
`osm_way_id`: a way already ingested under the real `thakot_dasu_kkh`
corridor would silently stay owned by that corridor_id rather than
transferring to this pseudo-corridor, so a corridor_id-filtered distance
query would miss it. Faults don't have this specific problem (FaultTrace is
deleted-and-replaced per corridor_id, not globally upserted) but the same
corridor-agnostic query is used for both, for one consistent code path."""

from geoalchemy2.shape import from_shape
from shapely.geometry import LineString, Point, box
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.geo import point_radius_bbox
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment

PSEUDO_CORRIDOR_CODE = "kkh_training_region"
TRAINING_AOI_RADIUS_M = 500.0

# Copied from the real corridor's own thresholds -- see
# config/corridors/thakot_dasu_kkh.yaml's usgs_earthquake block. Kept as a
# literal default here (not read from the real corridor's YAML) so this
# module has no import-time dependency on corridor config file layout.
DEFAULT_USGS_EARTHQUAKE_CONFIG = {"enabled": True, "search_radius_km": 150, "min_magnitude": 3.0}
DEFAULT_CRS_PROJECTED = "EPSG:32643"


async def ensure_pseudo_corridor(db: AsyncSession, bbox: tuple[float, float, float, float]) -> Corridor:
    """Idempotent: reuses the same pseudo-corridor (and its two scaffolding
    segments) across training runs rather than creating a fresh one every
    time, so repeated runs don't leave behind ever-more scaffolding rows."""
    existing = (await db.execute(select(Corridor).where(Corridor.code == PSEUDO_CORRIDOR_CODE))).scalar_one_or_none()
    if existing is not None:
        return existing

    corridor = Corridor(
        code=PSEUDO_CORRIDOR_CODE,
        name="KKH Regional Training Scaffold (not a real monitored corridor)",
        start_place_name="training_bbox_sw_corner",
        end_place_name="training_bbox_ne_corner",
        segment_length_km=0.0,
        source_metadata={"purpose": "offline_weight_calibration_scaffolding"},
        config_snapshot={"crs_projected": DEFAULT_CRS_PROJECTED},
        active=True,
    )
    db.add(corridor)
    await db.flush()

    min_lon, min_lat, max_lon, max_lat = bbox
    # Two degenerate diagonal-corner segments -- just enough real geometry
    # for `_corridor_bbox` to derive a bbox covering the full training
    # region. Each needs its own throwaway AOI (CorridorSegment.aoi_id is a
    # required unique FK), never used for factor computation itself.
    for i, (lon, lat) in enumerate(((min_lon, min_lat), (max_lon, max_lat))):
        scaffold_aoi = AOI(
            code=f"training_scaffold_{corridor.id}_{i}",
            name=f"Training scaffold segment {i}",
            boundary=from_shape(box(*point_radius_bbox(lon, lat, 50.0)), srid=4326),
            centroid=from_shape(Point(lon, lat), srid=4326),
            config_snapshot={},
            active=False,
        )
        db.add(scaffold_aoi)
        await db.flush()
        db.add(
            CorridorSegment(
                corridor_id=corridor.id,
                aoi_id=scaffold_aoi.id,
                segment_index=i,
                code=f"training_scaffold_segment_{corridor.id}_{i}",
                chainage_start_km=float(i),
                chainage_end_km=float(i) + 0.001,
                centerline=from_shape(LineString([(lon, lat), (lon + 0.0001, lat + 0.0001)]), srid=4326),
            )
        )
    await db.commit()
    return corridor


async def create_training_aoi(
    db: AsyncSession, run_id: str, label: int, index: int, lat: float, lon: float,
    crs_projected: str = DEFAULT_CRS_PROJECTED,
) -> AOI:
    """Idempotent by `code` -- a resumed run (`train_landslide_weights.py
    --run-id`) can re-request the same (run_id, kind, index) for a point that
    was in-flight (AOI already created and committed) when a previous
    attempt was interrupted before that point's row got checkpointed; `AOI
    .code` has a real unique constraint, so a blind insert would raise an
    IntegrityError there and the point would fail instantly on every future
    resume. Reusing the existing row is safe: every downstream ingestion/
    plugin call in `extract_features_for_point` (DEM fetch, terrain/
    hydrology analysis, etc.) is already safe to re-run against an AOI that
    has partial data from an earlier interrupted attempt -- same pattern the
    live production pipeline relies on for its own repeat/refresh calls."""
    kind = "pos" if label == 1 else "neg"
    code = f"training_{run_id}_{kind}_{index:04d}"
    existing = (await db.execute(select(AOI).where(AOI.code == code))).scalar_one_or_none()
    if existing is not None:
        return existing

    min_lon, min_lat, max_lon, max_lat = point_radius_bbox(lon, lat, TRAINING_AOI_RADIUS_M)
    aoi = AOI(
        code=code,
        name=f"Training sample {code}",
        boundary=from_shape(box(min_lon, min_lat, max_lon, max_lat), srid=4326),
        centroid=from_shape(Point(lon, lat), srid=4326),
        config_snapshot={
            "training_run_id": run_id,
            "crs_projected": crs_projected,
            "data_sources": {
                "copernicus_dem": {"enabled": True, "product": "glo30", "buffer_km": 1},
                "usgs_earthquake": DEFAULT_USGS_EARTHQUAKE_CONFIG,
            },
        },
        # False from creation, not flipped after the fact -- every ingestion/
        # plugin function this script calls (fetch_dem_for_aoi,
        # run_segment_terrain_analysis, run_hydrology_analysis,
        # fetch_forest_loss_for_aoi, fetch_lithology_for_aoi) is called
        # directly on this specific AOI object, never through an
        # `active_aois_for_source()`-filtered batch, so `active` never gates
        # anything this script needs. Leaving it True instead would risk a
        # concurrent live cron sweep (open_meteo/era5/smap poll every
        # active AOI) picking up ~100+ ephemeral training AOIs mid-run.
        active=False,
    )
    db.add(aoi)
    await db.commit()
    await db.refresh(aoi)
    return aoi
