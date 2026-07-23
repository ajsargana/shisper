import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin


class LakeMetric(Base, UUIDPKMixin):
    __tablename__ = "lake_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    perimeter_m: Mapped[float] = mapped_column(Float, nullable=False)
    centroid: Mapped[str] = mapped_column(Geometry(geometry_type="POINT", srid=4326), nullable=False)
    volume_m3_estimate: Mapped[float | None] = mapped_column(Float, nullable=True)
    area_change_pct_7d: Mapped[float | None] = mapped_column(Float, nullable=True)
    area_change_pct_30d: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_vector_feature_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("vector_features.id"), nullable=False)
    method: Mapped[str] = mapped_column(String, nullable=False)


class GlacierMetric(Base, UUIDPKMixin):
    __tablename__ = "glacier_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    terminus_position: Mapped[str | None] = mapped_column(Geometry(geometry_type="POINT", srid=4326), nullable=True)
    retreat_m_since_last: Mapped[float | None] = mapped_column(Float, nullable=True)
    method: Mapped[str] = mapped_column(String, nullable=False)


class SnowCoverMetric(Base, UUIDPKMixin):
    __tablename__ = "snow_cover_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    snow_area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    snow_fraction_pct: Mapped[float] = mapped_column(Float, nullable=False)
    method: Mapped[str] = mapped_column(String, nullable=False)


class HydrologyMetric(Base, UUIDPKMixin):
    __tablename__ = "hydrology_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    dem_tile_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dem_tiles.id"), nullable=False)
    mean_slope_deg: Mapped[float] = mapped_column(Float, nullable=False)
    max_slope_deg: Mapped[float] = mapped_column(Float, nullable=False)
    watershed_area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    flow_accumulation_max: Mapped[float] = mapped_column(Float, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class TerrainMetric(Base, UUIDPKMixin):
    """Segment-wide terrain statistics for a linear corridor segment (as
    opposed to HydrologyMetric's single-watershed-around-a-pour-point stats,
    which model a lake/dam, not a highway segment)."""

    __tablename__ = "terrain_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    dem_tile_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dem_tiles.id"), nullable=False)
    mean_slope_deg: Mapped[float] = mapped_column(Float, nullable=False)
    max_slope_deg: Mapped[float] = mapped_column(Float, nullable=False)
    mean_aspect_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_curvature: Mapped[float] = mapped_column(Float, nullable=False)
    mean_roughness_m: Mapped[float] = mapped_column(Float, nullable=False)
    mean_tpi_m: Mapped[float] = mapped_column(Float, nullable=False)
    relative_relief_m: Mapped[float] = mapped_column(Float, nullable=False)
    flow_accumulation_max: Mapped[float] = mapped_column(Float, nullable=False)
    stream_network_present: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # Topographic Wetness Index, ln(flow_accum / tan(slope)) -- nullable
    # because it's genuinely undefined on flat/degenerate terrain (slope ~0),
    # not because the layer failed to compute.
    mean_twi: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Mean elevation over the segment's DEM tile (metres). Nullable only so the
    # column could be added to pre-existing rows; re-running segment terrain
    # analysis always populates it. Feeds the snowmelt / rain-on-snow signal,
    # which needs the true on-ground elevation to split precip phase against
    # the forecast freezing level (landslide_hazard_engine/snowmelt.py).
    mean_elevation_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class RainfallClimatology(Base, UUIDPKMixin):
    """A real multi-year monthly precipitation baseline per AOI, fetched once
    from Open-Meteo's historical Archive API (not a guessed/invented normal)
    and refreshed only occasionally -- climatology doesn't change day to day,
    so this is cached rather than re-fetched on every rainfall_analysis run."""

    __tablename__ = "rainfall_climatology"
    __table_args__ = (UniqueConstraint("aoi_id", "month", name="uq_rainfall_climatology_aoi_month"),)

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    month: Mapped[int] = mapped_column(Integer, nullable=False)  # 1-12
    mean_monthly_precip_mm: Mapped[float] = mapped_column(Float, nullable=False)
    sample_year_count: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False, default="open_meteo_archive")
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class RainfallMetric(Base, UUIDPKMixin):
    """Cumulative rainfall windows computed from real, already-ingested
    WeatherObservation rows, plus a monthly anomaly against a real
    climatological baseline (RainfallClimatology) -- never a fabricated
    normal. `monthly_anomaly_pct` is null when a real baseline isn't
    available yet, not defaulted to 0."""

    __tablename__ = "rainfall_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    rainfall_24h_mm: Mapped[float] = mapped_column(Float, nullable=False)
    rainfall_3d_mm: Mapped[float] = mapped_column(Float, nullable=False)
    rainfall_7d_mm: Mapped[float] = mapped_column(Float, nullable=False)
    month_to_date_mm: Mapped[float] = mapped_column(Float, nullable=False)
    monthly_anomaly_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    baseline_mean_monthly_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    method: Mapped[str] = mapped_column(String, nullable=False)


class SoilMoistureMetric(Base, UUIDPKMixin):
    """Real NASA SMAP soil moisture, one row per (aoi, source, day).
    `source`/`resolution_km` distinguish the daily 9km passive-radiometer
    product ("smap_9km") from the sparse (~monthly for this corridor,
    verified live) 3km SMAP+Sentinel-1 combined product ("smap_s1_3km") --
    both real measurements of the same physical quantity at different
    resolution/cadence, not blended into one number."""

    __tablename__ = "soil_moisture_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String, nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    soil_moisture_m3m3: Mapped[float] = mapped_column(Float, nullable=False)
    resolution_km: Mapped[float] = mapped_column(Float, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LandCoverMetric(Base, UUIDPKMixin):
    """Real ESA WorldCover 10m land cover classification for an AOI,
    fetched once per boundary (like DEM/SoilGrids -- land cover for a fixed
    polygon doesn't change on a daily cron). `class_histogram` maps the real
    ESA class codes (verified live: {10,20,30,40,50,60,70,80,90,95,100} per
    the official v200 legend) to pixel counts within the AOI window."""

    __tablename__ = "land_cover_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    source_version: Mapped[str] = mapped_column(String, nullable=False)
    dominant_class_code: Mapped[int] = mapped_column(Integer, nullable=False)
    dominant_class_label: Mapped[str] = mapped_column(String, nullable=False)
    class_histogram: Mapped[dict] = mapped_column(JSONB, nullable=False)
    resolution_m: Mapped[float] = mapped_column(Float, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ForestLossMetric(Base, UUIDPKMixin):
    """Hansen Global Forest Change tree-cover-loss history for an AOI,
    fetched once per boundary (like LandCoverMetric -- a static reference
    layer, not a daily-cadence one). Distinct from LandCoverMetric/
    vegetation_loss: this captures multi-year deforestation *history* (a
    real, literature-linked landslide precondition), not a recent NDVI dip."""

    __tablename__ = "forest_loss_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    source_version: Mapped[str] = mapped_column(String, nullable=False)
    baseline_tree_cover_pct: Mapped[float] = mapped_column(Float, nullable=False)
    cumulative_loss_pct_within_lookback: Mapped[float] = mapped_column(Float, nullable=False)
    lookback_years: Mapped[int] = mapped_column(Integer, nullable=False)
    resolution_m: Mapped[float] = mapped_column(Float, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class HydrologyAnalysisMetric(Base, UUIDPKMixin):
    """Real hydrology-layer metrics composed from other plugins' already-real
    outputs (TerrainMetric's slope, RainfallMetric's 7d total, SoilProperties'
    clay fraction, LandCoverMetric's dominant class, RiverFeature's real OSM
    geometry) plus a fresh DEM-derived stream network for drainage density.
    `flash_flood_susceptibility_score`/`confidence_pct` follow the same
    weighted-normalization-over-available-factors pattern as
    RiskAssessment/glof_risk_engine -- not a substitute for the eventual
    landslide hazard engine (M8), just this layer's own composite."""

    __tablename__ = "hydrology_analysis_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    distance_to_river_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    drainage_density_km_km2: Mapped[float] = mapped_column(Float, nullable=False)
    runoff_curve_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    runoff_potential_category: Mapped[str | None] = mapped_column(String, nullable=True)
    toe_erosion_proxy: Mapped[float | None] = mapped_column(Float, nullable=True)
    flash_flood_susceptibility_score: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_pct: Mapped[float] = mapped_column(Float, nullable=False)
    method: Mapped[str] = mapped_column(String, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class SusceptibilityMetric(Base, UUIDPKMixin):
    """Per-segment summary of the per-pixel (30m DEM-native) susceptibility
    raster produced by plugins/susceptibility_mapping -- the raster itself is
    a RasterProduct (product_type="susceptibility"); this row carries the
    numbers a map can't: p95/max (so one hot 30m cell is visible even when
    the segment mean is tame) and the real lat/lon of the worst pixel,
    following the same worst-pixel-hotspot convention as
    InSARDeformationMetric's max_abs_los_hotspot_lat/lon. Display/triage
    layer only -- the hazard engine's segment score stays the system of
    record and nothing here feeds back into it."""

    __tablename__ = "susceptibility_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    raster_product_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("raster_products.id"), nullable=False)
    mean_score: Mapped[float] = mapped_column(Float, nullable=False)
    p95_score: Mapped[float] = mapped_column(Float, nullable=False)
    max_score: Mapped[float] = mapped_column(Float, nullable=False)
    max_score_hotspot_lat: Mapped[float] = mapped_column(Float, nullable=False)
    max_score_hotspot_lon: Mapped[float] = mapped_column(Float, nullable=False)
    pct_pixels_at_or_above_elevated: Mapped[float] = mapped_column(Float, nullable=False)
    valid_pixel_count: Mapped[int] = mapped_column(Integer, nullable=False)
    resolution_m: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_pct: Mapped[float] = mapped_column(Float, nullable=False)
    method_version: Mapped[str] = mapped_column(String, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)


class SusceptibilityHotspotPolygon(Base, UUIDPKMixin):
    """The actual footprint of a contiguous above-threshold patch within one
    segment's per-pixel susceptibility raster -- not just the single
    worst-pixel point SusceptibilityMetric already carries. Real vectorized
    geometry (`plugins.susceptibility_mapping.core.extract_hotspot_polygons`),
    never a hand-drawn or interpolated shape: every polygon boundary follows
    real pixel edges that crossed the corridor's `elevated` cutoff.

    `geom` is GEOMETRY (not POLYGON) because unioning diagonally-touching
    pixel squares can legitimately produce a MultiPolygon, same reasoning as
    FaultTrace/VectorFeature's own geom columns. Up to `max_polygons` (see
    the extraction function) rows per SusceptibilityMetric, `rank` 1 = worst
    `max_score` in the segment; a prior run's rows for the same metric are
    replaced, not accumulated (see service.py)."""

    __tablename__ = "susceptibility_hotspot_polygons"

    susceptibility_metric_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("susceptibility_metrics.id"), nullable=False, index=True
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    mean_score: Mapped[float] = mapped_column(Float, nullable=False)
    max_score: Mapped[float] = mapped_column(Float, nullable=False)
    area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    pixel_count: Mapped[int] = mapped_column(Integer, nullable=False)
    geom: Mapped[str] = mapped_column(Geometry(geometry_type="GEOMETRY", srid=4326), nullable=False)
