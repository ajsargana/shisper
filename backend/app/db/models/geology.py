import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import DateTime, Float, ForeignKey, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin

# Geology layer, built in three real pieces from three different sources:
# measured soil properties from ISRIC SoilGrids, real fault traces from the
# GEM Foundation's Global Active Faults Database (CC BY-SA 4.0, live-
# verified to have 3 real fault traces directly within this corridor's bbox,
# one essentially on the corridor itself), and lithology (see LithologyMetric
# below). Deliberately does NOT include a derived USDA soil texture-class
# label (clay/sand loam/etc.) -- that classification has 12 classes with
# boundary conditions that are easy to get subtly wrong from memory, and
# shipping an unverified label with false confidence would be worse than not
# having one.
#
# Lithology: the only free global dataset with confirmed worldwide coverage
# (GLiM, Hartmann & Moosdorf 2012) is gridded at 0.5 degrees (~50km) -- too
# coarse to differentiate anything within a 90km corridor on its own, so
# using it alone would add a single near-constant value across every
# segment, not real per-segment signal. A finer regional source (e.g.
# OneGeology's WMS) may have real coverage for northern Pakistan, but this
# has NOT been live-verified as of this writing -- ingestion.lithology's
# module docstring records the outcome of that check. Until/unless a finer
# source is confirmed, `LithologyMetric.source` discloses which tier was
# actually used (`"glim_0.5deg_coarse"` vs a real regional source) rather
# than presenting a fine-grained-looking score backed by a coarse grid.


class SoilProperties(Base, UUIDPKMixin):
    __tablename__ = "soil_properties"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    depth_label: Mapped[str] = mapped_column(String, nullable=False)  # e.g. "0-5cm"
    clay_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sand_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    silt_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    soc_g_kg: Mapped[float | None] = mapped_column(Float, nullable=True)  # soil organic carbon
    bdod_kg_dm3: Mapped[float | None] = mapped_column(Float, nullable=True)  # bulk density
    source: Mapped[str] = mapped_column(String, nullable=False, default="soilgrids")
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class FaultTrace(Base, UUIDPKMixin):
    """Real fault traces from the GEM Foundation's Global Active Faults
    Database (github.com/GEMScienceTools/gem-global-active-faults, CC
    BY-SA 4.0), filtered to this corridor's bbox. Corridor-scoped like
    RiverFeature/InfrastructureObject -- one fetch per corridor, not per
    segment. No unique constraint on `source_catalog_id` -- the raw dataset
    itself contains duplicate catalog_ids for distinct real fault segments
    (verified live), so re-fetching deletes and replaces every row for the
    corridor rather than upserting by key (fault traces don't change
    between refetches anyway)."""

    __tablename__ = "fault_traces"

    corridor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corridors.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="gem_global_active_faults")
    source_catalog_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    slip_type: Mapped[str | None] = mapped_column(String, nullable=True)
    average_dip: Mapped[str | None] = mapped_column(String, nullable=True)
    average_rake: Mapped[str | None] = mapped_column(String, nullable=True)
    net_slip_rate: Mapped[str | None] = mapped_column(String, nullable=True)
    epistemic_quality: Mapped[str | None] = mapped_column(String, nullable=True)
    properties: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    geom: Mapped[str] = mapped_column(Geometry(geometry_type="GEOMETRY", srid=4326), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LithologyMetric(Base, UUIDPKMixin):
    """Rock-type / lithology signal for an AOI. `lithology_class` is the raw
    provider label (kept verbatim, not normalized, since the lookup table
    mapping it to `susceptibility_score` lives in the landslide_hazard_engine
    plugin and may be revised independently of this ingested value).
    `susceptibility_score` is null when the raw class has no entry in that
    lookup table yet, not defaulted to a mid-range guess. `source` discloses
    which tier of data actually backs this row -- see the module docstring
    above."""

    __tablename__ = "lithology_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    lithology_class: Mapped[str] = mapped_column(String, nullable=False)
    susceptibility_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String, nullable=False)
    source_provider: Mapped[str] = mapped_column(String, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
