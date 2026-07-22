import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPKMixin

# Mirrors HyP3's own job status vocabulary directly (PENDING/RUNNING/SUCCEEDED/
# FAILED), plus a local "processed" once this platform has downloaded and
# extracted per-segment metrics from a succeeded job's real product.
INSAR_JOB_STATUSES = ("PENDING", "RUNNING", "SUCCEEDED", "FAILED", "processed")


class InSARJob(Base, UUIDPKMixin, CreatedAtMixin):
    """A real ASF HyP3 InSAR processing job for a corridor -- HyP3 does the
    actual interferometric processing (GAMMA software, coregistration,
    interferogram formation, phase unwrapping, displacement conversion) on
    real Sentinel-1 SLC pairs; this platform only submits jobs, polls real
    status, and downloads real results. No interferometric math is
    hand-rolled here -- that would require SAR-processing software this
    codebase deliberately doesn't reimplement (see docs/landslide_corridor_architecture.md
    on why InSAR was flagged as the largest remaining engineering effort)."""

    __tablename__ = "insar_jobs"
    __table_args__ = (
        UniqueConstraint("hyp3_job_id", name="uq_insar_jobs_hyp3_job_id"),
        CheckConstraint(f"status IN {INSAR_JOB_STATUSES}", name="ck_insar_jobs_status"),
    )

    corridor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corridors.id"), nullable=False, index=True)
    hyp3_job_id: Mapped[str] = mapped_column(String, nullable=False)
    job_type: Mapped[str] = mapped_column(String, nullable=False, default="INSAR_GAMMA")
    reference_scene: Mapped[str] = mapped_column(String, nullable=False)
    secondary_scene: Mapped[str] = mapped_column(String, nullable=False)
    reference_acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    secondary_acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    relative_orbit: Mapped[int] = mapped_column(Integer, nullable=False)
    flight_direction: Mapped[str] = mapped_column(String, nullable=False)
    temporal_baseline_days: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, default="PENDING")
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    product_urls: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(String, nullable=True)


class InSARDeformationMetric(Base, UUIDPKMixin):
    """Real per-segment ground-deformation values extracted from a real,
    succeeded HyP3 InSAR product -- mean LOS/vertical displacement (mm) and
    mean coherence within the segment's boundary. `coherence_mean` matters
    as much as the displacement value itself: low coherence (dense
    vegetation, steep layover/shadow terrain, long temporal baseline) means
    the displacement estimate for that segment is unreliable, and this is
    stored explicitly rather than presented as an equally-confident number
    everywhere."""

    __tablename__ = "insar_deformation_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    insar_job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("insar_jobs.id"), nullable=False, index=True)
    mean_los_displacement_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_vertical_displacement_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Display-only hotspot context, not fed into the hazard engine's weighted
    # score (which stays on mean_los_displacement_mm) -- a segment's mean can
    # look moderate while one small real sub-area is deforming much faster;
    # max/p95 of the absolute value (not signed) surfaces that without
    # changing what the score itself means. Added alongside the mean rather
    # than replacing it -- see the resolution-mismatch discussion in
    # docs/landslide_corridor_architecture.md.
    max_abs_los_displacement_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    p95_abs_los_displacement_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Real location of the max_abs_los_displacement_mm pixel (EPSG:4326),
    # not just its value -- lets the viewer place a small marker at the
    # actual worst point in the segment instead of implying the whole
    # ~1-2km segment deforms uniformly. Plain floats, not a PostGIS Geometry
    # column, matching the scope actually agreed for this pass.
    max_abs_los_hotspot_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_abs_los_hotspot_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    coherence_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    valid_pixel_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    method: Mapped[str] = mapped_column(String, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
