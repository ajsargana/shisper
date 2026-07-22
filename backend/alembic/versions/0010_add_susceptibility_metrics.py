"""add susceptibility_metrics table + susceptibility raster product type

Revision ID: 0010
Revises: 0009
Create Date: 2026-07-11

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate). Two related changes shipped together:
plugins/susceptibility_mapping writes both a per-pixel raster
(product_type="susceptibility", requiring the check-constraint update) and
its per-segment summary row (the new table) in the same run.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: Union[str, None] = "0009"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD_TYPES = (
    "cloud_mask", "ndwi", "ndsi", "ndvi", "water_mask", "snow_mask", "change_mask",
    "dem_slope", "dem_aspect", "dem_flow_accum", "dem_flow_direction", "dem_hillshade",
    "dem_curvature", "dem_roughness", "dem_tpi", "dem_twi", "ndvi_change", "bsi",
)
NEW_TYPES = OLD_TYPES + ("susceptibility",)


def upgrade() -> None:
    op.drop_constraint("ck_raster_products_type", "raster_products", type_="check")
    op.create_check_constraint("ck_raster_products_type", "raster_products", f"product_type IN {NEW_TYPES}")

    op.create_table(
        "susceptibility_metrics",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("aoi_id", sa.UUID(), sa.ForeignKey("aois.id"), nullable=False, index=True),
        sa.Column("raster_product_id", sa.UUID(), sa.ForeignKey("raster_products.id"), nullable=False),
        sa.Column("mean_score", sa.Float(), nullable=False),
        sa.Column("p95_score", sa.Float(), nullable=False),
        sa.Column("max_score", sa.Float(), nullable=False),
        sa.Column("max_score_hotspot_lat", sa.Float(), nullable=False),
        sa.Column("max_score_hotspot_lon", sa.Float(), nullable=False),
        sa.Column("pct_pixels_at_or_above_elevated", sa.Float(), nullable=False),
        sa.Column("valid_pixel_count", sa.Integer(), nullable=False),
        sa.Column("resolution_m", sa.Float(), nullable=False),
        sa.Column("confidence_pct", sa.Float(), nullable=False),
        sa.Column("method_version", sa.String(), nullable=False),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False, index=True),
    )


def downgrade() -> None:
    op.drop_table("susceptibility_metrics")
    op.drop_constraint("ck_raster_products_type", "raster_products", type_="check")
    op.create_check_constraint("ck_raster_products_type", "raster_products", f"product_type IN {OLD_TYPES}")
