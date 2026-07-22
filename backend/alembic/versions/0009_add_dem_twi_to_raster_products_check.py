"""add dem_twi to raster_products product_type check constraint

Revision ID: 0009
Revises: 0008
Create Date: 2026-07-11

segment_terrain_analysis writes a "dem_twi" raster product (0005 added the
mean_twi terrain_metrics column, but never updated RASTER_PRODUCT_TYPES /
this constraint to allow the matching raster product) -- every live
segment-terrain run was failing with a CheckViolationError until this
was caught by a real run against the docker stack.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0009"
down_revision: Union[str, None] = "0008"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD_TYPES = (
    "cloud_mask", "ndwi", "ndsi", "ndvi", "water_mask", "snow_mask", "change_mask",
    "dem_slope", "dem_aspect", "dem_flow_accum", "dem_flow_direction", "dem_hillshade",
    "dem_curvature", "dem_roughness", "dem_tpi", "ndvi_change", "bsi",
)
NEW_TYPES = (
    "cloud_mask", "ndwi", "ndsi", "ndvi", "water_mask", "snow_mask", "change_mask",
    "dem_slope", "dem_aspect", "dem_flow_accum", "dem_flow_direction", "dem_hillshade",
    "dem_curvature", "dem_roughness", "dem_tpi", "dem_twi", "ndvi_change", "bsi",
)


def upgrade() -> None:
    op.drop_constraint("ck_raster_products_type", "raster_products", type_="check")
    op.create_check_constraint("ck_raster_products_type", "raster_products", f"product_type IN {NEW_TYPES}")


def downgrade() -> None:
    op.drop_constraint("ck_raster_products_type", "raster_products", type_="check")
    op.create_check_constraint("ck_raster_products_type", "raster_products", f"product_type IN {OLD_TYPES}")
