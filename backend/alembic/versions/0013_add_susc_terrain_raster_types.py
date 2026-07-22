"""add susc_terrain_* factor raster types to raster_products check constraint

Revision ID: 0013
Revises: 0012
Create Date: 2026-07-20

The susceptibility_mapping plugin now persists the four per-pixel terrain
factor rasters (slope/curvature/roughness/TWI) it actually scored -- at the
run's real resolution, i.e. the true 8m HMA-derived grid on the hma_8m path,
30m on the GLO-30 fallback. The live what-if endpoint
(/corridors/{code}/segments/{aoi_code}/susceptibility-sim) reads these back so
a simulated rainfall/seismic scenario recomputes the footprint on the exact
same grid the stored susceptibility raster used, instead of re-deriving 8m
terrain (a multi-second DEM fetch + flow-accumulation) on every slider drag.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0013"
down_revision: Union[str, None] = "0012"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD_TYPES = (
    "cloud_mask", "ndwi", "ndsi", "ndvi", "water_mask", "snow_mask", "change_mask",
    "dem_slope", "dem_aspect", "dem_flow_accum", "dem_flow_direction", "dem_hillshade",
    "dem_curvature", "dem_roughness", "dem_tpi", "dem_twi", "ndvi_change", "bsi",
    "susceptibility",
)
NEW_TYPES = OLD_TYPES + (
    "susc_terrain_slope", "susc_terrain_curvature", "susc_terrain_roughness", "susc_terrain_twi",
)


def upgrade() -> None:
    op.drop_constraint("ck_raster_products_type", "raster_products", type_="check")
    op.create_check_constraint("ck_raster_products_type", "raster_products", f"product_type IN {NEW_TYPES}")


def downgrade() -> None:
    op.drop_constraint("ck_raster_products_type", "raster_products", type_="check")
    op.create_check_constraint("ck_raster_products_type", "raster_products", f"product_type IN {OLD_TYPES}")
