"""Prototype demo (option 1): does moving the SoilGrids sample off the valley
floor onto the adjacent slope actually change the measured soil texture?

Queries live ISRIC SoilGrids at the corridor-segment centroid (on the road /
Indus valley floor) versus a point offset ~600m onto the flank away from the
river, and prints both. No DB required -- uses a representative real point on
the Thakot-Dasu KKH corridor.

Run:  python -m scripts.prototype_slope_soil_point
"""

import asyncio

import httpx
from pyproj import Geod

from app.ingestion.soilgrids import fetch_soilgrids_properties

_GEOD = Geod(ellps="WGS84")


async def _fetch_with_retry(lat: float, lon: float, tries: int = 6) -> dict:
    """ISRIC's free endpoint is genuinely flaky (503 / ReadTimeout under load);
    retry a few times so this demo is reproducible."""
    for attempt in range(tries):
        try:
            return await fetch_soilgrids_properties(lat, lon)
        except (httpx.HTTPError, httpx.TimeoutException):
            if attempt == tries - 1:
                raise
            await asyncio.sleep(10)
    raise RuntimeError("unreachable")

# A representative valley-floor point on the corridor (road/river), ~mid-corridor.
CENTROID_LAT, CENTROID_LON = 34.90, 73.10
# Local corridor bearing here runs roughly N (Thakot->Dasu follows the Indus
# north); the Indus is on the eastern bank at this reach, so the failure slope
# is to the WEST. Offset ~1.8km west (azimuth 270deg) to clear the valley floor
# and the river entirely, well onto that flank.
OFFSET_M = 1800.0
SLOPE_AZIMUTH_DEG = 270.0


def _fmt(props: dict) -> str:
    return (
        f"clay={props['clay_pct']}%  silt={props['silt_pct']}%  "
        f"sand={props['sand_pct']}%  soc={props['soc_g_kg']}g/kg  "
        f"bdod={props['bdod_kg_dm3']}kg/dm3"
    )


async def main() -> None:
    slope_lon, slope_lat, _ = _GEOD.fwd(CENTROID_LON, CENTROID_LAT, SLOPE_AZIMUTH_DEG, OFFSET_M)

    print("Thakot-Dasu KKH -- SoilGrids centroid vs slope-offset sample\n")
    print(f"  centroid (valley floor): {CENTROID_LAT:.5f}, {CENTROID_LON:.5f}")
    centroid_props = await _fetch_with_retry(CENTROID_LAT, CENTROID_LON)
    print(f"    {_fmt(centroid_props)}\n")

    print(f"  slope    ({OFFSET_M:.0f}m to flank): {slope_lat:.5f}, {slope_lon:.5f}")
    slope_props = await _fetch_with_retry(slope_lat, slope_lon)
    print(f"    {_fmt(slope_props)}\n")

    dclay = slope_props["clay_pct"] - centroid_props["clay_pct"]
    dsand = slope_props["sand_pct"] - centroid_props["sand_pct"]
    print(f"  delta:  clay {dclay:+.1f}%   sand {dsand:+.1f}%")


if __name__ == "__main__":
    asyncio.run(main())
