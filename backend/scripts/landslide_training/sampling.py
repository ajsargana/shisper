"""Positive (real COOLR events) and negative (generated pseudo-absence)
sample points for regional weight-calibration training.

Positives reuse `ingestion.historical_landslides._fetch_coolr_reports`
unmodified against a widened bbox -- COOLR is a real global NASA catalog,
nothing in that function is corridor-specific except the bbox callers pass
it. These are deliberately NOT persisted as `HistoricalLandslideEvent` rows
-- that table feeds production `backtest.py` and the corridor API; bulk
regional training points would corrupt both.

`fetch_positive_samples_from_db` is a real alternative source, not a
fallback fabrication: the corridor's own `historical_landslide_events` rows
are the exact same COOLR data, already live-fetched and ingested by
`historical_landslides.py` on an earlier run. It's a smaller, corridor-
bounded sample rather than a fresh wider regional pull, but it costs zero
additional live COOLR queries -- useful when that service is slow/degraded,
or for a quick smoke test that doesn't need a bigger n."""

import math
import random
from dataclasses import dataclass
from datetime import datetime

from geoalchemy2.shape import to_shape
from pyproj import Transformer
from shapely.geometry import Point
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.corridor import Corridor
from app.db.models.historical_events import HistoricalLandslideEvent
from app.ingestion.historical_landslides import _fetch_coolr_reports, parse_epoch_ms

EARTH_RADIUS_KM = 6371.0


def _nearest_distance_km(point: Point, geoms_4326: list, crs_projected: str) -> float | None:
    """Corridor-agnostic min-distance from `point` to any geometry in
    `geoms_4326`, in a real projected CRS (meters) rather than raw degrees.
    Lives here (not `feature_extraction.py`, which imports it from here) so
    both live feature extraction and road-matched negative sampling below
    share one implementation -- `feature_extraction.py` already depends on
    this module for `SamplePoint`/`haversine_km`, so the reverse import
    direction would be circular."""
    if not geoms_4326:
        return None
    to_projected = Transformer.from_crs("EPSG:4326", crs_projected, always_xy=True)
    point_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), point)
    min_distance_m = None
    for geom in geoms_4326:
        geom_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), geom)
        distance = point_proj.distance(geom_proj)
        if min_distance_m is None or distance < min_distance_m:
            min_distance_m = distance
    return min_distance_m / 1000.0


@dataclass
class SamplePoint:
    point_id: str
    lat: float
    lon: float
    label: int  # 1 = real landslide event, 0 = generated pseudo-absence
    reference_date: datetime | None
    source: str  # "coolr" or "generated_pseudo_absence"


def expand_bbox_km(
    bbox: tuple[float, float, float, float], buffer_km: float
) -> tuple[float, float, float, float]:
    min_lon, min_lat, max_lon, max_lat = bbox
    lat_buffer_deg = buffer_km / 111.0
    lon_buffer_deg = buffer_km / (111.0 * math.cos(math.radians((min_lat + max_lat) / 2)))
    return (min_lon - lon_buffer_deg, min_lat - lat_buffer_deg, max_lon + lon_buffer_deg, max_lat + lat_buffer_deg)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_r, lon1_r, lat2_r, lon2_r = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2_r - lat1_r, lon2_r - lon1_r
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


async def fetch_positive_samples(bbox: tuple[float, float, float, float]) -> list[SamplePoint]:
    """Real COOLR "Reports" layer query (same endpoint/parsing as the
    production corridor ingestion) against `bbox` -- widened well beyond any
    single corridor's own bbox by the caller. Skips features with no real
    event_date (a resimulation/backtest needs a date to reconstruct
    time-dependent factors around; matches `resimulate_event`'s own
    `event.event_date is None` skip)."""
    features = await _fetch_coolr_reports(bbox)
    points: list[SamplePoint] = []
    for feature in features:
        attrs = feature["attributes"]
        event_date = parse_epoch_ms(attrs.get("event_date"))
        if event_date is None:
            continue
        geometry = feature["geometry"]
        points.append(
            SamplePoint(
                point_id=f"coolr_{attrs['event_id']}",
                lat=geometry["y"],
                lon=geometry["x"],
                label=1,
                reference_date=event_date,
                source="coolr",
            )
        )
    return points


async def fetch_positive_samples_from_db(db: AsyncSession, corridor: Corridor) -> list[SamplePoint]:
    """Real COOLR positives already ingested for this corridor by
    `historical_landslides.py` -- reads `historical_landslide_events`
    directly instead of live-querying COOLR again. Same
    `event_date is None` skip as `fetch_positive_samples`. A real, smaller,
    corridor-bounded sample, not a fresh wider regional pull -- see this
    module's docstring for when to prefer it."""
    events = (
        await db.execute(select(HistoricalLandslideEvent).where(HistoricalLandslideEvent.corridor_id == corridor.id))
    ).scalars().all()
    points: list[SamplePoint] = []
    for event in events:
        if event.event_date is None:
            continue
        point = to_shape(event.geom)
        points.append(
            SamplePoint(
                point_id=f"coolr_{event.source_event_id}",
                lat=point.y,
                lon=point.x,
                label=1,
                reference_date=event.event_date,
                source="coolr_db_cached",
            )
        )
    return points


def generate_negative_samples(
    positives: list[SamplePoint],
    bbox: tuple[float, float, float, float],
    count: int,
    exclusion_km: float = 1.0,
    rng: random.Random | None = None,
) -> list[SamplePoint]:
    """Random background points within `bbox`, rejected if within
    `exclusion_km` of any known positive -- standard pseudo-absence sampling
    practice for landslide susceptibility studies (see the literature review
    doc's "Additional Research" section).

    Each negative's `reference_date` is drawn uniformly from the observed
    positive date range, NOT "today" -- otherwise rainfall/seismic/
    freeze-thaw factors would be systematically biased between positives
    (real historical dates, often clustered around actual storm/quake
    events) and negatives (all "now"), which would let the model learn to
    separate classes by season/recency rather than by the real hazard
    factors this is meant to calibrate."""
    rng = rng or random.Random()
    min_lon, min_lat, max_lon, max_lat = bbox

    dated_positives = [p for p in positives if p.reference_date is not None]
    if not dated_positives:
        raise ValueError("cannot generate negatives -- no positive sample has a real reference_date to draw from")
    min_epoch = min(p.reference_date.timestamp() for p in dated_positives)
    max_epoch = max(p.reference_date.timestamp() for p in dated_positives)

    negatives: list[SamplePoint] = []
    attempts = 0
    max_attempts = count * 200  # generous -- exclusion zones are small relative to a multi-hundred-km bbox
    while len(negatives) < count and attempts < max_attempts:
        attempts += 1
        lat = rng.uniform(min_lat, max_lat)
        lon = rng.uniform(min_lon, max_lon)
        if any(haversine_km(lat, lon, p.lat, p.lon) < exclusion_km for p in positives):
            continue
        epoch = rng.uniform(min_epoch, max_epoch)
        negatives.append(
            SamplePoint(
                point_id=f"neg_{len(negatives):04d}",
                lat=lat, lon=lon, label=0,
                reference_date=datetime.fromtimestamp(epoch, tz=dated_positives[0].reference_date.tzinfo),
                source="generated_pseudo_absence",
            )
        )
    if len(negatives) < count:
        raise ValueError(
            f"only generated {len(negatives)}/{count} negatives after {max_attempts} attempts -- "
            "bbox may be too small relative to exclusion_km, or count is too large"
        )
    return negatives


def _interpolate_offset_point_proj(
    rng: random.Random, road_geoms_proj: list, road_weights: list[float], lo_km: float, hi_km: float
):
    """One candidate `Point`, already in the projected CRS, at a real random
    perpendicular offset within [lo_km, hi_km) from a random point along a
    real (already-projected) road geometry, the road chosen weighted by its
    real projected length. Exists because plain uniform-bbox rejection
    sampling (`generate_negative_samples`'s approach) essentially never
    lands within a tight near-road bin by chance: real positives documented
    in `kkh172patch2` sit as close as 0-50m from a road, but roads are
    1-dimensional lines inside a 75km-buffered 2D bbox, so randomly hitting
    within 50m of one has near-zero probability. Anchoring the draw to a
    real road and offsetting perpendicular to it makes hitting any target
    distance bin direct instead of a rejection-sampling lottery. The caller
    still verifies the *actual* nearest-road distance afterward (a
    different, closer road can exist near the chosen offset point), so this
    only needs to get close, not be exactly correct.

    Takes pre-projected geometries/weights rather than re-projecting per
    call -- see `generate_negative_samples_road_matched`'s docstring for why
    that matters at this region's real road density (~16,700 real OSM ways
    in the training bbox)."""
    road = rng.choices(road_geoms_proj, weights=road_weights, k=1)[0]
    base = road.interpolate(rng.random(), normalized=True)
    offset_m = rng.uniform(lo_km, hi_km) * 1000.0
    angle = rng.uniform(0.0, 2 * math.pi)
    return Point(base.x + offset_m * math.cos(angle), base.y + offset_m * math.sin(angle))


def generate_negative_samples_road_matched(
    positives: list[SamplePoint],
    bbox: tuple[float, float, float, float],
    count: int,
    road_geoms_4326: list,
    crs_projected: str,
    exclusion_km: float = 1.0,
    n_bins: int = 10,
    rng: random.Random | None = None,
) -> list[SamplePoint]:
    """Same real pseudo-absence philosophy as `generate_negative_samples`,
    but stratified so the negative sample's `road_proximity_km` distribution
    matches the real positives' -- not just "random elsewhere."

    Why this exists: `kkh172patch2`'s calibration proposed a ~9x weight
    increase for `road_proximity_km`, but positives (real COOLR reports,
    documented because they threatened/blocked accessible infrastructure)
    and plain-uniform negatives (drawn anywhere across a 75km-buffered bbox,
    mostly remote high-mountain terrain in this region) turned out to have
    almost non-overlapping road-distance distributions -- median positive
    152m from a road, median negative 2.28km, only 8/80 negatives closer
    than the median positive. That gap is at least partly an artifact of
    *how the two classes were sampled*, not proof of a graded physical
    hazard signal, and the model can't tell those apart from a single
    uniformly-sampled negative set. Matching the negative sample's road-
    distance distribution to the positives' removes that confound so
    whatever weight `road_proximity_km` gets after refitting reflects
    within-similar-accessibility separation instead.

    Quantile bins are built from the real positive distribution itself
    (`n_bins` equal-count bins by default), so a bin's negative quota is
    proportional to how many real positives actually occupy that distance
    range -- not an arbitrary fixed grid. Each candidate is drawn anchored
    to a real road (`_interpolate_offset_point_proj`) for bins close to a
    road (where uniform-bbox rejection sampling would never converge), then
    verified against its *actual* nearest-road distance (which may differ
    from the anchor road) before being accepted into that bin.

    Road geometries are projected and spatially indexed (`shapely.STRtree`)
    exactly once up front, not per candidate -- this region has ~16,700
    real OSM road features in the training bbox, and a naive per-candidate
    "reproject every road, scan linearly for the minimum" (what
    `_nearest_distance_km` does, fine for its original one-call-per-point
    use in `feature_extraction.py`) becomes a real O(candidates x roads)
    reprojection blowup once called for every rejection-sampling attempt
    here -- confirmed live: the first, un-indexed version of this function
    didn't finish within two minutes on this exact dataset. `STRtree.nearest`
    gives an O(log n) query per candidate instead."""
    rng = rng or random.Random()
    min_lon, min_lat, max_lon, max_lat = bbox

    dated_positives = [p for p in positives if p.reference_date is not None]
    if not dated_positives:
        raise ValueError("cannot generate negatives -- no positive sample has a real reference_date to draw from")
    min_epoch = min(p.reference_date.timestamp() for p in dated_positives)
    max_epoch = max(p.reference_date.timestamp() for p in dated_positives)

    if not road_geoms_4326:
        raise ValueError("cannot road-match negatives -- no real road geometries available in this bbox")

    to_proj = Transformer.from_crs("EPSG:4326", crs_projected, always_xy=True)
    to_wgs84 = Transformer.from_crs(crs_projected, "EPSG:4326", always_xy=True)
    road_geoms_proj = [shapely_transform(lambda x, y, z=None: to_proj.transform(x, y), g) for g in road_geoms_4326]
    road_weights = [max(g.length, 1e-9) for g in road_geoms_proj]
    road_tree = STRtree(road_geoms_proj)

    def _project(lat: float, lon: float) -> Point:
        x, y = to_proj.transform(lon, lat)
        return Point(x, y)

    def _unproject(point_proj: Point) -> tuple[float, float]:
        lon, lat = to_wgs84.transform(point_proj.x, point_proj.y)
        return lat, lon

    def _dist_km(point_proj: Point) -> float:
        idx = road_tree.nearest(point_proj)
        return point_proj.distance(road_geoms_proj[idx]) / 1000.0

    pos_road_km = sorted(_dist_km(_project(p.lat, p.lon)) for p in positives)
    if not pos_road_km:
        raise ValueError("no positives have a computable road distance -- cannot build bins")
    # Degrades gracefully for a small sample (e.g. --dry-run's 2 positives)
    # rather than hard-failing -- fewer, coarser bins still match the
    # negative distribution's shape to the positives', just less finely.
    n_bins = min(n_bins, len(pos_road_km))

    # Quantile bin edges from the real positive distribution -- each bin
    # spans an equal *count* of positives, not an equal km width, so a
    # tight cluster of near-road positives gets several fine bins instead
    # of being absorbed into one coarse one.
    edges = [pos_road_km[min(int(q * len(pos_road_km) / n_bins), len(pos_road_km) - 1)] for q in range(n_bins)]
    edges.append(pos_road_km[-1] + 0.001)  # inclusive upper bound on the last bin
    bin_counts = [
        sum(1 for d in pos_road_km if edges[i] <= d < edges[i + 1]) for i in range(n_bins)
    ]
    total = sum(bin_counts) or 1
    bin_quotas = [round(count * c / total) for c in bin_counts]
    # Rounding can leave the total a little short/long of `count` -- top up
    # or trim from the largest bin(s) rather than silently returning the
    # wrong count.
    while sum(bin_quotas) < count:
        bin_quotas[bin_counts.index(max(bin_counts))] += 1
    while sum(bin_quotas) > count:
        bin_quotas[bin_quotas.index(max(bin_quotas))] -= 1

    negatives: list[SamplePoint] = []
    max_attempts_per_negative = 300
    for bin_idx in range(n_bins):
        lo, hi = edges[bin_idx], edges[bin_idx + 1]
        needed = bin_quotas[bin_idx]
        got = 0
        attempts = 0
        while got < needed and attempts < needed * max_attempts_per_negative:
            attempts += 1
            candidate_proj = _interpolate_offset_point_proj(rng, road_geoms_proj, road_weights, lo, hi)
            lat, lon = _unproject(candidate_proj)
            if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
                continue
            if any(haversine_km(lat, lon, p.lat, p.lon) < exclusion_km for p in positives):
                continue
            actual_km = _dist_km(candidate_proj)
            if not (lo <= actual_km < hi):
                continue
            epoch = rng.uniform(min_epoch, max_epoch)
            negatives.append(
                SamplePoint(
                    point_id=f"neg_{len(negatives):04d}",
                    lat=lat, lon=lon, label=0,
                    reference_date=datetime.fromtimestamp(epoch, tz=dated_positives[0].reference_date.tzinfo),
                    source="generated_pseudo_absence_road_matched",
                )
            )
            got += 1
        if got < needed:
            raise ValueError(
                f"road-matched bin {bin_idx} ([{lo:.3f}, {hi:.3f})km): only generated {got}/{needed} negatives "
                f"after {attempts} attempts -- this distance range may be geometrically hard to hit "
                "(e.g. exclusion zones dominating a narrow band) with the current road geometry"
            )
    return negatives
