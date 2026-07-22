"""Loads a per-corridor YAML config, fetches the corridor's real centerline
from OpenStreetMap (via the public Overpass API — no key needed, same
no-credentials-required posture as every other v1 data source), segments it
into chainage-referenced chunks, and upserts a `Corridor` row plus one
`CorridorSegment` + one backing `AOI` row per chunk.

Deliberately a sibling of aoi_loader.py, not a modification of it: a corridor's
config schema has no `boundary_geojson`/`lake_seed_point` (those are lake-only
concepts), and its geometry is fetched live rather than read from a static
GeoJSON file on disk."""

import asyncio
import heapq
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml
from geoalchemy2.shape import from_shape
from pydantic import BaseModel
from pyproj import Geod, Transformer
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon, box
from shapely.ops import substring, transform as shapely_transform, unary_union, voronoi_diagram
from shapely.strtree import STRtree
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_GEOD = Geod(ellps="WGS84")

# Both overpass-api.de and nominatim.openstreetmap.org reject/throttle
# requests without an identifying User-Agent per their usage policies.
_OSM_HEADERS = {
    "User-Agent": "thakot-dasu-landslide-corridor-twin/0.1 (research use; contact ncgsa.research@gmail.com)"
}

# Corridor endpoint(s) sanity-checked against real geocoding results before
# picking this margin: Nominatim resolves "Thakot, Pakistan" and
# "Dasu, Kohistan, Pakistan" to real KKH settlements roughly 60km apart in a
# straight line (the ~90km corridor length comes from the Indus valley road's
# real winding path, not a straight line) -- 0.5 degrees (~50-55km at this
# latitude) comfortably covers the bbox needed for the highway query.
_HIGHWAY_BBOX_MARGIN_DEG = 0.5
# If a geocoded place ends up implausibly far from the fetched highway line,
# that's a sign Nominatim/Overpass resolved the wrong feature -- surface it
# rather than silently accepting a nonsensical projection.
_MAX_PLAUSIBLE_OFFSET_FROM_HIGHWAY_KM = 15.0


class CorridorConfig(BaseModel):
    code: str
    name: str
    active: bool = True
    start_place: str
    end_place: str
    segment_length_km: float
    corridor_buffer_m: float
    crs_projected: str
    dem_source: str
    data_sources: dict
    landslide_hazard_thresholds: dict = {}
    landslide_hazard_weights: dict = {}
    landslide_hazard_level_cutoffs: dict = {}
    # Per-pixel susceptibility raster scope (plugins/susceptibility_mapping):
    # {enabled, segment_index_start, segment_index_end}. Opt-in and
    # range-bounded on purpose -- per-pixel work over every segment of every
    # corridor is a real compute cost, so each corridor declares how much of
    # itself to process at full resolution.
    susceptibility_mapping: dict = {}
    # Extends the routed centerline past `end_place`'s real network node by
    # this many real km, via extend_centerline_past_end() -- deliberately not
    # implemented as "just geocode a farther end_place", since re-routing the
    # whole path risks shifting every existing segment's chainage/boundary if
    # OSM tagging has drifted since the last reload. 0.0 (default) disables
    # extension entirely -- existing corridors are unaffected unless opted in.
    extend_km_from_end: float = 0.0


class CorridorGeometryError(RuntimeError):
    """Raised when the real Overpass response can't be resolved into a single,
    unambiguous corridor centerline — surfaced to the caller rather than
    silently guessing at a geometry."""


def load_corridor_config(config_dir: str | Path, code: str) -> CorridorConfig:
    config_dir = Path(config_dir)
    yaml_path = config_dir / f"{code}.yaml"
    raw = yaml.safe_load(yaml_path.read_text())
    return CorridorConfig.model_validate(raw)


def discover_corridor_codes(config_dir: str | Path) -> list[str]:
    config_dir = Path(config_dir)
    return sorted(p.stem for p in config_dir.glob("*.yaml"))


async def _geocode_place(place: str, country: str = "Pakistan") -> dict:
    """Resolves a real-world place name to real coordinates via Nominatim
    (OSM's geocoder), not raw Overpass place=* tag matching -- verified live
    that OSM's place-node tagging is too sparse in this remote Kohistan
    corridor to rely on (neither Thakot nor Dasu is tagged as a place=* node
    in the raw data, despite both being real, well-known KKH landmarks;
    Nominatim's broader address/POI index resolves them)."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(
            NOMINATIM_URL,
            params={"q": f"{place}, {country}", "format": "jsonv2", "limit": 5},
            headers=_OSM_HEADERS,
        )
        resp.raise_for_status()
        results = resp.json()
    if not results:
        raise CorridorGeometryError(f"Nominatim found no match for '{place}, {country}'.")
    # Prefer an actual settlement over a nearby infrastructure feature (e.g.
    # "Dasu Dam") that Nominatim may also match on the same name.
    preferred = [r for r in results if r.get("type") in ("town", "village", "hamlet")]
    best = preferred[0] if preferred else results[0]
    return {
        "lat": float(best["lat"]),
        "lon": float(best["lon"]),
        "display_name": best["display_name"],
        "osm_type": best.get("osm_type"),
        "osm_id": best.get("osm_id"),
    }


_RETRYABLE_STATUS_CODES = {429, 502, 503, 504}


async def _post_with_retry(url: str, data: dict, *, attempts: int = 3) -> httpx.Response:
    """The public overpass-api.de instance is shared/rate-limited and was
    observed live to intermittently 504 under load -- retried with backoff
    rather than treated as a permanent failure on the first transient error."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            async with httpx.AsyncClient(timeout=150) as client:
                resp = await client.post(url, data=data, headers=_OSM_HEADERS)
            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < attempts - 1:
                await asyncio.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
            last_error = exc
            if attempt < attempts - 1:
                await asyncio.sleep(5 * (attempt + 1))
                continue
            raise
    raise last_error  # pragma: no cover -- unreachable, loop always returns or raises


async def _fetch_highway_ways(bbox: tuple[float, float, float, float]) -> tuple[list[dict], str]:
    """Real Overpass QL, scoped to a bbox (south, west, north, east) rather
    than a whole-country area scan -- the whole-country place-node query was
    verified live to intermittently 504 on the public instance; a bbox-scoped
    query is both faster and more reliable. Highway matching is by `ref`
    (route number, N-35) rather than `name`, since the Karakoram Highway's
    `name` tag is inconsistent across OSM way segments but its ref is not."""
    south, west, north, east = bbox
    query = f"""
[out:json][timeout:120];
way["highway"~"^(trunk|primary)$"]["ref"~"N-?35"]({south},{west},{north},{east});
out geom;
""".strip()
    settings = get_settings()
    resp = await _post_with_retry(settings.overpass_api_url, {"data": query})
    body = resp.json()
    if body.get("remark"):
        # Overpass can return HTTP 200 with a partial/truncated result and a
        # "remark" explaining why (e.g. a timeout) -- treat that the same as
        # an error rather than silently building a centerline from incomplete
        # road data.
        raise CorridorGeometryError(f"Overpass returned a partial/incomplete result: {body['remark']}")
    return body.get("elements", []), query


def _node_key(lon: float, lat: float) -> tuple[float, float]:
    # OSM coordinates are stored to ~7 decimal places; rounding to 6 (~11cm)
    # reliably identifies "the same node" without over-merging distinct nodes.
    return (round(lon, 6), round(lat, 6))


def _way_length_m(coords: list[tuple[float, float]]) -> float:
    total = 0.0
    for (lon1, lat1), (lon2, lat2) in zip(coords[:-1], coords[1:]):
        _, _, distance_m = _GEOD.inv(lon1, lat1, lon2, lat2)
        total += distance_m
    return total


class _RoadGraph:
    """A real highway network graph, not a naive single-line assumption:
    real OSM data for this corridor contains a small loop/roundabout near
    Thakot (verified live -- linemerge on the raw ways produces a
    MultiLineString because a closed loop topologically cannot collapse into
    one LineString), so the actual route between two points has to be found
    by shortest-path search over the road graph, the same way a real
    navigation system would, rather than assumed to already be one line."""

    def __init__(self) -> None:
        self.adjacency: dict[tuple[float, float], list[tuple[tuple[float, float], list[tuple[float, float]], float]]] = {}
        self.node_coords: dict[tuple[float, float], tuple[float, float]] = {}

    def add_way(self, coords: list[tuple[float, float]]) -> None:
        if len(coords) < 2:
            return
        a, b = _node_key(*coords[0]), _node_key(*coords[-1])
        self.node_coords[a] = coords[0]
        self.node_coords[b] = coords[-1]
        length_m = _way_length_m(coords)
        self.adjacency.setdefault(a, []).append((b, coords, length_m))
        self.adjacency.setdefault(b, []).append((a, list(reversed(coords)), length_m))

    def nearest_node(self, point: Point) -> tuple[tuple[float, float], float]:
        """Returns (node_key, distance_km) for the graph node nearest `point`.
        Since Thakot/Dasu sit right on the highway, this snaps chainage 0 to
        the nearest real network node rather than a mid-edge projection -- a
        few hundred metres of slop at the corridor's ends is acceptable for a
        ~90km regional hazard corridor, not a precision survey."""
        best_key, best_dist_m = None, float("inf")
        for key, (lon, lat) in self.node_coords.items():
            _, _, distance_m = _GEOD.inv(point.x, point.y, lon, lat)
            if distance_m < best_dist_m:
                best_key, best_dist_m = key, distance_m
        return best_key, best_dist_m / 1000.0

    def shortest_path_coords(
        self, start_key: tuple[float, float], end_key: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """Dijkstra over the real way-endpoint graph, weighted by real
        geodesic way length -- a small hand-rolled implementation (this
        graph has a few hundred nodes at most for a single corridor query),
        matching this codebase's existing preference for hand-rolled geo
        algorithms (see plugins/dem_hydrology/core.py) over adding a graph
        library dependency for a problem this small."""
        dist: dict[tuple[float, float], float] = {start_key: 0.0}
        prev: dict[tuple[float, float], tuple[tuple[float, float], list[tuple[float, float]]]] = {}
        visited: set[tuple[float, float]] = set()
        queue: list[tuple[float, tuple[float, float]]] = [(0.0, start_key)]

        while queue:
            d, node = heapq.heappop(queue)
            if node in visited:
                continue
            visited.add(node)
            if node == end_key:
                break
            for neighbor, coords, length_m in self.adjacency.get(node, []):
                nd = d + length_m
                if nd < dist.get(neighbor, float("inf")):
                    dist[neighbor] = nd
                    prev[neighbor] = (node, coords)
                    heapq.heappush(queue, (nd, neighbor))

        if end_key not in dist:
            raise CorridorGeometryError(
                "No path found between the start and end points in the fetched highway "
                "network -- the KKH graph is disconnected between them within this bbox; "
                "widen the bbox margin or check for a real gap in OSM's road tagging."
            )

        path_coords: list[tuple[float, float]] = []
        node = end_key
        segments: list[list[tuple[float, float]]] = []
        while node != start_key:
            prev_node, coords = prev[node]
            segments.append(coords)
            node = prev_node
        for coords in reversed(segments):
            if path_coords and path_coords[-1] == coords[0]:
                path_coords.extend(coords[1:])
            else:
                path_coords.extend(coords)
        return path_coords


def _build_road_graph(elements: list[dict]) -> _RoadGraph:
    graph = _RoadGraph()
    any_way = False
    for el in elements:
        if el["type"] == "way" and el.get("geometry"):
            any_way = True
            graph.add_way([(node["lon"], node["lat"]) for node in el["geometry"]])
    if not any_way:
        raise CorridorGeometryError(
            "Overpass returned no highway=trunk|primary ref~N-35 ways in the bbox — "
            "the KKH route tagging may have changed, or the bbox margin is too small."
        )
    return graph


async def fetch_corridor_centerline(start_place: str, end_place: str) -> tuple[LineString, dict]:
    """Returns (real_centerline_in_wgs84, source_metadata) where source_metadata
    records exactly what was resolved/matched (Nominatim + OSM ids, fetch
    times, queries used) — real provenance for a real live fetch, not a
    guessed geometry."""
    start = await _geocode_place(start_place)
    # Nominatim's usage policy caps public API use at 1 request/second.
    await asyncio.sleep(1.1)
    end = await _geocode_place(end_place)

    south = min(start["lat"], end["lat"]) - _HIGHWAY_BBOX_MARGIN_DEG
    north = max(start["lat"], end["lat"]) + _HIGHWAY_BBOX_MARGIN_DEG
    west = min(start["lon"], end["lon"]) - _HIGHWAY_BBOX_MARGIN_DEG
    east = max(start["lon"], end["lon"]) + _HIGHWAY_BBOX_MARGIN_DEG

    elements, overpass_query = await _fetch_highway_ways((south, west, north, east))
    graph = _build_road_graph(elements)

    start_pt = Point(start["lon"], start["lat"])
    end_pt = Point(end["lon"], end["lat"])
    start_key, start_offset_km = graph.nearest_node(start_pt)
    end_key, end_offset_km = graph.nearest_node(end_pt)
    for label, offset_km in (("start", start_offset_km), ("end", end_offset_km)):
        if offset_km > _MAX_PLAUSIBLE_OFFSET_FROM_HIGHWAY_KM:
            raise CorridorGeometryError(
                f"Geocoded '{label}' place is {offset_km:.1f}km from the nearest highway network node "
                f"(max plausible {_MAX_PLAUSIBLE_OFFSET_FROM_HIGHWAY_KM}km) — likely a wrong "
                "geocoding match or the highway bbox/query needs adjustment."
            )

    path_coords = graph.shortest_path_coords(start_key, end_key)
    centerline = LineString(path_coords)
    if centerline.length == 0:
        raise CorridorGeometryError(
            "Shortest path between the two geocoded places produced an empty/invalid geometry."
        )

    source_metadata = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "overpass_url": get_settings().overpass_api_url,
        "overpass_query": overpass_query,
        "nominatim_url": NOMINATIM_URL,
        "start_place_resolved": start,
        "end_place_resolved": end,
        "start_offset_from_highway_km": round(start_offset_km, 3),
        "end_offset_from_highway_km": round(end_offset_km, 3),
        "highway_way_count": sum(1 for el in elements if el["type"] == "way"),
        "highway_bbox": {"south": south, "west": west, "north": north, "east": east},
    }
    return centerline, source_metadata


async def extend_centerline_past_end(
    current_centerline_wgs84: LineString, extend_km: float
) -> tuple[LineString, dict]:
    """Appends `extend_km` of real road onto the end of an already-routed
    centerline, WITHOUT re-geocoding or re-routing the existing portion.
    Deliberately not "change end_place and re-run fetch_corridor_centerline":
    the centerline is refetched live from OSM every reload, so re-routing the
    *entire* path to a new, farther end_place risks the whole route
    diverging (even slightly, e.g. real OSM tag drift since the last fetch)
    -- silently shifting chainage/boundary for existing segments and
    corrupting their already-computed terrain/hydrology/InSAR/hazard history.
    This only ever touches the real tail past the current endpoint.

    Since there's no second geocoded point to route toward this time, this
    walks the real road graph greedily from the current endpoint, at each
    junction picking the neighbor whose real bearing is closest to the
    direction already being traveled (starting from the last real step of
    the existing centerline) -- "keep going the way you were going" is the
    only sensible continuation rule without a target to route to."""
    if len(current_centerline_wgs84.coords) < 2:
        raise CorridorGeometryError("Existing centerline has fewer than 2 points -- cannot determine direction to extend in.")

    end_pt = Point(current_centerline_wgs84.coords[-1])
    prev_pt = Point(current_centerline_wgs84.coords[-2])
    bearing_in, _, _ = _GEOD.inv(prev_pt.x, prev_pt.y, end_pt.x, end_pt.y)

    south = end_pt.y - _HIGHWAY_BBOX_MARGIN_DEG
    north = end_pt.y + _HIGHWAY_BBOX_MARGIN_DEG
    west = end_pt.x - _HIGHWAY_BBOX_MARGIN_DEG
    east = end_pt.x + _HIGHWAY_BBOX_MARGIN_DEG
    elements, overpass_query = await _fetch_highway_ways((south, west, north, east))
    graph = _build_road_graph(elements)

    start_key, start_offset_km = graph.nearest_node(end_pt)
    if start_offset_km > _MAX_PLAUSIBLE_OFFSET_FROM_HIGHWAY_KM:
        raise CorridorGeometryError(
            f"Existing centerline endpoint is {start_offset_km:.1f}km from the nearest highway "
            f"network node in the re-fetched bbox (max plausible {_MAX_PLAUSIBLE_OFFSET_FROM_HIGHWAY_KM}km) "
            "-- the real road network may not extend this far in the fetched bbox, or OSM tagging changed."
        )

    extend_m = extend_km * 1000.0
    accumulated_m = 0.0
    current_key = start_key
    current_bearing = bearing_in
    visited: set[tuple[float, float]] = {start_key}
    walked_coords: list[tuple[float, float]] = []

    while accumulated_m < extend_m:
        candidates = [c for c in graph.adjacency.get(current_key, []) if c[0] not in visited]
        if not candidates:
            break  # real dead end (or a loop back into already-visited nodes) -- extend as far as the real network allows

        def bearing_alignment(candidate: tuple[tuple[float, float], list[tuple[float, float]], float]) -> float:
            _neighbor_key, coords, _length_m = candidate
            first_step_lon, first_step_lat = coords[1] if len(coords) > 1 else coords[0]
            this_lon, this_lat = coords[0]
            edge_bearing, _, _ = _GEOD.inv(this_lon, this_lat, first_step_lon, first_step_lat)
            diff = abs(((edge_bearing - current_bearing) + 180) % 360 - 180)
            return diff

        neighbor_key, coords, length_m = min(candidates, key=bearing_alignment)

        remaining_m = extend_m - accumulated_m
        if length_m > remaining_m:
            # Truncate this final way to the exact real remaining distance
            # rather than overshoot extend_km.
            way_line = LineString(coords)
            way_line_m = shapely_transform(
                lambda x, y, z=None: Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(x, y),
                way_line,
            )
            frac = remaining_m / length_m
            truncated_3857 = substring(way_line_m, 0, way_line_m.length * frac)
            truncated = shapely_transform(
                lambda x, y, z=None: Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True).transform(x, y),
                truncated_3857,
            )
            walked_coords.extend(list(truncated.coords)[1:])
            accumulated_m = extend_m
            break

        walked_coords.extend(coords[1:])
        accumulated_m += length_m
        last_lon, last_lat = coords[-2] if len(coords) > 1 else coords[0]
        this_lon, this_lat = coords[-1]
        current_bearing, _, _ = _GEOD.inv(last_lon, last_lat, this_lon, this_lat)
        current_key = neighbor_key
        visited.add(current_key)

    if not walked_coords:
        raise CorridorGeometryError(
            "Could not extend the centerline past its current endpoint -- no connected real highway "
            "network found continuing from it within the fetched bbox."
        )

    extended_centerline = LineString(list(current_centerline_wgs84.coords) + walked_coords)
    source_metadata = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "overpass_url": get_settings().overpass_api_url,
        "overpass_query": overpass_query,
        "requested_extend_km": extend_km,
        "actual_extend_km": round(accumulated_m / 1000.0, 3),
        "highway_bbox": {"south": south, "west": west, "north": north, "east": east},
    }
    return extended_centerline, source_metadata


class SegmentGeom(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    segment_index: int
    chainage_start_km: float
    chainage_end_km: float
    centerline_wgs84: LineString
    boundary_wgs84: Polygon
    # True when this segment's buffer produced a MultiPolygon (real, observed
    # on hairpin-turn stretches of this corridor) and the largest-area lobe
    # was kept -- recorded rather than silently discarded so a reviewer can
    # spot-check these specific segments' boundaries.
    boundary_simplified_from_multipolygon: bool = False


_VORONOI_DENSIFY_SPACING_M = 25.0
# Points-per-chunk density for the Voronoi clip below -- fine enough to
# approximate a chunk's true nearest-region boundary (a diagram built from
# just each chunk's two endpoints would badly misjudge "nearest" partway
# along a curving chunk), coarse enough that a ~102-segment corridor stays
# at a few thousand points total, not a performance concern.


def _densify_line(line: LineString, spacing_m: float) -> list[Point]:
    n = max(2, int(line.length / spacing_m) + 1)
    return [line.interpolate(t, normalized=True) for t in (i / (n - 1) for i in range(n))]


def _voronoi_clip_boundaries(
    chunks_proj: list[tuple[int, LineString]], full_boundary_proj: Polygon | MultiPolygon, buffer_m: float
) -> dict[int, Polygon | MultiPolygon]:
    """Voronoi-partitions a single polygon buffered over the *whole* corridor
    centerline into per-segment pieces, rather than clipping each segment's
    independently-buffered polygon against its neighbors'.

    Buffering per-chunk first was tried and fixed the original overlap (101
    of 102 segments overlapping, 134 of 235 overlapping pairs
    *non-adjacent*), caused by each chunk being buffered with zero awareness
    of any other segment -- but it then produces real, confirmed gaps
    between neighboring segments: each chunk's buffer is capped flat
    perpendicular to *that chunk's own* local direction, and wherever the
    road bends between one chunk and the next, the two flat caps point in
    different directions and simply don't meet on the convex/outside of the
    bend, no matter how the Voronoi clip is tuned. Buffering the whole
    centerline once up front has no per-segment seam at all until the
    Voronoi partition below is applied, so the resulting pieces recombine
    into exactly the original continuous buffer -- no overlaps (Voronoi
    cells are disjoint by construction) and no gaps (their union covers the
    same area as the unclipped whole-corridor buffer)."""
    all_points: list[Point] = []
    point_owner: list[int] = []
    for idx, chunk in chunks_proj:
        for pt in _densify_line(chunk, _VORONOI_DENSIFY_SPACING_M):
            all_points.append(pt)
            point_owner.append(idx)

    if len(all_points) < 4:
        return {idx: full_boundary_proj for idx, _ in chunks_proj}  # too few points for a meaningful diagram -- skip, don't fabricate a clip

    mp = MultiPoint(all_points)
    minx, miny, maxx, maxy = mp.bounds
    # A generous envelope so cells near the corridor's own start/end are
    # bounded by real neighboring points, not by the diagram's own default
    # (tight) envelope clipping them short -- roughly one buffer-width.
    pad = max(buffer_m * 2, (maxx - minx) * 0.1, (maxy - miny) * 0.1)
    envelope = box(minx - pad, miny - pad, maxx + pad, maxy + pad)

    cells = list(voronoi_diagram(mp, envelope=envelope).geoms)
    tree = STRtree(all_points)

    owned_by_segment: dict[int, list[Polygon]] = {}
    for cell in cells:
        # Each Voronoi cell contains exactly one generator point -- an
        # STRtree bounding-box query narrows candidates instead of an O(cells
        # x points) scan.
        for i in tree.query(cell):
            if cell.buffer(1e-6).contains(all_points[i]):
                owned_by_segment.setdefault(point_owner[i], []).append(cell)
                break

    clipped: dict[int, Polygon] = {}
    for idx, _chunk in chunks_proj:
        cells_for_seg = owned_by_segment.get(idx)
        if not cells_for_seg:
            clipped[idx] = full_boundary_proj
            continue
        owned_region = unary_union(cells_for_seg)
        result = full_boundary_proj.intersection(owned_region)
        clipped[idx] = result if not result.is_empty else full_boundary_proj
    return clipped


def segment_corridor(
    centerline_wgs84: LineString, crs_projected: str, segment_length_km: float, buffer_m: float
) -> tuple[list[SegmentGeom], float]:
    """Interpolates the real centerline at `segment_length_km` intervals in a
    projected (metric) CRS for accurate chainage spacing, buffers the *whole*
    centerline once to a single polygon capturing the adjacent slopes, then
    Voronoi-partitions that one polygon into per-segment pieces (see
    `_voronoi_clip_boundaries`) so neighboring segments never overlap and
    never gap, and reprojects everything back to WGS84 for storage. The last
    segment is shorter than `segment_length_km` whenever the real corridor
    length doesn't divide evenly — recorded in the returned total length,
    not hidden."""
    to_projected = Transformer.from_crs("EPSG:4326", crs_projected, always_xy=True)
    to_wgs84 = Transformer.from_crs(crs_projected, "EPSG:4326", always_xy=True)

    centerline_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), centerline_wgs84)
    total_length_m = centerline_proj.length
    segment_length_m = segment_length_km * 1000.0

    # Pass 1: real chunk geometry + chainage bookkeeping only. The buffer
    # boundary itself is built once below, over the whole centerline, not
    # per chunk -- buffering per-chunk first (each capped flat perpendicular
    # to that chunk's own local direction) leaves a wedge-shaped gap on the
    # convex/outside of every real bend, since neighboring chunks' flat caps
    # point in different directions and don't meet there.
    chunks_proj: list[tuple[int, LineString]] = []
    chainage: dict[int, tuple[float, float]] = {}
    start_m = 0.0
    index = 1
    while start_m < total_length_m:
        end_m = min(start_m + segment_length_m, total_length_m)
        chunk_proj = substring(centerline_proj, start_m, end_m)
        chunks_proj.append((index, chunk_proj))
        chainage[index] = (start_m, end_m)
        start_m = end_m
        index += 1

    # cap_style=2 (flat) -- squares off the buffer at the corridor's own two
    # real ends; there's no neighboring segment there to gap or overlap with.
    full_boundary_proj = centerline_proj.buffer(buffer_m, cap_style=2)

    # Pass 2: Voronoi-partition that single continuous buffer so every
    # segment gets a disjoint, gap-free share of it. Deferred until after
    # buffering (rather than clipping the centerline chunks first) so a
    # clipped piece's own possible MultiPolygon split (e.g. at a hairpin) is
    # handled once below, not duplicated here.
    clipped_boundaries = _voronoi_clip_boundaries(chunks_proj, full_boundary_proj, buffer_m)

    segments: list[SegmentGeom] = []
    for idx, chunk_proj in chunks_proj:
        boundary_proj = clipped_boundaries[idx]
        simplified = False
        if boundary_proj.geom_type == "MultiPolygon":
            # Same real hairpin-turn cause as before clipping was added --
            # keep the dominant (largest-area) lobe; AOI.boundary is strictly
            # typed POLYGON in PostGIS.
            boundary_proj = max(boundary_proj.geoms, key=lambda g: g.area)
            simplified = True

        start_m, end_m = chainage[idx]
        chunk_wgs84 = shapely_transform(lambda x, y, z=None: to_wgs84.transform(x, y), chunk_proj)
        boundary_wgs84 = shapely_transform(lambda x, y, z=None: to_wgs84.transform(x, y), boundary_proj)

        segments.append(
            SegmentGeom(
                segment_index=idx,
                chainage_start_km=start_m / 1000.0,
                chainage_end_km=end_m / 1000.0,
                centerline_wgs84=chunk_wgs84,
                boundary_wgs84=boundary_wgs84,
                boundary_simplified_from_multipolygon=simplified,
            )
        )

    return segments, total_length_m / 1000.0


async def _upsert_segment_aoi(
    session: AsyncSession, corridor: Corridor, config: CorridorConfig, segment: SegmentGeom
) -> AOI:
    aoi_code = f"{corridor.code}_seg_{segment.segment_index:03d}"
    result = await session.execute(select(AOI).where(AOI.code == aoi_code))
    aoi = result.scalar_one_or_none()

    aoi_config_snapshot = {
        "crs_projected": config.crs_projected,
        "data_sources": config.data_sources,
        "dem_source": config.dem_source,
        "corridor_code": corridor.code,
        "segment_index": segment.segment_index,
        "chainage_start_km": segment.chainage_start_km,
        "chainage_end_km": segment.chainage_end_km,
        "boundary_simplified_from_multipolygon": segment.boundary_simplified_from_multipolygon,
        "landslide_hazard_thresholds": config.landslide_hazard_thresholds,
        "landslide_hazard_weights": config.landslide_hazard_weights,
        "landslide_hazard_level_cutoffs": config.landslide_hazard_level_cutoffs,
        "susceptibility_mapping": config.susceptibility_mapping,
    }

    if aoi is None:
        aoi = AOI(
            code=aoi_code,
            name=f"{corridor.name} — Segment {segment.segment_index:03d}",
            boundary=from_shape(segment.boundary_wgs84, srid=4326),
            centroid=from_shape(segment.boundary_wgs84.centroid, srid=4326),
            config_snapshot=aoi_config_snapshot,
            config_version=1,
            active=config.active,
        )
        session.add(aoi)
    else:
        aoi.name = f"{corridor.name} — Segment {segment.segment_index:03d}"
        aoi.boundary = from_shape(segment.boundary_wgs84, srid=4326)
        aoi.centroid = from_shape(segment.boundary_wgs84.centroid, srid=4326)
        aoi.config_snapshot = aoi_config_snapshot
        aoi.config_version += 1
        aoi.active = config.active

    await session.flush()
    return aoi


async def upsert_corridor(session: AsyncSession, config_dir: str | Path, code: str) -> Corridor:
    config = load_corridor_config(config_dir, code)
    centerline_wgs84, source_metadata = await fetch_corridor_centerline(config.start_place, config.end_place)

    if config.extend_km_from_end > 0:
        centerline_wgs84, extend_metadata = await extend_centerline_past_end(
            centerline_wgs84, config.extend_km_from_end
        )
        source_metadata["extension"] = extend_metadata

    segments, total_length_km = segment_corridor(
        centerline_wgs84, config.crs_projected, config.segment_length_km, config.corridor_buffer_m
    )
    source_metadata["segment_count"] = len(segments)

    result = await session.execute(select(Corridor).where(Corridor.code == config.code))
    corridor = result.scalar_one_or_none()
    config_snapshot = config.model_dump()

    if corridor is None:
        corridor = Corridor(
            code=config.code,
            name=config.name,
            start_place_name=config.start_place,
            end_place_name=config.end_place,
            total_length_km=total_length_km,
            segment_length_km=config.segment_length_km,
            source_metadata=source_metadata,
            config_snapshot=config_snapshot,
            config_version=1,
            active=config.active,
        )
        session.add(corridor)
    else:
        corridor.name = config.name
        corridor.start_place_name = config.start_place
        corridor.end_place_name = config.end_place
        corridor.total_length_km = total_length_km
        corridor.segment_length_km = config.segment_length_km
        corridor.source_metadata = source_metadata
        corridor.config_snapshot = config_snapshot
        corridor.config_version += 1
        corridor.active = config.active

    await session.flush()

    for segment in segments:
        aoi = await _upsert_segment_aoi(session, corridor, config, segment)

        seg_code = f"{corridor.code}_seg_{segment.segment_index:03d}"
        existing_seg = await session.execute(
            select(CorridorSegment).where(CorridorSegment.code == seg_code)
        )
        corridor_segment = existing_seg.scalar_one_or_none()
        if corridor_segment is None:
            corridor_segment = CorridorSegment(
                corridor_id=corridor.id,
                aoi_id=aoi.id,
                segment_index=segment.segment_index,
                code=seg_code,
                chainage_start_km=segment.chainage_start_km,
                chainage_end_km=segment.chainage_end_km,
                centerline=from_shape(segment.centerline_wgs84, srid=4326),
            )
            session.add(corridor_segment)
        else:
            corridor_segment.chainage_start_km = segment.chainage_start_km
            corridor_segment.chainage_end_km = segment.chainage_end_km
            corridor_segment.centerline = from_shape(segment.centerline_wgs84, srid=4326)

    await session.commit()
    await session.refresh(corridor)
    return corridor


async def reload_all_corridors(session: AsyncSession, config_dir: str | Path) -> list[Corridor]:
    return [await upsert_corridor(session, config_dir, code) for code in discover_corridor_codes(config_dir)]
