from app.ingestion.landsat_hls import _band_urls, _footprint_from_umm

# Real UMM structure shape, verified live against a real HLSL30 CMR search result.
REAL_ENTRY = {
    "umm": {
        "GranuleUR": "HLS.L30.T43SCV.2026156T054651.v2.0",
        "RelatedUrls": [
            {
                "URL": "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/HLSL30.020/"
                "HLS.L30.T43SCV.2026156T054651.v2.0/HLS.L30.T43SCV.2026156T054651.v2.0.B04.tif"
            },
            {
                "URL": "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/HLSL30.020/"
                "HLS.L30.T43SCV.2026156T054651.v2.0/HLS.L30.T43SCV.2026156T054651.v2.0.B05.tif"
            },
            {
                "URL": "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/HLSL30.020/"
                "HLS.L30.T43SCV.2026156T054651.v2.0/HLS.L30.T43SCV.2026156T054651.v2.0.B02.tif"
            },
            {
                "URL": "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/HLSL30.020/"
                "HLS.L30.T43SCV.2026156T054651.v2.0/HLS.L30.T43SCV.2026156T054651.v2.0.B03.tif"
            },
            {
                "URL": "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/HLSL30.020/"
                "HLS.L30.T43SCV.2026156T054651.v2.0/HLS.L30.T43SCV.2026156T054651.v2.0.B06.tif"
            },
            {
                "URL": "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/HLSL30.020/"
                "HLS.L30.T43SCV.2026156T054651.v2.0/HLS.L30.T43SCV.2026156T054651.v2.0.Fmask.tif"
            },
            {
                "URL": "s3://lp-prod-protected/HLSL30.020/HLS.L30.T43SCV.2026156T054651.v2.0/"
                "HLS.L30.T43SCV.2026156T054651.v2.0.B04.tif"
            },
        ],
        "SpatialExtent": {
            "HorizontalSpatialDomain": {
                "Geometry": {
                    "GPolygons": [
                        {
                            "Boundary": {
                                "Points": [
                                    {"Longitude": 72.9, "Latitude": 34.7},
                                    {"Longitude": 73.9, "Latitude": 34.7},
                                    {"Longitude": 73.9, "Latitude": 35.7},
                                    {"Longitude": 72.9, "Latitude": 35.7},
                                    {"Longitude": 72.9, "Latitude": 34.7},
                                ]
                            }
                        }
                    ]
                }
            }
        },
    }
}


def test_band_urls_maps_real_band_codes_to_canonical_keys():
    urls = _band_urls(REAL_ENTRY)
    assert urls["red"].endswith("B04.tif")
    assert urls["nir"].endswith("B05.tif")
    assert urls["blue"].endswith("B02.tif")
    assert urls["green"].endswith("B03.tif")
    assert urls["swir16"].endswith("B06.tif")


def test_band_urls_excludes_s3_links_and_fmask():
    urls = _band_urls(REAL_ENTRY)
    assert all(u.startswith("https://") for u in urls.values())
    assert "fmask" not in urls
    assert len(urls) == 5


def test_band_urls_empty_for_missing_related_urls():
    assert _band_urls({"umm": {}}) == {}


def test_footprint_from_umm_builds_real_polygon():
    polygon = _footprint_from_umm(REAL_ENTRY)
    assert polygon is not None
    minx, miny, maxx, maxy = polygon.bounds
    assert (minx, miny, maxx, maxy) == (72.9, 34.7, 73.9, 35.7)


def test_footprint_from_umm_none_when_missing():
    assert _footprint_from_umm({"umm": {}}) is None
