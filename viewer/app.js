(function () {
  "use strict";

  const API_BASE = window.API_BASE_URL;
  const AOI_CODE = window.DEFAULT_AOI_CODE;
  const ESRI_ROOT = "https://services.arcgisonline.com/ArcGIS/rest/services";
  const ESRI_ELEVATION_URL =
    "https://elevation3d.arcgis.com/arcgis/rest/services/WorldElevation3D/Terrain3D/ImageServer";

  const statusEl = document.getElementById("status");
  const timelineEl = document.getElementById("timeline");
  const timelineDateEl = document.getElementById("timelineDate");
  const lakeInfoEl = document.getElementById("lakeInfo");
  const riskScoreEl = document.getElementById("riskScore");
  const riskLevelEl = document.getElementById("riskLevel");
  const riskConfidenceEl = document.getElementById("riskConfidence");
  const hillshadeToggleEl = document.getElementById("hillshadeToggle");
  const hillshadeRowEl = document.getElementById("hillshadeRow");
  const hydroToggleEl = document.getElementById("hydroToggle");
  const hydroRowEl = document.getElementById("hydroRow");
  const terrainToggleEl = document.getElementById("terrainToggle");

  function setStatus(text) {
    statusEl.textContent = text;
  }

  async function fetchJson(path) {
    const resp = await fetch(`${API_BASE}${path}`);
    if (!resp.ok) {
      throw new Error(`${path} -> HTTP ${resp.status}`);
    }
    return resp.json();
  }

  // No Cesium Ion token required anywhere below: satellite/topo/streets
  // imagery and the elevation terrain are all served from Esri's/OSM's free
  // no-auth public endpoints, since this is a debug viewer, not a production
  // Ion-backed app.
  const viewer = new Cesium.Viewer("cesiumContainer", {
    baseLayer: false,
    terrainProvider: new Cesium.EllipsoidTerrainProvider(),
    baseLayerPicker: false,
    geocoder: false,
    homeButton: false,
    sceneModePicker: false,
    navigationHelpButton: false,
    animation: false,
    timeline: false,
    fullscreenButton: false,
    infoBox: true,
    selectionIndicator: true,
  });
  viewer.scene.globe.enableLighting = true;

  viewer.camera.flyTo({
    destination: Cesium.Cartesian3.fromDegrees(74.625, 36.355, 15000),
  });

  // --- Base imagery layers (satellite / topographic / streets) -----------

  let activeBaseLayer = null;
  const baseLayerCache = {};

  async function buildBaseLayerProvider(kind) {
    if (kind === "satellite") {
      return Cesium.ArcGisMapServerImageryProvider.fromUrl(`${ESRI_ROOT}/World_Imagery/MapServer`);
    }
    if (kind === "topo") {
      return Cesium.ArcGisMapServerImageryProvider.fromUrl(`${ESRI_ROOT}/World_Topo_Map/MapServer`);
    }
    return new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" });
  }

  async function setBaseLayer(kind) {
    document.querySelectorAll(".baseLayerBtn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.layer === kind);
    });
    if (!baseLayerCache[kind]) {
      try {
        baseLayerCache[kind] = await buildBaseLayerProvider(kind);
      } catch (err) {
        setStatus(`base layer '${kind}' failed to load: ${err.message}`);
        return;
      }
    }
    if (activeBaseLayer) {
      viewer.imageryLayers.remove(activeBaseLayer, true);
    }
    activeBaseLayer = viewer.imageryLayers.addImageryProvider(baseLayerCache[kind]);
    viewer.imageryLayers.lowerToBottom(activeBaseLayer);
  }

  document.querySelectorAll(".baseLayerBtn").forEach((btn) => {
    btn.addEventListener("click", () => setBaseLayer(btn.dataset.layer));
  });

  // --- Real elevation terrain (falls back to flat ellipsoid on failure) --

  let realTerrainProvider = null;
  const flatTerrainProvider = new Cesium.EllipsoidTerrainProvider();

  async function loadRealTerrain() {
    try {
      realTerrainProvider =
        typeof Cesium.ArcGISTiledElevationTerrainProvider.fromUrl === "function"
          ? await Cesium.ArcGISTiledElevationTerrainProvider.fromUrl(ESRI_ELEVATION_URL)
          : new Cesium.ArcGISTiledElevationTerrainProvider({ url: ESRI_ELEVATION_URL });
      if (terrainToggleEl.checked) viewer.terrainProvider = realTerrainProvider;
    } catch (err) {
      setStatus(`terrain elevation unavailable, showing flat globe: ${err.message}`);
      terrainToggleEl.checked = false;
    }
  }

  terrainToggleEl.addEventListener("change", () => {
    viewer.terrainProvider = terrainToggleEl.checked && realTerrainProvider ? realTerrainProvider : flatTerrainProvider;
  });

  // --- DEM hillshade overlay (our own computed Copernicus-DEM product) ---

  let hillshadeLayer = null;

  async function loadHillshadeOverlay() {
    try {
      const meta = await fetchJson(`/aois/${AOI_CODE}/raster/dem_hillshade`);
      const rect = Cesium.Rectangle.fromDegrees(
        meta.bounds.west, meta.bounds.south, meta.bounds.east, meta.bounds.north
      );
      const url = `${API_BASE}${meta.image_url}`;
      const provider =
        typeof Cesium.SingleTileImageryProvider.fromUrl === "function"
          ? await Cesium.SingleTileImageryProvider.fromUrl(url, { rectangle: rect })
          : new Cesium.SingleTileImageryProvider({ url, rectangle: rect });
      hillshadeLayer = viewer.imageryLayers.addImageryProvider(provider);
      hillshadeLayer.show = hillshadeToggleEl.checked;
      hillshadeRowEl.classList.remove("disabled");
    } catch (err) {
      hillshadeRowEl.classList.add("disabled");
      hillshadeToggleEl.disabled = true;
      hillshadeRowEl.title = `DEM hillshade not available yet: ${err.message}`;
    }
  }

  hillshadeToggleEl.addEventListener("change", () => {
    if (hillshadeLayer) hillshadeLayer.show = hillshadeToggleEl.checked;
  });

  // --- Watershed boundary + stream network (DEM-derived hydrology) -------

  let hydroDataSource = null;

  async function loadHydrologyOverlay() {
    try {
      const fc = await fetchJson(`/aois/${AOI_CODE}/vector-features`);
      const hydroFeatures = {
        type: "FeatureCollection",
        features: fc.features.filter(
          (f) => f.properties.feature_type === "watershed_boundary" || f.properties.feature_type === "stream_network"
        ),
      };
      if (hydroFeatures.features.length === 0) {
        hydroRowEl.classList.add("disabled");
        hydroToggleEl.disabled = true;
        hydroRowEl.title = "No watershed/stream data yet — run the dem-hydrology admin trigger";
        return;
      }
      hydroDataSource = await Cesium.GeoJsonDataSource.load(hydroFeatures, {
        stroke: Cesium.Color.CYAN,
        strokeWidth: 2,
        fill: Cesium.Color.CYAN.withAlpha(0.05),
      });
      hydroDataSource.entities.values.forEach((entity) => {
        if (entity.polygon) {
          entity.polygon.fill = new Cesium.ConstantProperty(false);
          entity.polygon.outline = new Cesium.ConstantProperty(true);
          entity.polygon.outlineColor = new Cesium.ConstantProperty(Cesium.Color.ORANGE);
        }
        if (entity.polyline) {
          entity.polyline.width = new Cesium.ConstantProperty(2);
          entity.polyline.material = new Cesium.ColorMaterialProperty(Cesium.Color.CYAN);
        }
      });
      await viewer.dataSources.add(hydroDataSource);
      hydroDataSource.show = hydroToggleEl.checked;
    } catch (err) {
      hydroRowEl.classList.add("disabled");
      hydroToggleEl.disabled = true;
      hydroRowEl.title = `Hydrology overlay failed: ${err.message}`;
    }
  }

  hydroToggleEl.addEventListener("change", () => {
    if (hydroDataSource) hydroDataSource.show = hydroToggleEl.checked;
  });

  // --- Lake extent timeline + risk readout (unchanged behaviour) ---------

  let lakeDataSource = null;
  let observations = [];

  async function loadLakeExtentAt(observedAtIso) {
    const feature = await fetchJson(
      `/aois/${AOI_CODE}/lake-extent?at=${encodeURIComponent(observedAtIso)}`
    );

    if (lakeDataSource) {
      viewer.dataSources.remove(lakeDataSource, true);
    }
    lakeDataSource = await Cesium.GeoJsonDataSource.load(feature, {
      fill: Cesium.Color.DODGERBLUE.withAlpha(0.45),
      stroke: Cesium.Color.DODGERBLUE,
      strokeWidth: 2,
    });
    await viewer.dataSources.add(lakeDataSource);

    const areaKm2 = feature.properties.area_m2 ? (feature.properties.area_m2 / 1e6).toFixed(3) : "?";
    lakeInfoEl.textContent = `Lake extent: ${areaKm2} km² (observed ${feature.properties.valid_time})`;
  }

  async function loadTimeline() {
    observations = await fetchJson(`/aois/${AOI_CODE}/lake-metrics`);
    if (observations.length === 0) {
      timelineDateEl.textContent = "No lake observations yet";
      return;
    }
    timelineEl.min = 0;
    timelineEl.max = observations.length - 1;
    timelineEl.value = observations.length - 1;
    timelineEl.disabled = false;
    await onTimelineChange();
  }

  async function onTimelineChange() {
    const idx = Number(timelineEl.value);
    const obs = observations[idx];
    if (!obs) return;
    timelineDateEl.textContent = obs.observed_at;
    try {
      await loadLakeExtentAt(obs.observed_at);
    } catch (err) {
      lakeInfoEl.textContent = `(no lake extent for this date: ${err.message})`;
    }
  }

  timelineEl.addEventListener("input", onTimelineChange);

  async function refreshRisk() {
    try {
      const risk = await fetchJson(`/aois/${AOI_CODE}/risk`);
      riskScoreEl.textContent = risk.overall_score.toFixed(1);
      riskLevelEl.textContent = risk.risk_level;
      riskLevelEl.className = `level-${risk.risk_level}`;
      riskConfidenceEl.textContent = `${risk.confidence_pct.toFixed(0)}% confidence · assessed ${risk.assessed_at}`;
    } catch (err) {
      riskLevelEl.textContent = "no assessment yet";
      riskLevelEl.className = "";
      riskConfidenceEl.textContent = "";
    }
  }

  async function init() {
    setStatus(`connected to ${API_BASE}`);
    await setBaseLayer("satellite");
    await Promise.all([
      loadRealTerrain(),
      loadHillshadeOverlay(),
      loadHydrologyOverlay(),
      loadTimeline(),
      refreshRisk(),
    ]);
    setInterval(refreshRisk, 15000);
  }

  init().catch((err) => setStatus(`error: ${err.message}`));
})();
