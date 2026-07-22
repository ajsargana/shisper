(function () {
  "use strict";

  const API_BASE = window.API_BASE_URL;
  const AOI_CODE = window.DEFAULT_AOI_CODE;
  const ESRI_ROOT = "https://services.arcgisonline.com/ArcGIS/rest/services";
  const ESRI_ELEVATION_URL =
    "https://elevation3d.arcgis.com/arcgis/rest/services/WorldElevation3D/Terrain3D/ImageServer";

  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------------------
  // Static factor presentation + the physical-cascade coupling model.
  //
  // Coupling coefficients are illustrative sensitivities (in normalized space),
  // NOT a calibrated hydro-geotechnical model: raising rainfall / seismic /
  // snowmelt nudges the coupled factors upward the way pore-pressure, shaking
  // and inflow physically would, so the "add heavy rain -> InSAR deformation
  // rises" cascade is visible. Everything stays transparent — the coupled
  // portion is drawn separately on each driven slider.
  // ---------------------------------------------------------------------------
  const FACTOR_META = {
    lake_area_growth_rate:    { label: "Lake area growth",         ico: "💧", unit: "%/7d", decimals: 1, sliderMax: 25,  desc: "Rate the lake surface is expanding — Sentinel-2 water segmentation.", stub: false },
    rainfall_intensity:       { label: "Rainfall (24 h)",          ico: "🌧️", unit: "mm",   decimals: 0, sliderMax: 120, desc: "Precipitation over the catchment — Open-Meteo.", stub: false },
    snowmelt_rate:            { label: "Snowmelt / thaw",          ico: "🌡️", unit: "idx",  decimals: 1, sliderMax: 25,  desc: "Temperature anomaly + snow-cover loss driving meltwater inflow.", stub: false },
    seismic_activity:         { label: "Seismic load (30 d)",      ico: "🌐", unit: "idx",  decimals: 2, sliderMax: 1,   desc: "Magnitude / distance / time-decayed earthquake load — USGS.", stub: false },
    slope_instability:        { label: "Slope instability",        ico: "⛰️", unit: "°",    decimals: 1, sliderMax: 60,  desc: "Mean slope near the dam — DEM. Rises with saturation.", stub: false },
    glacier_velocity_anomaly: { label: "Glacier velocity anomaly", ico: "🧊", unit: "%",    decimals: 0, sliderMax: 60,  desc: "Feeder-glacier speed-up vs baseline.", stub: true },
    rockfall_activity:        { label: "Rockfall activity",        ico: "🪨", unit: "/wk",  decimals: 1, sliderMax: 8,   desc: "Rockfall events per week into the lake.", stub: true },
    moraine_stability_index:  { label: "Moraine deformation (InSAR)", ico: "📡", unit: "idx", decimals: 2, sliderMax: 1, desc: "InSAR-derived moraine-dam deformation index.", stub: true },
  };
  const FACTOR_ORDER = Object.keys(FACTOR_META);

  // target factor -> [{ src, coef }] in normalized [0,1] space.
  const COUPLING = {
    moraine_stability_index: [ { src: "rainfall_intensity", coef: 0.35 }, { src: "seismic_activity", coef: 0.30 }, { src: "snowmelt_rate", coef: 0.12 } ],
    slope_instability:       [ { src: "rainfall_intensity", coef: 0.25 }, { src: "seismic_activity", coef: 0.15 } ],
    lake_area_growth_rate:   [ { src: "snowmelt_rate", coef: 0.30 }, { src: "rainfall_intensity", coef: 0.18 } ],
    rockfall_activity:       [ { src: "seismic_activity", coef: 0.40 } ],
  };

  const RISK_COLORS = { low: "#34d399", moderate: "#fbbf24", elevated: "#fb923c", high: "#f87171", critical: "#ff2d55" };
  const RISK_GLOW = {
    low: "rgba(52,211,153,.35)", moderate: "rgba(251,191,36,.35)", elevated: "rgba(251,146,60,.4)",
    high: "rgba(248,113,113,.45)", critical: "rgba(255,45,85,.55)",
  };

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  let cfg = null;                 // { thresholds, weights, cutoffs, seed }
  const live = {};                // name -> { raw:Number|null, available:Bool }
  const sim = {};                 // name -> { userRaw:Number, included:Bool }
  let baselineScore = 0;          // live backend score, for the sim delta
  let backendRisk = null;         // latest live assessment object
  let mode = "live";
  let cascade = false;

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const fmt = (v, d) => (v == null ? "—" : Number(v).toFixed(d));

  function normalize(raw, low, high) {
    if (high === low) return 0;
    return clamp((raw - low) / (high - low), 0, 1);
  }
  function levelForScore(score) {
    const cuts = cfg ? cfg.cutoffs : { low: 0, moderate: 25, elevated: 50, high: 75, critical: 90 };
    const ordered = Object.entries(cuts).sort((a, b) => b[1] - a[1]);
    for (const [lvl, thr] of ordered) if (score >= thr) return lvl;
    return ordered[ordered.length - 1][0];
  }
  const colorForScore = (s) => RISK_COLORS[levelForScore(s)];

  async function fetchJson(path) {
    const resp = await fetch(`${API_BASE}${path}`);
    if (!resp.ok) throw new Error(`${path} -> HTTP ${resp.status}`);
    return resp.json();
  }
  function setStatus(text, kind) {
    $("statusText").textContent = text;
    const el = $("status");
    el.className = "status" + (kind ? " " + kind : "");
  }

  // ===========================================================================
  // Cesium scene
  // ===========================================================================
  const viewer = new Cesium.Viewer("cesiumContainer", {
    baseLayer: false,
    terrainProvider: new Cesium.EllipsoidTerrainProvider(),
    baseLayerPicker: false, geocoder: false, homeButton: false, sceneModePicker: false,
    navigationHelpButton: false, animation: false, timeline: false, fullscreenButton: false,
    infoBox: true, selectionIndicator: true,
  });
  viewer.scene.globe.enableLighting = true;
  viewer.camera.flyTo({ destination: Cesium.Cartesian3.fromDegrees(74.0327, 36.5455, 15000) });

  // ---- Base imagery -----------------------------------------------------
  let activeBaseLayer = null;
  const baseLayerCache = {};
  async function buildBaseLayerProvider(kind) {
    if (kind === "satellite") return Cesium.ArcGisMapServerImageryProvider.fromUrl(`${ESRI_ROOT}/World_Imagery/MapServer`);
    if (kind === "topo") return Cesium.ArcGisMapServerImageryProvider.fromUrl(`${ESRI_ROOT}/World_Topo_Map/MapServer`);
    return new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" });
  }
  async function setBaseLayer(kind) {
    document.querySelectorAll(".baseLayerBtn").forEach((b) => b.classList.toggle("active", b.dataset.layer === kind));
    if (!baseLayerCache[kind]) {
      try { baseLayerCache[kind] = await buildBaseLayerProvider(kind); }
      catch (err) { setStatus(`base layer '${kind}' failed: ${err.message}`, "err"); return; }
    }
    if (activeBaseLayer) viewer.imageryLayers.remove(activeBaseLayer, true);
    activeBaseLayer = viewer.imageryLayers.addImageryProvider(baseLayerCache[kind]);
    viewer.imageryLayers.lowerToBottom(activeBaseLayer);
  }
  document.querySelectorAll(".baseLayerBtn").forEach((b) => b.addEventListener("click", () => setBaseLayer(b.dataset.layer)));

  // ---- Terrain ----------------------------------------------------------
  let realTerrainProvider = null;
  const flatTerrainProvider = new Cesium.EllipsoidTerrainProvider();
  const terrainToggleEl = $("terrainToggle");
  async function loadRealTerrain() {
    if (window.CESIUM_ION_TOKEN) {
      try {
        Cesium.Ion.defaultAccessToken = window.CESIUM_ION_TOKEN;
        realTerrainProvider = await Cesium.createWorldTerrainAsync({ requestVertexNormals: true, requestWaterMask: true });
        if (terrainToggleEl.checked) viewer.terrainProvider = realTerrainProvider;
        return;
      } catch (err) { setStatus(`World Terrain unavailable (${err.message}), using Esri`, "err"); }
    }
    try {
      realTerrainProvider =
        typeof Cesium.ArcGISTiledElevationTerrainProvider.fromUrl === "function"
          ? await Cesium.ArcGISTiledElevationTerrainProvider.fromUrl(ESRI_ELEVATION_URL)
          : new Cesium.ArcGISTiledElevationTerrainProvider({ url: ESRI_ELEVATION_URL });
      if (terrainToggleEl.checked) viewer.terrainProvider = realTerrainProvider;
    } catch (err) {
      setStatus(`terrain unavailable, flat globe: ${err.message}`, "err");
      terrainToggleEl.checked = false;
    }
  }
  terrainToggleEl.addEventListener("change", () => {
    viewer.terrainProvider = terrainToggleEl.checked && realTerrainProvider ? realTerrainProvider : flatTerrainProvider;
  });

  // ---- DEM hillshade ----------------------------------------------------
  let hillshadeLayer = null;
  const hillshadeToggleEl = $("hillshadeToggle");
  const hillshadeRowEl = $("hillshadeRow");
  async function loadHillshadeOverlay() {
    try {
      const meta = await fetchJson(`/aois/${AOI_CODE}/raster/dem_hillshade`);
      const rect = Cesium.Rectangle.fromDegrees(meta.bounds.west, meta.bounds.south, meta.bounds.east, meta.bounds.north);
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
  hillshadeToggleEl.addEventListener("change", () => { if (hillshadeLayer) hillshadeLayer.show = hillshadeToggleEl.checked; });

  // ---- Hydrology --------------------------------------------------------
  let hydroDataSource = null;
  const hydroToggleEl = $("hydroToggle");
  const hydroRowEl = $("hydroRow");
  async function loadHydrologyOverlay() {
    try {
      const fc = await fetchJson(`/aois/${AOI_CODE}/vector-features`);
      const hydroFeatures = {
        type: "FeatureCollection",
        features: fc.features.filter((f) => f.properties.feature_type === "watershed_boundary" || f.properties.feature_type === "stream_network"),
      };
      if (hydroFeatures.features.length === 0) {
        hydroRowEl.classList.add("disabled"); hydroToggleEl.disabled = true;
        hydroRowEl.title = "No watershed/stream data yet — run the dem-hydrology admin trigger";
        return;
      }
      hydroDataSource = await Cesium.GeoJsonDataSource.load(hydroFeatures, { stroke: Cesium.Color.CYAN, strokeWidth: 2, fill: Cesium.Color.CYAN.withAlpha(0.05) });
      hydroDataSource.entities.values.forEach((e) => {
        if (e.polygon) { e.polygon.fill = new Cesium.ConstantProperty(false); e.polygon.outline = new Cesium.ConstantProperty(true); e.polygon.outlineColor = new Cesium.ConstantProperty(Cesium.Color.ORANGE); }
        if (e.polyline) { e.polyline.width = new Cesium.ConstantProperty(2); e.polyline.material = new Cesium.ColorMaterialProperty(Cesium.Color.CYAN); }
      });
      await viewer.dataSources.add(hydroDataSource);
      hydroDataSource.show = hydroToggleEl.checked;
    } catch (err) {
      hydroRowEl.classList.add("disabled"); hydroToggleEl.disabled = true;
      hydroRowEl.title = `Hydrology overlay failed: ${err.message}`;
    }
  }
  hydroToggleEl.addEventListener("change", () => {
    if (hydroDataSource) hydroDataSource.show = hydroToggleEl.checked;
    syncMapKey();
  });

  // ---- Risk halo (the live effect on the map) --------------------------
  let haloEntity = null;
  const haloToggleEl = $("haloToggle");
  function haloColor() {
    const base = Cesium.Color.fromCssColorString(colorForScore(displayScore));
    const t = performance.now() / 1000;
    const speed = 0.5 + displayScore / 35;
    const floor = 0.10 + (displayScore / 100) * 0.34;
    const a = floor + 0.12 * Math.sin(t * speed);
    return base.withAlpha(Math.max(0.05, a));
  }
  function buildHalo() {
    if (!cfg || !cfg.seed) return;
    haloEntity = viewer.entities.add({
      position: Cesium.Cartesian3.fromDegrees(cfg.seed.lon, cfg.seed.lat),
      ellipse: {
        semiMinorAxis: 950, semiMajorAxis: 1350,
        material: new Cesium.ColorMaterialProperty(new Cesium.CallbackProperty(haloColor, false)),
        heightReference: Cesium.HeightReference.CLAMP_TO_GROUND,
      },
    });
    haloEntity.show = haloToggleEl.checked;
  }
  haloToggleEl.addEventListener("change", () => { if (haloEntity) haloEntity.show = haloToggleEl.checked; syncMapKey(); });

  // ===========================================================================
  // Lake extent timeline (unchanged behaviour, new element ids)
  // ===========================================================================
  const timelineEl = $("timeline");
  let lakeDataSource = null;
  let observations = [];
  async function loadLakeExtentAt(iso) {
    const feature = await fetchJson(`/aois/${AOI_CODE}/lake-extent?at=${encodeURIComponent(iso)}`);
    if (lakeDataSource) viewer.dataSources.remove(lakeDataSource, true);
    lakeDataSource = await Cesium.GeoJsonDataSource.load(feature, { fill: Cesium.Color.DODGERBLUE.withAlpha(0.45), stroke: Cesium.Color.DODGERBLUE, strokeWidth: 2 });
    await viewer.dataSources.add(lakeDataSource);
    const areaKm2 = feature.properties.area_m2 ? (feature.properties.area_m2 / 1e6).toFixed(3) : "?";
    $("lakeInfo").textContent = `Lake extent: ${areaKm2} km² (observed ${feature.properties.valid_time})`;
  }
  async function loadTimeline() {
    observations = await fetchJson(`/aois/${AOI_CODE}/lake-metrics`);
    if (!observations.length) { $("timelineDate").textContent = "No lake observations yet"; return; }
    timelineEl.min = 0; timelineEl.max = observations.length - 1;
    timelineEl.value = observations.length - 1; timelineEl.disabled = false;
    await onTimelineChange();
  }
  async function onTimelineChange() {
    const obs = observations[Number(timelineEl.value)];
    if (!obs) return;
    $("timelineDate").textContent = obs.observed_at;
    try { await loadLakeExtentAt(obs.observed_at); }
    catch (err) { $("lakeInfo").textContent = `(no lake extent for this date: ${err.message})`; }
  }
  timelineEl.addEventListener("input", onTimelineChange);

  // ===========================================================================
  // Risk model — config, live data, simulation
  // ===========================================================================
  async function loadConfig() {
    const aoi = await fetchJson(`/aois/${AOI_CODE}`);
    const snap = aoi.config_snapshot || {};
    cfg = {
      thresholds: snap.risk_thresholds || {},
      weights: snap.risk_weights || {},
      cutoffs: snap.risk_level_cutoffs || { low: 0, moderate: 25, elevated: 50, high: 75, critical: 90 },
      seed: snap.lake_seed_point || { lon: 74.0327, lat: 36.5455 },
    };
  }

  async function loadLiveRisk() {
    try {
      backendRisk = await fetchJson(`/aois/${AOI_CODE}/risk`);
      baselineScore = backendRisk.overall_score;
      try {
        const bd = await fetchJson(`/aois/${AOI_CODE}/risk/${backendRisk.id}/breakdown`);
        for (const f of bd.factors) live[f.factor_name] = { raw: f.raw_value, available: f.available };
      } catch (_) { /* breakdown optional */ }
    } catch (_) {
      backendRisk = null; baselineScore = 0;
    }
  }

  function thr(name) {
    const t = cfg.thresholds[name] || {};
    return { low: t.low != null ? t.low : 0, high: t.high != null ? t.high : 1, unit: t.unit || "" };
  }
  const weightOf = (name) => cfg.weights[name] != null ? cfg.weights[name] : 0;
  function sliderRange(name) {
    const t = thr(name);
    const m = FACTOR_META[name];
    return { min: t.low, max: m.sliderMax != null ? m.sliderMax : t.high };
  }

  function seedSim() {
    for (const name of FACTOR_ORDER) {
      const meta = FACTOR_META[name];
      const t = thr(name);
      const l = live[name];
      let userRaw;
      if (l && l.available && l.raw != null) userRaw = l.raw;
      else if (meta.stub) userRaw = t.low + 0.05 * (t.high - t.low);
      else userRaw = t.low + 0.10 * (t.high - t.low);
      sim[name] = { userRaw, included: true };
    }
  }

  // Coupling delta (normalized) added to `name` from its driver sources.
  function couplingDelta(name) {
    if (!cascade || mode !== "sim") return 0;
    const rules = COUPLING[name];
    if (!rules) return 0;
    let d = 0;
    for (const r of rules) {
      const t = thr(r.src);
      const srcNorm = normalize(sim[r.src].userRaw, t.low, t.high);
      d += r.coef * srcNorm;
    }
    return d;
  }

  // Resolve one factor to everything the UI + scorer needs, for the active mode.
  function resolveFactor(name) {
    const t = thr(name);
    const meta = FACTOR_META[name];
    const span = t.high - t.low;
    if (mode === "live") {
      const l = live[name] || { raw: null, available: false };
      const active = !!l.available && l.raw != null;
      const norm = active ? normalize(l.raw, t.low, t.high) : 0;
      return { active, raw: l.raw, effRaw: l.raw, baseNorm: norm, effNorm: norm, couplingNorm: 0,
        badge: active ? "live" : "na", badgeText: active ? "LIVE" : (meta.stub ? "NO SENSOR" : "NO DATA") };
    }
    // simulation
    const s = sim[name];
    const baseNorm = normalize(s.userRaw, t.low, t.high);
    const cNorm = couplingDelta(name);
    const effNorm = clamp(baseNorm + cNorm, 0, 1);
    const effRaw = s.userRaw + cNorm * span;
    const liveBacked = live[name] && live[name].available;
    return { active: s.included, raw: s.userRaw, effRaw, baseNorm, effNorm, couplingNorm: cNorm,
      badge: liveBacked ? "live" : "sim", badgeText: liveBacked ? "LIVE→SIM" : "SIMULATED" };
  }

  function computeAssessment() {
    let wsum = 0, aw = 0, tw = 0;
    const resolved = {};
    for (const name of FACTOR_ORDER) {
      tw += weightOf(name);
      const r = resolveFactor(name);
      resolved[name] = r;
      if (r.active) { aw += weightOf(name); wsum += weightOf(name) * r.effNorm; }
    }
    const score = aw > 0 ? 100 * wsum / aw : 0;
    return { score, level: levelForScore(score), activeWeight: aw, totalWeight: tw, resolved };
  }

  // Honest live-data coverage — never inflated by simulation toggles.
  function liveCoverage() {
    let tw = 0, cw = 0;
    for (const name of FACTOR_ORDER) {
      tw += weightOf(name);
      if (live[name] && live[name].available) cw += weightOf(name);
    }
    return tw > 0 ? 100 * cw / tw : 0;
  }

  // ===========================================================================
  // Rendering
  // ===========================================================================
  const GAUGE_CIRC = 2 * Math.PI * 44;
  let displayScore = 0, targetScore = 0, tweenRAF = null;

  function renderScoreVisuals() {
    $("riskScore").textContent = displayScore.toFixed(1);
    $("gaugeVal").setAttribute("stroke-dashoffset", GAUGE_CIRC * (1 - displayScore / 100));
    const m = $("legendMarker");
    m.style.left = clamp(displayScore, 0, 100) + "%";
    m.setAttribute("data-score", Math.round(displayScore));
    const key = $("haloKeySw");
    if (key) key.style.background = colorForScore(displayScore);
  }
  function tweenStep() {
    const d = targetScore - displayScore;
    if (Math.abs(d) < 0.05) { displayScore = targetScore; renderScoreVisuals(); tweenRAF = null; return; }
    displayScore += d * 0.2;
    renderScoreVisuals();
    tweenRAF = requestAnimationFrame(tweenStep);
  }
  function setScore(target) {
    targetScore = target;
    if (tweenRAF == null) tweenRAF = requestAnimationFrame(tweenStep);
  }

  function renderHero(a) {
    const color = RISK_COLORS[a.level];
    const hero = $("riskHero");
    hero.style.setProperty("--risk-color", color);
    hero.style.setProperty("--risk-glow", RISK_GLOW[a.level]);
    $("gaugeVal").style.stroke = color;

    const pill = $("riskLevel");
    pill.style.setProperty("--risk-color", color);
    $("riskLevelText").textContent = a.level;
    pill.classList.toggle("pulse", a.level === "high" || a.level === "critical");

    // confidence / coverage
    if (mode === "live") {
      if (backendRisk) {
        $("riskConfidence").innerHTML = `<b>${backendRisk.confidence_pct.toFixed(0)}%</b> data coverage · assessed ${backendRisk.assessed_at.replace("T", " ").slice(0, 16)}`;
        $("shadowScore").textContent = backendRisk.shadow_gb_score != null ? `shadow (GB, experimental): ${backendRisk.shadow_gb_score.toFixed(1)}` : "";
      } else {
        $("riskConfidence").innerHTML = `<b>no live assessment</b> — switch to Simulate to explore a scenario`;
        $("shadowScore").textContent = "";
      }
      $("riskDelta").textContent = "";
      $("riskDelta").className = "risk-delta flat";
    } else {
      $("riskConfidence").innerHTML = `<b>Simulated scenario</b> · ${liveCoverage().toFixed(0)}% of weight is live-backed`;
      $("shadowScore").textContent = "";
      const delta = a.score - baselineScore;
      const dEl = $("riskDelta");
      if (Math.abs(delta) < 0.05) { dEl.textContent = "≈ same as live"; dEl.className = "risk-delta flat"; }
      else { dEl.textContent = `${delta > 0 ? "▲ +" : "▼ "}${delta.toFixed(1)} vs live (${baselineScore.toFixed(1)})`; dEl.className = "risk-delta " + (delta > 0 ? "up" : "down"); }
    }
    setScore(a.score);
  }

  // Build factor rows once.
  function buildFactorRows() {
    const wrap = $("params");
    wrap.innerHTML = "";
    for (const name of FACTOR_ORDER) {
      const meta = FACTOR_META[name];
      const t = thr(name);
      const rng = sliderRange(name);
      const step = (rng.max - rng.min) / 100;
      const row = document.createElement("div");
      row.className = "factor";
      row.dataset.name = name;
      row.innerHTML =
        `<div class="factor-head">
           <span class="factor-ico">${meta.ico}</span>
           <span class="factor-name">${meta.label}</span>
           <span class="factor-badge" data-role="badge">—</span>
           <span class="factor-val"><span class="num" data-role="num">—</span><span class="unit">${meta.unit || ""}</span></span>
         </div>
         <div class="slider">
           <div class="rail"><div class="fill" data-role="fill"></div><div class="coupled-fill" data-role="cfill" style="width:0"></div></div>
           <input type="range" data-role="range" min="${rng.min}" max="${rng.max}" step="${step}" value="${rng.min}" disabled>
         </div>
         <div class="factor-contrib"><div class="bar"><i data-role="cbar"></i></div><span class="lbl" data-role="pts">—</span></div>
         <div class="factor-note" data-role="note">${meta.desc}</div>`;
      wrap.appendChild(row);

      const input = row.querySelector('[data-role="range"]');
      input.addEventListener("input", () => {
        if (mode !== "sim") return;
        sim[name].userRaw = Number(input.value);
        refresh();
      });
    }
  }

  function renderFactorRows(a) {
    for (const name of FACTOR_ORDER) {
      const row = document.querySelector(`.factor[data-name="${name}"]`);
      const r = a.resolved[name];
      const meta = FACTOR_META[name];
      const t = thr(name);
      const rng = sliderRange(name);
      const span = rng.max - rng.min || 1;

      const input = row.querySelector('[data-role="range"]');
      input.disabled = mode !== "sim";
      if (mode === "sim") input.value = sim[name].userRaw;
      else if (r.raw != null) input.value = r.raw;

      // fill widths
      const basePct = clamp((( (mode === "sim" ? r.raw : (r.raw != null ? r.raw : rng.min)) - rng.min) / span) * 100, 0, 100);
      const effPct = clamp(((r.effRaw != null ? r.effRaw : rng.min) - rng.min) / span * 100, 0, 100);
      row.querySelector('[data-role="fill"]').style.width = basePct + "%";
      const cf = row.querySelector('[data-role="cfill"]');
      if (r.couplingNorm > 0.001 && effPct > basePct) { cf.style.left = basePct + "%"; cf.style.width = (effPct - basePct) + "%"; }
      else { cf.style.width = "0"; }

      // colour by saturation
      const col = r.active ? colorForScore(r.effNorm * 100) : "#5b6675";
      row.querySelector(".slider").style.setProperty("--fill-col", col);
      row.querySelector('.factor-contrib .bar > i').style.setProperty("--fill-col", col);

      // number
      const num = row.querySelector('[data-role="num"]');
      if (!r.active || r.raw == null) num.textContent = "—";
      else num.textContent = fmt(r.effRaw, meta.decimals);
      num.classList.toggle("coupled", r.couplingNorm > 0.001);

      // badge
      const badge = row.querySelector('[data-role="badge"]');
      badge.className = "factor-badge " + r.badge;
      badge.textContent = r.badgeText;

      // contribution
      const cbar = row.querySelector('[data-role="cbar"]');
      cbar.style.width = (r.active ? r.effNorm * 100 : 0) + "%";
      const pts = row.querySelector('[data-role="pts"]');
      if (r.active && a.activeWeight > 0) pts.textContent = `${(100 * weightOf(name) * r.effNorm / a.activeWeight).toFixed(1)} pts · w${weightOf(name).toFixed(2)}`;
      else pts.textContent = mode === "sim" ? "excluded" : "unavailable";

      // note (append coupling explanation)
      const note = row.querySelector('[data-role="note"]');
      if (r.couplingNorm > 0.001) {
        const rules = COUPLING[name].filter((x) => normalize(sim[x.src].userRaw, thr(x.src).low, thr(x.src).high) > 0.01);
        const drivers = rules.map((x) => FACTOR_META[x.src].label.split(" (")[0]).join(", ");
        note.innerHTML = `${meta.desc} <span class="factor-coupled-note">↑ driven by cascade: ${drivers}</span>`;
      } else {
        note.textContent = meta.desc;
      }
    }
  }

  function refresh() {
    const a = computeAssessment();
    renderHero(a);
    renderFactorRows(a);
  }

  // ===========================================================================
  // Mode + panel controls
  // ===========================================================================
  function setMode(next) {
    mode = next;
    document.querySelectorAll("#modeSeg button").forEach((b) => b.classList.toggle("active", b.dataset.mode === next));
    $("resetSim").disabled = next !== "sim";
    $("params").classList.toggle("locked", next !== "sim");
    $("modeHint").textContent = next === "live" ? "showing live sensor data" : "what-if scenario";
    $("paramHint").textContent = next === "live" ? "read-only" : "drag to explore";
    if (next === "sim") seedSimIfNeeded();
    refresh();
  }
  let simSeeded = false;
  function seedSimIfNeeded() { if (!simSeeded) { seedSim(); simSeeded = true; } }

  document.querySelectorAll("#modeSeg button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("resetSim").addEventListener("click", () => { seedSim(); refresh(); });
  $("cascadeToggle").addEventListener("change", (e) => { cascade = e.target.checked; if (mode === "sim") refresh(); });

  // panel slide
  $("panelToggle").addEventListener("click", () => document.body.classList.add("panel-open"));
  $("panelClose").addEventListener("click", () => document.body.classList.remove("panel-open"));

  // map key sync with layer toggles
  function syncMapKey() {
    const map = { shed: hydroToggleEl.checked && !hydroToggleEl.disabled, stream: hydroToggleEl.checked && !hydroToggleEl.disabled, halo: haloToggleEl.checked, lake: true };
    document.querySelectorAll("#mapKey .k").forEach((k) => k.classList.toggle("off", !map[k.dataset.key]));
  }

  // ===========================================================================
  // Init
  // ===========================================================================
  async function init() {
    setStatus(`connecting to ${API_BASE}…`);
    await setBaseLayer("satellite");
    try { await loadConfig(); }
    catch (err) { setStatus(`config load failed: ${err.message}`, "err"); }
    if (!cfg) {
      cfg = { thresholds: {}, weights: {}, cutoffs: { low: 0, moderate: 25, elevated: 50, high: 75, critical: 90 }, seed: { lon: 74.0327, lat: 36.5455 } };
    }

    await loadLiveRisk();
    buildFactorRows();
    buildHalo();
    syncMapKey();
    refresh();

    if (backendRisk) setStatus(`live · connected to ${API_BASE}`, "ok");
    else setStatus(`connected · no live assessment yet — try Simulate`, "ok");

    await Promise.all([ loadRealTerrain(), loadHillshadeOverlay(), loadHydrologyOverlay(), loadTimeline() ]);
    syncMapKey();

    // Poll live risk only while in Live mode, so it never overwrites a scenario.
    setInterval(async () => {
      if (mode !== "live") return;
      await loadLiveRisk();
      if (mode === "live") refresh();
    }, 15000);
  }

  init().catch((err) => setStatus(`error: ${err.message}`, "err"));
})();
