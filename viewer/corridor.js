(function () {
  "use strict";

  const API_BASE = window.API_BASE_URL;
  const CORRIDOR_CODE = window.DEFAULT_CORRIDOR_CODE;
  const ESRI_ROOT = "https://services.arcgisonline.com/ArcGIS/rest/services";
  const ESRI_ELEVATION_URL =
    "https://elevation3d.arcgis.com/arcgis/rest/services/WorldElevation3D/Terrain3D/ImageServer";

  const $ = (id) => document.getElementById(id);

  const RISK_COLORS = { low: "#34d399", moderate: "#fbbf24", elevated: "#fb923c", high: "#f87171", critical: "#ff2d55" };
  const RISK_GLOW = { low: "rgba(52,211,153,.35)", moderate: "rgba(251,191,36,.35)", elevated: "rgba(251,146,60,.4)", high: "rgba(248,113,113,.45)", critical: "rgba(255,45,85,.55)" };
  const LEVEL_COLOR = Object.fromEntries(Object.entries(RISK_COLORS).map(([k, v]) => [k, Cesium.Color.fromCssColorString(v)]));
  const NO_ASSESSMENT_COLOR = Cesium.Color.fromCssColorString("#6b7889");

  // Early-warning trigger layer (relative_trigger.py). A second, independent
  // axis from risk_level: that ranks WHERE, this times WHEN, and a segment can
  // be critical-but-quiet or moderate-but-ALERT. The palette is deliberately
  // outside the green→red risk ramp so the two can never be misread for each
  // other on the same map. `null` (no rainfall reading or no stored segment
  // climatology) is drawn as "no basis to judge", NOT as an all-clear.
  const TRIGGER_COLORS = { ALERT: "#c084fc", WATCH: "#38bdf8", NONE: "#5b6675" };
  const TRIGGER_UNKNOWN_COLOR = "#4a5361";
  const TRIGGER_CESIUM = Object.fromEntries(
    Object.entries(TRIGGER_COLORS).map(([k, v]) => [k, Cesium.Color.fromCssColorString(v)])
  );
  const TRIGGER_CESIUM_UNKNOWN = Cesium.Color.fromCssColorString(TRIGGER_UNKNOWN_COLOR);
  const TRIGGER_WIDTH = { ALERT: 6, WATCH: 4 };
  const SEGMENT_FILL = Cesium.Color.WHITE.withAlpha(0);
  const SELECTED_FILL = Cesium.Color.WHITE.withAlpha(0.10);

  // --- Landslide factor presentation + physical cascade ---------------------
  // Coupling coefficients (illustrative, normalized-space sensitivities, not a
  // calibrated model): raising 7-day rain / seismic load / monthly-rain anomaly
  // pushes the coupled factors toward more hazard the way saturation, shaking
  // and pore-pressure physically would — so "heavy rain → InSAR deformation +
  // toe erosion rise, factor-of-safety drops" is visible. The coupled portion
  // is drawn separately on each driven slider; nothing is hidden.
  const FACTOR_META = {
    slope:                        { label: "Slope",                    ico: "⛰️", unit: "°",        decimals: 1 },
    curvature:                    { label: "Profile curvature",        ico: "〰️", unit: "1/m",      decimals: 3 },
    terrain_roughness:            { label: "Terrain roughness",        ico: "🪨", unit: "m",        decimals: 1 },
    relative_relief:              { label: "Relative relief",          ico: "🏔️", unit: "m",        decimals: 0, sliderMax: 600 },
    rainfall_7d:                  { label: "Rainfall (7-day)",         ico: "🌧️", unit: "mm",       decimals: 0, sliderMax: 400, driver: true },
    monthly_rainfall_anomaly:     { label: "Monthly rain anomaly",     ico: "📈", unit: "%",        decimals: 0, sliderMax: 200, driver: true },
    soil_moisture:                { label: "Soil moisture",            ico: "💧", unit: "m³/m³",     decimals: 3 },
    vegetation_loss:              { label: "Vegetation loss (NDVI Δ)", ico: "🍂", unit: "ΔNDVI",    decimals: 3 },
    bare_soil_index:              { label: "Bare soil index",          ico: "🟤", unit: "BSI",      decimals: 3 },
    insar_deformation:            { label: "InSAR deformation",        ico: "📡", unit: "mm",       decimals: 1, sliderMax: 60 },
    drainage_density:             { label: "Drainage density",         ico: "🌊", unit: "km/km²",   decimals: 1, sliderMax: 8 },
    toe_erosion_proxy:            { label: "Toe erosion",              ico: "🏞️", unit: "idx",      decimals: 2 },
    seismic_activity:             { label: "Seismic load (30 d)",      ico: "🌐", unit: "idx",      decimals: 2, driver: true },
    distance_to_fault_km:         { label: "Distance to fault",        ico: "🧭", unit: "km",       decimals: 1 },
    historical_landslide_density: { label: "Historical landslides",    ico: "📛", unit: "count",    decimals: 1, sliderMax: 6 },
    freeze_thaw_frequency:        { label: "Active-layer thaw depth",  ico: "❄️", unit: "m",        decimals: 2 },
    twi:                          { label: "Topographic wetness",      ico: "💦", unit: "TWI",      decimals: 1 },
    deforestation_history:        { label: "Deforestation (10 yr)",    ico: "🪓", unit: "%",        decimals: 0 },
    lithology_susceptibility:     { label: "Lithology susceptibility", ico: "🧱", unit: "idx",      decimals: 2 },
    road_proximity_km:            { label: "Road proximity",           ico: "🛣️", unit: "km",       decimals: 2 },
    slope_stability_factor:       { label: "Slope factor of safety",   ico: "🧮", unit: "FoS",      decimals: 2 },
  };
  const COUPLING = {
    soil_moisture:          [ { src: "rainfall_7d", coef: 0.40 }, { src: "monthly_rainfall_anomaly", coef: 0.15 } ],
    twi:                    [ { src: "rainfall_7d", coef: 0.20 } ],
    toe_erosion_proxy:      [ { src: "rainfall_7d", coef: 0.25 } ],
    insar_deformation:      [ { src: "rainfall_7d", coef: 0.30 }, { src: "seismic_activity", coef: 0.35 } ],
    slope_stability_factor: [ { src: "rainfall_7d", coef: 0.30 }, { src: "seismic_activity", coef: 0.15 } ],
  };

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const fmt = (v, d) => (v == null ? "—" : Number(v).toFixed(d));
  function normalize(raw, low, high) { if (high === low) return 0; return clamp((raw - low) / (high - low), 0, 1); }

  let hazCfg = { thresholds: {}, weights: {}, cutoffs: { low: 0, moderate: 25, elevated: 50, high: 75, critical: 90 } };
  function levelForScore(score) {
    const ordered = Object.entries(hazCfg.cutoffs).sort((a, b) => b[1] - a[1]);
    for (const [lvl, thr] of ordered) if (score >= thr) return lvl;
    return ordered[ordered.length - 1][0];
  }
  const colorForScore = (s) => RISK_COLORS[levelForScore(s)];

  async function fetchJson(path) {
    const resp = await fetch(`${API_BASE}${path}`);
    if (!resp.ok) throw new Error(`${path} -> HTTP ${resp.status}`);
    return resp.json();
  }
  async function postJson(path, body) {
    const resp = await fetch(`${API_BASE}${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!resp.ok) throw new Error(`${path} -> HTTP ${resp.status}`);
    return resp.json();
  }
  function setStatus(text, kind) { $("statusText").textContent = text; $("status").className = "status" + (kind ? " " + kind : ""); }

  // ===========================================================================
  // Cesium scene
  // ===========================================================================
  const viewer = new Cesium.Viewer("cesiumContainer", {
    baseLayer: false, terrainProvider: new Cesium.EllipsoidTerrainProvider(),
    baseLayerPicker: false, geocoder: false, homeButton: false, sceneModePicker: false,
    navigationHelpButton: false, animation: false, timeline: false, fullscreenButton: false,
    infoBox: false, selectionIndicator: false,
  });
  viewer.scene.globe.enableLighting = true;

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

  async function loadRealTerrain() {
    if (window.CESIUM_ION_TOKEN) {
      try {
        Cesium.Ion.defaultAccessToken = window.CESIUM_ION_TOKEN;
        viewer.terrainProvider = await Cesium.createWorldTerrainAsync({ requestVertexNormals: true, requestWaterMask: true });
        return;
      } catch (err) { setStatus(`World Terrain unavailable (${err.message}), using Esri`, "err"); }
    }
    try {
      viewer.terrainProvider =
        typeof Cesium.ArcGISTiledElevationTerrainProvider.fromUrl === "function"
          ? await Cesium.ArcGISTiledElevationTerrainProvider.fromUrl(ESRI_ELEVATION_URL)
          : new Cesium.ArcGISTiledElevationTerrainProvider({ url: ESRI_ELEVATION_URL });
    } catch (err) { setStatus(`terrain unavailable, flat globe: ${err.message}`, "err"); }
  }

  // ===========================================================================
  // Segments + hazard
  // ===========================================================================
  const segmentEntitiesByAoiId = new Map();
  const roadEntities = [];
  let hazardByAoiId = new Map();
  const roadToggleEl = $("roadToggle");

  async function loadHazardConfig(sampleSegmentCode) {
    try {
      const aoi = await fetchJson(`/aois/${sampleSegmentCode}`);
      const snap = aoi.config_snapshot || {};
      if (snap.landslide_hazard_thresholds) hazCfg.thresholds = snap.landslide_hazard_thresholds;
      if (snap.landslide_hazard_weights) hazCfg.weights = snap.landslide_hazard_weights;
      if (snap.landslide_hazard_level_cutoffs) hazCfg.cutoffs = snap.landslide_hazard_level_cutoffs;
    } catch (_) { /* keep defaults */ }
  }

  async function loadSegmentsAndHazard() {
    const [segments, hazard] = await Promise.all([
      fetchJson(`/corridors/${CORRIDOR_CODE}/segments`),
      fetchJson(`/corridors/${CORRIDOR_CODE}/hazard`),
    ]);
    hazardByAoiId = new Map(hazard.map((h) => [h.aoi_id, h]));
    if (segments.length) await loadHazardConfig(segments[Math.floor(segments.length / 2)].code);

    let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
    for (const seg of segments) {
      const haInfo = hazardByAoiId.get(seg.aoi_id);
      const level = haInfo && haInfo.hazard_assessment ? haInfo.hazard_assessment.risk_level : null;
      const color = level ? (LEVEL_COLOR[level] || NO_ASSESSMENT_COLOR) : NO_ASSESSMENT_COLOR;
      const positions = seg.boundary.coordinates[0].map(([lon, lat]) => {
        minLon = Math.min(minLon, lon); maxLon = Math.max(maxLon, lon);
        minLat = Math.min(minLat, lat); maxLat = Math.max(maxLat, lat);
        return Cesium.Cartesian3.fromDegrees(lon, lat);
      });
      const entity = viewer.entities.add({
        polygon: { hierarchy: new Cesium.PolygonHierarchy(positions), material: SEGMENT_FILL },
        properties: { segmentCode: seg.code, aoiId: seg.aoi_id },
      });
      const outlineEntity = viewer.entities.add({
        polyline: { positions: [...positions, positions[0]], width: 2, material: color, clampToGround: true },
      });
      segmentEntitiesByAoiId.set(seg.aoi_id, { entity, outlineEntity, seg, color });

      const roadPositions = seg.centerline.coordinates.map(([lon, lat]) => Cesium.Cartesian3.fromDegrees(lon, lat));
      const roadEntity = viewer.entities.add({ polyline: { positions: roadPositions, width: 4, material: Cesium.Color.WHITE, clampToGround: true } });
      roadEntity.show = roadToggleEl.checked;
      roadEntities.push(roadEntity);
    }

    $("corridorSub").textContent = `${segments.length} segments · ${segments[segments.length - 1].chainage_end_km.toFixed(1)} km`;
    if (Number.isFinite(minLon)) {
      viewer.camera.flyTo({
        destination: Cesium.Rectangle.fromDegrees(minLon, minLat, maxLon, maxLat),
        duration: 3.0, easingFunction: Cesium.EasingFunction.QUADRATIC_IN_OUT,
      });
    }
  }

  function flyToSegment(seg) {
    const cl = seg.centerline.coordinates;
    const [centerLon, centerLat] = cl[Math.floor(cl.length / 2)];
    const lengthKm = seg.chainage_end_km - seg.chainage_start_km;
    const heightM = Cesium.Math.clamp(lengthKm * 1200, 1200, 3000);
    viewer.camera.flyTo({
      destination: Cesium.Cartesian3.fromDegrees(centerLon, centerLat, heightM),
      orientation: { heading: Cesium.Math.toRadians(0), pitch: Cesium.Math.toRadians(-42), roll: 0.0 },
      duration: 1.8, easingFunction: Cesium.EasingFunction.QUADRATIC_IN_OUT,
    });
  }

  // ===========================================================================
  // Simulation state + scoring
  // ===========================================================================
  const FACTOR_ORDER = Object.keys(FACTOR_META);
  let mode = "live";
  let cascade = false;
  let selected = null; // { aoiId, seg, ha, live:{name:{raw,available,weight}}, sim:{name:{userRaw}}, baseline, susceptRow }

  function thr(name) {
    const t = hazCfg.thresholds[name] || {};
    return { low: t.low != null ? t.low : 0, high: t.high != null ? t.high : 1 };
  }
  function weightOf(name) {
    if (selected && selected.live[name] && selected.live[name].weight != null) return selected.live[name].weight;
    return hazCfg.weights[name] != null ? hazCfg.weights[name] : 0;
  }
  function sliderRange(name) {
    const t = thr(name), meta = FACTOR_META[name];
    let lo = Math.min(t.low, t.high), hi = Math.max(t.low, t.high);
    if (meta.sliderMin != null) lo = meta.sliderMin;
    if (meta.sliderMax != null) hi = meta.sliderMax;
    return { lo, hi };
  }

  function seedSimFromLive() {
    selected.sim = {};
    for (const name of FACTOR_ORDER) {
      const l = selected.live[name];
      const t = thr(name);
      let userRaw;
      if (l && l.available && l.raw != null) userRaw = l.raw;
      else userRaw = t.low + 0.08 * (t.high - t.low);
      selected.sim[name] = { userRaw };
    }
  }

  function couplingDelta(name) {
    if (!cascade || mode !== "sim") return 0;
    const rules = COUPLING[name];
    if (!rules) return 0;
    let d = 0;
    for (const r of rules) {
      const t = thr(r.src);
      d += r.coef * normalize(selected.sim[r.src].userRaw, t.low, t.high);
    }
    return d;
  }

  function resolveFactor(name) {
    const t = thr(name), meta = FACTOR_META[name], span = t.high - t.low;
    const l = selected.live[name] || { raw: null, available: false };
    if (mode === "live") {
      const active = !!l.available && l.raw != null;
      const norm = active ? normalize(l.raw, t.low, t.high) : 0;
      return { active, raw: l.raw, effRaw: l.raw, effNorm: norm, couplingNorm: 0,
        badge: active ? "live" : "na", badgeText: active ? "LIVE" : "NO DATA" };
    }
    const s = selected.sim[name];
    const baseNorm = normalize(s.userRaw, t.low, t.high);
    const cNorm = couplingDelta(name);
    const effNorm = clamp(baseNorm + cNorm, 0, 1);
    const effRaw = s.userRaw + cNorm * span;
    return { active: true, raw: s.userRaw, effRaw, effNorm, couplingNorm: cNorm,
      badge: (l && l.available) ? "live" : "sim", badgeText: (l && l.available) ? "LIVE→SIM" : "SIMULATED" };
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
  function liveCoverage() {
    let tw = 0, cw = 0;
    for (const name of FACTOR_ORDER) {
      const w = weightOf(name); tw += w;
      if (selected.live[name] && selected.live[name].available) cw += w;
    }
    return tw > 0 ? 100 * cw / tw : 0;
  }

  // ===========================================================================
  // Rendering
  // ===========================================================================
  const GAUGE_CIRC = 2 * Math.PI * 42;
  let displayScore = 0, targetScore = 0, tweenRAF = null;
  function renderScoreVisuals() {
    $("riskScore").textContent = displayScore.toFixed(1);
    $("gaugeVal").setAttribute("stroke-dashoffset", GAUGE_CIRC * (1 - displayScore / 100));
    const m = $("legendMarker");
    m.classList.add("on");
    m.style.left = clamp(displayScore, 0, 100) + "%";
    m.setAttribute("data-score", Math.round(displayScore));
  }
  function tweenStep() {
    const d = targetScore - displayScore;
    if (Math.abs(d) < 0.05) { displayScore = targetScore; renderScoreVisuals(); tweenRAF = null; return; }
    displayScore += d * 0.2; renderScoreVisuals(); tweenRAF = requestAnimationFrame(tweenStep);
  }
  function setScore(t) { targetScore = t; if (tweenRAF == null) tweenRAF = requestAnimationFrame(tweenStep); }

  function susceptNoteHtml(row) {
    if (!row) return "";
    return `<b>${row.resolution_m.toFixed(0)}m per-pixel:</b> mean ${row.mean_score.toFixed(1)} · p95 ${row.p95_score.toFixed(1)}
      · max <b>${row.max_score.toFixed(1)}</b> (${row.pct_pixels_at_or_above_elevated.toFixed(1)}% of pixels ≥ elevated)`;
  }

  // Forward-looking counterpart to the live nowcast: same calibrated weights/
  // thresholds, projected onto Open-Meteo's forecast rainfall instead of
  // observed (see landslide_hazard_engine.gather_factors_forecast). Static
  // metadata (not affected by the live/sim toggle below it), so it's rendered
  // once per segment selection rather than on every simulation tweak.
  function renderForecastNote() {
    const el = $("forecastNote");
    const hfAll = selected ? (selected.hfAll || []) : [];
    if (!hfAll.length) {
      el.style.display = "block";
      el.classList.add("na");
      el.style.removeProperty("--fc-color");
      el.innerHTML = `No rainfall forecast ingested yet for this segment — early-warning projection unavailable.`;
      return;
    }
    el.classList.remove("na");
    const order = ["low", "moderate", "elevated", "high", "critical"];

    // Peak horizon drives the left accent + headline (the worst the next 7 days
    // are projected to get, not just the most imminent 24 h).
    const peak = hfAll.reduce((a, b) => (order.indexOf(b.risk_level) > order.indexOf(a.risk_level) ? b : a));
    const peakColor = RISK_COLORS[peak.risk_level] || "#9aa5b1";
    el.style.setProperty("--fc-color", peakColor);
    const peakDays = (peak.horizon_hours / 24).toFixed(0);

    const ha = selected.ha;
    let trendHtml = "";
    if (ha) {
      const d = order.indexOf(peak.risk_level) - order.indexOf(ha.risk_level);
      const trendCls = d > 0 ? "up" : d < 0 ? "down" : "flat";
      const trendTxt = d > 0 ? "▲ worsening" : d < 0 ? "▼ improving" : "≈ steady vs current";
      trendHtml = ` · <span class="fc-trend ${trendCls}">${trendTxt}</span>`;
    }

    // Per-lead-time fan: one chip per horizon so you can see *when* the hazard
    // rises across the 7-day window, not just the peak.
    const chips = hfAll
      .map((f) => {
        const c = RISK_COLORS[f.risk_level] || "#9aa5b1";
        const d = (f.horizon_hours / 24).toFixed(0);
        const isPeak = f === peak && hfAll.length > 1;
        return (
          `<span class="fc-chip${isPeak ? " peak" : ""}" style="--chip:${c}">` +
          `<span class="fc-chip-lead">${d}d</span>` +
          `<span class="fc-chip-lvl">${f.risk_level}</span>` +
          `<span class="fc-chip-score">${f.overall_score.toFixed(1)}</span>` +
          `</span>`
        );
      })
      .join("");

    el.style.display = "block";
    el.innerHTML =
      `<b>7-day forecast fan</b> — peak <span class="fc-level">${peak.risk_level}</span> ` +
      `at ${peakDays} d${trendHtml}` +
      `<div class="fc-fan">${chips}</div>`;
  }

  // Trigger grade for the selected segment. Only shown while the layer is on,
  // so the panel matches what the map is drawing.
  function renderTriggerNote() {
    const el = $("triggerNote");
    if (!triggerLayer || !selected) { el.style.display = "none"; return; }
    el.style.display = "block";

    // Always the live nowcast: the trigger is graded on observed rainfall against
    // the segment's own record, so a simulated factor set has no grade to show.
    const ha = selected.ha;
    const grade = ha ? ha.trigger_grade : undefined;
    if (grade == null) {
      // Distinguish the two absences instead of flattening them to "no alarm".
      el.classList.add("na");
      el.style.setProperty("--tg-color", TRIGGER_UNKNOWN_COLOR);
      el.innerHTML = ha
        ? "<b>Early warning:</b> no basis to judge — this segment has no rainfall reading or no stored climatology. Not an all-clear."
        : "<b>Early warning:</b> no live assessment for this segment yet.";
      return;
    }
    el.classList.remove("na");
    el.style.setProperty("--tg-color", TRIGGER_COLORS[grade] || TRIGGER_UNKNOWN_COLOR);
    const pct = ha.trigger_rain7d_pct;
    const armed = grade === "WATCH" || grade === "ALERT";
    // The percentile behind a grade can sit BELOW that grade's cut, and that is
    // not a contradiction: relative_trigger.py holds a raised grade through its
    // dwell window (3 days for WATCH) so an alarm doesn't drop out mid-storm.
    // Shown explicitly, because "WATCH" next to a bare "p75" reads as a bug and
    // an operator who thinks the alarm is broken is worse off than one with none.
    const cut = grade === "ALERT" ? 97 : 90;
    let why;
    if (pct == null) why = "no percentile recorded for this cycle";
    else if (armed && pct < cut) {
      why = `7-day rainfall now at this segment's own <b>p${pct.toFixed(0)}</b>, ` +
            `back under its p${cut} cut — grade held through its dwell window`;
    } else if (armed) {
      why = `7-day rainfall at this segment's own <b>p${pct.toFixed(0)}</b>, clearing its p${cut} cut`;
    } else {
      why = `7-day rainfall at this segment's own <b>p${pct.toFixed(0)}</b> — below its p90 cut`;
    }
    el.innerHTML =
      `<b>Early warning</b> · <span class="trigger-badge${armed ? " armed" : ""}">` +
      `<span class="tg-dot"></span>${grade}</span>` +
      `<span class="tg-why">${why}</span>`;
  }

  function renderHero(a) {
    const ha = selected.ha;
    const level = mode === "live" ? (ha ? ha.risk_level : a.level) : a.level;
    const color = RISK_COLORS[level];
    const hero = $("riskHero");
    hero.style.setProperty("--risk-color", color);
    hero.style.setProperty("--risk-glow", RISK_GLOW[level]);
    $("gaugeVal").style.stroke = color;
    const pill = $("riskLevel");
    pill.style.setProperty("--risk-color", color);
    $("riskLevelText").textContent = level;
    pill.classList.toggle("pulse", level === "high" || level === "critical");

    $("segCode").textContent = selected.seg.code;
    $("segChainage").textContent = `chainage ${selected.seg.chainage_start_km.toFixed(2)}–${selected.seg.chainage_end_km.toFixed(2)} km`;

    if (mode === "live") {
      if (ha) $("riskConfidence").innerHTML = `<b>${ha.confidence_pct.toFixed(0)}%</b> confidence · assessed ${ha.assessed_at.replace("T", " ").slice(0, 16)}`;
      else $("riskConfidence").innerHTML = `<b>no assessment</b> — try Simulate`;
      $("riskDelta").textContent = ""; $("riskDelta").className = "risk-delta flat";
    } else {
      $("riskConfidence").innerHTML = `<b>Simulated scenario</b> · ${liveCoverage().toFixed(0)}% of weight live-backed`;
      const delta = a.score - selected.baseline;
      const dEl = $("riskDelta");
      if (Math.abs(delta) < 0.05) { dEl.textContent = "≈ same as live"; dEl.className = "risk-delta flat"; }
      else { dEl.textContent = `${delta > 0 ? "▲ +" : "▼ "}${delta.toFixed(1)} vs live (${selected.baseline.toFixed(1)})`; dEl.className = "risk-delta " + (delta > 0 ? "up" : "down"); }
    }
    renderShadow(a);

    const noteEl = $("susceptNote");
    if (selected.susceptRow) { noteEl.style.display = "block"; noteEl.innerHTML = susceptNoteHtml(selected.susceptRow); }
    else noteEl.style.display = "none";

    renderTriggerNote();
    renderForecastNote();

    // live effect on the map: recolor the selected segment outline to match
    const finalScore = mode === "live" ? (ha ? ha.overall_score : a.score) : a.score;
    setScore(finalScore);
    recolorSelectedOutline(level);
  }

  function buildFactorRows() {
    const wrap = $("params");
    wrap.innerHTML = "";
    const ordered = FACTOR_ORDER.slice().sort((x, y) => weightOf(y) - weightOf(x));
    for (const name of ordered) {
      const meta = FACTOR_META[name];
      const rng = sliderRange(name);
      const step = (rng.hi - rng.lo) / 100 || 0.01;
      const zero = weightOf(name) <= 0.0005;
      const row = document.createElement("div");
      row.className = "factor" + (zero ? " zero-weight" : "");
      row.dataset.name = name;
      row.innerHTML =
        `<div class="factor-head">
           <span class="factor-ico">${meta.ico}</span>
           <span class="factor-name">${meta.label}</span>
           <span class="factor-badge" data-role="badge">—</span>
           <span class="factor-val"><span data-role="num">—</span><span class="unit">${meta.unit}</span></span>
         </div>
         <div class="slider">
           <div class="rail"><div class="fill" data-role="fill"></div><div class="coupled-fill" data-role="cfill" style="width:0"></div></div>
           <input type="range" data-role="range" min="${rng.lo}" max="${rng.hi}" step="${step}" value="${rng.lo}" disabled>
         </div>
         <div class="factor-contrib"><div class="bar"><i data-role="cbar"></i></div><span class="lbl" data-role="pts">—</span></div>
         <div class="factor-note" data-role="note"></div>`;
      wrap.appendChild(row);
      const input = row.querySelector('[data-role="range"]');
      input.addEventListener("input", () => {
        if (mode !== "sim" || !selected) return;
        selected.sim[name].userRaw = Number(input.value);
        refresh();
      });
    }
  }

  function renderFactorRows(a) {
    for (const name of FACTOR_ORDER) {
      const row = document.querySelector(`.factor[data-name="${name}"]`);
      if (!row) continue;
      const r = a.resolved[name], meta = FACTOR_META[name], rng = sliderRange(name), span = rng.hi - rng.lo || 1;
      const input = row.querySelector('[data-role="range"]');
      input.disabled = mode !== "sim";
      const curRaw = mode === "sim" ? r.raw : (r.raw != null ? r.raw : rng.lo);
      input.value = curRaw;
      const basePct = clamp((curRaw - rng.lo) / span, 0, 1) * 100;
      const effPct = clamp(((r.effRaw != null ? r.effRaw : rng.lo) - rng.lo) / span, 0, 1) * 100;
      row.querySelector('[data-role="fill"]').style.width = basePct + "%";
      const cf = row.querySelector('[data-role="cfill"]');
      if (Math.abs(r.couplingNorm) > 0.001) { cf.style.left = Math.min(basePct, effPct) + "%"; cf.style.width = Math.abs(effPct - basePct) + "%"; }
      else cf.style.width = "0";

      const col = r.active ? colorForScore(r.effNorm * 100) : "#5b6675";
      row.querySelector(".slider").style.setProperty("--fill-col", col);
      row.querySelector('.factor-contrib .bar > i').style.setProperty("--fill-col", col);

      const num = row.querySelector('[data-role="num"]');
      num.textContent = (!r.active || r.raw == null) ? "—" : fmt(r.effRaw, meta.decimals);
      row.querySelector(".factor-val").classList.toggle("coupled", Math.abs(r.couplingNorm) > 0.001);

      const badge = row.querySelector('[data-role="badge"]');
      const zero = weightOf(name) <= 0.0005;
      badge.className = "factor-badge " + (zero ? "zero" : r.badge);
      badge.textContent = zero ? "w0" : r.badgeText;

      row.querySelector('[data-role="cbar"]').style.width = (r.active ? r.effNorm * 100 : 0) + "%";
      const pts = row.querySelector('[data-role="pts"]');
      pts.textContent = (r.active && a.activeWeight > 0)
        ? `${(100 * weightOf(name) * r.effNorm / a.activeWeight).toFixed(1)} pts · w${weightOf(name).toFixed(3)}`
        : (mode === "sim" ? `w${weightOf(name).toFixed(3)}` : "unavailable");

      const note = row.querySelector('[data-role="note"]');
      if (Math.abs(r.couplingNorm) > 0.001) {
        const drivers = COUPLING[name]
          .filter((x) => normalize(selected.sim[x.src].userRaw, thr(x.src).low, thr(x.src).high) > 0.01)
          .map((x) => FACTOR_META[x.src].label.split(" (")[0]).join(", ");
        note.innerHTML = `<span class="factor-coupled-note">↑ driven by cascade: ${drivers}</span>`;
      } else note.textContent = "";
    }
  }

  // Live "second opinion": the real frozen Gradient Boosting shadow model,
  // re-scored server-side on the simulated factor values (debounced).
  let shadowTimer = null, shadowSeq = 0;
  function renderShadow(a) {
    const el = $("shadowScore");
    const base = selected.ha ? selected.ha.shadow_gb_score : null;
    if (mode === "live") {
      el.innerHTML = base != null ? `🤖 GB shadow: <b>${base.toFixed(1)}</b>` : `🤖 GB shadow: n/a`;
      return;
    }
    el.innerHTML = `🤖 GB shadow: <span style="opacity:.55">…</span>`;
    const factors = {};
    for (const name of FACTOR_ORDER) { const r = a.resolved[name]; if (r.active && r.effRaw != null) factors[name] = r.effRaw; }
    const seq = ++shadowSeq;
    clearTimeout(shadowTimer);
    shadowTimer = setTimeout(async () => {
      try {
        const resp = await postJson(`/corridors/${CORRIDOR_CODE}/hazard/shadow-predict`, { factors });
        if (seq !== shadowSeq) return;
        if (resp.shadow_gb_score == null) { el.innerHTML = `🤖 GB shadow: too few factors`; return; }
        let deltaTxt = "";
        if (base != null) {
          const d = resp.shadow_gb_score - base;
          deltaTxt = ` <span style="color:${d > 0 ? "var(--c-high)" : "var(--c-low)"}">(${d > 0 ? "+" : ""}${d.toFixed(1)})</span>`;
        }
        el.innerHTML = `🤖 GB shadow: <b>${resp.shadow_gb_score.toFixed(1)}</b>${deltaTxt}`;
      } catch (err) { if (seq === shadowSeq) el.innerHTML = `🤖 GB shadow: unavailable`; }
    }, 200);
  }

  function refresh() {
    if (!selected) return;
    const a = computeAssessment();
    renderHero(a);
    renderFactorRows(a);
    renderRainfallExtras();
    renderSimSusceptibility(a);
  }

  // ===========================================================================
  // Segment selection
  // ===========================================================================
  let selectedAoiId = null;

  // --- Early-warning trigger layer ------------------------------------------
  // When on, segment outlines are driven by trigger_grade instead of
  // risk_level. It replaces rather than blends with the risk colouring: the
  // whole point of the layer is that the two axes disagree, so drawing both
  // into one channel would hide exactly the cases worth seeing.
  let triggerLayer = false;
  const triggerGradeOf = (aoiId) => {
    const info = hazardByAoiId.get(aoiId);
    const ha = info ? info.hazard_assessment : null;
    // undefined = segment never assessed; null = assessed but no basis to judge.
    return ha ? ha.trigger_grade : undefined;
  };
  // The outline a segment should carry right now, given the active layer.
  function outlineStyleFor(aoiId, entry) {
    if (!triggerLayer) return { material: entry.color, width: 2 };
    const grade = triggerGradeOf(aoiId);
    if (grade == null) return { material: TRIGGER_CESIUM_UNKNOWN, width: 2 };
    return { material: TRIGGER_CESIUM[grade] || TRIGGER_CESIUM_UNKNOWN, width: TRIGGER_WIDTH[grade] || 2 };
  }
  function applyTriggerLayer() {
    for (const [aoiId, entry] of segmentEntitiesByAoiId) {
      const style = outlineStyleFor(aoiId, entry);
      entry.outlineEntity.polyline.material = style.material;
      // The selected segment keeps its emphasis width so it stays findable.
      entry.outlineEntity.polyline.width = aoiId === selectedAoiId ? Math.max(style.width, 5) : style.width;
    }
  }

  function recolorSelectedOutline(level) {
    const cur = segmentEntitiesByAoiId.get(selectedAoiId);
    if (!cur) return;
    if (triggerLayer) {
      const style = outlineStyleFor(selectedAoiId, cur);
      cur.outlineEntity.polyline.material = style.material;
      cur.outlineEntity.polyline.width = Math.max(style.width, 5);
      return;
    }
    cur.outlineEntity.polyline.material = LEVEL_COLOR[level] || Cesium.Color.WHITE;
    cur.outlineEntity.polyline.width = 5;
  }
  function selectSegment(aoiId) {
    if (selectedAoiId != null && selectedAoiId !== aoiId) {
      const prev = segmentEntitiesByAoiId.get(selectedAoiId);
      if (prev) {
        const style = outlineStyleFor(selectedAoiId, prev);
        prev.entity.polygon.material = SEGMENT_FILL;
        prev.outlineEntity.polyline.material = style.material;
        prev.outlineEntity.polyline.width = style.width;
      }
    }
    selectedAoiId = aoiId;
    const cur = segmentEntitiesByAoiId.get(aoiId);
    if (cur) cur.entity.polygon.material = SELECTED_FILL;
  }

  function onSegmentClicked(aoiId, entry) {
    const haInfo = hazardByAoiId.get(aoiId);
    const ha = haInfo ? haInfo.hazard_assessment : null;
    const hf = haInfo ? haInfo.hazard_forecast : null;
    // Full multi-horizon fan (24/48/72/168 h), shortest lead first. `hf`
    // (singular) is just hfAll[0], kept for back-compat.
    const hfAll = haInfo && haInfo.hazard_forecasts ? haInfo.hazard_forecasts : (hf ? [hf] : []);
    const liveFactors = {};
    if (ha && ha.factors) for (const f of ha.factors) liveFactors[f.factor_name] = { raw: f.raw_value, available: f.available, weight: f.weight };
    selected = {
      aoiId, seg: entry.seg, ha, hf, hfAll, live: liveFactors,
      baseline: ha ? ha.overall_score : 0,
      susceptRow: susceptibilityByAoiCode.get(entry.seg.code) || null,
      sim: {},
    };
    seedSimFromLive();
    selectSegment(aoiId);
    // reveal hero
    $("heroEmpty").style.display = "none";
    $("heroGauge").style.display = "block";
    $("heroMeta").style.display = "block";
    $("heroHint").textContent = mode === "live" ? "live data" : "what-if";
    $("params").classList.toggle("locked", mode !== "sim");
    $("paramHint").textContent = mode === "sim" ? "drag to explore" : "read-only";
    $("resetSim").disabled = mode !== "sim";
    buildFactorRows();
    refresh();
    loadRainfallSeries(entry.seg.aoi_code);
    flyToSegment(entry.seg);
  }

  // ===========================================================================
  // Entity popup + click handling
  // ===========================================================================
  const entityPopupEl = $("entityPopup");
  $("entityPopupClose").addEventListener("click", () => { entityPopupEl.style.display = "none"; });
  function showEntityPopup(title, html, screenPos) {
    $("entityPopupTitle").textContent = title || "Details";
    $("entityPopupBody").innerHTML = html || "";
    entityPopupEl.style.display = "block";
    const maxLeft = viewer.container.clientWidth - entityPopupEl.offsetWidth - 12;
    const maxTop = viewer.container.clientHeight - entityPopupEl.offsetHeight - 12;
    entityPopupEl.style.left = `${Math.max(12, Math.min(screenPos.x + 16, maxLeft))}px`;
    entityPopupEl.style.top = `${Math.max(12, Math.min(screenPos.y - 24, maxTop))}px`;
  }

  const clickHandler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);
  clickHandler.setInputAction((movement) => {
    entityPopupEl.style.display = "none";
    const picked = viewer.scene.pick(movement.position, 12, 12);
    if (!Cesium.defined(picked) || !(picked.id instanceof Cesium.Entity)) return;
    const entity = picked.id;
    const aoiId = entity.properties?.aoiId?.getValue();
    const entry = aoiId != null ? segmentEntitiesByAoiId.get(aoiId) : null;
    if (entry) { document.body.classList.add("panel-open"); onSegmentClicked(aoiId, entry); return; }
    const description = entity.description ? entity.description.getValue(viewer.clock.currentTime) : null;
    if (description || entity.name) showEntityPopup(entity.name, description, movement.position);
  }, Cesium.ScreenSpaceEventType.LEFT_CLICK);
  clickHandler.setInputAction((movement) => {
    const picked = viewer.scene.pick(movement.endPosition, 8, 8);
    viewer.scene.canvas.style.cursor = Cesium.defined(picked) && picked.id instanceof Cesium.Entity ? "pointer" : "";
  }, Cesium.ScreenSpaceEventType.MOUSE_MOVE);

  // ===========================================================================
  // Mode + panel controls
  // ===========================================================================
  function setMode(next) {
    mode = next;
    document.querySelectorAll("#modeSeg button").forEach((b) => b.classList.toggle("active", b.dataset.mode === next));
    $("modeHint").textContent = next === "live" ? "live sensor data" : "what-if scenario";
    if (selected) {
      $("resetSim").disabled = next !== "sim";
      $("params").classList.toggle("locked", next !== "sim");
      $("paramHint").textContent = next === "sim" ? "drag to explore" : "read-only";
      $("heroHint").textContent = next === "live" ? "live data" : "what-if";
      refresh();
    } else {
      $("modeHint").textContent = next === "sim" ? "select a segment first" : "live sensor data";
    }
  }
  document.querySelectorAll("#modeSeg button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("resetSim").addEventListener("click", () => { if (selected) { seedSimFromLive(); refresh(); } });
  $("cascadeToggle").addEventListener("change", (e) => { cascade = e.target.checked; if (mode === "sim") refresh(); });
  $("panelToggle").addEventListener("click", () => document.body.classList.add("panel-open"));
  $("panelClose").addEventListener("click", () => document.body.classList.remove("panel-open"));

  roadToggleEl.addEventListener("change", () => { roadEntities.forEach((e) => { e.show = roadToggleEl.checked; }); });

  $("triggerToggle").addEventListener("change", (e) => {
    triggerLayer = e.target.checked;
    applyTriggerLayer();
    renderTriggerNote();
    document.body.classList.toggle("trigger-on", triggerLayer);
  });

  // ===========================================================================
  // Overlays: rivers, historical, faults, hotspots, susceptibility, infra
  // ===========================================================================
  const riverToggleEl = $("riverToggle"), historicalToggleEl = $("historicalToggle"), faultToggleEl = $("faultToggle");
  const infraToggleEl = $("infraToggle"), infraRowEl = $("infraRow"), infraTypesEl = $("infraTypes");
  const hotspotToggleEl = $("hotspotToggle"), susceptibilityToggleEl = $("susceptibilityToggle");

  const INFRA_TYPE_LABELS = { bridge: "Bridges", tunnel: "Tunnels", hospital: "Hospitals", school: "Schools", power_tower: "Power towers", power_line: "Power lines", settlement: "Settlements", building: "Buildings", other_amenity: "Other amenities" };
  const INFRA_TYPE_COLOR = { bridge: Cesium.Color.ORANGE, tunnel: Cesium.Color.PURPLE, hospital: Cesium.Color.RED, school: Cesium.Color.DODGERBLUE, power_tower: Cesium.Color.YELLOW, power_line: Cesium.Color.YELLOW, settlement: Cesium.Color.WHITE, building: Cesium.Color.LIGHTGRAY, other_amenity: Cesium.Color.CYAN };
  const DEFAULT_INFRA_TYPES_ON = new Set(["bridge", "tunnel", "hospital", "school"]);

  let riverDataSource = null;
  async function loadRivers() {
    try {
      const rivers = await fetchJson(`/corridors/${CORRIDOR_CODE}/rivers`);
      if (rivers.length === 0) { riverToggleEl.disabled = true; return; }
      const fc = { type: "FeatureCollection", features: rivers.map((r) => ({ type: "Feature", geometry: r.geom, properties: r })) };
      riverDataSource = await Cesium.GeoJsonDataSource.load(fc, { stroke: Cesium.Color.DODGERBLUE, strokeWidth: 3, clampToGround: true });
      riverDataSource.entities.values.forEach((e) => { const p = e.properties.getValue(); e.name = p.name || p.waterway_type || "River"; if (e.polyline) e.polyline.width = new Cesium.ConstantProperty(p.waterway_type === "river" ? 4 : 2); });
      riverDataSource.show = riverToggleEl.checked;
      await viewer.dataSources.add(riverDataSource);
    } catch (err) { riverToggleEl.disabled = true; setStatus(`rivers unavailable: ${err.message}`, "err"); }
  }
  riverToggleEl.addEventListener("change", () => { if (riverDataSource) riverDataSource.show = riverToggleEl.checked; });

  let historicalDataSource = null;
  async function loadHistoricalEvents() {
    try {
      const events = await fetchJson(`/corridors/${CORRIDOR_CODE}/historical-landslides`);
      if (events.length === 0) { historicalToggleEl.disabled = true; return; }
      const fc = { type: "FeatureCollection", features: events.map((e) => ({ type: "Feature", geometry: e.geom, properties: e })) };
      historicalDataSource = await Cesium.GeoJsonDataSource.load(fc, { markerColor: Cesium.Color.RED, markerSize: 32, clampToGround: true });
      historicalDataSource.entities.values.forEach((e) => {
        const p = e.properties.getValue();
        e.name = p.title || "Historical landslide event";
        e.description = `<b>${p.title || "(untitled report)"}</b><br>Source: NASA COOLR (${p.source})<br>Date: ${p.event_date || "unknown"}<br>Category: ${p.category || "unknown"} · Trigger: ${p.trigger || "unknown"}<br>Location: ${p.location_description || "?"} (±${p.location_accuracy_km ?? "?"} km)<br>Fatalities: ${p.fatality_count ?? 0} · Injuries: ${p.injury_count ?? 0}<br>${p.source_link ? `<a href="${p.source_link}" target="_blank" rel="noopener">source article</a>` : ""}`;
      });
      historicalDataSource.show = historicalToggleEl.checked;
      await viewer.dataSources.add(historicalDataSource);
    } catch (err) { historicalToggleEl.disabled = true; setStatus(`historical events unavailable: ${err.message}`, "err"); }
  }
  historicalToggleEl.addEventListener("change", () => { if (historicalDataSource) historicalDataSource.show = historicalToggleEl.checked; });

  let faultDataSource = null;
  async function loadFaults() {
    try {
      const faults = await fetchJson(`/corridors/${CORRIDOR_CODE}/faults`);
      if (faults.length === 0) { faultToggleEl.disabled = true; return; }
      const fc = { type: "FeatureCollection", features: faults.map((f) => ({ type: "Feature", geometry: f.geom, properties: f })) };
      faultDataSource = await Cesium.GeoJsonDataSource.load(fc, { stroke: Cesium.Color.MAGENTA, strokeWidth: 3, clampToGround: true });
      faultDataSource.entities.values.forEach((e) => {
        const p = e.properties.getValue();
        e.name = `Fault ${p.source_catalog_id}`;
        e.description = `<b>${p.source_catalog_id}</b> (${p.source})<br>Slip type: ${p.slip_type || "unknown"}<br>Dip: ${p.average_dip || "?"} · Rake: ${p.average_rake || "?"}<br>Net slip rate: ${p.net_slip_rate || "?"}`;
        if (e.polyline) e.polyline.width = new Cesium.ConstantProperty(3);
      });
      faultDataSource.show = faultToggleEl.checked;
      await viewer.dataSources.add(faultDataSource);
    } catch (err) { faultToggleEl.disabled = true; setStatus(`fault traces unavailable: ${err.message}`, "err"); }
  }
  faultToggleEl.addEventListener("change", () => { if (faultDataSource) faultDataSource.show = faultToggleEl.checked; });

  const HOTSPOT_COLOR = { insar: Cesium.Color.fromCssColorString("#22d3ee"), ndvi: Cesium.Color.fromCssColorString("#ff5a36"), bsi: Cesium.Color.fromCssColorString("#facc15") };
  const hotspotEntities = [];
  function hotspotPointGraphics(color) {
    return { pixelSize: 14, color, outlineColor: Cesium.Color.WHITE.withAlpha(0.9), outlineWidth: 2, heightReference: Cesium.HeightReference.CLAMP_TO_GROUND, scaleByDistance: new Cesium.NearFarScalar(1.0e4, 1.3, 8.0e5, 0.6) };
  }
  function addHotspotMarker(lon, lat, kind, label, description) {
    if (lon == null || lat == null) return;
    const entity = viewer.entities.add({ position: Cesium.Cartesian3.fromDegrees(lon, lat), point: hotspotPointGraphics(HOTSPOT_COLOR[kind]), name: label, description });
    hotspotEntities.push(entity);
  }
  async function loadHotspots() {
    try {
      const [insar, veg] = await Promise.all([ fetchJson(`/corridors/${CORRIDOR_CODE}/insar/deformation`), fetchJson(`/corridors/${CORRIDOR_CODE}/vegetation-hotspots`) ]);
      for (const row of insar) addHotspotMarker(row.max_abs_los_hotspot_lon, row.max_abs_los_hotspot_lat, "insar", `${row.aoi_code} — InSAR hotspot`, `Real worst-pixel LOS displacement: <b>${row.max_abs_los_displacement_mm?.toFixed(3)} mm</b> (segment mean: ${row.mean_los_displacement_mm?.toFixed(3)} mm)<br>Coherence: ${row.coherence_mean?.toFixed(2) ?? "?"}`);
      for (const row of veg) {
        addHotspotMarker(row.min_ndvi_hotspot_lon, row.min_ndvi_hotspot_lat, "ndvi", `${row.aoi_code} — vegetation loss hotspot`, `Real worst-pixel NDVI change: <b>${row.min_ndvi_change?.toFixed(3)}</b>`);
        addHotspotMarker(row.max_bsi_hotspot_lon, row.max_bsi_hotspot_lat, "bsi", `${row.aoi_code} — bare soil hotspot`, `Real worst-pixel BSI: <b>${row.max_bsi?.toFixed(3)}</b>`);
      }
      hotspotEntities.forEach((e) => { e.show = hotspotToggleEl.checked; });
    } catch (err) { setStatus(`hotspot markers unavailable: ${err.message}`, "err"); }
  }
  hotspotToggleEl.addEventListener("change", () => { hotspotEntities.forEach((e) => { e.show = hotspotToggleEl.checked; }); });

  const susceptibilityByAoiCode = new Map();
  const susceptibilityLayers = [], susceptibilityMarkers = [];
  // Static (precomputed) footprint entities keyed by segment code, so the live
  // what-if recompute can hide/replace exactly one segment's polygons.
  const staticHotspotEntitiesByAoiCode = new Map();
  let simHotspotEntities = [];   // currently-drawn what-if footprint entities
  let simmedAoiCode = null;      // segment whose static footprint is hidden for sim
  const HOTSPOT_POLYGON_COLOR = Cesium.Color.fromCssColorString("#ff2d55");     // stored/real
  const SIM_HOTSPOT_POLYGON_COLOR = Cesium.Color.fromCssColorString("#8b5cff"); // what-if/projected
  function ringsFromGeoJsonPolygon(geometry) {
    if (!geometry) return [];
    if (geometry.type === "Polygon") return [geometry.coordinates[0]];
    if (geometry.type === "MultiPolygon") return geometry.coordinates.map((poly) => poly[0]);
    return [];
  }
  function drawHotspotPolygons(aoiCode, polygons, resolutionM, opts) {
    const kind = opts.sim ? "Simulated (what-if)" : "Real";
    const entities = [];
    for (const hotspot of polygons || []) {
      for (const ring of ringsFromGeoJsonPolygon(hotspot.geometry)) {
        const positions = ring.map(([lon, lat]) => Cesium.Cartesian3.fromDegrees(lon, lat));
        const description = `${kind} vectorized hazard footprint (rank ${hotspot.rank})<br>max <b>${hotspot.max_score.toFixed(1)}</b> / mean ${hotspot.mean_score.toFixed(1)} / 100<br>~${Math.round(hotspot.area_m2)} m² (${hotspot.pixel_count} pixels @ ${resolutionM.toFixed(0)}m)`;
        // Outline only -- no filled polygon. The per-pixel susceptibility
        // raster underneath already shows the hot cells; a translucent fill
        // over the most-susceptible zone just hid exactly the pixels the
        // raster exists to show. The border still delineates the vectorized
        // footprint and carries its stats popup.
        const outlineEntity = viewer.entities.add({ polyline: { positions: [...positions, positions[0]], width: opts.sim ? 3 : 2, material: opts.color, clampToGround: true }, name: `${aoiCode} — ${opts.sim ? "what-if " : ""}hazard footprint #${hotspot.rank}`, description });
        entities.push(outlineEntity);
      }
    }
    return entities;
  }
  function applySusceptibilityVisibility() {
    const on = susceptibilityToggleEl.checked;
    susceptibilityLayers.forEach((l) => { l.show = on; });
    susceptibilityMarkers.forEach((e) => { e.show = on; });
    for (const [code, ents] of staticHotspotEntitiesByAoiCode) {
      const hiddenBySim = code === simmedAoiCode;  // replaced by its what-if footprint
      ents.forEach((e) => { e.show = on && !hiddenBySim; });
    }
    simHotspotEntities.forEach((e) => { e.show = on; });
  }
  async function loadSusceptibility() {
    try {
      const rows = await fetchJson(`/corridors/${CORRIDOR_CODE}/susceptibility`);
      if (rows.length === 0) { susceptibilityToggleEl.disabled = true; return; }
      for (const row of rows) {
        susceptibilityByAoiCode.set(row.aoi_code, row);
        if (row.bounds) {
          const provider = await Cesium.SingleTileImageryProvider.fromUrl(`${API_BASE}${row.image_url}`, { rectangle: Cesium.Rectangle.fromDegrees(row.bounds.west, row.bounds.south, row.bounds.east, row.bounds.north) });
          susceptibilityLayers.push(viewer.imageryLayers.addImageryProvider(provider));
        }
        const marker = viewer.entities.add({
          position: Cesium.Cartesian3.fromDegrees(row.max_score_hotspot_lon, row.max_score_hotspot_lat),
          point: hotspotPointGraphics(Cesium.Color.fromCssColorString("#ff5aa8")),
          name: `${row.aoi_code} — susceptibility hotspot`,
          description: `Real worst-pixel susceptibility: <b>${row.max_score.toFixed(1)}</b> / 100 (segment mean ${row.mean_score.toFixed(1)}, p95 ${row.p95_score.toFixed(1)})<br>${row.pct_pixels_at_or_above_elevated.toFixed(1)}% of ${row.valid_pixel_count} pixels ≥ elevated · ${row.resolution_m.toFixed(0)}m resolution · ${row.confidence_pct.toFixed(0)}% confidence`,
        });
        susceptibilityMarkers.push(marker);
        staticHotspotEntitiesByAoiCode.set(row.aoi_code, drawHotspotPolygons(row.aoi_code, row.hotspot_polygons, row.resolution_m, { color: HOTSPOT_POLYGON_COLOR, sim: false }));
      }
      applySusceptibilityVisibility();
    } catch (err) { susceptibilityToggleEl.disabled = true; setStatus(`susceptibility rasters unavailable: ${err.message}`, "err"); }
  }
  susceptibilityToggleEl.addEventListener("change", () => {
    applySusceptibilityVisibility();
    if (mode === "sim") { if (susceptibilityToggleEl.checked) refresh(); else clearSimSusceptibility(); }
  });

  // Live what-if footprint: recompute this segment's per-pixel hazard polygons
  // from the simulated factor values, so raising rain/seismic grows or reveals
  // the real slide-prone footprint instead of the static precomputed layer.
  function clearSimSusceptibility() {
    const link = $("open3dSlide"); if (link) link.style.display = "none";
    if (!simHotspotEntities.length && simmedAoiCode == null) return;
    simHotspotEntities.forEach((e) => viewer.entities.remove(e));
    simHotspotEntities = [];
    simmedAoiCode = null;
    applySusceptibilityVisibility();  // re-reveal any static footprint we had hidden
  }
  let simSuscTimer = null, simSuscSeq = 0;
  function renderSimSusceptibility(a) {
    if (mode !== "sim" || !selected || !susceptibilityToggleEl.checked) { clearSimSusceptibility(); return; }
    const aoiCode = selected.susceptRow ? selected.susceptRow.aoi_code : selected.seg.code;
    if (simmedAoiCode && simmedAoiCode !== aoiCode) clearSimSusceptibility();  // moved to another segment
    const factors = {};
    for (const name of FACTOR_ORDER) { const r = a.resolved[name]; if (r.active && r.effRaw != null) factors[name] = r.effRaw; }
    const seq = ++simSuscSeq;
    clearTimeout(simSuscTimer);
    simSuscTimer = setTimeout(async () => {
      try {
        const resp = await postJson(`/corridors/${CORRIDOR_CODE}/segments/${aoiCode}/susceptibility-sim`, { factors });
        if (seq !== simSuscSeq || mode !== "sim") return;
        simHotspotEntities.forEach((e) => viewer.entities.remove(e));
        simHotspotEntities = drawHotspotPolygons(aoiCode, resp.hotspot_polygons, resp.resolution_m, { color: SIM_HOTSPOT_POLYGON_COLOR, sim: true });
        simmedAoiCode = aoiCode;
        applySusceptibilityVisibility();
        const n = resp.hotspot_polygons.length;
        const res = resp.resolution_m.toFixed(0);
        const demTag = /hma/i.test(resp.dem_source || "") ? `${res}m HMA DEM` : `${res}m GLO-30`;
        const noteEl = $("susceptNote");
        noteEl.style.display = "block";
        noteEl.innerHTML = `<b style="color:#b794ff">What-if ${res}m:</b> `
          + (n ? `${n} patch${n > 1 ? "es" : ""} · worst <b>${resp.max_score.toFixed(1)}</b> · ${resp.pct_pixels_at_or_above_elevated.toFixed(0)}% ≥ elevated`
               : (resp.max_score >= resp.elevated_cutoff ? `elevated, no patch ≥ min size` : `below elevated cutoff`))
          + ` <span style="opacity:.6">(${demTag})</span>`;
        const link = $("open3dSlide");
        if (resp.release) {
          const wf = encodeURIComponent(JSON.stringify(factors));
          link.href = `terrain3d.html?aoi=${encodeURIComponent(aoiCode)}&corridor=${encodeURIComponent(CORRIDOR_CODE)}&scenario=whatif&wf=${wf}&focus=1`;
          link.textContent = `⛰ Run 3D: ~${Math.round(resp.release.volume_m3).toLocaleString()} m³, ${resp.release.mean_depth_m.toFixed(1)}m deep →`;
          link.style.display = "inline-block";
        } else { link.style.display = "none"; }
      } catch (err) {
        if (seq !== simSuscSeq) return;
        simHotspotEntities.forEach((e) => viewer.entities.remove(e));
        simHotspotEntities = []; simmedAoiCode = null; applySusceptibilityVisibility();
        const noteEl = $("susceptNote");
        noteEl.style.display = "block";
        noteEl.innerHTML = `<span style="opacity:.7">What-if unavailable: ${err.message.replace(/.*HTTP \d+.*/, "terrain not processed for this segment")}</span>`;
      }
    }, 250);
  }

  const infraDataSourceByType = new Map();
  async function loadInfrastructure() {
    try {
      const objects = await fetchJson(`/corridors/${CORRIDOR_CODE}/infrastructure`);
      const byType = new Map();
      for (const obj of objects) { if (!byType.has(obj.object_type)) byType.set(obj.object_type, []); byType.get(obj.object_type).push(obj); }
      for (const [type, objs] of byType) {
        const fc = { type: "FeatureCollection", features: objs.map((o) => ({ type: "Feature", geometry: o.geom, properties: o })) };
        const color = INFRA_TYPE_COLOR[type] || Cesium.Color.WHITE;
        const ds = await Cesium.GeoJsonDataSource.load(fc, { stroke: color, fill: color.withAlpha(0.4), strokeWidth: 2, markerColor: color, markerSize: 24, clampToGround: true });
        ds.entities.values.forEach((e) => { const p = e.properties.getValue(); e.name = p.name || INFRA_TYPE_LABELS[type] || type; e.description = `<b>${p.name || "(unnamed)"}</b><br>Type: ${type}<br>OSM: ${p.osm_type} ${p.osm_id}`; });
        ds.show = infraToggleEl.checked && DEFAULT_INFRA_TYPES_ON.has(type);
        await viewer.dataSources.add(ds);
        infraDataSourceByType.set(type, ds);
        const label = document.createElement("label");
        label.className = "chk";
        label.innerHTML = `<input type="checkbox" ${DEFAULT_INFRA_TYPES_ON.has(type) ? "checked" : ""}> ${INFRA_TYPE_LABELS[type] || type} (${objs.length})`;
        label.querySelector("input").addEventListener("change", (ev) => { ds.show = infraToggleEl.checked && ev.target.checked; });
        infraTypesEl.appendChild(label);
      }
    } catch (err) { infraRowEl.classList.add("disabled"); infraToggleEl.disabled = true; setStatus(`infrastructure unavailable: ${err.message}`, "err"); }
  }
  infraToggleEl.addEventListener("change", () => {
    infraTypesEl.classList.toggle("open", infraToggleEl.checked);
    for (const [type, ds] of infraDataSourceByType) {
      const checkbox = Array.from(infraTypesEl.querySelectorAll("label.chk")).find((l) => l.textContent.trim().startsWith(INFRA_TYPE_LABELS[type] || type))?.querySelector("input");
      ds.show = infraToggleEl.checked && (checkbox ? checkbox.checked : DEFAULT_INFRA_TYPES_ON.has(type));
    }
  });

  // ===========================================================================
  // Rainfall breakdown: last 7 days observed + next 7 days forecast,
  // shown standalone (per-day) vs accumulated (cumulative).
  // ===========================================================================
  const RAIN_OBS_COLOR = "#38bdf8", RAIN_FC_COLOR = "#fb923c";
  let rainfallSeq = 0, rainView = "daily";

  async function loadRainfallSeries(aoiCode) {
    if (!selected) return;
    selected.rainfall = undefined;  // "loading" sentinel
    renderRainfallExtras();
    const seq = ++rainfallSeq;
    try {
      const data = await fetchJson(`/corridors/${CORRIDOR_CODE}/segments/${encodeURIComponent(aoiCode)}/rainfall-series`);
      if (seq !== rainfallSeq || !selected || selected.seg.aoi_code !== aoiCode) return;
      selected.rainfall = data;
    } catch (err) {
      if (seq !== rainfallSeq) return;
      selected.rainfall = null;  // failed
    }
    renderRainfallExtras();
    if ($("rainModal").classList.contains("open")) renderRainModal();
  }

  // Inject the observed/forecast chip + breakdown button onto the rainfall_7d
  // factor row. Called on every refresh (cheap); the row is rebuilt by
  // buildFactorRows on each segment select, so we recreate the child as needed.
  function renderRainfallExtras() {
    const row = document.querySelector('.factor[data-name="rainfall_7d"]');
    if (!row) return;
    let ex = row.querySelector(".rain-extra");
    if (!ex) { ex = document.createElement("div"); ex.className = "rain-extra"; row.appendChild(ex); }
    const rf = selected ? selected.rainfall : null;
    if (rf === undefined) { ex.innerHTML = `<span style="opacity:.6">loading 7-day forecast…</span>`; return; }
    if (rf === null) { ex.innerHTML = `<span style="opacity:.6">forecast unavailable</span>`; return; }
    const fcTxt = rf.forecast_available
      ? `<span class="rain-fc">🌦 Next 7 d: <b>${rf.forecast_total_7d_mm.toFixed(0)} mm</b> forecast</span>`
      : `<span style="opacity:.6">no forecast on record</span>`;
    ex.innerHTML =
      `<span class="rain-obs">Last 7 d: <b>${rf.observed_total_7d_mm.toFixed(0)} mm</b> observed</span>`
      + fcTxt
      + `<button type="button" class="rain-breakdown-btn">📊 daily breakdown</button>`;
    ex.querySelector(".rain-breakdown-btn").addEventListener("click", (e) => { e.stopPropagation(); openRainModal(); });
  }

  function openRainModal() { if (selected && selected.rainfall) { $("rainModal").classList.add("open"); renderRainModal(); } }
  function closeRainModal() { $("rainModal").classList.remove("open"); }
  $("rainModalClose").addEventListener("click", closeRainModal);
  $("rainModal").addEventListener("click", (e) => { if (e.target === $("rainModal")) closeRainModal(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeRainModal(); });
  document.querySelectorAll("#rainViewToggle button").forEach((b) =>
    b.addEventListener("click", () => {
      rainView = b.dataset.view;
      document.querySelectorAll("#rainViewToggle button").forEach((x) => x.classList.toggle("active", x.dataset.view === rainView));
      renderRainChart();
    }));

  function renderRainModal() {
    const rf = selected && selected.rainfall;
    if (!rf) return;
    $("rainModalSub").textContent = selected.seg.code
      + (rf.forecast_issued_at ? ` · forecast issued ${rf.forecast_issued_at.replace("T", " ").slice(0, 16)} UTC` : " · no forecast issue on record");
    $("rainObsTotal").innerHTML = `${rf.observed_total_7d_mm.toFixed(1)}<span class="u">mm</span>`;
    $("rainFcTotal").innerHTML = rf.forecast_available ? `${rf.forecast_total_7d_mm.toFixed(1)}<span class="u">mm</span>` : `n/a`;
    $("rainModalNote").innerHTML =
      `The <b>observed</b> total is exactly the antecedent 7-day rainfall the hazard model scores (rolling 24-h windows ending now). `
      + `The <b>forecast</b> half is the latest Open-Meteo 7-day forecast for this segment — shown for context, not fed into the live score.`;
    document.querySelectorAll("#rainViewToggle button").forEach((x) => x.classList.toggle("active", x.dataset.view === rainView));
    renderRainChart();
  }

  function niceCeil(v) {
    if (v <= 0) return 1;
    const mag = Math.pow(10, Math.floor(Math.log10(v)));
    const norm = v / mag;
    const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
    return step * mag;
  }
  function fmtRainDay(iso) { return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" }); }

  function renderRainChart() {
    const rf = selected && selected.rainfall;
    const wrap = $("rainChartWrap");
    if (!rf) { wrap.innerHTML = ""; return; }
    const bars = [
      ...rf.past.map((d) => ({ ...d, side: "obs" })),
      ...rf.forecast.map((d) => ({ ...d, side: "fc" })),
    ];
    const n = bars.length;                       // 14
    const W = 640, H = 300, L = 46, R = 18, T = 18, B = 54;
    const plotW = W - L - R, plotH = H - T - B;
    const slot = plotW / n;
    const x0 = (i) => L + i * slot;
    const cx = (i) => L + i * slot + slot / 2;

    let cObs = 0, cFc = 0;                        // cumulative resets at 'now'
    const cum = bars.map((b) => (b.side === "obs" ? (cObs += b.precip_mm) : (cFc += b.precip_mm)));
    const daily = bars.map((b) => b.precip_mm);
    const yMax = niceCeil(Math.max(1, ...(rainView === "daily" ? daily : cum)));
    const y = (v) => T + plotH * (1 - v / yMax);

    const parts = [];
    const ticks = 4;
    for (let t = 0; t <= ticks; t++) {
      const v = (yMax / ticks) * t, yy = y(v);
      parts.push(`<line x1="${L}" y1="${yy.toFixed(1)}" x2="${W - R}" y2="${yy.toFixed(1)}" stroke="rgba(255,255,255,.08)" stroke-width="1"/>`);
      parts.push(`<text x="${L - 6}" y="${(yy + 3).toFixed(1)}" text-anchor="end" font-size="9" fill="#6b7889">${v.toFixed(0)}</text>`);
    }
    const nowX = x0(rf.past.length);
    parts.push(`<line x1="${nowX.toFixed(1)}" y1="${T}" x2="${nowX.toFixed(1)}" y2="${T + plotH}" stroke="rgba(255,255,255,.35)" stroke-width="1" stroke-dasharray="3 3"/>`);
    parts.push(`<text x="${nowX.toFixed(1)}" y="${(T - 6).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="700" fill="#eef2f7">now</text>`);

    if (rainView === "daily") {
      const bw = Math.min(slot * 0.62, 34);
      bars.forEach((b, i) => {
        const h = plotH * (b.precip_mm / yMax), by = T + plotH - h;
        const col = b.side === "obs" ? RAIN_OBS_COLOR : RAIN_FC_COLOR;
        const probTxt = (b.side === "fc" && b.precip_prob_pct != null) ? ` · ${b.precip_prob_pct}% chance` : "";
        parts.push(`<rect x="${(cx(i) - bw / 2).toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(0, h).toFixed(1)}" rx="2" fill="${col}" opacity="${b.side === "fc" ? 0.85 : 1}"><title>${fmtRainDay(b.window_start)} · ${b.precip_mm.toFixed(1)} mm${probTxt}</title></rect>`);
        if (b.precip_mm >= yMax * 0.06)
          parts.push(`<text x="${cx(i).toFixed(1)}" y="${(by - 3).toFixed(1)}" text-anchor="middle" font-size="8" fill="#9aa7b8">${b.precip_mm.toFixed(b.precip_mm < 10 ? 1 : 0)}</text>`);
      });
    } else {
      const drawSeg = (idxs, col) => {
        parts.push(`<polyline points="${idxs.map((i) => `${cx(i).toFixed(1)},${y(cum[i]).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`);
        idxs.forEach((i) => parts.push(`<circle cx="${cx(i).toFixed(1)}" cy="${y(cum[i]).toFixed(1)}" r="3" fill="${col}"><title>${fmtRainDay(bars[i].window_start)} · cumulative ${cum[i].toFixed(1)} mm</title></circle>`));
      };
      const allIdx = bars.map((_, i) => i);
      drawSeg(allIdx.filter((i) => bars[i].side === "obs"), RAIN_OBS_COLOR);
      drawSeg(allIdx.filter((i) => bars[i].side === "fc"), RAIN_FC_COLOR);
    }

    bars.forEach((b, i) => {
      if (i % 2 === 0 || i === n - 1)
        parts.push(`<text x="${cx(i).toFixed(1)}" y="${(T + plotH + 14).toFixed(1)}" text-anchor="middle" font-size="8" fill="#6b7889">${fmtRainDay(b.window_start)}</text>`);
    });
    parts.push(`<text x="${((L + nowX) / 2).toFixed(1)}" y="${(H - 8).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="600" fill="${RAIN_OBS_COLOR}">observed</text>`);
    parts.push(`<text x="${((nowX + W - R) / 2).toFixed(1)}" y="${(H - 8).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="600" fill="${RAIN_FC_COLOR}">forecast</text>`);
    const midY = (T + plotH / 2).toFixed(1);
    parts.push(`<text x="12" y="${midY}" text-anchor="middle" font-size="9" fill="#6b7889" transform="rotate(-90 12 ${midY})">mm ${rainView === "daily" ? "per day" : "cumulative"}</text>`);

    wrap.innerHTML = `<svg id="rainChart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Rainfall breakdown">${parts.join("")}</svg>`;
  }

  // ===========================================================================
  // Init
  // ===========================================================================
  async function init() {
    setStatus(`connecting to ${API_BASE}…`);
    await setBaseLayer("satellite");
    await loadRealTerrain();
    await loadSegmentsAndHazard();
    setStatus(`live · ${CORRIDOR_CODE} — click a segment`, "ok");
    await Promise.all([ loadRivers(), loadHistoricalEvents(), loadFaults(), loadInfrastructure(), loadHotspots(), loadSusceptibility() ]);
  }
  init().catch((err) => setStatus(`error: ${err.message}`, "err"));
})();
