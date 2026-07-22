// 3D terrain + mass-flow simulator.
//
// Terrain: the AOI's Copernicus GLO-30 DEM, served by the backend as a uniform
// square-cell heightmap in the AOI's projected CRS (metres), rendered as a
// smooth displaced mesh with cubic-resampled elevations and per-vertex normals.
// Imagery: Esri World Imagery tiles, warped per-pixel from web-mercator onto
// the projected DEM grid so drainage lines on the photo align with the relief.
//
// Physics: a depth-averaged mass-flow solver on the DEM grid using a
// staggered-grid local-inertial scheme (Bates et al. 2010 / de Almeida et al.
// 2012): each cell face stores a signed volume flux that persists between
// steps, so the flow carries real momentum — it runs up adverse slopes,
// superelevates in channel bends and overtops low ridges instead of always
// sliding down the instantaneous gradient. Resistance is Voellmy-Salm: a
// Coulomb yield μ·χ (μ reduced by pore pressure — rain-soaked material is
// weaker; χ = bed-curvature normal-stress factor) that arrests material on
// gentle slopes and builds deposits, plus implicit turbulent drag u²/(ξh),
// with McDougall-Hungr bed entrainment. Landslides release along a
// slope-parallel elliptical failure surface (sharp headscarp, thick upper
// bench, thin toe — footprint from the Larsen et al. 2010 V=εA^γ scaling);
// the GLOF scenario drains a real standing lake through a progressively
// carved breach and routes the flood downstream.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const API = window.API_BASE_URL;
const G = 9.81;
const DT = 0.25;            // physics substep, seconds

const $ = (id) => document.getElementById(id);
const status = (msg) => { $("status").textContent = msg; };
const loadMsg = (msg) => { $("loadMsg").textContent = msg; };

// ?aoi= accepts an AOI code (lake or single segment) or "corridor:<code>" for
// one seamless terrain spanning every segment of a corridor. Corridor grids
// get more cells in both the render and physics grids — same model, larger
// domain.
const aoiCode = new URLSearchParams(location.search).get("aoi") || window.DEFAULT_AOI_CODE;
const isCorridor = aoiCode.startsWith("corridor:");
const bareCode = isCorridor ? aoiCode.slice("corridor:".length) : aoiCode;
const TERRAIN_BASE = isCorridor ? `${API}/corridors/${bareCode}/terrain` : `${API}/aois/${bareCode}/terrain`;
const TERRAIN_GRID = isCorridor ? 1024 : 512;   // heightmap cells requested (long side)
// Physics grid (long side). The solver only iterates the active region (the
// bounding window of moving material), so these can be much finer than a
// whole-grid sweep could afford. AOIs/segments run 1:1 with the render grid —
// a coarser physics grid made flow visibly sit beside/above the imagery's
// drainage lines; at 1:1 the sim bed IS the render terrain, so debris hugs
// the real gullies. The corridor stays at 512 (~81 m cells) for speed.
const SIM_MAX = isCorridor ? 512 : TERRAIN_GRID;

// ---------------------------------------------------------------------------
// Scenario presets — Voellmy-Salm (μ, ξ) rheology.
// ---------------------------------------------------------------------------
// Effective Coulomb friction μ_eff = (1 − r_u)·tanφ_dry: pore-water pressure
// r_u cuts the effective normal stress, which is why rain-triggered slides
// (back-analysed r_u ≈ 0.33–0.36) and saturated debris flows (apparent
// friction 3–10°) run so much farther than dry material at φ ≈ 30–40°.
// ξ (m/s²) is the Voellmy turbulent-drag coefficient, from RAMMS
// back-analysis ranges: debris flows 150–500, dry/rocky events 500–1000;
// for water, ξ = h^{1/3}/n² with Manning n ≈ 0.05 gives ~500 at flood depths.
// Es (1/m) is the McDougall-Hungr entrainment growth rate; hmin (m) is the
// minimum face flow depth (thin distal tails arrest instead of creeping).
const SCENARIOS = {
  // Rain-triggered debris slide: φ_dry 33°, r_u 0.40 → μ_eff ≈ 0.39 (φ_app ≈ 21°)
  landslide: { mode: 0, phiDry: 33, ru: 0.40, xi: 450, Es: 0.003, hmin: 0.05, legend: ["#8d7a63", "#5e4630", "#b08d5a"] },
  // Saturated mudflow: φ_dry 30°, r_u 0.75 → μ_eff ≈ 0.14 (φ_app ≈ 8°)
  mudflow:   { mode: 0, phiDry: 30, ru: 0.75, xi: 300, Es: 0.005, hmin: 0.03, legend: ["#7a6a55", "#4d3a28", "#93744e"] },
  // Water: μ is a tiny yield (~0.06°) that only keeps a standing lake from
  // numerically creeping — far below valley-floor gradients.
  glof:      { mode: 1, phiDry: 0, ru: 0, mu: 0.001, xi: 500, Es: 0.0012, hmin: 0.02, legend: ["#0a2e44", "#0d5e83", "#3fc0e8"] },
};
let scenario = "landslide";

// ---------------------------------------------------------------------------
// Simulation state (row 0 = SOUTH, matching PlaneGeometry uv space)
// ---------------------------------------------------------------------------
// Mass-conserving by construction: every m³ of moving material is taken OUT
// of the terrain — a landslide excavates a scar, a GLOF drains a real lake
// standing in the DEM basin through a progressively carved breach — and bed
// deformation (scar, breach notch, scour, drained basin) is part of the
// rendered surface. Nothing is injected "from another world".
const sim = {
  w: 0, h: 0, cell: 0, area: 0,
  bed: null, bed0: null, ero: null, d: null, spd: null,
  // Signed face fluxes (m³/s) on a staggered grid: qx[k] crosses the face
  // between cell k and k+1 (east-positive), qy[k] between k and k+w
  // (north-positive). These persist between steps — they ARE the momentum.
  qx: null, qy: null, lim: null, H: null,
  running: true, t: 0,
  breach: null,         // {cells:[idx], depth, dur, t0, carved} — active dam breach
  breachQ: 0,           // emergent discharge through the breach, m³/s
  lastSource: null,     // {i, j} for runout measurement
  // Active-region bounds (grow-only until reset): the solver sweeps only
  // this window, so an idle grid costs nothing and a local slide stays local.
  bi0: 0, bi1: -1, bj0: 0, bj1: -1,
  erosionOn: true,
  // Voellmy-Salm rheology (set by scenario/material UI via applyFriction()).
  mu: 0.39, xi: 450, Es: 0.003, hmin: 0.05,
  muScheid: Infinity,   // volume-dependent mobility cap on μ (Scheidegger 1973)
  vmax: 0, dmax: 0,     // last-step maxima, drive the CFL sub-step guard
};

function allocSim(w, h, cell) {
  sim.w = w; sim.h = h; sim.cell = cell; sim.area = cell * cell;
  const n = w * h;
  sim.bed = new Float32Array(n);
  sim.bed0 = new Float32Array(n);
  sim.ero = new Float32Array(n);
  sim.d = new Float32Array(n);
  sim.spd = new Float32Array(n);
  sim.qx = new Float32Array(n);
  sim.qy = new Float32Array(n);
  sim.lim = new Float32Array(n);
  sim.H = new Float32Array(n);
  sim.bi0 = w; sim.bi1 = -1; sim.bj0 = h; sim.bj1 = -1;
  if (typeof window !== "undefined") window.__sim = sim;   // debug/inspection hook
}

function resetFlow() {
  sim.bed.set(sim.bed0);
  sim.d.fill(0); sim.spd.fill(0); sim.ero.fill(0);
  sim.qx.fill(0); sim.qy.fill(0);
  sim.H.set(sim.bed);
  sim.t = 0; sim.breach = null; sim.breachQ = 0; sim.lastSource = null;
  sim.bi0 = sim.w; sim.bi1 = -1; sim.bj0 = sim.h; sim.bj1 = -1;
  sim.muScheid = Infinity; sim.vmax = 0; sim.dmax = 0;
  applyFriction();
  updateStats(true);
}

function growActive(i, j) {
  if (i < sim.bi0) sim.bi0 = i;
  if (i > sim.bi1) sim.bi1 = i;
  if (j < sim.bj0) sim.bj0 = j;
  if (j > sim.bj1) sim.bj1 = j;
}

// de Almeida et al. (2012) flux weighting: (1-θ) of each face flux is blended
// from its along-axis neighbours, which suppresses the near-arrest chatter of
// explicit schemes without adding artificial bulk drag.
const THETA = 0.8;

// One physics step. Internally splits into CFL-safe sub-steps using the
// previous step's maxima, so a Chamoli-scale surge (~65 m/s) stays stable on
// fine grids without slowing the common case down.
function simStep(dt) {
  const wave = sim.vmax + Math.sqrt(G * Math.max(sim.dmax, 0.1));
  const nsub = Math.min(4, Math.max(1, Math.ceil((dt * wave) / (0.45 * sim.cell))));
  for (let s = 0; s < nsub; s++) coreStep(dt / nsub);
}

// One local-inertial substep: signed face fluxes carry momentum between steps;
// resistance is Voellmy-Salm — Coulomb yield μ·χ (χ = bed-curvature
// normal-stress factor) plus turbulent drag u²/(ξh) treated implicitly.
function coreStep(dt) {
  const { w, h, cell, area, bed, ero, d, spd, qx, qy, lim, H } = sim;
  const mu = sim.mu, xi = sim.xi, hmin = sim.hmin, Es = sim.Es;
  const gdt = G * dt;
  const granular = mu > 0.01;   // earth-pressure/curvature terms are for debris, not water

  // Progressive dam-breach carving: the notch deepens linearly over the
  // breach-opening time, and the lake drains through it by gravity alone —
  // the discharge hydrograph is emergent, not prescribed.
  if (sim.breach) {
    const br = sim.breach;
    const progress = Math.min(1, (sim.t - br.t0) / br.dur);
    const want = br.depth * progress;
    const delta = want - br.carved;
    if (delta > 0) {
      for (const idx of br.cells) ero[idx] -= delta;
      br.carved = want;
    }
  }

  if (sim.bi1 < sim.bi0) { sim.t += dt; return; }   // nothing mobile anywhere

  // Sweep windows around the active region: faces read H one cell out, and
  // volume lands one cell beyond that, so each pass gets its own margin.
  const pj0 = Math.max(0, sim.bj0 - 3), pj1 = Math.min(h - 1, sim.bj1 + 3);
  const pi0 = Math.max(0, sim.bi0 - 3), pi1 = Math.min(w - 1, sim.bi1 + 3);
  const hj0 = Math.max(0, pj0 - 1), hj1 = Math.min(h - 1, pj1 + 1);
  const hi0 = Math.max(0, pi0 - 1), hi1 = Math.min(w - 1, pi1 + 1);

  for (let j = hj0; j <= hj1; j++) {
    const row = j * w;
    for (let i = hi0; i <= hi1; i++) {
      H[row + i] = bed[row + i] + ero[row + i] + d[row + i];
    }
  }

  let vmax = 0, dmax = 0;

  // Local-inertial update of one face. k = upwind-side cell, kn = the
  // neighbour across the face (k+1 for x, k+w for y); kb/kf extend the axis
  // one cell each way for curvature + flux smoothing (-1 near the border).
  const face = (qArr, k, kn, kb, kf) => {
    const q0 = qArr[k];
    const Hu = H[k], Hd = H[kn];
    const zu = Hu - d[k], zd = Hd - d[kn];
    const hf = Math.max(Hu, Hd) - Math.max(zu, zd);   // effective depth at the face
    if (hf < hmin) { qArr[k] = 0; return; }
    const S = (Hu - Hd) / cell;                       // >0 drives positive q (k -> kn)
    const u = q0 / (hf * cell);
    const fdir = u > 0.02 ? 1 : u < -0.02 ? -1 : Math.sign(S);
    // Bed-normal stress factor from along-flow bed curvature (Savage-Hutter):
    // fast flow pressed into a concave gully bottom feels more friction, flow
    // launching over a convex crest feels less.
    let chi = 1;
    if (granular && kb >= 0 && u !== 0) {
      const curv = ((H[kf] - d[kf]) - zd - zu + (H[kb] - d[kb])) / (2 * cell * cell);
      chi = Math.min(3, Math.max(0.25, 1 + (u * u * curv) / G));
    }
    // Driving slope: bed slope + earth-pressure-scaled depth gradient. A
    // granular flow compressing into thicker material ahead pushes back
    // harder (passive K), a stretching one pushes less (active K); water
    // keeps isotropic pressure (K = 1).
    let Sdrive = S;
    if (granular) {
      const Sz = (zu - zd) / cell;
      const comp = fdir > 0 ? d[kn] > d[k] : d[k] > d[kn];
      Sdrive = Sz + (S - Sz) * (comp ? 1.6 : 0.9);
    }
    const yld = mu * chi;
    // Convective momentum transport (upwind u·∂q/∂x — the term plain
    // local-inertial schemes omit): a surge advects its own flux forward, so
    // the front overshoots static repose, crosses slope breaks and runs up
    // adverse slopes on inertia instead of stalling at the first flat cell.
    let conv = 0;
    if (kb >= 0) {
      const qUp = u >= 0 ? qArr[kb] : qArr[kn];
      const uAdv = 0.5 * (q0 + qUp) / (hf * cell);
      if (uAdv !== 0) {
        const cfl = Math.min(0.9, Math.abs(uAdv) * dt / cell);
        conv = cfl * ((uAdv > 0 ? qArr[kb] : qArr[kn]) - q0);
      }
    }
    if (q0 === 0 && conv === 0 && Math.abs(Sdrive) <= yld) return;   // static, below Coulomb yield
    const Sd = Sdrive - yld * fdir;
    // θ-blend with the along-axis neighbour fluxes, then the inertial update
    // with the turbulent term implicit in the denominator.
    const qhat = (q0 !== 0 && kb >= 0) ? THETA * q0 + 0.5 * (1 - THETA) * (qArr[kb] + qArr[kn]) : q0;
    let qn = (qhat + conv + gdt * hf * Sd * cell) / (1 + gdt * Math.abs(u) / (xi * hf));
    // Coulomb friction can stop the flow but never drive it backwards.
    if (q0 !== 0 && qn * q0 < 0 && !(Math.abs(Sdrive) > yld && Sdrive * qn > 0)) qn = 0;
    qArr[k] = qn;
    // CFL speed tracking; thin films (hf < 0.25 m) are drag-dominated and
    // can't carry real waves — excluding them keeps the sub-step guard honest.
    if (hf > 0.25) {
      const un = Math.abs(qn) / (hf * cell);
      if (un > vmax) vmax = un;
    }
  };

  // Pass 1: face fluxes (x-faces stored at their west cell, y at their south).
  for (let j = pj0; j <= pj1; j++) {
    const row = j * w;
    for (let i = pi0; i <= pi1; i++) {
      const k = row + i;
      if (i + 1 < w) face(qx, k, k + 1, i > 0 && i + 2 < w ? k - 1 : -1, k + 2);
      if (j + 1 < h) face(qy, k, k + w, j > 0 && j + 2 < h ? k - w : -1, k + 2 * w);
    }
  }

  // Pass 2: per-cell outflow limiter (each face is owned by its upwind cell),
  // so a cell can never export more volume than it holds.
  for (let j = hj0; j <= hj1; j++) {
    const row = j * w;
    for (let i = hi0; i <= hi1; i++) {
      const k = row + i;
      let out = 0;
      if (i + 1 < w && qx[k] > 0) out += qx[k];
      if (i > 0 && qx[k - 1] < 0) out -= qx[k - 1];
      if (j + 1 < h && qy[k] > 0) out += qy[k];
      if (j > 0 && qy[k - w] < 0) out -= qy[k - w];
      lim[k] = out > 0 ? Math.min(1, (d[k] * area) / (out * dt)) : 1;
    }
  }
  for (let j = pj0; j <= pj1; j++) {
    const row = j * w;
    for (let i = pi0; i <= pi1; i++) {
      const k = row + i;
      if (i + 1 < w && qx[k] !== 0) qx[k] *= qx[k] > 0 ? lim[k] : lim[k + 1];
      if (j + 1 < h && qy[k] !== 0) qy[k] *= qy[k] > 0 ? lim[k] : lim[k + w];
    }
  }

  // Pass 3: exchange volume, update the speed field, entrain bed material.
  const f = dt / area;
  for (let j = hj0; j <= hj1; j++) {
    const row = j * w;
    for (let i = hi0; i <= hi1; i++) {
      const k = row + i;
      let dv = 0;
      if (i + 1 < w) dv -= qx[k];
      if (i > 0) dv += qx[k - 1];
      if (j + 1 < h) dv -= qy[k];
      if (j > 0) dv += qy[k - w];
      const nd = d[k] + dv * f;
      d[k] = nd > 1e-6 ? nd : 0;
      if (d[k] > 1e-4) growActive(i, j);
      if (d[k] > dmax) dmax = d[k];

      // Depth-averaged speed from the face fluxes (drag colour, damage, entrainment).
      const dd = Math.max(d[k], 0.05);
      const ux = ((i > 0 ? qx[k - 1] : 0) + (i + 1 < w ? qx[k] : 0)) / (2 * cell * dd);
      const uy = ((j > 0 ? qy[k - w] : 0) + (j + 1 < h ? qy[k] : 0)) / (2 * cell * dd);
      spd[k] = spd[k] * 0.85 + Math.sqrt(ux * ux + uy * uy) * 0.15;

      // Entrainment (McDougall-Hungr): scoop rate ∝ v·d — how a slide that
      // "starts small" grows by taking the slope below with it. Capped at the
      // field-measured ~0.025 m/s bed-lowering rate (Illgraben sensors).
      if (sim.erosionOn && d[k] > 0.3 && spd[k] > 2 && ero[k] > -8) {
        const de = Math.min(0.025 * dt, Es * spd[k] * d[k] * dt);
        ero[k] -= de; d[k] += de;
      }
    }
  }
  sim.vmax = vmax; sim.dmax = dmax;

  if (sim.breach) {
    let q = 0;
    for (const k of sim.breach.cells) {
      const i = k % w, j = (k / w) | 0;
      if (i + 1 < w) q += Math.abs(qx[k]);
      if (i > 0) q += Math.abs(qx[k - 1]);
      if (j + 1 < h) q += Math.abs(qy[k]);
      if (j > 0) q += Math.abs(qy[k - w]);
    }
    sim.breachQ = sim.breachQ * 0.9 + (q / 2) * 0.1;
  }
  sim.t += dt;
}

// Excavates the release volume OUT of the hillside along a slope-parallel
// elliptical failure surface — the way real translational slides detach: an
// ellipse elongated ~2.5:1 down the fall line, a sharp headscarp at the top,
// the thickest bench just below it, thinning to nothing at the toe. The
// footprint area follows the Larsen et al. (2010) volume–area scaling
// V = ε·A^γ (soil: ε 0.146, γ 1.332; rock: ε 0.15, γ 1.45), so shallow
// rain-triggered slides stay 1–3 m thick while big rock failures deepen.
// ero goes negative (= the scar) and the same volume sits on top as mobile
// material given a gentle downslope shove (coherent-slab start, DAN3D-FLEX
// style) — the surface is momentarily unchanged, then the mass slides away
// and the scar is revealed.
function releaseSlab(ci, cj, volume) {
  const { w, h, cell, area, d, ero, bed, qx, qy } = sim;
  const n = w * h;

  // Local downslope unit vector from the bed gradient (±2-cell stencil so a
  // single noisy DEM cell can't flip the scar orientation).
  const iE = Math.min(w - 1, ci + 2), iW = Math.max(0, ci - 2);
  const jN = Math.min(h - 1, cj + 2), jS = Math.max(0, cj - 2);
  const gx = (bed[cj * w + iE] - bed[cj * w + iW]) / (Math.max(1, iE - iW) * cell);
  const gy = (bed[jN * w + ci] - bed[jS * w + ci]) / (Math.max(1, jN - jS) * cell);
  const gm = Math.hypot(gx, gy);
  const dx = gm > 1e-4 ? -gx / gm : 0, dy = gm > 1e-4 ? -gy / gm : -1;

  // Footprint from the volume–area law, as a fall-line-aligned ellipse.
  const soilLike = volume < 5e5;
  const A = Math.pow(volume / (soilLike ? 0.146 : 0.15), 1 / (soilLike ? 1.332 : 1.45));
  const AR = 2.5;   // length : width down the fall line
  const a = Math.max(Math.sqrt((A * AR) / Math.PI), 2.6 * cell);
  const b = Math.max(a / AR, 1.6 * cell);

  const rc = Math.ceil(a / cell);
  let sumW = 0;
  const weights = [];
  for (let dj = -rc; dj <= rc; dj++) {
    for (let di = -rc; di <= rc; di++) {
      const jj = cj + dj, ii = ci + di;
      if (jj < 0 || jj >= h || ii < 0 || ii >= w) continue;
      const px = di * cell, py = dj * cell;
      const lon = (px * dx + py * dy) / a;      // -1 = head (upslope), +1 = toe
      const tra = (px * dy - py * dx) / b;
      if (lon * lon + tra * tra > 1) continue;
      // Longitudinal thickness: headscarp cut over the top ~12% of the
      // length, thickest bench at ~35% below the head, tapering to the toe;
      // parabolic across the width.
      const s = (lon + 1) / 2;                  // 0 = head, 1 = toe
      const rise = Math.min(1, s / 0.12);
      const taper = s < 0.35 ? 1 - 0.15 * ((0.35 - s) / 0.35) ** 2
                             : 1 - ((s - 0.35) / 0.65) ** 1.7;
      const wgt = rise * Math.max(0, taper) * (1 - tra * tra);
      if (wgt <= 1e-4) continue;
      weights.push([jj * w + ii, wgt]);
      sumW += wgt;
    }
  }
  if (!sumW) return;
  const scale = volume / (sumW * area);   // renormalized: released volume is exact
  for (const [k, wgt] of weights) {
    const t = wgt * scale;
    ero[k] -= t;
    d[k] += t;
    growActive(k % w, (k / w) | 0);
  }
  // Coherent-slab start: seed the momentum field so the failed mass departs
  // as a body sliding downhill, not an isotropic splash.
  const u0 = 2.0;
  for (const [k] of weights) {
    if ((k % w) + 1 < w) qx[k] += u0 * dx * d[k] * cell;
    if (k + w < n) qy[k] += u0 * dy * d[k] * cell;
  }
  // Volume-dependent mobility (Scheidegger 1973): big releases run
  // empirically farther than any constant friction allows — cap μ_eff.
  if (scenario !== "glof") {
    const muCeil = 10 ** (0.62419 - 0.15666 * Math.log10(volume));
    if (muCeil < sim.muScheid) { sim.muScheid = muCeil; applyFriction(); }
  }
  sim.lastSource = { i: ci, j: cj };
}

// --- What-if coupling: release the corridor simulator's exact initiation ----
// footprint as a per-pixel slab. Unlike releaseSlab (which invents a Larsen
// ellipse around one click point), this detaches the REAL vectorized
// susceptibility patches the corridor what-if produced -- every sim cell inside
// them moves -- so "how much land slides" is the real per-pixel source area,
// not the 10^4 m³ volume-slider floor. Volume (Larsen mean depth × real area,
// from the backend) is conserved across the grid resample: it's spread over the
// filled sim cells, so the mobilized mass equals the backend's regardless of
// how the 8m footprint lands on the coarser sim grid. The Voellmy-Salm solver
// then does the rest -- path, entrainment, deposition, stopping (H/L, runout).
function ringsOfGeoJson(geometry) {
  if (!geometry) return [];
  if (geometry.type === "Polygon") return [geometry.coordinates[0]];
  if (geometry.type === "MultiPolygon") return geometry.coordinates.map((p) => p[0]);
  return [];
}
function pointInRingIJ(x, y, pts) {
  let inside = false;
  for (let a = 0, b = pts.length - 1; a < pts.length; b = a++) {
    const xi = pts[a][0], yi = pts[a][1], xj = pts[b][0], yj = pts[b][1];
    if (((yi > y) !== (yj > y)) && (x < ((xj - xi) * (y - yi)) / (yj - yi) + xi)) inside = !inside;
  }
  return inside;
}
function polygonToSimCells(geometry) {
  // lon/lat -> sim (i,j): u across (west→east), sim row 0 = south, and
  // lonLatToUV's v is top-down (0=north), so j = (1−v)(h−1). Same mapping
  // triggerFromRiskModel uses for hotspot points.
  const { w, h } = sim;
  const set = new Set();
  for (const ring of ringsOfGeoJson(geometry)) {
    const pts = ring.map(([lon, lat]) => { const uv = lonLatToUV(lon, lat); return [uv[0] * (w - 1), (1 - uv[1]) * (h - 1)]; });
    let loI = w, hiI = 0, loJ = h, hiJ = 0;
    for (const p of pts) { loI = Math.min(loI, p[0]); hiI = Math.max(hiI, p[0]); loJ = Math.min(loJ, p[1]); hiJ = Math.max(hiJ, p[1]); }
    const i0 = Math.max(0, Math.floor(loI)), i1 = Math.min(w - 1, Math.ceil(hiI));
    const j0 = Math.max(0, Math.floor(loJ)), j1 = Math.min(h - 1, Math.ceil(hiJ));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) if (pointInRingIJ(i + 0.5, j + 0.5, pts)) set.add(j * w + i);
  }
  return [...set];
}

// Detach ONE contiguous source patch of `volume` m³ and let it go from REST.
// No artificial momentum: the failed mass sits at the pre-failure ground
// surface (ero drops the bed, d fills it back, so bed+d = bed0 at t=0) and is
// then driven purely by gravity on the real terrain -- so it follows the DEM
// downhill and cannot be launched across a valley by an injected shove.
function releaseOneBlob(cells, volume) {
  const { w, area, d, ero } = sim;
  if (!cells.length) return;
  const perCell = volume / (cells.length * area);
  let sumI = 0, sumJ = 0;
  for (const k of cells) { ero[k] -= perCell; d[k] += perCell; growActive(k % w, (k / w) | 0); sumI += k % w; sumJ += (k / w) | 0; }
  const muCeil = 10 ** (0.62419 - 0.15666 * Math.log10(Math.max(1, volume)));
  if (muCeil < sim.muScheid) { sim.muScheid = muCeil; applyFriction(); }
  sim.lastSource = { i: Math.round(sumI / cells.length), j: Math.round(sumJ / cells.length) };
}

// Release the what-if footprint as INDEPENDENT slides -- one per contiguous
// susceptibility patch -- each with its own Larsen volume from its own real
// area. The worst-5% susceptibility zone is often several disconnected slivers
// spread across the whole slope (toe-erosion pulls one low, terrain pulls
// others high); merging them into a single blob with one centroid + shove made
// the top sliver's mass launch across the valley. Per-patch, from-rest release
// keeps every source coherent and gravity-driven. Larsen (soil) V=εA^γ, same
// law the offline release-volume estimate uses.
function releaseFootprint(polygons) {
  const EPS = 0.146, GAMMA = 1.332;
  let total = 0, primarySrc = null;
  for (const poly of polygons) {   // polygons are rank-ordered (worst first)
    const cells = polygonToSimCells(poly.geometry);
    if (!cells.length) continue;
    const areaReal = poly.area_m2 && poly.area_m2 > 0 ? poly.area_m2 : cells.length * sim.area;
    releaseOneBlob(cells, EPS * Math.pow(areaReal, GAMMA));
    total += cells.length;
    if (!primarySrc) primarySrc = sim.lastSource;   // rank-1 patch = the marker
  }
  if (primarySrc) sim.lastSource = primarySrc;
  return total;
}

// Fetch the corridor what-if initiation footprint (same POST the corridor
// viewer's Susceptibility overlay makes) and release it here. Driven by
// ?aoi=<segment>&corridor=<code>&scenario=whatif&wf=<json factors>.
async function triggerWhatIf(params) {
  const corridor = params.get("corridor");
  const wfRaw = params.get("wf");
  if (!corridor || !wfRaw) { status("what-if link is missing its corridor/factors"); return; }
  let factors;
  try { factors = JSON.parse(decodeURIComponent(wfRaw)); } catch { status("what-if factors unreadable"); return; }
  // Saturation-aware rheology: a 7-day-rain-triggered failure mobilizes as a
  // saturated debris flow, not a stiff dry slide. Drive pore-pressure r_u from
  // the scenario's wetness (7-day rainfall, soil-moisture as a floor) so μ_eff
  // drops and the mass is mobile enough to follow/channelize the valley rather
  // than stalling on the slope or crossing it as a rigid block.
  const rainMM = Number(factors.rainfall_7d) || 0;
  const smSat = Math.max(0, Math.min(1, (Number(factors.soil_moisture) || 0) / 0.45));
  const sat = Math.max(Math.min(1, rainMM / 200), smSat);
  selectScenario(sat > 0.55 ? "mudflow" : "landslide");
  $("wet").value = Math.round((0.30 + 0.48 * sat) * 100);   // pore-pressure r_u 30%..78%
  applyFriction();
  status(`computing what-if initiation footprint… (saturation ${(sat * 100).toFixed(0)}%, rᵤ ${(Number($("wet").value) / 100).toFixed(2)})`);
  let resp;
  try {
    const r = await fetch(`${API}/corridors/${encodeURIComponent(corridor)}/segments/${encodeURIComponent(bareCode)}/susceptibility-sim`,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ factors }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    resp = await r.json();
  } catch (err) { status(`what-if footprint unavailable: ${err.message}`); return; }
  if (!resp.release || !resp.hotspot_polygons || !resp.hotspot_polygons.length) {
    status(`no slide at these inputs (max susceptibility ${resp.max_score != null ? resp.max_score.toFixed(1) : "?"} — raise rainfall/seismic in the corridor sim)`);
    return;
  }
  const cnt = releaseFootprint(resp.hotspot_polygons);
  if (!cnt) { status("what-if footprint falls outside this segment's terrain window"); return; }
  placeMarker(sim.lastSource.i, sim.lastSource.j);
  sim.running = true;
  $("pauseBtn").textContent = "⏸ Pause";
  const rel = resp.release;
  status(`what-if release: ${fmtNum(rel.volume_m3)} m³ over ${fmtNum(rel.source_area_m2)} m² (${rel.mean_depth_m.toFixed(1)} m mean depth, ${cnt} cells) — runout animating`);
  runWarm(params);
}

// Flood-fills the flat lake surface around (ci,cj) on the bed grid. Returns
// cell indices, or null when the point isn't on a lake-flat area.
function identifyLake(ci, cj) {
  const { w, h, bed } = sim;
  const seedIdx = cj * w + ci;
  // Seed on the lowest bed in a 3x3 so a click on the shoreline still works.
  let seedBed = Infinity;
  for (let dj = -1; dj <= 1; dj++) {
    for (let di = -1; di <= 1; di++) {
      const jj = cj + dj, ii = ci + di;
      if (jj >= 0 && jj < h && ii >= 0 && ii < w) seedBed = Math.min(seedBed, bed[jj * w + ii]);
    }
  }
  const tol = 2.5;   // m — DEM water surfaces are flat to about a metre
  const MAX_CELLS = 60000;
  const cells = [];
  const visited = new Uint8Array(w * h);
  const queue = [seedIdx];
  visited[seedIdx] = 1;
  while (queue.length && cells.length < MAX_CELLS) {
    const idx = queue.pop();
    if (Math.abs(bed[idx] - seedBed) > tol) continue;
    cells.push(idx);
    const i = idx % w, j = (idx / w) | 0;
    if (i + 1 < w && !visited[idx + 1]) { visited[idx + 1] = 1; queue.push(idx + 1); }
    if (i > 0 && !visited[idx - 1]) { visited[idx - 1] = 1; queue.push(idx - 1); }
    if (j + 1 < h && !visited[idx + w]) { visited[idx + w] = 1; queue.push(idx + w); }
    if (j > 0 && !visited[idx - w]) { visited[idx - w] = 1; queue.push(idx - w); }
  }
  return cells.length >= 4 ? cells : null;
}

// Turns the DEM's flat lake surface into real standing water (bed drops by
// the assumed mean depth, water depth fills back to the original surface, so
// nothing moves yet), then starts carving the dam at the lake's natural
// outlet — the lowest cell on the shoreline — so it drains by gravity.
function breachLake(ci, cj) {
  const { w, h, cell, area, bed, d } = sim;
  const cells = identifyLake(ci, cj);
  if (!cells) {
    status("no lake surface here — click on a lake (or use the breach button at the seed)");
    return false;
  }
  const lakeDepth = Number($("lakeDepth").value);
  const inLake = new Uint8Array(w * h);
  for (const idx of cells) inLake[idx] = 1;
  for (const idx of cells) {
    bed[idx] -= lakeDepth;
    d[idx] += lakeDepth;
    growActive(idx % w, (idx / w) | 0);
  }

  // Outlet = lowest non-lake cell touching the shoreline; carve a short
  // channel from it along steepest descent so the notch cuts through the dam.
  let outlet = -1, outletBed = Infinity;
  for (const idx of cells) {
    const i = idx % w, j = (idx / w) | 0;
    for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const ii = i + di, jj = j + dj;
      if (ii < 0 || ii >= w || jj < 0 || jj >= h) continue;
      const nIdx = jj * w + ii;
      if (!inLake[nIdx] && bed[nIdx] < outletBed) { outletBed = bed[nIdx]; outlet = nIdx; }
    }
  }
  if (outlet < 0) return false;
  const breachCells = [outlet];
  let cur = outlet;
  for (let step = 0; step < 8; step++) {
    const i = cur % w, j = (cur / w) | 0;
    let next = -1, nb = bed[cur];
    for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const ii = i + di, jj = j + dj;
      if (ii < 0 || ii >= w || jj < 0 || jj >= h) continue;
      const nIdx = jj * w + ii;
      if (!inLake[nIdx] && bed[nIdx] < nb) { nb = bed[nIdx]; next = nIdx; }
    }
    if (next < 0) break;
    breachCells.push(next);
    cur = next;
  }

  sim.breach = {
    cells: breachCells,
    depth: Number($("breachDepth").value),
    dur: Number($("duration").value) * 60,
    t0: sim.t,
    carved: 0,
  };
  sim.lastSource = { i: outlet % w, j: (outlet / w) | 0 };
  const lakeVol = cells.length * area * lakeDepth;
  status(`lake found: ${cells.length} cells ≈ ${fmtNum(lakeVol)} m³ stored · breach opening over ${$("duration").value} min`);
  return true;
}

// lon/lat -> grid uv (v top-down) via the corner frame; affine is sub-cell
// accurate over these extents.
function lonLatToUV(lon, lat) {
  const c = meta.corners_wgs84;
  const A0 = c.ne[0] - c.nw[0], A1 = c.ne[1] - c.nw[1];
  const B0 = c.sw[0] - c.nw[0], B1 = c.sw[1] - c.nw[1];
  const det = A0 * B1 - A1 * B0;
  const dx = lon - c.nw[0], dy = lat - c.nw[1];
  return [(dx * B1 - dy * B0) / det, (A0 * dy - A1 * dx) / det];
}

// Risk-model coupling: the susceptibility raster picks WHERE the slope fails,
// the flow physics animates what happens next. Landslide/mudflow only — GLOF
// release points come from the lake, not the susceptibility model.
async function triggerFromRiskModel() {
  const n = Number($("nRisk").value);
  status("querying susceptibility model…");
  let data = null;
  try {
    const r = await fetch(`${TERRAIN_BASE}/risk-hotspots?count=${n}`);
    if (r.ok) data = await r.json();
  } catch { /* fall through to the message below */ }
  if (!data || !data.hotspots || !data.hotspots.length) {
    status("no susceptibility raster covers this area — risk-based triggering works on corridor segments");
    return;
  }
  const maxScore = data.max_score || data.hotspots[0].score;
  const released = [];
  for (const hs of data.hotspots) {
    const [u, v] = lonLatToUV(hs.lon, hs.lat);
    if (u < 0 || u > 1 || v < 0 || v > 1) continue;
    const ci = Math.max(0, Math.min(sim.w - 1, Math.round(u * (sim.w - 1))));
    const cj = Math.max(0, Math.min(sim.h - 1, Math.round((1 - v) * (sim.h - 1))));
    // Higher-scoring slopes release more: scale the slider volume by score.
    releaseSlab(ci, cj, volumeVal() * (0.4 + 0.6 * hs.score / maxScore));
    released.push(hs.score);
  }
  if (!released.length) {
    status("risk hotspots fall outside this terrain window");
    return;
  }
  placeMarker(sim.lastSource.i, sim.lastSource.j);
  sim.running = true;
  $("pauseBtn").textContent = "⏸ Pause";
  status(`released ${released.length} slide(s) at susceptibility hotspots — scores ${released.map((s) => s.toFixed(0)).join(", ")} / 100`);
}

function triggerAt(ci, cj) {
  if (scenario === "glof") {
    if (!breachLake(ci, cj)) return;
  } else {
    const v = volumeVal();
    releaseSlab(ci, cj, v);
    status(`${scenario}: ${fmtNum(v)} m³ excavated from the slope and mobilized`);
  }
  placeMarker(sim.lastSource.i, sim.lastSource.j);
  sim.running = true;
  $("pauseBtn").textContent = "⏸ Pause";
}

// ---------------------------------------------------------------------------
// Three.js scene
// ---------------------------------------------------------------------------
let renderer, scene, camera, controls, terrainGroup, terrainMesh, flowMesh, marker;
let stateTex, stateData;   // RGBA float: depth, speed, erosion, bed
let deformTex, deformData; // R float: total bed change vs pristine — displaces the terrain mesh
let meta, heights;         // terrain grid (row 0 = north)
let extentX, extentZ, minElev;

function initScene() {
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  $("canvasHost").appendChild(renderer.domElement);

  scene = new THREE.Scene();
  const span = Math.max(extentX, extentZ);
  scene.fog = new THREE.Fog(0xcdd9e5, span * 1.6, span * 5.5);

  camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 5, span * 12);
  camera.position.set(extentX * 0.55, span * 0.55, extentZ * 0.85);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.minDistance = 25;   // metres — allow walking right up to a village
  controls.maxDistance = span * 4;
  controls.target.set(0, (meta.elevation.max - minElev) * 0.4, 0);
  // Without this, scroll-zoom always dollies along the camera→target ray, so
  // a corner far from target barely gets closer no matter how much you
  // scroll. Zooming toward the point under the cursor instead lets any
  // corner of the terrain be approached directly.
  controls.zoomToCursor = true;

  // Sky dome: simple zenith→horizon gradient, fog-matched at the horizon.
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(span * 6, 32, 16),
    new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, fog: false,
      uniforms: { top: { value: new THREE.Color(0x4a7fb5) }, bottom: { value: new THREE.Color(0xd6e2ec) } },
      vertexShader: `varying vec3 vP; void main(){ vP = position; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `uniform vec3 top; uniform vec3 bottom; varying vec3 vP;
        void main(){ float t = clamp(normalize(vP).y*1.6+0.25, 0.0, 1.0); gl_FragColor = vec4(mix(bottom, top, t), 1.0); }`,
    })
  );
  scene.add(sky);

  scene.add(new THREE.HemisphereLight(0xbfd4e8, 0x54514a, 0.85));
  const sun = new THREE.DirectionalLight(0xfff0dd, 1.6);
  sun.position.set(-0.55, 0.75, -0.35).multiplyScalar(span);
  scene.add(sun);

  terrainGroup = new THREE.Group();
  terrainGroup.scale.y = Number($("exag").value) / 10;
  scene.add(terrainGroup);

  addEventListener("resize", () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });
}

function buildTerrainMesh(texture) {
  const W = meta.grid.width, H = meta.grid.height, cell = meta.grid.cell_size_m;
  extentX = (W - 1) * cell;
  extentZ = (H - 1) * cell;
  minElev = meta.elevation.min;

  const geo = new THREE.PlaneGeometry(extentX, extentZ, W - 1, H - 1);
  geo.rotateX(-Math.PI / 2);   // row 0 (north) maps to -Z, uv.y=1 at north
  const pos = geo.attributes.position;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      pos.setY(r * W + c, heights[r * W + c] - minElev);
    }
  }
  geo.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({ map: texture, roughness: 1.0, metalness: 0.0 });
  // The terrain itself is deformable: a sim-grid texture of (current bed −
  // pristine bed) displaces the render mesh, so scars, breach notches and
  // drained lake basins appear in the photo-textured surface, not only in
  // the flow overlay (which the un-deformed mesh would otherwise occlude).
  // The photo itself distorts too: where ground was removed the satellite
  // imagery gives way to raw exposed earth (darker the deeper the cut), and
  // where debris aggraded it takes a grey-brown deposit tone — so a slide
  // that eats a hillside visibly changes the mountain, not just its silhouette.
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uDeform = { value: deformTex };
    shader.vertexShader =
      "uniform sampler2D uDeform;\nvarying float vDeform;\n" +
      shader.vertexShader.replace(
        "#include <begin_vertex>",
        "#include <begin_vertex>\n\tvDeform = texture2D(uDeform, uv).r;\n\ttransformed.y += vDeform;"
      );
    shader.fragmentShader =
      "varying float vDeform;\n" +
      shader.fragmentShader.replace(
        "#include <map_fragment>",
        `#include <map_fragment>
        {
          float cut = -vDeform;
          float scar = smoothstep(0.35, 4.0, cut);
          vec3 earth = mix(vec3(0.48, 0.39, 0.30), vec3(0.27, 0.20, 0.14), smoothstep(2.0, 30.0, cut));
          diffuseColor.rgb = mix(diffuseColor.rgb, earth, scar * 0.88);
          float dep = smoothstep(0.35, 4.0, vDeform);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.55, 0.48, 0.39), dep * 0.75);
        }`
      );
  };
  terrainMesh = new THREE.Mesh(geo, mat);
  terrainGroup.add(terrainMesh);
  terrainGroup.add(buildSkirt(W, H, cell));
}

// Vertical walls from the terrain border down to a dark pedestal, so the mesh
// reads as a solid block of ground instead of a floating sheet.
function buildSkirt(W, H, cell) {
  const bottom = -Math.max(120, (meta.elevation.max - minElev) * 0.06);
  const verts = [], idx = [];
  const border = [];
  for (let c = 0; c < W; c++) border.push([0, c]);                 // north edge, west→east
  for (let r = 1; r < H; r++) border.push([r, W - 1]);             // east edge
  for (let c = W - 2; c >= 0; c--) border.push([H - 1, c]);        // south edge
  for (let r = H - 2; r >= 1; r--) border.push([r, 0]);            // west edge
  border.push(border[0]);
  for (let k = 0; k < border.length; k++) {
    const [r, c] = border[k];
    const x = -extentX / 2 + c * cell;
    const z = -extentZ / 2 + r * cell;
    verts.push(x, heights[r * W + c] - minElev, z, x, bottom, z);
  }
  for (let k = 0; k + 1 < border.length; k++) {
    const a = k * 2, b = a + 1, c2 = a + 2, d2 = a + 3;
    idx.push(a, b, c2, b, d2, c2);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    color: 0x4a3b2c, emissive: 0x1f1811, roughness: 1, side: THREE.DoubleSide,
  }));
}

function buildDeformTexture() {
  const { w, h } = sim;
  deformData = new Float32Array(w * h);
  deformTex = new THREE.DataTexture(deformData, w, h, THREE.RedFormat, THREE.FloatType);
  // Linear filtering (float-linear is universal on WebGL2 desktop) so the
  // coarser physics grid doesn't stamp blocky steps into the fine mesh.
  deformTex.magFilter = THREE.LinearFilter;
  deformTex.minFilter = THREE.LinearFilter;
  deformTex.needsUpdate = true;
}

function buildFlowMesh() {
  const { w, h } = sim;
  stateData = new Float32Array(w * h * 4);
  for (let k = 0; k < w * h; k++) stateData[k * 4 + 3] = sim.bed[k];
  stateTex = new THREE.DataTexture(stateData, w, h, THREE.RGBAFormat, THREE.FloatType);
  stateTex.needsUpdate = true;

  const geo = new THREE.PlaneGeometry(extentX, extentZ, w - 1, h - 1);
  geo.rotateX(-Math.PI / 2);
  // Plane uv.y=1 is the -Z (north) row; sim row 0 is south, i.e. texture v=0.
  // Those agree, so uvs need no flip.

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
    uniforms: {
      uState: { value: stateTex },
      uMinElev: { value: minElev },
      uMode: { value: 0 },
      uSun: { value: new THREE.Vector3(-0.55, 0.75, -0.35).normalize() },
      uTexel: { value: new THREE.Vector2(1 / w, 1 / h) },
      uCell: { value: new THREE.Vector2(extentX / w, extentZ / h) },
      uExag: { value: 1.3 },
    },
    vertexShader: `
      uniform sampler2D uState;
      uniform float uMinElev;
      uniform vec2 uTexel;
      varying float vD; varying float vS; varying float vE; varying vec2 vUv; varying vec3 vWp;
      void main() {
        vec4 st = texture2D(uState, uv);
        // Display-only smoothing of the depth field: the Coulomb yield makes
        // deposits settle in cell-sized angle-of-repose benches; a 5-tap blur
        // renders them as smooth lobes without touching the physics.
        float dSm = st.r * 0.4 + 0.15 * (
          texture2D(uState, uv + vec2(uTexel.x, 0.0)).r +
          texture2D(uState, uv - vec2(uTexel.x, 0.0)).r +
          texture2D(uState, uv + vec2(0.0, uTexel.y)).r +
          texture2D(uState, uv - vec2(0.0, uTexel.y)).r);
        vD = dSm; vS = st.g; vE = st.b; vUv = uv;
        vec3 p = position;
        float lift = clamp(dSm * 0.4, 0.0, 1.2);
        p.y = (st.a + st.b + dSm) - uMinElev + lift;
        vec4 wp = modelMatrix * vec4(p, 1.0);
        vWp = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }`,
    fragmentShader: `
      uniform sampler2D uState;
      uniform int uMode;
      uniform vec3 uSun;
      uniform vec2 uTexel;
      uniform vec2 uCell;
      uniform float uExag;
      varying float vD; varying float vS; varying float vE; varying vec2 vUv; varying vec3 vWp;
      float hash21(vec2 p) {
        return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
      }
      float surfAt(vec2 t) {
        vec4 s = texture2D(uState, t);
        float dSm = s.r * 0.4 + 0.15 * (
          texture2D(uState, t + vec2(uTexel.x, 0.0)).r +
          texture2D(uState, t - vec2(uTexel.x, 0.0)).r +
          texture2D(uState, t + vec2(0.0, uTexel.y)).r +
          texture2D(uState, t - vec2(0.0, uTexel.y)).r);
        return s.a + s.b + dSm;
      }
      void main() {
        // Smooth normal from the state-texture height gradient (screen-space
        // dFdx normals shade each triangle flat and look faceted).
        float hL = surfAt(vUv - vec2(uTexel.x, 0.0));
        float hR = surfAt(vUv + vec2(uTexel.x, 0.0));
        float hU = surfAt(vUv + vec2(0.0, uTexel.y));   // +v = north = -z
        float hD = surfAt(vUv - vec2(0.0, uTexel.y));
        vec3 n = normalize(vec3(
          (hL - hR) * uExag / (2.0 * uCell.x),
          1.0,
          (hU - hD) * uExag / (2.0 * uCell.y)
        ));
        float light = clamp(dot(n, uSun), 0.0, 1.0) * 0.55 + 0.55;
        vec3 col;
        float alpha;
        if (vD < 0.015) {
          // No flow here, but the bed changed: render the deformation —
          // landslide scar, breach notch, scoured channel — as exposed earth.
          if (vE > -0.4) discard;
          col = mix(vec3(0.47, 0.38, 0.29), vec3(0.33, 0.26, 0.20), smoothstep(0.4, 12.0, -vE));
          alpha = smoothstep(0.4, 2.5, -vE) * 0.9;
        } else if (uMode == 1) {
          col = mix(vec3(0.02, 0.17, 0.28), vec3(0.13, 0.56, 0.74), smoothstep(0.3, 6.0, vS));
          // Turbulent water carries entrained sediment + churned foam streaks.
          float streak = hash21(floor(vUv * 900.0));
          col = mix(col, vec3(0.42, 0.44, 0.40), smoothstep(4.0, 10.0, vS) * 0.35);
          col = mix(col, vec3(0.88, 0.93, 0.95), smoothstep(6.0, 14.0, vS) * streak * 0.6);
          // Sun glint: cheap Blinn specular off the water surface.
          vec3 viewDir = normalize(cameraPosition - vWp);
          vec3 hv = normalize(viewDir + uSun);
          col += vec3(1.0, 0.97, 0.9) * pow(max(dot(n, hv), 0.0), 70.0) * 0.45;
          alpha = smoothstep(0.015, 0.35, vD) * 0.88;
        } else {
          col = mix(vec3(0.56, 0.49, 0.40), vec3(0.33, 0.24, 0.16), smoothstep(0.08, 1.0, vS));
          col = mix(col, vec3(0.64, 0.51, 0.34), smoothstep(3.0, 11.0, vS));
          // Granular surface texture so debris reads as material, not paint.
          col *= 0.90 + 0.20 * hash21(floor(vUv * 1400.0));
          alpha = smoothstep(0.015, 0.30, vD) * 0.97;
        }
        gl_FragColor = vec4(col * light, alpha);
      }`,
  });
  flowMesh = new THREE.Mesh(geo, mat);
  flowMesh.frustumCulled = false;
  terrainGroup.add(flowMesh);

  marker = new THREE.Mesh(
    new THREE.TorusGeometry(sim.cell * 2.2, sim.cell * 0.22, 10, 40),
    new THREE.MeshBasicMaterial({ color: 0xff5544, transparent: true, opacity: 0.9 })
  );
  marker.rotation.x = -Math.PI / 2;
  marker.visible = false;
  terrainGroup.add(marker);
}

function placeMarker(ci, cj) {
  const x = -extentX / 2 + (ci / (sim.w - 1)) * extentX;
  const z = extentZ / 2 - (cj / (sim.h - 1)) * extentZ;   // j=0 is south (+Z)
  const y = sim.bed[cj * sim.w + ci] - minElev + 4;
  marker.position.set(x, y, z);
  marker.visible = true;
}

function pushStateToGPU() {
  const { w, h, d, spd, ero, bed, bed0 } = sim;
  for (let k = 0; k < w * h; k++) {
    stateData[k * 4] = d[k];
    stateData[k * 4 + 1] = spd[k];
    stateData[k * 4 + 2] = ero[k];
    stateData[k * 4 + 3] = bed[k];   // bed mutates too (lake init, breach carve)
    deformData[k] = bed[k] - bed0[k] + ero[k];
  }
  stateTex.needsUpdate = true;
  deformTex.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Buildings — GlobalBuildingAtlas LoD1 footprints+heights extruded onto the
// terrain, each tracking the peak flow intensity (I = depth·v², the standard
// debris-flow damage proxy) it experiences so damage can be classified.
// ---------------------------------------------------------------------------
let buildingsMesh = null;
const buildings = [];   // {k: sim cell, start, count: vertex range, maxI, maxD, state}
const DMG_COLORS = [
  [0.86, 0.83, 0.76],   // 0 intact
  [0.93, 0.84, 0.31],   // 1 minor (sediment/inundation)
  [0.93, 0.60, 0.28],   // 2 moderate (structural damage)
  [0.86, 0.32, 0.27],   // 3 severe (partial collapse)
  [0.52, 0.10, 0.10],   // 4 destroyed
];
const DMG_LABELS = ["intact", "minor", "moderate", "severe", "destroyed"];

function classifyDamage(maxI, maxD) {
  if (maxI >= 100 || maxD >= 3) return 4;
  if (maxI >= 30 || maxD >= 2) return 3;
  if (maxI >= 3 || maxD >= 1) return 2;
  if (maxD >= 0.25) return 1;
  return 0;
}

function groundY(x, z) {
  const u = (x + extentX / 2) / extentX;
  const v = (z + extentZ / 2) / extentZ;
  if (u < 0 || u > 1 || v < 0 || v > 1) return null;
  return bilinearSample(heights, meta.grid.width, meta.grid.height, u, v) - minElev;
}

async function fetchOverpassBuildings() {
  const c = meta.corners_wgs84;
  const lons = [c.nw[0], c.ne[0], c.sw[0], c.se[0]];
  const lats = [c.nw[1], c.ne[1], c.sw[1], c.se[1]];
  const q = `[out:json][timeout:60];way["building"](${Math.min(...lats)},${Math.min(...lons)},${Math.max(...lats)},${Math.max(...lons)});out geom 40000;`;
  const r = await fetch("https://overpass-api.de/api/interpreter", { method: "POST", body: q });
  const j = await r.json();
  return {
    features: (j.elements || [])
      .filter((el) => el.type === "way" && el.geometry && el.geometry.length > 3)
      .map((el) => ({
        geometry: { type: "Polygon", coordinates: [el.geometry.map((g) => [g.lon, g.lat])] },
        properties: { height: Number(el.tags?.height) || (Number(el.tags?.["building:levels"]) || 1) * 3.2 },
      })),
  };
}

async function loadBuildings() {
  let fc = null, sourceName = "GlobalBuildingAtlas";
  try {
    const r = await fetch(`${TERRAIN_BASE}/buildings?limit=100000`);
    if (r.ok) fc = await r.json();
  } catch { /* backend unavailable — fall through */ }
  if (!fc || !fc.features || !fc.features.length) {
    sourceName = "OpenStreetMap";
    fc = await fetchOverpassBuildings().catch(() => null);
  }
  if (!fc || !fc.features || !fc.features.length) return 0;
  buildBuildingsMesh(fc.features);
  return { n: buildings.length, sourceName };
}

function buildBuildingsMesh(features) {
  // lon/lat -> grid uv via the corner frame (affine is sub-cell accurate here).
  const c = meta.corners_wgs84;
  const A = [c.ne[0] - c.nw[0], c.ne[1] - c.nw[1]];
  const B = [c.sw[0] - c.nw[0], c.sw[1] - c.nw[1]];
  const det = A[0] * B[1] - A[1] * B[0];

  const pos = [], col = [], idx = [];
  const base0 = DMG_COLORS[0];

  for (const f of features) {
    const polys = f.geometry.type === "Polygon" ? [f.geometry.coordinates]
      : f.geometry.type === "MultiPolygon" ? f.geometry.coordinates : [];
    const hgt = Math.min(40, Math.max(2.8, Number(f.properties?.height) || 4));

    for (const poly of polys) {
      let ring = poly[0];
      if (!ring || ring.length < 4) continue;
      if (ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1]) {
        ring = ring.slice(0, -1);
      }
      if (ring.length < 3 || ring.length > 64) continue;

      const pts = [];
      let cx = 0, cz = 0;
      for (const [lon, lat] of ring) {
        const dx = lon - c.nw[0], dy = lat - c.nw[1];
        const u = (dx * B[1] - dy * B[0]) / det;
        const v = (A[0] * dy - A[1] * dx) / det;
        const x = (u - 0.5) * extentX;
        const z = (v - 0.5) * extentZ;
        pts.push([x, z]);
        cx += x; cz += z;
      }
      cx /= pts.length; cz /= pts.length;
      const gy = groundY(cx, cz);
      if (gy === null) continue;

      const start = pos.length / 3;
      const bottom = gy - 1.5, top = gy + hgt;   // embed base so slopes don't leave gaps
      // Deterministic per-building tone variation (plaster/stone spread) so a
      // village doesn't render as one uniform white block; roofs run darker.
      const tint = 0.82 + 0.30 * ((((buildings.length + 1) * 2654435761) >>> 0) % 997) / 997;
      for (const [x, z] of pts) {
        pos.push(x, bottom, z, x, top, z);
        col.push(base0[0] * tint, base0[1] * tint, base0[2] * tint,
                 base0[0] * tint * 0.78, base0[1] * tint * 0.78, base0[2] * tint * 0.78);
      }
      const n = pts.length;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const bi = start + 2 * i, bj = start + 2 * j;
        idx.push(bi, bj, bj + 1, bi, bj + 1, bi + 1);
      }
      const tris = THREE.ShapeUtils.triangulateShape(pts.map(([x, z]) => new THREE.Vector2(x, -z)), []);
      for (const [a, b2, d2] of tris) idx.push(start + 2 * a + 1, start + 2 * b2 + 1, start + 2 * d2 + 1);

      const ci = Math.round(((cx + extentX / 2) / extentX) * (sim.w - 1));
      const cj = Math.round((1 - (cz + extentZ / 2) / extentZ) * (sim.h - 1));
      buildings.push({
        k: Math.max(0, Math.min(sim.h - 1, cj)) * sim.w + Math.max(0, Math.min(sim.w - 1, ci)),
        start: start, count: pos.length / 3 - start,
        maxI: 0, maxD: 0, state: 0,
        tint, baseY: bottom, rubbleY: gy + Math.max(1.2, hgt * 0.14), collapsed: false,
      });
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  buildingsMesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    vertexColors: true, flatShading: true, roughness: 0.95, metalness: 0.0,
  }));
  buildingsMesh.frustumCulled = false;
  terrainGroup.add(buildingsMesh);
}

// Tracks each building's peak experienced intensity and recolours on class
// change. Cheap enough to run every stats tick and periodically during warm.
function assessBuildingDamage() {
  if (!buildingsMesh) return null;
  const { d, spd } = sim;
  const colAttr = buildingsMesh.geometry.attributes.color;
  const counts = [0, 0, 0, 0, 0];
  let dirty = false;
  for (const b of buildings) {
    const dd = d[b.k], v = spd[b.k];
    const I = dd * v * v;
    if (dd > b.maxD) b.maxD = dd;
    if (I > b.maxI) b.maxI = I;
    const st = classifyDamage(b.maxI, b.maxD);
    if (st !== b.state) {
      b.state = st;
      const [r, g, bl] = DMG_COLORS[st];
      for (let k = 0; k < b.count; k++) {
        const roof = k % 2 === 1 ? 0.78 : 1.0;   // odd vertices are the top ring
        colAttr.setXYZ(b.start + k, r * b.tint * roof, g * b.tint * roof, bl * b.tint * roof);
      }
      // Destroyed buildings collapse to a rubble slab instead of standing
      // freshly painted red — the deformation IS the information.
      if (st === 4 && !b.collapsed) {
        b.collapsed = true;
        const posAttr = buildingsMesh.geometry.attributes.position;
        for (let k = 1; k < b.count; k += 2) posAttr.setY(b.start + k, b.rubbleY);
        posAttr.needsUpdate = true;
      }
      dirty = true;
    }
    counts[st]++;
  }
  if (dirty) colAttr.needsUpdate = true;
  return counts;
}

// ---------------------------------------------------------------------------
// Satellite texture: stitch Esri World Imagery tiles, then warp per-pixel from
// web-mercator into the projected DEM grid (bilinear lon/lat across corners).
// ---------------------------------------------------------------------------
const mercX = (lon) => (lon + 180) / 360;
const mercY = (lat) => {
  const s = Math.sin((lat * Math.PI) / 180);
  return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
};

async function buildSatelliteTexture() {
  // Long side 4096 px for lake/segment windows (metres-per-pixel that holds
  // up at the 25 m zoom floor), 2560 for the ~60 km corridor.
  const texLong = Math.max(extentX, extentZ) < 25000 ? 4096 : 2560;
  let texW, texH;
  if (extentX >= extentZ) {
    texW = texLong;
    texH = Math.max(64, Math.round(texLong * extentZ / extentX));
  } else {
    texH = texLong;
    texW = Math.max(64, Math.round(texLong * extentX / extentZ));
  }

  const c = meta.corners_wgs84;
  const lons = [c.nw[0], c.ne[0], c.sw[0], c.se[0]];
  const lats = [c.nw[1], c.ne[1], c.sw[1], c.se[1]];
  const mx0 = Math.min(...lons.map(mercX)), mx1 = Math.max(...lons.map(mercX));
  const my0 = Math.min(...lats.map(mercY)), my1 = Math.max(...lats.map(mercY));

  let z = Math.ceil(Math.log2((texW * 1.1) / (256 * (mx1 - mx0))));
  z = Math.max(8, Math.min(16, z));
  const scale = 256 * 2 ** z;
  const tx0 = Math.floor(mx0 * 2 ** z), tx1 = Math.floor(mx1 * 2 ** z);
  const ty0 = Math.floor(my0 * 2 ** z), ty1 = Math.floor(my1 * 2 ** z);

  const stitch = document.createElement("canvas");
  stitch.width = (tx1 - tx0 + 1) * 256;
  stitch.height = (ty1 - ty0 + 1) * 256;
  const sctx = stitch.getContext("2d", { willReadFrequently: true });

  const jobs = [];
  for (let ty = ty0; ty <= ty1; ty++) {
    for (let tx = tx0; tx <= tx1; tx++) {
      jobs.push(new Promise((resolve) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => { sctx.drawImage(img, (tx - tx0) * 256, (ty - ty0) * 256); resolve(true); };
        img.onerror = () => resolve(false);
        img.src = `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${ty}/${tx}`;
      }));
    }
  }
  loadMsg(`Fetching satellite imagery (${jobs.length} tiles, z${z})…`);
  const results = await Promise.all(jobs);
  if (!results.some(Boolean)) throw new Error("no imagery tiles loaded");

  loadMsg("Warping imagery onto DEM grid…");
  await new Promise((r) => setTimeout(r, 20));   // let the message paint

  const src = sctx.getImageData(0, 0, stitch.width, stitch.height);
  const out = new ImageData(texW, texH);
  const sd = src.data, od = out.data, sw = stitch.width, sh = stitch.height;

  for (let py = 0; py < texH; py++) {
    const v = py / (texH - 1);           // 0 = north row of the grid
    const lonW = c.nw[0] + (c.sw[0] - c.nw[0]) * v;
    const lonE = c.ne[0] + (c.se[0] - c.ne[0]) * v;
    const latW = c.nw[1] + (c.sw[1] - c.nw[1]) * v;
    const latE = c.ne[1] + (c.se[1] - c.ne[1]) * v;
    for (let px = 0; px < texW; px++) {
      const u = px / (texW - 1);
      const lon = lonW + (lonE - lonW) * u;
      const lat = latW + (latE - latW) * u;
      let sx = (mercX(lon) * 2 ** z - tx0) * 256;
      let sy = (mercY(lat) * 2 ** z - ty0) * 256;
      sx = Math.min(sw - 1.001, Math.max(0, sx));
      sy = Math.min(sh - 1.001, Math.max(0, sy));
      const x0 = sx | 0, y0 = sy | 0, fx = sx - x0, fy = sy - y0;
      const i00 = (y0 * sw + x0) * 4, i10 = i00 + 4, i01 = i00 + sw * 4, i11 = i01 + 4;
      const o = (py * texW + px) * 4;
      for (let ch = 0; ch < 3; ch++) {
        od[o + ch] =
          sd[i00 + ch] * (1 - fx) * (1 - fy) + sd[i10 + ch] * fx * (1 - fy) +
          sd[i01 + ch] * (1 - fx) * fy + sd[i11 + ch] * fx * fy;
      }
      od[o + 3] = 255;
    }
  }
  const cv = document.createElement("canvas");
  cv.width = texW; cv.height = texH;
  cv.getContext("2d").putImageData(out, 0, 0);
  return canvasToTexture(cv);
}

// Fallback if imagery can't be fetched: hypsometric tint + analytic hillshade.
function buildFallbackTexture() {
  const W = meta.grid.width, H = meta.grid.height, cell = meta.grid.cell_size_m;
  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(W, H);
  const lo = meta.elevation.min, hi = meta.elevation.max;
  const stops = [
    [0.0, [86, 114, 76]], [0.3, [140, 143, 98]], [0.55, [158, 134, 100]],
    [0.75, [148, 132, 122]], [0.9, [200, 200, 200]], [1.0, [245, 245, 250]],
  ];
  const ramp = (t) => {
    let a = stops[0], b = stops[stops.length - 1];
    for (let k = 0; k + 1 < stops.length; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) { a = stops[k]; b = stops[k + 1]; break; }
    }
    const f = (t - a[0]) / Math.max(1e-6, b[0] - a[0]);
    return [0, 1, 2].map((ch) => a[1][ch] + (b[1][ch] - a[1][ch]) * f);
  };
  for (let r = 0; r < H; r++) {
    for (let cc = 0; cc < W; cc++) {
      const e = heights[r * W + cc];
      const zx = (heights[r * W + Math.min(W - 1, cc + 1)] - heights[r * W + Math.max(0, cc - 1)]) / (2 * cell);
      const zy = (heights[Math.min(H - 1, r + 1) * W + cc] - heights[Math.max(0, r - 1) * W + cc]) / (2 * cell);
      const shade = Math.max(0.25, (0.5 - zx * 1.4 + zy * 1.0));
      const col = ramp((e - lo) / (hi - lo));
      const o = (r * W + cc) * 4;
      img.data[o] = col[0] * shade; img.data[o + 1] = col[1] * shade; img.data[o + 2] = col[2] * shade;
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvasToTexture(cv);
}

function canvasToTexture(cv) {
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  return tex;
}

// ---------------------------------------------------------------------------
// Interaction
// ---------------------------------------------------------------------------
let armed = false;
const raycaster = new THREE.Raycaster();

// World-space displayed terrain height (includes vertical exaggeration).
function heightAtWorld(x, z) {
  const W = meta.grid.width, H = meta.grid.height;
  const u = (x + extentX / 2) / extentX;
  const v = (z + extentZ / 2) / extentZ;   // 0 = north row
  if (u < 0 || u > 1 || v < 0 || v > 1) return null;
  return (bilinearSample(heights, W, H, u, v) - minElev) * terrainGroup.scale.y;
}

// Analytic ray/heightfield intersection: coarse march then bisection. Far
// cheaper than raycasting the half-million-triangle terrain mesh.
function pickTerrain(ndc) {
  raycaster.setFromCamera(ndc, camera);
  const o = raycaster.ray.origin, dir = raycaster.ray.direction;
  const step = meta.grid.cell_size_m * 0.6;
  const maxDist = Math.max(extentX, extentZ) * 4;
  let tPrev = 0, prevAbove = true;
  for (let t = 0; t < maxDist; t += step) {
    const x = o.x + dir.x * t, y = o.y + dir.y * t, z = o.z + dir.z * t;
    const hgt = heightAtWorld(x, z);
    const above = hgt === null || y > hgt;
    if (!above && prevAbove && hgt !== null) {
      let lo = tPrev, hi = t;
      for (let k = 0; k < 14; k++) {
        const mid = (lo + hi) / 2;
        const mh = heightAtWorld(o.x + dir.x * mid, o.z + dir.z * mid);
        if (mh !== null && o.y + dir.y * mid > mh) lo = mid; else hi = mid;
      }
      const tf = (lo + hi) / 2;
      return { x: o.x + dir.x * tf, z: o.z + dir.z * tf };
    }
    prevAbove = above;
    tPrev = t;
  }
  return null;
}

function setupPicking() {
  const el = renderer.domElement;
  let downPos = null;
  el.addEventListener("pointerdown", (e) => { downPos = [e.clientX, e.clientY]; });
  el.addEventListener("pointerup", (e) => {
    if (!downPos) return;
    const moved = Math.hypot(e.clientX - downPos[0], e.clientY - downPos[1]);
    downPos = null;
    if (moved > 5) return;
    if (!armed && !e.shiftKey) return;
    const ndc = new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    const hit = pickTerrain(ndc);
    if (!hit) return;
    const ci = Math.round(((hit.x + extentX / 2) / extentX) * (sim.w - 1));
    const cj = Math.round((1 - (hit.z + extentZ / 2) / extentZ) * (sim.h - 1));  // +Z is south = sim row 0
    triggerAt(Math.max(0, Math.min(sim.w - 1, ci)), Math.max(0, Math.min(sim.h - 1, cj)));
    setArmed(false);
  });
}

function setArmed(on) {
  armed = on;
  $("canvasHost").classList.toggle("armed", on);
  const btn = $("armBtn");
  btn.classList.toggle("armed", on);
  btn.classList.toggle("primary", !on);
  btn.textContent = on ? "✖ Cancel — click terrain…" : armLabel();
}

function armLabel() {
  return scenario === "glof" && meta.lake_seed ? "🌊 Breach lake (or click terrain)" : "🎯 Click terrain to trigger";
}

// ---------------------------------------------------------------------------
// UI wiring
// ---------------------------------------------------------------------------
const volumeVal = () => 10 ** (4 + (Number($("volume").value) / 100) * 3);       // 10⁴..10⁷ m³
const fmtNum = (v) => v >= 1e6 ? (v / 1e6).toFixed(2) + " M" : v >= 1e3 ? (v / 1e3).toFixed(1) + " k" : v.toFixed(0);

// Effective Coulomb friction from the material sliders: μ_eff = (1−r_u)·tanφ
// (pore pressure cuts effective normal stress), further capped by the
// Scheidegger volume-mobility ceiling once a large volume has been released.
function applyFriction() {
  if (scenario === "glof") { sim.mu = SCENARIOS.glof.mu; return; }
  const phi = Number($("phi").value) * Math.PI / 180;
  const ru = Number($("wet").value) / 100;
  const muBase = (1 - ru) * Math.tan(phi);
  sim.mu = Math.min(muBase, sim.muScheid);
  $("muRead").textContent = `μ_eff ${sim.mu.toFixed(2)} · φ_apparent ${(Math.atan(sim.mu) * 180 / Math.PI).toFixed(0)}°` +
    (sim.muScheid < muBase ? " (volume-capped)" : "");
}

function refreshReads() {
  $("volRead").textContent = fmtNum(volumeVal()) + " m³";
  $("phiRead").textContent = $("phi").value + "°";
  $("wetRead").textContent = "rᵤ " + (Number($("wet").value) / 100).toFixed(2);
  $("ldRead").textContent = $("lakeDepth").value + " m";
  $("bdRead").textContent = $("breachDepth").value + " m";
  $("durRead").textContent = $("duration").value + " min";
  $("speedRead").textContent = $("simSpeed").value + "×";
  $("exagRead").textContent = (Number($("exag").value) / 10).toFixed(1) + "×";
  $("nRiskRead").textContent = $("nRisk").value;
}

function selectScenario(name) {
  scenario = name;
  const p = SCENARIOS[name];
  for (const id of ["scnLandslide", "scnMudflow", "scnGlof"]) $(id)?.classList.remove("active");
  $("scn" + name[0].toUpperCase() + name.slice(1))?.classList.add("active");
  $("slideParams").style.display = name === "glof" ? "none" : "";
  $("glofParams").style.display = name === "glof" ? "" : "none";
  if (name !== "glof") {
    $("phi").value = p.phiDry;
    $("wet").value = Math.round(p.ru * 100);
  }
  sim.xi = p.xi; sim.Es = p.Es; sim.hmin = p.hmin;
  applyFriction();
  if (flowMesh) flowMesh.material.uniforms.uMode.value = p.mode;
  $("legendBar").style.background = `linear-gradient(90deg, ${p.legend.join(",")})`;
  $("armBtn").textContent = armLabel();
  refreshReads();
}

function setupUI() {
  $("scnLandslide").onclick = () => selectScenario("landslide");
  $("scnMudflow").onclick = () => selectScenario("mudflow");
  // GLOF only makes physical sense where a real lake basin exists in the DEM
  // (meta.lake_seed) — corridor/segment AOIs have no lake, so the scenario
  // is removed from that path entirely rather than left selectable with
  // nothing to breach. Badsawat Lake (the only AOI with lake_seed today) is
  // reached via its own viewer/index.html, where this stays available.
  if (meta.lake_seed) {
    $("scnGlof").onclick = () => selectScenario("glof");
  } else {
    $("scnGlof").remove();
  }
  for (const id of ["volume", "phi", "wet", "lakeDepth", "breachDepth", "duration", "simSpeed", "exag", "nRisk"]) {
    $(id).addEventListener("input", refreshReads);
  }
  $("riskBtn").onclick = () => { triggerFromRiskModel(); };
  $("phi").addEventListener("input", applyFriction);
  $("wet").addEventListener("input", applyFriction);
  $("exag").addEventListener("input", () => {
    const e = Number($("exag").value) / 10;
    terrainGroup.scale.y = e;
    if (flowMesh) flowMesh.material.uniforms.uExag.value = e;
  });
  $("erosion").addEventListener("change", () => { sim.erosionOn = $("erosion").checked; });
  $("bldToggle").addEventListener("change", () => {
    if (buildingsMesh) buildingsMesh.visible = $("bldToggle").checked;
  });

  $("armBtn").onclick = () => {
    if (armed) { setArmed(false); return; }
    if (scenario === "glof" && meta.lake_seed) {
      // One click breaches at the configured lake seed; clicking terrain still works.
      const ci = Math.round(meta.lake_seed.u * (sim.w - 1));
      const cj = Math.round((1 - meta.lake_seed.v) * (sim.h - 1));
      triggerAt(ci, cj);
    } else {
      setArmed(true);
    }
  };
  $("pauseBtn").onclick = () => {
    sim.running = !sim.running;
    $("pauseBtn").textContent = sim.running ? "⏸ Pause" : "▶ Resume";
  };
  $("resetBtn").onclick = () => { resetFlow(); pushStateToGPU(); marker.visible = false; status("flow reset"); };
  $("shotBtn").onclick = () => {
    renderer.render(scene, camera);
    renderer.domElement.toBlob((blob) => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${aoiCode}_sim_${Math.round(sim.t)}s.png`;
      a.click();
      URL.revokeObjectURL(a.href);
    });
  };
  refreshReads();
}

async function populateAoiSelect() {
  const sel = $("aoiSelect");
  try {
    const [corridors, aois] = await Promise.all([
      fetch(`${API}/corridors`).then((r) => r.json()).catch(() => []),
      fetch(`${API}/aois`).then((r) => r.json()),
    ]);
    if (corridors.length) {
      const grp = document.createElement("optgroup");
      grp.label = "Corridors — full extent";
      for (const c of corridors) {
        const opt = document.createElement("option");
        opt.value = `corridor:${c.code}`;
        opt.textContent = `${c.name || c.code} (whole corridor)`;
        if (opt.value === aoiCode) opt.selected = true;
        grp.appendChild(opt);
      }
      sel.appendChild(grp);
    }
    const grp = document.createElement("optgroup");
    grp.label = "AOIs & individual segments";
    for (const a of aois) {
      const opt = document.createElement("option");
      opt.value = a.code;
      opt.textContent = a.name || a.code;
      if (a.code === aoiCode) opt.selected = true;
      grp.appendChild(opt);
    }
    sel.appendChild(grp);
  } catch {
    const opt = document.createElement("option");
    opt.value = aoiCode; opt.textContent = aoiCode; opt.selected = true;
    sel.appendChild(opt);
  }
  sel.onchange = () => { location.href = `terrain3d.html?aoi=${encodeURIComponent(sel.value)}`; };
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------
function setStat(id, text) {
  const el = $(id);
  if (el.textContent === text) return;
  el.textContent = text;
  el.classList.remove("flash");
  void el.offsetWidth; // restart animation
  el.classList.add("flash");
}

let statFrame = 0;
function updateStats(force = false) {
  if (!force && ++statFrame % 30 !== 0) return;
  const { w, h, d, spd, ero, area, cell } = sim;
  let vol = 0, cells = 0, maxD = 0, maxS = 0, runout = 0, eroded = 0, lowE = Infinity;
  const src = sim.lastSource;
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const k = j * w + i;
      if (ero[k] < 0) eroded -= ero[k];
      const dd = d[k];
      if (dd < 0.15) continue;
      vol += dd; cells++;
      if (dd > maxD) maxD = dd;
      if (spd[k] > maxS) maxS = spd[k];
      const se = sim.bed[k] + ero[k];
      if (se < lowE) lowE = se;
      if (src) {
        const dist = Math.hypot(i - src.i, j - src.j) * cell;
        if (dist > runout) runout = dist;
      }
    }
  }
  // Angle-of-reach H/L — the standard empirical mobility check (compare with
  // the Scheidegger volume band: log10(H/L) = 0.624 − 0.157·log10 V).
  const drop = src && lowE < Infinity ? sim.bed0[src.j * w + src.i] - lowE : 0;
  setStat("stHL", src && runout > 2 * cell && drop > 0
    ? (drop / runout).toFixed(2) + ` (H ${drop.toFixed(0)} m)` : "—");
  setStat("stTime", sim.t < 120 ? `${sim.t.toFixed(0)} s` : `${(sim.t / 60).toFixed(1)} min`);
  setStat("stVol", fmtNum(vol * area) + " m³");
  setStat("stArea", (cells * area / 1e4).toFixed(1) + " ha");
  setStat("stDepth", maxD.toFixed(1) + " m");
  setStat("stSpeed", maxS.toFixed(1) + " m/s");
  setStat("stRunout", runout >= 1000 ? (runout / 1e3).toFixed(2) + " km" : runout.toFixed(0) + " m");
  setStat("stQ", sim.breach ? fmtNum(sim.breachQ) + " m³/s" : "—");
  setStat("stEro", fmtNum(eroded * area) + " m³");

  const counts = assessBuildingDamage();
  if (counts) {
    const hit = counts[1] + counts[2] + counts[3] + counts[4];
    setStat("stBld", `${hit} / ${buildings.length}`);
    setStat("stDestr", `${counts[4]} destr · ${counts[3]} severe`);
    updateBuildingsDonut(counts, buildings.length);
  }
}

const DONUT_R = 21, DONUT_C = 2 * Math.PI * DONUT_R;
function updateBuildingsDonut(counts, total) {
  const pct = total > 0 ? Math.round(100 * (counts[1] + counts[2] + counts[3] + counts[4]) / total) : 0;
  setStat("bldPct", pct + "%");
  let offset = 0;
  for (const [id, n] of [["bldMinor", counts[1]], ["bldModerate", counts[2]], ["bldSevere", counts[3]], ["bldDestroyed", counts[4]]]) {
    const len = total > 0 ? (n / total) * DONUT_C : 0;
    const circle = $(id);
    circle.setAttribute("stroke-dasharray", `${len} ${DONUT_C - len}`);
    circle.setAttribute("stroke-dashoffset", (-offset).toFixed(2));
    offset += len;
  }
}

// Demo/automation hook: ?trigger=landslide|mudflow|glof[&u=0.4&v=0.6][&warm=300]
// auto-fires a scenario on load (at the lake seed for GLOF, at the steepest
// cell otherwise unless u/v are given) and optionally pre-runs `warm` seconds
// of simulation so a static screenshot already shows the flow.
async function autoTrigger() {
  const params = new URLSearchParams(location.search);
  if (params.get("scenario") === "whatif") { await triggerWhatIf(params); return; }
  const trig = params.get("trigger");
  if (!trig || (!SCENARIOS[trig] && trig !== "risk")) return;
  if (trig === "glof" && !meta.lake_seed) {
    status("GLOF trigger ignored: this AOI has no real lake basin");
    return;
  }
  if (trig === "risk") {
    // Risk-model mode: susceptibility hotspots choose the release points.
    selectScenario("landslide");
    await triggerFromRiskModel();
    runWarm(params);
    return;
  }
  selectScenario(trig);

  let ci, cj;
  if (params.get("u") !== null && params.get("v") !== null) {
    ci = Math.round(Number(params.get("u")) * (sim.w - 1));
    cj = Math.round((1 - Number(params.get("v"))) * (sim.h - 1));   // v is top-down
  } else if (trig === "glof" && meta.lake_seed) {
    ci = Math.round(meta.lake_seed.u * (sim.w - 1));
    cj = Math.round((1 - meta.lake_seed.v) * (sim.h - 1));
  } else {
    // Steepest interior cell: max relief against its 4-neighbours.
    let best = -1;
    ci = sim.w >> 1; cj = sim.h >> 1;
    for (let j = 4; j < sim.h - 4; j++) {
      for (let i = 4; i < sim.w - 4; i++) {
        const k = j * sim.w + i, b = sim.bed;
        const relief = Math.max(b[k] - b[k + 1], b[k] - b[k - 1], b[k] - b[k + sim.w], b[k] - b[k - sim.w]);
        if (relief > best) { best = relief; ci = i; cj = j; }
      }
    }
  }
  triggerAt(Math.max(0, Math.min(sim.w - 1, ci)), Math.max(0, Math.min(sim.h - 1, cj)));
  runWarm(params);
}

function runWarm(params) {
  const warm = Math.min(1800, Number(params.get("warm")) || 0);
  if (warm > 0) {
    let step = 0;
    for (let t = 0; t < warm; t += DT) {
      simStep(DT);
      // Sample building damage during the fast-forward too, so transient
      // peak intensities aren't missed in the damage classification.
      if (++step % 40 === 0) assessBuildingDamage();
    }
    pushStateToGPU();
    updateStats(true);
  }
  if (params.get("focus") && sim.lastSource) {
    const sx = -extentX / 2 + (sim.lastSource.i / (sim.w - 1)) * extentX;
    const sz = extentZ / 2 - (sim.lastSource.j / (sim.h - 1)) * extentZ;
    const sy = (sim.bed[sim.lastSource.j * sim.w + sim.lastSource.i] - minElev) * terrainGroup.scale.y;
    controls.target.set(sx, sy, sz);
    // Steep oblique from short standoff — high enough that intervening
    // ridges can't block the view, never buried in a hillside.
    const px = sx + extentX * 0.03, pz = sz + extentZ * 0.05;
    const py = Math.max(sy + 900, (heightAtWorld(px, pz) ?? 0) + 300);
    camera.position.set(px, py, pz);
  }
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------
function bilinearSample(src, sw, sh, u, v) {
  const x = u * (sw - 1), y = v * (sh - 1);
  const x0 = Math.min(sw - 2, x | 0), y0 = Math.min(sh - 2, y | 0);
  const fx = x - x0, fy = y - y0;
  return src[y0 * sw + x0] * (1 - fx) * (1 - fy) + src[y0 * sw + x0 + 1] * fx * (1 - fy) +
         src[(y0 + 1) * sw + x0] * (1 - fx) * fy + src[(y0 + 1) * sw + x0 + 1] * fx * fy;
}

async function main() {
  if (!aoiCode) { loadMsg("No AOI configured"); return; }
  populateAoiSelect();

  loadMsg("Fetching DEM heightmap…");
  let metaResp;
  try {
    metaResp = await fetch(`${TERRAIN_BASE}/meta?size=${TERRAIN_GRID}`);
    if (!metaResp.ok) throw new Error((await metaResp.json()).detail || metaResp.statusText);
  } catch (err) {
    loadMsg(`Terrain unavailable: ${err.message}`);
    $("loadOverlay").querySelector(".spin").style.display = "none";
    return;
  }
  meta = await metaResp.json();
  $("aoiTitle").textContent = `${meta.name || meta.aoi} — 3D Simulator`;
  document.title = `${meta.aoi} — 3D Landslide/GLOF Simulator`;

  const buf = await (await fetch(`${API}${meta.heights_url}`)).arrayBuffer();
  heights = new Float32Array(buf);

  const W = meta.grid.width, H = meta.grid.height, cell = meta.grid.cell_size_m;
  extentX = (W - 1) * cell;
  extentZ = (H - 1) * cell;
  minElev = meta.elevation.min;

  // Physics grid: downsample of the height grid, row 0 = south.
  const ratio = Math.max(W, H) / SIM_MAX;
  const sw2 = ratio > 1 ? Math.round(W / ratio) : W;
  const sh2 = ratio > 1 ? Math.round(H / ratio) : H;
  allocSim(sw2, sh2, cell * (W - 1) / (sw2 - 1));
  for (let j = 0; j < sh2; j++) {
    const v = 1 - j / (sh2 - 1);       // flip: sim row 0 = south = source bottom row
    for (let i = 0; i < sw2; i++) {
      sim.bed[j * sw2 + i] = bilinearSample(heights, W, H, i / (sw2 - 1), v);
    }
  }
  sim.bed0.set(sim.bed);
  sim.H.set(sim.bed);   // so out-of-window reads (curvature stencil) see real ground

  initScene();

  let texture;
  try {
    texture = await buildSatelliteTexture();
  } catch (err) {
    console.warn("satellite texture failed, using hypsometric fallback:", err);
    texture = buildFallbackTexture();
  }
  buildDeformTexture();
  buildTerrainMesh(texture);
  buildFlowMesh();
  setupPicking();
  setupUI();
  selectScenario("landslide");

  $("loadOverlay").style.opacity = "0";
  setTimeout(() => $("loadOverlay").remove(), 700);
  const srcLabel = meta.dem_source === "hma_8m" ? "HMA 8 m DEM" : "GLO-30 DEM";
  const readyMsg = `terrain ready — ${W}×${H} @ ${cell.toFixed(0)} m/cell (${srcLabel}), physics ${sw2}×${sh2}` +
    (meta.lake_seed ? " · lake seed loaded" : "");
  status(readyMsg);

  loadMsg("Loading buildings…");
  const bld = await loadBuildings().catch(() => 0);
  if (bld && bld.n) status(`${readyMsg} · ${bld.n} buildings (${bld.sourceName})`);

  await autoTrigger();

  let nanGuard = 0;
  renderer.setAnimationLoop(() => {
    controls.update();
    if (sim.running) {
      const sub = Number($("simSpeed").value);
      for (let s = 0; s < sub; s++) simStep(DT);
      if (++nanGuard % 120 === 0 && !Number.isFinite(sim.d[0] + sim.d[sim.d.length >> 1] + sim.vmax)) {
        for (let k = 0; k < sim.d.length; k++) {
          if (!Number.isFinite(sim.d[k])) sim.d[k] = 0;
          if (!Number.isFinite(sim.qx[k])) sim.qx[k] = 0;
          if (!Number.isFinite(sim.qy[k])) sim.qy[k] = 0;
        }
        sim.vmax = 0; sim.dmax = 0;
      }
      pushStateToGPU();
      updateStats();
    }
    if (marker.visible) {
      const pulse = 1 + 0.15 * Math.sin(performance.now() / 250);
      marker.scale.set(pulse, pulse, pulse);
    }
    renderer.render(scene, camera);
  });
}

main();
