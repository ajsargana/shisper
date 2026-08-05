// 3D terrain + mass-flow simulator.
//
// Terrain: the AOI's Copernicus GLO-30 DEM, served by the backend as a uniform
// square-cell heightmap in the AOI's projected CRS (metres), rendered as a
// smooth displaced mesh with cubic-resampled elevations and per-vertex normals.
// Imagery: Esri World Imagery, warped from web-mercator onto the projected DEM
// grid so drainage lines on the photo align with the relief. Preferably a
// pre-baked drape (meta.imagery) fetched as one ready-warped JPEG at native
// zoom — z18, ~0.5 m/px here; the in-browser tile stitch below is the fallback
// and is capped at z16 (~2 m/px) because the warp runs on the main thread.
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
// Fast-forward damage/obstruction sampling interval, in substeps (2.5 s of sim
// time). Four times finer than the stats tick it used to ride on, and still
// bounded: the 1800 s warm cap works out to at most 720 passes.
const DAMAGE_SAMPLE_STEPS = 10;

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
// Corridor code for corridor-SCOPED endpoints (hazard fan, infrastructure,
// hotspot-polygon susceptibility summary) -- known outright in full-corridor
// mode, or passed explicitly as ?corridor=<code> when opening a single
// segment AOI directly (the convention corridor.html's own "open in 3D"
// what-if links already use). null when neither applies, e.g. a bare
// segment/lake AOI code with no corridor context at all -- those corridor-
// scoped features are then genuinely unavailable, not broken.
const CORRIDOR_CODE = isCorridor ? bareCode : new URLSearchParams(location.search).get("corridor");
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
// How the built environment enters the momentum balance.
// ---------------------------------------------------------------------------
// Two regimes, picked by cell size against typical structure size. Below the
// threshold a building spans several cells and can be resolved geometrically
// as an obstruction; above it a building is smaller than one cell and
// pretending to resolve it would be worse than not trying, so it is carried
// as sub-grid drag. Segment AOIs (~8 m cells) take the first path, the
// corridor (~81 m cells) the second.
const BUILDING_RESOLVE_CELL_M = 20;
// Composite roughness for the drag path: n_eff² = (1-λ)·n_bare² + λ·n_built²
// with n_bare ≈ 0.05 and n_built ≈ 0.15 (Chow's dense built-up range) gives
// n_eff² = n_bare²(1 + 8λ). Voellmy ξ = h^{1/3}/n², so ξ_eff = ξ/(1 + 8λ).
const BUILT_DRAG_K = 8;
// Fraction of a cell that must be covered before it counts as solid ground in
// the resolved path — below this the structure doesn't block the whole cell.
const BUILDING_SOLID_COVERAGE = 0.5;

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
  // Built environment (see rasterizeBuildings). `obs` is a solid obstruction
  // height in metres added to the ground surface the flow sees — used only
  // when cells are fine enough to resolve individual structures. `bfrac` is
  // the built area fraction per cell, used at coarser cells where a building
  // can't be resolved and must be carried as drag instead. Neither is part of
  // `bed`: bed feeds slide initiation, curvature and the deformation render,
  // and buildings are not geology.
  obs: null, bfrac: null,
  obsOn: false, dragOn: false,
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
  sim.obs = new Float32Array(n);
  sim.bfrac = new Float32Array(n);
  sim.obsOn = false; sim.dragOn = false;
  sim.bi0 = w; sim.bi1 = -1; sim.bj0 = h; sim.bj1 = -1;
  if (typeof window !== "undefined") window.__sim = sim;   // debug/inspection hook
}

// Out-of-window reads (the curvature stencil) must see real standing ground,
// which now includes anything built on it.
function seedH() {
  const { H, bed, obs } = sim;
  for (let k = 0; k < H.length; k++) H[k] = bed[k] + obs[k];
}

// True right after a flow-only reset, so the buildings stay damaged for a
// quick before/after look; a second consecutive reset press then clears them too.
let pendingBuildingReset = false;

function resetFlow(alsoBuildings) {
  sim.bed.set(sim.bed0);
  sim.d.fill(0); sim.spd.fill(0); sim.ero.fill(0);
  sim.qx.fill(0); sim.qy.fill(0);
  if (alsoBuildings) resetBuildings();   // un-collapse structures and restore their obstruction
  seedH();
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
  const { w, h, cell, area, bed, ero, d, spd, qx, qy, lim, H, obs, bfrac } = sim;
  const mu = sim.mu, xi = sim.xi, hmin = sim.hmin, Es = sim.Es;
  const dragOn = sim.dragOn;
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

  // Free surface. `obs` raises the standing ground under resolved buildings,
  // so a structure is an obstruction the flow must divert around — and can
  // overtop once it runs deeper than the building is tall, which falls out of
  // the same max() the terrain already uses. It carries no volume, so mass
  // conservation is untouched.
  for (let j = hj0; j <= hj1; j++) {
    const row = j * w;
    for (let i = hi0; i <= hi1; i++) {
      const k = row + i;
      H[k] = bed[k] + ero[k] + obs[k] + d[k];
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
    // Sub-grid building drag: where cells are too coarse to resolve structures
    // geometrically, the built fraction is carried as extra turbulent
    // resistance instead (see BUILT_DRAG_K).
    const xiF = dragOn ? xi / (1 + BUILT_DRAG_K * 0.5 * (bfrac[k] + bfrac[kn])) : xi;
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
    let qn = (qhat + conv + gdt * hf * Sd * cell) / (1 + gdt * Math.abs(u) / (xiF * hf));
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

// General GeoJSON -> sim-cell-index lookup, covering the point/line shapes
// real OSM infrastructure comes in as (bridges and power lines are
// LineStrings, hospitals/schools are often Points) in addition to the
// polygon case polygonToSimCells already handles. Lines are walked in
// sim-cell steps (never coarser than one cell) so a bridge spanning many
// cells doesn't only register at its two endpoints.
function geometryToSimCells(geometry) {
  if (!geometry) return [];
  const { w, h } = sim;
  const clampI = (i) => Math.max(0, Math.min(w - 1, i));
  const clampJ = (j) => Math.max(0, Math.min(h - 1, j));
  const toCell = ([lon, lat]) => {
    const uv = lonLatToUV(lon, lat);
    return [uv[0] * (w - 1), (1 - uv[1]) * (h - 1)];
  };
  const set = new Set();
  const addPoint = (lon, lat) => {
    const [i, j] = toCell([lon, lat]);
    set.add(clampJ(Math.round(j)) * w + clampI(Math.round(i)));
  };
  const addLine = (coords) => {
    for (let k = 0; k < coords.length - 1; k++) {
      const [i0, j0] = toCell(coords[k]), [i1, j1] = toCell(coords[k + 1]);
      const steps = Math.max(1, Math.round(Math.max(Math.abs(i1 - i0), Math.abs(j1 - j0))));
      for (let s = 0; s <= steps; s++) {
        const i = clampI(Math.round(i0 + (i1 - i0) * s / steps));
        const j = clampJ(Math.round(j0 + (j1 - j0) * s / steps));
        set.add(j * w + i);
      }
    }
  };
  if (geometry.type === "Point") addPoint(...geometry.coordinates);
  else if (geometry.type === "MultiPoint") geometry.coordinates.forEach((pt) => addPoint(...pt));
  else if (geometry.type === "LineString") addLine(geometry.coordinates);
  else if (geometry.type === "MultiLineString") geometry.coordinates.forEach(addLine);
  else if (geometry.type === "Polygon" || geometry.type === "MultiPolygon") polygonToSimCells(geometry).forEach((k) => set.add(k));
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

// Forward of lonLatToUV's affine (same corner frame) -- turns a terrain uv
// coordinate back into WGS84 lon/lat. Used to walk the susceptibility
// raster overlay's output grid and ask "what real lon/lat does this cell
// cover", the opposite direction from every other lon/lat-driven lookup
// in this file.
function uvToLonLat(u, v) {
  const c = meta.corners_wgs84;
  const A0 = c.ne[0] - c.nw[0], A1 = c.ne[1] - c.nw[1];
  const B0 = c.sw[0] - c.nw[0], B1 = c.sw[1] - c.nw[1];
  return [c.nw[0] + u * A0 + v * B0, c.nw[1] + u * A1 + v * B1];
}

// Lazily fetches and caches the corridor's per-segment, per-lead-time
// hazard fan (nowcast + FORECAST_HORIZONS, see landslide_hazard_engine's
// gather_factors_forecast) -- the same data corridor.html's hazard panel
// reads. null when there's no corridor context at all (CORRIDOR_CODE),
// where no per-segment hazard record applies to a single terrain window.
async function fetchHazardFan() {
  if (!CORRIDOR_CODE || hazardFanFetched) return hazardFan;
  hazardFanFetched = true;
  try {
    const r = await fetch(`${API}/corridors/${encodeURIComponent(CORRIDOR_CODE)}/hazard`);
    if (r.ok) hazardFan = await r.json();
  } catch { /* hazardFan stays null -- forecast scaling degrades to 1x, disclosed in status */ }
  return hazardFan;
}

// Reduces the hazard fan to a single corridor-wide scale factor for a given
// forecast lead time: the ratio of summed forecast overall_score to summed
// nowcast overall_score across every segment carrying both, at that
// horizon. This is deliberately a MAGNITUDE scale on the CURRENT nowcast
// hotspot locations, not a re-run of the spatial susceptibility model at a
// projected factor set -- gather_factors_forecast only projects 5 of 21
// factors (see its own docstring), and per-pixel susceptibility-sim has no
// forecast-horizon variant at all. Disclosed here rather than presented as
// "the terrain will fail exactly here at +72h", which would overstate what
// the underlying data supports.
function horizonScale(fan, horizonHours) {
  if (!fan || !horizonHours) return { scale: 1, info: "" };
  let sumNow = 0, sumFc = 0, n = 0, worst = null;
  for (const row of fan) {
    const now = row.hazard_assessment;
    const fc = (row.hazard_forecasts || []).find((f) => f.horizon_hours === horizonHours);
    if (!now || !fc) continue;
    sumNow += now.overall_score; sumFc += fc.overall_score; n++;
    if (!worst || fc.overall_score > worst.overall_score) worst = { ...fc, code: row.code };
  }
  if (!n || sumNow <= 0) return { scale: 1, info: "" };
  const scale = Math.max(0.4, Math.min(2.2, sumFc / sumNow));
  const info = worst ? ` — worst segment projects ${worst.code} → ${worst.risk_level} (${worst.overall_score.toFixed(0)}/100)` : "";
  return { scale, info };
}

// Risk-model coupling: the susceptibility raster picks WHERE the slope fails,
// the flow physics animates what happens next. Landslide/mudflow only — GLOF
// release points come from the lake, not the susceptibility model.
//
// horizonHours (0 = live/nowcast) scales the released volume by how much the
// corridor's projected hazard score at that lead time differs from today's —
// see horizonScale's docstring for exactly what is and isn't projected.
async function triggerFromRiskModel(horizonHours = 0) {
  const n = Number($("nRisk").value);
  status("querying susceptibility model…");
  let data = null;
  const fanPromise = horizonHours ? fetchHazardFan() : Promise.resolve(null);
  try {
    const r = await fetch(`${TERRAIN_BASE}/risk-hotspots?count=${n}`);
    if (r.ok) data = await r.json();
  } catch { /* fall through to the message below */ }
  if (!data || !data.hotspots || !data.hotspots.length) {
    status("no susceptibility raster covers this area — risk-based triggering works on corridor segments");
    return;
  }
  pendingBuildingReset = false;
  const fan = await fanPromise;
  const { scale, info } = horizonScale(fan, horizonHours);
  const maxScore = data.max_score || data.hotspots[0].score;
  const released = [];
  for (const hs of data.hotspots) {
    const [u, v] = lonLatToUV(hs.lon, hs.lat);
    if (u < 0 || u > 1 || v < 0 || v > 1) continue;
    const ci = Math.max(0, Math.min(sim.w - 1, Math.round(u * (sim.w - 1))));
    const cj = Math.max(0, Math.min(sim.h - 1, Math.round((1 - v) * (sim.h - 1))));
    // Higher-scoring slopes release more: scale the slider volume by score,
    // then by the forecast horizon's corridor-wide magnitude scale (1x for
    // "now").
    releaseSlab(ci, cj, volumeVal() * (0.4 + 0.6 * hs.score / maxScore) * scale);
    released.push(hs.score);
  }
  if (!released.length) {
    status("risk hotspots fall outside this terrain window");
    return;
  }
  placeMarker(sim.lastSource.i, sim.lastSource.j);
  sim.running = true;
  $("pauseBtn").textContent = "⏸ Pause";
  const horizonNote = horizonHours ? ` — sized for the +${horizonHours}h forecast (×${scale.toFixed(2)})${info}` : "";
  status(`released ${released.length} slide(s) at susceptibility hotspots — scores ${released.map((s) => s.toFixed(0)).join(", ")} / 100${horizonNote}`);
}

function triggerAt(ci, cj) {
  pendingBuildingReset = false;   // damage since the last reset is fresh again — keep it around next time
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
// Susceptibility hotspot drape — a toggleable overlay of the REAL vectorized
// hotspot footprints the corridor's per-pixel susceptibility raster already
// produced (same polygons triggerFromRiskModel/triggerWhatIf release
// against), tinted by each patch's own mean_score. Built lazily on first
// toggle-on since most sessions never open it. Corridor AOIs only — no
// aggregate susceptibility endpoint exists for a single non-corridor AOI.
let susceptMesh = null, susceptTex = null, susceptData = null, susceptLoadState = "unloaded";
// The same real per-pixel colorized susceptibility PNGs corridor.html
// already drapes onto its Cesium globe (image_url + bounds from
// /corridors/{code}/susceptibility) -- composited here into one texture
// over the sim grid so the 3D view shows the identical raster, not a
// reconstruction of it. Separate toggle/mesh from the hotspot overlay
// above so both can be shown independently.
let susceptRasterMesh = null, susceptRasterTex = null, susceptRasterData = null, susceptRasterLoadState = "unloaded";
// Real ingested infrastructure (bridges, power lines/towers, hospitals,
// schools, settlements — see INFRASTRUCTURE_OBJECT_TYPES) pre-resolved to
// sim cells once at load, so the per-frame stats tick only has to check
// flow depth at those cells, not re-walk any geometry. Corridor AOIs only.
let infraFeatures = [];
// Per-lead-time hazard fan (/corridors/{code}/hazard), fetched once and
// cached — drives the "forecast lead time" scaling on risk-hotspot
// triggering. null until fetched (or permanently, for non-corridor AOIs).
let hazardFan = null, hazardFanFetched = false;
let stateTex, stateData;   // RGBA float: depth, speed, erosion, bed
let deformTex, deformData; // R float: total bed change vs pristine — displaces the terrain mesh
// RG float: depth-averaged velocity in world XZ (m/s). Only the renderer needs
// it — the solver keeps momentum on faces — so it is derived in pushStateToGPU
// rather than carried by the physics. It drives the debris surface texture,
// which is advected with the material instead of being locked to the ground.
let flowTex, flowData;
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
  // Target the ground at the terrain centre, not a point floating at 40% of
  // peak elevation. Orbit dolly converges on the target, so a mid-air target
  // meant "zoom in" asymptotically parked you kilometres above the surface and
  // simply refused to get closer.
  controls.target.set(0, bedHeightAt(0, 0) * (Number($("exag").value) / 10), 0);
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

// Where ground was removed the satellite imagery gives way to raw exposed
// earth (darker the deeper the cut), and where debris aggraded it takes a
// grey-brown deposit tone — so a slide that eats a hillside visibly changes
// the mountain, not just its silhouette. Shared by the single-mesh and
// quadtree drapes so both deform identically.
const MAP_FRAGMENT_WITH_SCARS = `#include <map_fragment>
        {
          float cut = -vDeform;
          float scar = smoothstep(0.35, 4.0, cut);
          vec3 earth = mix(vec3(0.48, 0.39, 0.30), vec3(0.27, 0.20, 0.14), smoothstep(2.0, 30.0, cut));
          diffuseColor.rgb = mix(diffuseColor.rgb, earth, scar * 0.88);
          float dep = smoothstep(0.35, 4.0, vDeform);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.55, 0.48, 0.39), dep * 0.75);
        }`;

// Unscaled bed elevation in mesh-local metres (terrainGroup applies the
// vertical exaggeration, so geometry must not pre-multiply it).
function bedHeightAt(x, z) {
  const u = Math.min(1, Math.max(0, (x + extentX / 2) / extentX));
  const v = Math.min(1, Math.max(0, (z + extentZ / 2) / extentZ));   // 0 = north
  return bilinearSample(heights, meta.grid.width, meta.grid.height, u, v) - minElev;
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
  // The photo itself distorts too — see MAP_FRAGMENT_WITH_SCARS.
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uDeform = { value: deformTex };
    shader.uniforms.uSimUvFix = { value: simUvFix };
    shader.vertexShader =
      "uniform sampler2D uDeform;\nuniform vec4 uSimUvFix;\nvarying float vDeform;\n" +
      shader.vertexShader.replace(
        "#include <begin_vertex>",
        "#include <begin_vertex>\n\tvDeform = texture2D(uDeform, uv * uSimUvFix.xy + uSimUvFix.zw).r;\n\ttransformed.y += vDeform;"
      );
    shader.fragmentShader =
      "varying float vDeform;\n" +
      shader.fragmentShader.replace("#include <map_fragment>", MAP_FRAGMENT_WITH_SCARS);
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

// ---------------------------------------------------------------------------
// LOD drape: a quadtree of terrain nodes, each textured from the baked pyramid
// at whatever resolution the camera can actually resolve.
//
// The whole corridor at native 0.49 m/px is 8.7 gigapixels — unloadable as one
// texture. Instead the tree is descended per frame against a screen-space
// metre-per-pixel budget: framed on the full corridor you get a handful of
// coarse nodes, flown down to a slope you get native nodes over just that
// slope. Resident textures are capped and evicted LRU, so GPU load is bounded
// by what's on screen, not by how far you have flown along the road.
//
// Two properties keep it seamless. A node whose own texture hasn't arrived
// draws its nearest loaded ancestor's texture, offset to the right sub-square,
// so terrain is never blank or stale-looking mid-flight. And every node
// carries a skirt, which hides the T-junction cracks where a fine node abuts a
// coarse neighbour without any of the cost of true edge stitching.
// ---------------------------------------------------------------------------
const LOD_QUALITY = 1.0;      // texel:pixel target — lower is sharper and heavier
const LOD_MAX_NODES = 320;    // hard cap on drawn nodes, whatever the camera does
const LOD_TEX_BUDGET = 160;   // resident node textures (512² RGBA ≈ 1.4 MB each)
const LOD_GEO_BUDGET = 420;
const LOD_MAX_CONCURRENT = 6;

const lod = {
  on: false, manifest: null, exists: null, maxLevel: 0,
  textures: new Map(),        // "L/x/y" -> {tex, used}
  geometries: new Map(),      // "L/x/y" -> {geo, used}
  meshes: new Map(),          // "L/x/y" -> THREE.Mesh currently in the scene
  loading: new Set(),
  queue: [],
  group: null,
  tick: 0,
  clock: 0,
  stats: { drawn: 0, resident: 0, finest: 0 },
};

const nodeKey = (l, x, y) => `${l}/${x}/${y}`;

// Node square -> world metres. The pyramid's root is anchored at the terrain
// rectangle's NW corner and sized to its long axis, so this is a pure scale.
function nodeBox(level, nx, ny) {
  const rect = meta.proj_rect;
  const side = lod.manifest.root_size_m / 2 ** level;
  const spanX = rect.east - rect.west, spanZ = rect.north - rect.south;
  const x0 = -extentX / 2 + ((nx * side) / spanX) * extentX;
  const z0 = -extentZ / 2 + ((ny * side) / spanZ) * extentZ;
  return { x0, z0, sx: (side / spanX) * extentX, sz: (side / spanZ) * extentZ, side };
}

function buildNodeGeometry(level, nx, ny) {
  const key = nodeKey(level, nx, ny);
  const hit = lod.geometries.get(key);
  if (hit) { hit.used = ++lod.clock; return hit.geo; }

  const box = nodeBox(level, nx, ny);
  // Clip to the terrain: the root square overhangs the rectangle's short axis,
  // and edge nodes hang off the east/south sides.
  const xa = Math.max(box.x0, -extentX / 2), xb = Math.min(box.x0 + box.sx, extentX / 2);
  const za = Math.max(box.z0, -extentZ / 2), zb = Math.min(box.z0 + box.sz, extentZ / 2);
  if (xb - xa <= 0 || zb - za <= 0) return null;

  // Vertex density follows the DEM: a node never resolves more relief than the
  // heightmap holds, and never less than 8x8 so silhouettes stay smooth.
  const cell = meta.grid.cell_size_m;
  const want = Math.max(xb - xa, zb - za) / cell;
  const segs = Math.min(64, Math.max(8, 2 ** Math.round(Math.log2(Math.max(1, want)))));
  const n = segs + 1;

  const pos = new Float32Array(n * n * 3);
  const uv = new Float32Array(n * n * 2);
  const guv = new Float32Array(n * n * 2);
  for (let j = 0; j < n; j++) {
    const z = za + ((zb - za) * j) / segs;
    for (let i = 0; i < n; i++) {
      const x = xa + ((xb - xa) * i) / segs;
      const k = j * n + i;
      pos[k * 3] = x;
      pos[k * 3 + 1] = bedHeightAt(x, z);
      pos[k * 3 + 2] = z;
      // Drape uv spans the node *square* (not the clipped patch) so the
      // texture stays registered when a node is cut by the terrain edge.
      uv[k * 2] = (x - box.x0) / box.sx;
      uv[k * 2 + 1] = 1 - (z - box.z0) / box.sz;
      guv[k * 2] = (x + extentX / 2) / extentX;
      guv[k * 2 + 1] = 1 - (z + extentZ / 2) / extentZ;
    }
  }
  const idx = [];
  for (let j = 0; j < segs; j++) {
    for (let i = 0; i < segs; i++) {
      const a = j * n + i, b = a + 1, c = a + n, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  }

  // Skirt: an apron hanging off each edge, deep enough to cover the height
  // mismatch against a neighbour one level coarser. Capped: 6% of a 13 km L2
  // node would be an 800 m curtain of stretched edge texels, which dominates
  // the frame the moment the camera gets near a coarse node.
  const drop = Math.min(250, Math.max(40, (xb - xa) * 0.06));
  const base = n * n;
  const skirtPos = [], skirtUv = [], skirtGuv = [];
  const edges = [];
  for (let i = 0; i < n; i++) edges.push(i);                       // north row
  for (let j = 1; j < n; j++) edges.push(j * n + n - 1);           // east
  for (let i = n - 2; i >= 0; i--) edges.push((n - 1) * n + i);    // south
  for (let j = n - 2; j >= 1; j--) edges.push(j * n);              // west
  edges.push(edges[0]);
  edges.forEach((k) => {
    skirtPos.push(pos[k * 3], pos[k * 3 + 1] - drop, pos[k * 3 + 2]);
    skirtUv.push(uv[k * 2], uv[k * 2 + 1]);
    skirtGuv.push(guv[k * 2], guv[k * 2 + 1]);
  });
  for (let e = 0; e + 1 < edges.length; e++) {
    idx.push(edges[e], base + e, edges[e + 1], edges[e + 1], base + e, base + e + 1);
  }

  // Normals analytically from the height field, not computeVertexNormals().
  // Face averaging would fold each skirt's near-vertical faces into the top
  // ring, darkening the rim of every node — which paints a visible dark
  // lattice along every node boundary in the drape. Sampling the DEM gradient
  // instead makes a node's edge normal identical to its neighbour's, so the
  // seam disappears. Skirt vertices inherit their top-ring normal for the
  // same reason.
  const nrm = new Float32Array(n * n * 3);
  const h = cell;
  for (let j = 0; j < n; j++) {
    const z = za + ((zb - za) * j) / segs;
    for (let i = 0; i < n; i++) {
      const x = xa + ((xb - xa) * i) / segs;
      const dhdx = (bedHeightAt(x + h, z) - bedHeightAt(x - h, z)) / (2 * h);
      const dhdz = (bedHeightAt(x, z + h) - bedHeightAt(x, z - h)) / (2 * h);
      const len = Math.hypot(dhdx, 1, dhdz) || 1;
      const k = (j * n + i) * 3;
      nrm[k] = -dhdx / len;
      nrm[k + 1] = 1 / len;
      nrm[k + 2] = -dhdz / len;
    }
  }
  const skirtNrm = [];
  edges.forEach((k) => skirtNrm.push(nrm[k * 3], nrm[k * 3 + 1], nrm[k * 3 + 2]));

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(
    Float32Array.from([...pos, ...skirtPos]), 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(
    Float32Array.from([...nrm, ...skirtNrm]), 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(
    Float32Array.from([...uv, ...skirtUv]), 2));
  geo.setAttribute("aGuv", new THREE.Float32BufferAttribute(
    Float32Array.from([...guv, ...skirtGuv]), 2));
  geo.setIndex(idx);
  geo.userData = { box, xa, xb, za, zb };

  lod.geometries.set(key, { geo, used: ++lod.clock });
  evictLod(lod.geometries, LOD_GEO_BUDGET, (v) => v.geo.dispose());
  return geo;
}

function makeNodeMaterial(initialMap) {
  // The map must be bound before the first compile. three keys its program
  // cache on the material's defines, not on what onBeforeCompile emitted, so a
  // material first compiled without a map would have its map-less program
  // reused after a map was attached — the uv retarget below would silently
  // vanish and every ancestor-fallback node would stretch the whole ancestor
  // square across itself.
  const mat = new THREE.MeshStandardMaterial({ map: initialMap, roughness: 1.0, metalness: 0.0 });
  mat.customProgramCacheKey = () => "terrainNode";
  mat.userData.drape = {
    scale: { value: new THREE.Vector2(1, 1) },
    offset: { value: new THREE.Vector2(0, 0) },
  };
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uDeform = { value: deformTex };
    shader.uniforms.uSimUvFix = { value: simUvFix };
    shader.uniforms.uDrapeScale = mat.userData.drape.scale;
    shader.uniforms.uDrapeOffset = mat.userData.drape.offset;
    const vs = shader.vertexShader
      // Deformation is indexed globally: the sim grid spans the whole terrain,
      // not this node.
      .replace("#include <begin_vertex>",
        "#include <begin_vertex>\n\tvDeform = texture2D(uDeform, aGuv * uSimUvFix.xy + uSimUvFix.zw).r;\n\ttransformed.y += vDeform;")
      // Retarget the drape lookup to the sub-square this node occupies in
      // whichever ancestor texture it ended up drawing.
      .replace("#include <uv_vertex>",
        "#include <uv_vertex>\n\tvMapUv = vMapUv * uDrapeScale + uDrapeOffset;");
    shader.vertexShader =
      "attribute vec2 aGuv;\nuniform sampler2D uDeform;\nuniform vec4 uSimUvFix;\nuniform vec2 uDrapeScale;\n" +
      "uniform vec2 uDrapeOffset;\nvarying float vDeform;\n" + vs;
    shader.fragmentShader =
      "varying float vDeform;\n" +
      shader.fragmentShader.replace("#include <map_fragment>", MAP_FRAGMENT_WITH_SCARS);
  };
  return mat;
}

function lodPickTexture(level, nx, ny) {
  // This node's own drape if it's resident, else the nearest loaded ancestor,
  // with the uv transform that selects this node's square inside it.
  for (let l = level, x = nx, y = ny; l >= 0; l--, x >>= 1, y >>= 1) {
    const hit = lod.textures.get(nodeKey(l, x, y));
    if (hit) {
      hit.used = ++lod.clock;
      const f = 2 ** (level - l);
      return { tex: hit.tex, scale: 1 / f, ox: (nx - x * f) / f, oy: (ny - y * f) / f, level: l };
    }
  }
  return null;
}

function lodEnqueue(level, nx, ny, priority) {
  const key = nodeKey(level, nx, ny);
  if (lod.textures.has(key) || lod.loading.has(key) || !lod.exists.has(key)) return;
  lod.queue.push({ key, level, nx, ny, priority });
}

function lodPumpQueue() {
  if (!lod.queue.length) return;
  lod.queue.sort((a, b) => a.priority - b.priority);
  const tmpl = lod.manifest.node_url_template;
  while (lod.loading.size < LOD_MAX_CONCURRENT && lod.queue.length) {
    const job = lod.queue.shift();
    if (lod.textures.has(job.key) || lod.loading.has(job.key)) continue;
    lod.loading.add(job.key);
    const url = API + tmpl.replace("{level}", job.level).replace("{x}", job.nx).replace("{y}", job.ny);
    // createImageBitmap keeps JPEG decode off the main thread — the whole
    // point of the pyramid is that flying around never stutters.
    //
    // imageOrientation is load-bearing, not a detail: three.js *ignores*
    // Texture.flipY for ImageBitmap sources (unlike HTMLImageElement, where
    // the renderer applies UNPACK_FLIP_Y_WEBGL at upload). Node rasters are
    // written north-row-first, and this geometry's uv has v=1 at the node's
    // north edge, so an unflipped bitmap makes v=1 sample the *south* row —
    // every node mirrored about its own square. Flipping at bitmap creation
    // and declaring flipY=false puts north back at v=1.
    fetch(url)
      .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
      .then((b) => createImageBitmap(b, { imageOrientation: "flipY" }))
      .then((bmp) => {
        const tex = new THREE.Texture(bmp);
        tex.flipY = false;
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
        tex.generateMipmaps = true;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.needsUpdate = true;
        lod.textures.set(job.key, { tex, used: ++lod.clock });
        evictLod(lod.textures, LOD_TEX_BUDGET, (v) => v.tex.dispose(), lodProtectedKeys());
      })
      .catch(() => { /* node genuinely absent: the ancestor drape stands in */ })
      .finally(() => { lod.loading.delete(job.key); });
  }
}

// Coarse levels are pinned: they are the fallback every finer node draws while
// its own texture is in flight, and there are few enough of them to keep
// forever (L0-L2 is 17 nodes, ~24 MB). Without this the LRU evicts exactly the
// ancestors the fallback depends on, lodPickTexture returns null, and the
// terrain renders as ribbons of surface separated by sky.
const LOD_PINNED_LEVELS = 2;

function lodProtectedKeys() {
  const keep = new Set();
  for (const key of lod.meshes.keys()) {
    // The node itself and its whole ancestor chain — the chain is what makes
    // a not-yet-loaded node draw something instead of nothing.
    const [l, x, y] = key.split("/").map(Number);
    for (let li = l, xi = x, yi = y; li >= 0; li--, xi >>= 1, yi >>= 1) {
      keep.add(nodeKey(li, xi, yi));
    }
  }
  return keep;
}

function evictLod(map, budget, dispose, protectedKeys) {
  if (map.size <= budget) return;
  const keep = protectedKeys || lod.meshes;
  const entries = [...map.entries()].sort((a, b) => a[1].used - b[1].used);
  for (let i = 0; map.size > budget && i < entries.length; i++) {
    const [key, val] = entries[i];
    if (Number(key.split("/")[0]) <= LOD_PINNED_LEVELS) continue;
    if (keep.has(key)) continue;
    dispose(val);
    map.delete(key);
  }
}

// Metres of ground per screen pixel at a given distance — the yardstick the
// whole cut is chosen against.
function metresPerPixel(dist) {
  return (2 * dist * Math.tan((camera.fov * Math.PI) / 360)) / innerHeight;
}

const _lodFrustum = new THREE.Frustum();
const _lodMat = new THREE.Matrix4();
const _lodBox = new THREE.Box3();

function updateLodCut() {
  const rect = meta.proj_rect;
  const spanX = rect.east - rect.west;
  const cam = camera.position;
  const yScale = terrainGroup.scale.y;
  camera.updateMatrixWorld();
  const frustum = _lodFrustum.setFromProjectionMatrix(
    _lodMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
  const wanted = [];
  const nodePx = lod.manifest.node_px;

  const QUADS = [[0, 0], [1, 0], [0, 1], [1, 1]];
  const outsideTerrain = (box) =>
    box.x0 >= extentX / 2 || box.z0 >= extentZ / 2 ||
    box.x0 + box.sx <= -extentX / 2 || box.z0 + box.sz <= -extentZ / 2;

  const visit = (level, nx, ny) => {
    const box = nodeBox(level, nx, ny);
    if (outsideTerrain(box)) return;

    const aabb = _lodBox.set(
      new THREE.Vector3(box.x0, 0, box.z0),
      new THREE.Vector3(box.x0 + box.sx, (meta.elevation.max - minElev) * yScale, box.z0 + box.sz));
    if (!frustum.intersectsBox(aabb)) return;

    const dist = Math.max(1, aabb.distanceToPoint(cam));
    const res = (box.side / spanX) * extentX / (nodePx - 1);   // node metres per texel

    // Refine as soon as *any* child carries a finer drape. The finest levels
    // are baked along the road strip only, so a node straddling the road
    // typically has one or two real children; refining into all four and
    // letting the siblings inherit this node's texture (lodPickTexture climbs
    // to the nearest loaded ancestor) keeps the surface unbroken while the
    // road itself sharpens. Requiring all four would mean the strip never
    // reached native resolution at all.
    const canRefine = level < lod.maxLevel &&
      QUADS.some(([dx, dy]) => lod.exists.has(nodeKey(level + 1, nx * 2 + dx, ny * 2 + dy)));

    // Budget is spent by refusing to refine, never by dropping a node — a
    // dropped node is a hole, a coarse node is just blurrier.
    if (canRefine && wanted.length + 4 <= LOD_MAX_NODES &&
        res > metresPerPixel(dist) * LOD_QUALITY) {
      for (const [dx, dy] of QUADS) visit(level + 1, nx * 2 + dx, ny * 2 + dy);
      return;
    }
    wanted.push({ level, nx, ny, dist });
  };
  visit(0, 0, 0);

  // Attach/detach meshes to match the new cut.
  const keys = new Set();
  for (const node of wanted) {
    const key = nodeKey(node.level, node.nx, node.ny);
    keys.add(key);
    lodEnqueue(node.level, node.nx, node.ny, node.dist);

    const pick = lodPickTexture(node.level, node.nx, node.ny);
    let mesh = lod.meshes.get(key);
    if (!mesh) {
      // Wait for a drape before creating the node: a mesh built map-less
      // would compile the wrong shader variant, and there is nothing useful
      // to show anyway. The pinned coarse levels make this a brief startup
      // case rather than a steady-state one.
      if (!pick) continue;
      const geo = buildNodeGeometry(node.level, node.nx, node.ny);
      if (!geo) continue;
      mesh = new THREE.Mesh(geo, makeNodeMaterial(pick.tex));
      lod.meshes.set(key, mesh);
      lod.group.add(mesh);
    } else if (mesh.material.map !== pick.tex) {
      mesh.material.map = pick.tex;
      mesh.material.needsUpdate = true;
    }
    mesh.material.userData.drape.scale.value.set(pick.scale, pick.scale);
    mesh.material.userData.drape.offset.value.set(pick.ox, 1 - pick.scale - pick.oy);
    mesh.visible = true;
  }
  for (const [key, mesh] of [...lod.meshes]) {
    if (keys.has(key)) continue;
    lod.group.remove(mesh);
    mesh.material.dispose();
    lod.meshes.delete(key);
  }
  lodPumpQueue();

  lod.stats.drawn = lod.meshes.size;
  lod.stats.resident = lod.textures.size;
  lod.stats.finest = wanted.reduce((m, n) => Math.max(m, n.level), 0);
}

function buildTerrainQuadtree(pyramid) {
  lod.on = true;
  lod.manifest = pyramid;
  lod.exists = new Set(pyramid.nodes);
  lod.maxLevel = pyramid.levels.reduce((m, l) => Math.max(m, l.level), 0);
  lod.group = new THREE.Group();
  terrainGroup.add(lod.group);
  terrainGroup.add(buildSkirt(meta.grid.width, meta.grid.height, meta.grid.cell_size_m));

  // Load the pinned coarse levels first so every node has something to draw
  // from the very first frame, before any of its own level has arrived.
  for (let l = 0; l <= LOD_PINNED_LEVELS; l++) {
    const n = 2 ** l;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) lodEnqueue(l, x, y, -1e9 + l);
    }
  }
  lodPumpQueue();
  updateLodCut();
}

// Maps a [0,1] grid uv onto sim-texel centres: node i sits at i/(n-1) but
// texel i is centred at (i+0.5)/n, so a raw lookup is offset half a cell.
// Uniform is vec4(scaleU, scaleV, offsetU, offsetV).
const simUvFix = new THREE.Vector4(1, 1, 0, 0);
function updateSimUvFix() {
  const { w, h } = sim;
  simUvFix.set((w - 1) / w, (h - 1) / h, 0.5 / w, 0.5 / h);
}

// Rewrites a PlaneGeometry's uvs so vertex i samples texel i's centre exactly,
// leaving interpolation to smooth between sample points instead of smearing them.
function remapUvToTexelCentres(geo, w, h) {
  const uvAttr = geo.attributes.uv;
  const su = (w - 1) / w, ou = 0.5 / w;
  const sv = (h - 1) / h, ov = 0.5 / h;
  for (let k = 0; k < uvAttr.count; k++) {
    uvAttr.setXY(k, uvAttr.getX(k) * su + ou, uvAttr.getY(k) * sv + ov);
  }
  uvAttr.needsUpdate = true;
}

function buildDeformTexture() {
  const { w, h } = sim;
  updateSimUvFix();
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
  // DataTexture defaults to NearestFilter (unlike Texture). Left at the default
  // the fragment shader's surfAt() gradient reads one constant texel per cell,
  // so the lighting normal is flat across each cell and the flow renders as
  // cell-sized facets — the "blocky squares" look, at any grid resolution.
  // Same reason deformTex is linear; see buildDeformTexture().
  stateTex.magFilter = THREE.LinearFilter;
  stateTex.minFilter = THREE.LinearFilter;
  stateTex.needsUpdate = true;

  flowData = new Float32Array(w * h * 2);
  flowTex = new THREE.DataTexture(flowData, w, h, THREE.RGFormat, THREE.FloatType);
  flowTex.magFilter = THREE.LinearFilter;
  flowTex.minFilter = THREE.LinearFilter;
  flowTex.needsUpdate = true;

  const geo = new THREE.PlaneGeometry(extentX, extentZ, w - 1, h - 1);
  geo.rotateX(-Math.PI / 2);
  // Plane uv.y=1 is the -Z (north) row; sim row 0 is south, i.e. texture v=0.
  // Those agree, so uvs need no flip.
  //
  // They do need a half-texel remap. PlaneGeometry puts vertex i at uv i/(w-1),
  // but texel i is centred at (i+0.5)/w, so sampling the state field at raw uv
  // shifts it by half a cell and (with linear filtering) blends every vertex
  // between two texels. Remapping vertex i to the texel centre makes each
  // vertex read its own cell exactly, and lets interpolation do the smoothing
  // between them rather than smearing at the sample points.
  remapUvToTexelCentres(geo, w, h);

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
    uniforms: {
      uState: { value: stateTex },
      uFlow: { value: flowTex },
      uMinElev: { value: minElev },
      uMode: { value: 0 },
      uSun: { value: new THREE.Vector3(-0.55, 0.75, -0.35).normalize() },
      uTexel: { value: new THREE.Vector2(1 / w, 1 / h) },
      uCell: { value: new THREE.Vector2(extentX / w, extentZ / h) },
      uExag: { value: 1.3 },
      uTime: { value: 0 },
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
      uniform sampler2D uFlow;
      uniform int uMode;
      uniform vec3 uSun;
      uniform vec2 uTexel;
      uniform vec2 uCell;
      uniform float uExag;
      uniform float uTime;
      varying float vD; varying float vS; varying float vE; varying vec2 vUv; varying vec3 vWp;
      float hash21(vec2 p) {
        return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
      }

      // --- surface texture -------------------------------------------------
      // World-space (metre) value noise. Grain size is therefore physical and
      // independent of both the sim grid and the camera, so the same boulder
      // reads the same size whether the cells are 8 m or 30 m and whether you
      // are 200 m up or 5 km out.
      float vnoise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        float a = hash21(i);
        float b = hash21(i + vec2(1.0, 0.0));
        float c = hash21(i + vec2(0.0, 1.0));
        float d = hash21(i + vec2(1.0, 1.0));
        return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
      }
      float fbm4(vec2 p) {
        float s = 0.0, a = 0.53;
        for (int i = 0; i < 4; i++) { s += a * vnoise(p); p = p * 2.07 + 13.7; a *= 0.5; }
        return s;
      }
      float fbm2(vec2 p) {
        return 0.66 * vnoise(p) + 0.34 * vnoise(p * 2.07 + 13.7);
      }
      // Flow frame + two-phase advection clock, filled once in main().
      vec2 gWp;      // world XZ, metres
      vec2 gVel;     // world XZ velocity, m/s
      vec2 gDir;     // unit flow direction (arbitrary but stable where still)
      vec2 gPerp;
      float gPhA, gPhB, gMix, gDecorr, gShear;
      // Cross-fading two decorrelated noise fields flattens their variance,
      // worst at the halfway point — the surface would visibly breathe once
      // per cycle. Divide it back out, in proportion to how far apart the two
      // phases have actually drifted (a stopped deposit samples the same field
      // twice and needs no correction).
      float blendPhases(float a, float b) {
        float v = mix(b, a, gMix);
        float k = mix(1.0, sqrt(gMix * gMix + (1.0 - gMix) * (1.0 - gMix)), gDecorr);
        return 0.5 + (v - 0.5) / k;
      }
      // Debris is stretched along the flow: shear bands, boulder trains and
      // levee streaks all run longitudinally. Squashing the along-flow axis of
      // the sample point stretches the noise features the same way. The fabric
      // is a product of shear, so it fades out with speed rather than stamping
      // a direction onto barely-moving material (which has none — gDir there is
      // an arbitrary constant).
      vec2 warp(vec2 q, float aniso) {
        float a = mix(1.0, aniso, gShear);
        return gPerp * dot(q, gPerp) + gDir * dot(q, gDir) * a;
      }
      // The texture rides with the material rather than sitting on the ground.
      // A single advected sample would shear without bound where the direction
      // field diverges, so this is the usual flow-map pair: two samples half a
      // cycle apart, cross-faded so each one is discarded before its distortion
      // becomes visible. Where the material has stopped, gVel is ~0 and both
      // samples collapse to the same static field — a settled deposit does not
      // crawl.
      float flowFbm(vec2 off, float scale, float aniso) {
        return blendPhases(fbm4(warp(gWp + off - gVel * gPhA, aniso) * scale),
                           fbm4(warp(gWp + off - gVel * gPhB, aniso) * scale));
      }
      float flowFbmLo(vec2 off, float scale, float aniso) {
        return blendPhases(fbm2(warp(gWp + off - gVel * gPhA, aniso) * scale),
                           fbm2(warp(gWp + off - gVel * gPhB, aniso) * scale));
      }
      // Coarse clast field, used for both tone and relief. ~8 m shear bands
      // over ~1.5 m clasts; the fbm cascade carries it down to sand.
      float debrisGrain(vec2 off) {
        return 0.55 * flowFbm(off, 0.13, 0.22) + 0.45 * flowFbm(off, 0.65, 0.85);
      }
      float debrisRelief(vec2 off) {
        return flowFbmLo(off, 0.65, 0.85);
      }
      // Tilt the macro normal by the gradient of a detail field. Lighting the
      // grain is what makes it read as material with depth rather than a noise
      // tint painted on a smooth sheet.
      vec3 bumpNormal(vec3 n, float h0, float hx, float hz, float amp, float sp) {
        float k = amp / sp;
        return normalize(vec3(n.x - (hx - h0) * k, n.y, n.z - (hz - h0) * k));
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
        // Flow frame for the surface texture (see flowFbm).
        gWp = vWp.xz;
        gVel = texture2D(uFlow, vUv).rg;
        float fspd = length(gVel);
        gDir = fspd > 0.08 ? gVel / fspd : vec2(0.7071, 0.7071);
        gPerp = vec2(-gDir.y, gDir.x);
        const float PERIOD = 2.6;                 // seconds per advection cycle
        float ph = uTime / PERIOD;
        gPhA = fract(ph) * PERIOD;
        gPhB = fract(ph + 0.5) * PERIOD;
        gMix = abs(1.0 - 2.0 * fract(ph));
        // Metres of drift between the two phases, against the ~1.5 m clast size.
        gDecorr = smoothstep(0.0, 1.5, fspd * PERIOD * 0.5);
        gShear = smoothstep(0.3, 3.0, fspd);

        vec3 nrm = n;
        vec3 col;
        float alpha;
        float ao = 1.0;
        vec3 spec = vec3(0.0);
        if (vD < 0.015) {
          // No flow here, but the bed changed: render the deformation —
          // landslide scar, breach notch, scoured channel — as exposed earth.
          if (vE > -0.4) discard;
          col = mix(vec3(0.47, 0.38, 0.29), vec3(0.33, 0.26, 0.20), smoothstep(0.4, 12.0, -vE));
          // Freshly stripped ground is rubbly, not a flat brown wash: mottle it
          // and light the relief. Static — nothing is moving over a scar.
          gVel = vec2(0.0); gDecorr = 0.0; gShear = 0.0;
          float e = 0.9;
          float g0 = debrisGrain(vec2(0.0));
          col *= 0.74 + 0.50 * g0;
          // Coarser blocks where the cut is deep enough to expose bedrock.
          col = mix(col, vec3(0.44, 0.42, 0.40) * (0.65 + 0.6 * g0),
                    smoothstep(0.60, 0.95, g0) * smoothstep(1.5, 7.0, -vE) * 0.5);
          nrm = bumpNormal(n, debrisRelief(vec2(0.0)), debrisRelief(vec2(e, 0.0)),
                           debrisRelief(vec2(0.0, e)), 0.55, e);
          ao = 0.80 + 0.20 * smoothstep(0.25, 0.80, g0);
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
          // Debris. Moving material is a saturated slurry — dark, wet, low
          // albedo; once it stops it drains and dusts over to a pale tan crust.
          float wet = smoothstep(0.15, 2.5, vS);
          col = mix(vec3(0.55, 0.48, 0.39), vec3(0.25, 0.20, 0.155), wet * 0.88);

          float e = 0.9;                              // bump step, metres
          float g0 = debrisGrain(vec2(0.0));
          // Tone from the clast field. Wide range on purpose: a debris surface
          // is mostly shadow and highlight between blocks, not a flat colour.
          col *= 0.70 + 0.62 * g0;
          // Coarse clasts are rock, not mud — greyer, and they concentrate in
          // the fast snout where the boulder front rides ahead of the matrix.
          float clast = smoothstep(0.60, 0.96, g0);
          col = mix(col, vec3(0.48, 0.465, 0.445) * (0.65 + 0.65 * g0),
                    clast * (0.34 + 0.30 * smoothstep(1.0, 6.0, vS)));
          // Thin margins are a mud film over the ground: darker and wetter than
          // the body of the flow, which is what makes levees stand out.
          float thin = 1.0 - smoothstep(0.06, 0.65, vD);
          col *= 1.0 - thin * 0.28;
          // Drying dust bloom on settled deposits.
          col += vec3(0.045, 0.040, 0.032) * (1.0 - wet) * smoothstep(0.30, 0.75, g0);

          nrm = bumpNormal(n, debrisRelief(vec2(0.0)), debrisRelief(vec2(e, 0.0)),
                           debrisRelief(vec2(0.0, e)), 0.85, e);
          ao = 0.74 + 0.26 * smoothstep(0.20, 0.85, g0);
          // Wet slurry has a broad, weak sheen — nothing like the water glint.
          vec3 viewDir = normalize(cameraPosition - vWp);
          vec3 hv = normalize(viewDir + uSun);
          spec = vec3(0.95, 0.93, 0.88) * pow(max(dot(nrm, hv), 0.0), 16.0) * 0.13 * wet;
          alpha = smoothstep(0.015, 0.30, vD) * 0.97;
        }
        float light = clamp(dot(nrm, uSun), 0.0, 1.0) * 0.55 + 0.55;
        gl_FragColor = vec4(col * light * ao + spec, alpha);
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

// Builds the susceptibility hotspot drape mesh, lazily (first toggle-on
// only). Shares flowMesh's already-uploaded state texture to read the
// CURRENT bed height per vertex (st.a = bed, st.b = erosion, st.r = depth,
// same convention as buildFlowMesh's vertex shader) so the overlay follows
// scars/deposits exactly like the flow surface does, rather than carrying
// its own separate (and potentially stale) height source. The score
// texture is a second, independent DataTexture this function owns —
// NaN texels (no hotspot here) are discarded in the fragment shader, so
// only the real vectorized hotspot footprints paint, never the whole grid.
function buildSusceptMesh() {
  const { w, h } = sim;
  susceptData = new Float32Array(w * h).fill(NaN);
  susceptTex = new THREE.DataTexture(susceptData, w, h, THREE.RedFormat, THREE.FloatType);
  susceptTex.magFilter = THREE.LinearFilter;
  susceptTex.minFilter = THREE.LinearFilter;
  susceptTex.needsUpdate = true;

  const geo = new THREE.PlaneGeometry(extentX, extentZ, w - 1, h - 1);
  geo.rotateX(-Math.PI / 2);
  remapUvToTexelCentres(geo, w, h);

  // Bake real per-vertex elevation from the full-resolution DEM (`heights`,
  // the same array the displayed terrain/LOD drape renders from) rather
  // than sim.bed: in corridor mode sim.bed is the downsampled PHYSICS grid
  // (SIM_MAX cells across a 60km corridor -- much coarser than the render
  // grid/LOD drape), so a height baked from it can sit measurably below the
  // real, peakier displayed surface and get depth-occluded by it -- this
  // was reported as "the overlay isn't showing" after the first cut of this
  // mesh sourced its height from the sim state texture instead. Static
  // (baked once, not updated with sim.bed/erosion): the susceptibility
  // raster is a pre-trigger, terrain-only product, not a live sim quantity.
  const W = meta.grid.width, H = meta.grid.height;
  const pos = geo.attributes.position, uvAttr = geo.attributes.uv;
  for (let k = 0; k < pos.count; k++) {
    const u = uvAttr.getX(k), v = 1 - uvAttr.getY(k);   // uv.y=1 is north; heights' v=0 is north
    pos.setY(k, bilinearSample(heights, W, H, u, v) - minElev + 2.0);
  }
  pos.needsUpdate = true;

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    // Informational highlight layer, not a physical surface: always visible
    // rather than depth-tested against the terrain, so it can never end up
    // hidden by a resolution mismatch between this grid and whichever
    // drape/LOD tile happens to be rendering underneath it.
    depthTest: false,
    uniforms: { uScore: { value: susceptTex } },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      uniform sampler2D uScore;
      varying vec2 vUv;
      void main() {
        float s = texture2D(uScore, vUv).r;
        if (s != s) discard;   // NaN = not part of any real hotspot patch
        vec3 lo = vec3(0.96, 0.86, 0.20), hi = vec3(0.88, 0.10, 0.10);
        float t = clamp(s / 100.0, 0.0, 1.0);
        gl_FragColor = vec4(mix(lo, hi, t), 0.18 + 0.45 * t);
      }`,
  });
  susceptMesh = new THREE.Mesh(geo, mat);
  susceptMesh.frustumCulled = false;
  susceptMesh.visible = false;
  susceptMesh.renderOrder = 10;   // after terrain/buildings/flow -- never drawn under them
  terrainGroup.add(susceptMesh);
}

// Companion mesh for the real per-pixel raster (see loadSusceptibilityRaster
// below) -- same lazy-build, real-height-baked, depth-test-immune pattern as
// buildSusceptMesh, but an RGBA byte texture holding actual composited
// image pixels rather than a score driving a fixed color ramp.
function buildSusceptRasterMesh() {
  const { w, h } = sim;
  susceptRasterData = new Uint8Array(w * h * 4);
  susceptRasterTex = new THREE.DataTexture(susceptRasterData, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  susceptRasterTex.magFilter = THREE.LinearFilter;
  susceptRasterTex.minFilter = THREE.LinearFilter;
  susceptRasterTex.needsUpdate = true;

  const geo = new THREE.PlaneGeometry(extentX, extentZ, w - 1, h - 1);
  geo.rotateX(-Math.PI / 2);
  remapUvToTexelCentres(geo, w, h);

  const W = meta.grid.width, H = meta.grid.height;
  const pos = geo.attributes.position, uvAttr = geo.attributes.uv;
  for (let k = 0; k < pos.count; k++) {
    const u = uvAttr.getX(k), v = 1 - uvAttr.getY(k);
    pos.setY(k, bilinearSample(heights, W, H, u, v) - minElev + 1.4);   // just under the hotspot wash's own +2.0 lift
  }
  pos.needsUpdate = true;

  const mat = new THREE.MeshBasicMaterial({
    map: susceptRasterTex, transparent: true, depthWrite: false, depthTest: false,
    opacity: 0.82,
  });
  susceptRasterMesh = new THREE.Mesh(geo, mat);
  susceptRasterMesh.frustumCulled = false;
  susceptRasterMesh.visible = false;
  susceptRasterMesh.renderOrder = 9;   // under the hotspot wash (10), still after terrain/buildings/flow
  terrainGroup.add(susceptRasterMesh);
}

// The AOI codes to drape a susceptibility raster for: every segment in the
// corridor when a corridor is known (full-corridor view, or a single
// segment opened with ?corridor=<code>), or just this one AOI otherwise --
// the raster image itself is served per-AOI (/aois/{code}/raster/...), so
// unlike the hotspot-polygon overlay it needs no corridor-scoped endpoint
// at all. This is what makes the raster layer work for a segment opened
// directly (e.g. ?aoi=thakot_dasu_kkh_seg_057, no &corridor= at all),
// where the hotspot overlay genuinely has no data source to draw on.
async function susceptibilityRasterAoiCodes() {
  if (!CORRIDOR_CODE) return [bareCode];
  const r = await fetch(`${API}/corridors/${encodeURIComponent(CORRIDOR_CODE)}/segments`);
  if (!r.ok) throw new Error(`segments fetch: ${r.status} ${r.statusText}`);
  const rows = await r.json();
  return rows.map((s) => s.aoi_code);
}

// Fetches the SAME real per-pixel colorized susceptibility PNGs
// corridor.html's Cesium view drapes (per-AOI image_url + bounds, from
// GET /aois/{code}/raster/susceptibility), decodes each to real pixel data,
// and composites them directly into susceptRasterData -- actual image
// colors, not a reconstruction from mean_score. For each output cell this
// walks only the small lon/lat bounding box of tiles that could plausibly
// cover it (via lonLatToUV on each tile's four corners), rather than
// testing every tile against every cell.
// Returns { painted, attempted, succeeded } rather than a bare count -- the
// hotspot overlay only needs two JSON fetches and rarely fails silently,
// but this path also has to fetch+decode N real PNGs, which fails in more
// places (404 for a segment genuinely not yet processed -- expected, not
// an error -- a real fetch failure, or a decode error). The
// attempted/succeeded split is surfaced in the status bar so a failure is
// diagnosable ("0/8 images loaded") instead of a bare "nothing happened".
async function loadSusceptibilityRaster() {
  susceptRasterLoadState = "loading";
  let aoiCodes;
  try {
    aoiCodes = await susceptibilityRasterAoiCodes();
  } catch (err) {
    console.error("susceptibility raster: AOI list fetch failed", err);
    susceptRasterLoadState = "unavailable";
    return { painted: 0, attempted: 0, succeeded: 0 };
  }

  const tiles = [];
  let attempted = 0;
  for (const code of aoiCodes) {
    attempted++;
    const metaUrl = `${API}/aois/${encodeURIComponent(code)}/raster/susceptibility`;
    try {
      const metaResp = await fetch(metaUrl);
      if (metaResp.status === 404) continue;   // not processed yet -- expected for many segments, not an error
      if (!metaResp.ok) throw new Error(`${metaResp.status} ${metaResp.statusText}`);
      const rasterMeta = await metaResp.json();
      if (!rasterMeta.bounds || !rasterMeta.image_url) {
        console.warn(`susceptibility raster: ${code} raster meta has no bounds/image_url`, rasterMeta);
        continue;
      }
      const imgResp = await fetch(`${API}${rasterMeta.image_url}`);
      if (!imgResp.ok) throw new Error(`${imgResp.status} ${imgResp.statusText}`);
      const bitmap = await createImageBitmap(await imgResp.blob());
      const cv = document.createElement("canvas");
      cv.width = bitmap.width; cv.height = bitmap.height;
      const ctx = cv.getContext("2d");
      ctx.drawImage(bitmap, 0, 0);
      tiles.push({ bounds: rasterMeta.bounds, img: ctx.getImageData(0, 0, bitmap.width, bitmap.height) });
    } catch (err) {
      console.warn(`susceptibility raster: ${code} (${metaUrl}) failed`, err);
    }
  }
  if (!tiles.length) {
    console.warn(`susceptibility raster: 0/${attempted} image(s) decoded successfully`);
    susceptRasterLoadState = "empty";
    return { painted: 0, attempted, succeeded: 0 };
  }

  try {
    if (!susceptRasterMesh) buildSusceptRasterMesh();
  } catch (err) {
    console.error("susceptibility raster: mesh build failed", err);
    susceptRasterLoadState = "unavailable";
    return { painted: 0, attempted, succeeded: tiles.length };
  }

  const { w, h } = sim;
  susceptRasterData.fill(0);
  let painted = 0;
  for (const tile of tiles) {
    const b = tile.bounds, img = tile.img;
    let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
    for (const [lon, lat] of [[b.west, b.south], [b.west, b.north], [b.east, b.south], [b.east, b.north]]) {
      const [u, v] = lonLatToUV(lon, lat);
      uMin = Math.min(uMin, u); uMax = Math.max(uMax, u);
      vMin = Math.min(vMin, v); vMax = Math.max(vMax, v);
    }
    const i0 = Math.max(0, Math.floor(uMin * (w - 1))), i1 = Math.min(w - 1, Math.ceil(uMax * (w - 1)));
    const j0 = Math.max(0, Math.floor((1 - vMax) * (h - 1))), j1 = Math.min(h - 1, Math.ceil((1 - vMin) * (h - 1)));
    if (i1 < i0 || j1 < j0) {
      // This tile's real bounds don't overlap the current terrain window at
      // all -- either genuinely outside it, or (if this fires for every
      // tile) a sign the corner-frame math disagrees with bounds_wgs84's
      // convention. Logged rather than silently skipped so a total raster
      // failure is diagnosable from the console instead of just "nothing
      // painted".
      console.warn(`susceptibility raster: tile bounds don't overlap terrain (u ${uMin.toFixed(3)}..${uMax.toFixed(3)}, v ${vMin.toFixed(3)}..${vMax.toFixed(3)})`);
      continue;
    }
    let tilePainted = 0;
    for (let j = j0; j <= j1; j++) {
      const uvY = 1 - j / (h - 1);
      for (let i = i0; i <= i1; i++) {
        const [lon, lat] = uvToLonLat(i / (w - 1), uvY);
        if (lon < b.west || lon > b.east || lat < b.south || lat > b.north) continue;
        const px = (lon - b.west) / (b.east - b.west);
        const py = 1 - (lat - b.south) / (b.north - b.south);   // image row 0 = north
        const ix = Math.min(img.width - 1, Math.max(0, Math.round(px * (img.width - 1))));
        const iy = Math.min(img.height - 1, Math.max(0, Math.round(py * (img.height - 1))));
        const srcIdx = (iy * img.width + ix) * 4;
        const a = img.data[srcIdx + 3];
        if (a === 0) continue;   // transparent/nodata pixel in the source raster -- leave uncovered
        const dstIdx = (j * w + i) * 4;
        susceptRasterData[dstIdx] = img.data[srcIdx];
        susceptRasterData[dstIdx + 1] = img.data[srcIdx + 1];
        susceptRasterData[dstIdx + 2] = img.data[srcIdx + 2];
        susceptRasterData[dstIdx + 3] = a;
        painted++; tilePainted++;
      }
    }
    if (tilePainted === 0) {
      console.warn(`susceptibility raster: tile overlapped the terrain window but painted 0 cells (every sampled pixel was transparent/nodata)`);
    }
  }
  susceptRasterTex.needsUpdate = true;
  susceptRasterLoadState = painted > 0 ? "loaded" : "empty";
  return { painted, attempted, succeeded: tiles.length };
}

// Fetches the corridor's per-segment susceptibility summary (real
// per-pixel raster, already computed server-side — see
// susceptibility_mapping/core.py) and paints it onto susceptMesh in two
// layers, via the exact same lon/lat-to-sim-cell mapping
// triggerFromRiskModel and triggerWhatIf already use:
//
//  1. A baseline wash across each processed segment's own real boundary
//     (from /corridors/{code}/segments), tinted by that segment's own
//     mean_score. This is the part the earlier hotspot-only version was
//     missing: absolute susceptibility cutoffs commonly leave EVERY
//     segment's hotspot_polygons empty (a terrain-only floor around
//     score 30 is normal here -- see the corridor trigger design notes),
//     which made the overlay paint nothing even when real, displayable
//     per-segment scores existed.
//  2. The real vectorized hotspot polygons painted on top with their own
//     (generally higher) mean_score, so genuine worst-patches stand out
//     brighter/redder against the segment wash wherever they exist.
//
// Needs corridor context (CORRIDOR_CODE) -- no aggregate endpoint exists
// scoped to a single AOI. Reported as "not_corridor" when that context is
// missing entirely, distinct from "unavailable" (a real fetch/build
// failure), so the status bar doesn't send someone to check a console that
// has nothing in it. Works for a single segment opened directly as long as
// ?corridor=<code> is in the URL (same convention corridor.html's own
// what-if links already use), not just the full-corridor view. Any REAL
// failure (fetch or mesh build) leaves susceptLoadState at "unavailable"
// rather than stuck mid-state, so the checkbox handler can retry on the
// next toggle instead of silently doing nothing forever.
async function loadSusceptibilityOverlay() {
  if (!CORRIDOR_CODE) { susceptLoadState = "not_corridor"; return 0; }
  susceptLoadState = "loading";
  let susceptRows, segmentRows;
  try {
    const [sr, gr] = await Promise.all([
      fetch(`${API}/corridors/${encodeURIComponent(CORRIDOR_CODE)}/susceptibility`),
      fetch(`${API}/corridors/${encodeURIComponent(CORRIDOR_CODE)}/segments`),
    ]);
    if (!sr.ok) throw new Error(`susceptibility fetch: ${sr.statusText}`);
    if (!gr.ok) throw new Error(`segments fetch: ${gr.statusText}`);
    susceptRows = await sr.json();
    segmentRows = await gr.json();
  } catch (err) {
    console.error("susceptibility overlay: fetch failed", err);
    susceptLoadState = "unavailable";
    return 0;
  }

  try {
    if (!susceptMesh) buildSusceptMesh();
  } catch (err) {
    console.error("susceptibility overlay: mesh build failed", err);
    susceptLoadState = "unavailable";
    return 0;
  }

  susceptData.fill(NaN);
  const boundaryByAoi = new Map(segmentRows.map((s) => [s.aoi_code, s.boundary]));
  let painted = 0;
  for (const row of susceptRows) {
    const boundary = boundaryByAoi.get(row.aoi_code);
    if (boundary && row.mean_score != null) {
      for (const k of polygonToSimCells(boundary)) { susceptData[k] = row.mean_score; painted++; }
    }
  }
  for (const row of susceptRows) {
    for (const hs of row.hotspot_polygons || []) {
      for (const k of polygonToSimCells(hs.geometry)) { susceptData[k] = hs.mean_score; painted++; }
    }
  }
  susceptTex.needsUpdate = true;
  susceptLoadState = painted > 0 ? "loaded" : "empty";
  return painted;
}

// Real ingested OSM infrastructure (bridges, power lines/towers, hospitals,
// schools, settlements — INFRASTRUCTURE_OBJECT_TYPES) resolved once to sim
// cells so the stats tick can just check flow depth at those cells each
// frame. Needs corridor context (no equivalent per-segment endpoint), same
// scoping as the susceptibility hotspot overlay and risk-hotspot triggering.
async function loadInfrastructure() {
  if (!CORRIDOR_CODE) return 0;
  let rows;
  try {
    const r = await fetch(`${API}/corridors/${encodeURIComponent(CORRIDOR_CODE)}/infrastructure`);
    if (!r.ok) throw new Error(r.statusText);
    rows = await r.json();
  } catch { return 0; }
  infraFeatures = [];
  for (const f of rows) {
    const cells = geometryToSimCells(f.geom);
    if (cells.length) infraFeatures.push({ type: f.object_type, name: f.name || f.object_type, cells });
  }
  return infraFeatures.length;
}

function placeMarker(ci, cj) {
  const x = -extentX / 2 + (ci / (sim.w - 1)) * extentX;
  const z = extentZ / 2 - (cj / (sim.h - 1)) * extentZ;   // j=0 is south (+Z)
  const y = sim.bed[cj * sim.w + ci] - minElev + 4;
  marker.position.set(x, y, z);
  marker.visible = true;
}

function pushStateToGPU() {
  const { w, h, cell, d, spd, ero, bed, bed0, obs, qx, qy } = sim;
  for (let j = 0; j < h; j++) {
    const row = j * w;
    for (let i = 0; i < w; i++) {
      const k = row + i;
      stateData[k * 4] = d[k];
      stateData[k * 4 + 1] = spd[k];
      stateData[k * 4 + 2] = ero[k];
      // Channel a is the surface the flow rests on, which is what the solver
      // uses too: bed (it mutates — lake init, breach carve) plus anything built
      // standing on it, so material that overtops a building renders on the roof
      // rather than buried inside it.
      stateData[k * 4 + 3] = bed[k] + obs[k];
      // Deformation is geology only — buildings are not scars.
      deformData[k] = bed[k] - bed0[k] + ero[k];

      // Depth-averaged velocity, face fluxes centred on the cell — the same
      // reconstruction coreStep uses for spd, kept as a vector this time.
      // Sim +j runs north, which is -Z in world space, hence the flip.
      const dd = Math.max(d[k], 0.05);
      const inv = 1 / (2 * cell * dd);
      flowData[k * 2] = ((i > 0 ? qx[k - 1] : 0) + (i + 1 < w ? qx[k] : 0)) * inv;
      flowData[k * 2 + 1] = -((j > 0 ? qy[k - w] : 0) + (j + 1 < h ? qy[k] : 0)) * inv;
    }
  }
  stateTex.needsUpdate = true;
  deformTex.needsUpdate = true;
  flowTex.needsUpdate = true;
  flowMesh.material.uniforms.uTime.value = sim.t;
}

// ---------------------------------------------------------------------------
// Buildings — GlobalBuildingAtlas LoD1 footprints+heights extruded onto the
// terrain, each tracking the peak flow intensity (I = depth·v², the standard
// debris-flow damage proxy) it experiences so damage can be classified.
// ---------------------------------------------------------------------------
let buildingsMesh = null;
const buildings = [];   // see buildBuildingsMesh for the record shape
// sim cell -> [{b: building index, cov: 0..1 coverage of that cell}]. Lets a
// cell's obstruction/drag be recomputed from whichever structures still stand
// when one of them collapses.
const cellOwners = new Map();
// A collapsed structure is rubble, not a wall: it still roughens the ground
// but stops blocking flow the way a standing building does.
const RUBBLE_DRAG_FACTOR = 0.35;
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

// Rasterizes a footprint (world x,z ring) onto the sim grid, returning the
// cells it touches with the fraction of each that it covers. Coverage comes
// from a 3x3 subsample of the cell's own square, which is enough to separate
// "this cell is a building" from "this cell is mostly street".
const FOOTPRINT_MAX_CELLS = 4096;
function footprintCoverage(pts) {
  const { w, h } = sim;
  // World -> sim node coords, matching the grid's south-first row order.
  const P = pts.map(([x, z]) => [
    ((x + extentX / 2) / extentX) * (w - 1),
    ((extentZ / 2 - z) / extentZ) * (h - 1),
  ]);
  let i0 = Infinity, i1 = -Infinity, j0 = Infinity, j1 = -Infinity;
  for (const [pi, pj] of P) {
    if (pi < i0) i0 = pi;
    if (pi > i1) i1 = pi;
    if (pj < j0) j0 = pj;
    if (pj > j1) j1 = pj;
  }
  i0 = Math.max(0, Math.floor(i0 - 0.5)); i1 = Math.min(w - 1, Math.ceil(i1 + 0.5));
  j0 = Math.max(0, Math.floor(j0 - 0.5)); j1 = Math.min(h - 1, Math.ceil(j1 + 0.5));
  if (i1 < i0 || j1 < j0) return [];

  const inside = (px, py) => {
    let c = false;
    for (let a = 0, b = P.length - 1; a < P.length; b = a++) {
      const [xa, ya] = P[a], [xb, yb] = P[b];
      if ((ya > py) !== (yb > py) && px < ((xb - xa) * (py - ya)) / (yb - ya) + xa) c = !c;
    }
    return c;
  };

  const cells = [];
  // Degenerate/huge footprints (bad height tags, multipolygon islands) would
  // otherwise cost a full-grid scan; fall back to the single centre cell.
  if ((i1 - i0 + 1) * (j1 - j0 + 1) > FOOTPRINT_MAX_CELLS) {
    let si = 0, sj = 0;
    for (const [pi, pj] of P) { si += pi; sj += pj; }
    const ci = Math.max(0, Math.min(w - 1, Math.round(si / P.length)));
    const cj = Math.max(0, Math.min(h - 1, Math.round(sj / P.length)));
    return [{ k: cj * w + ci, cov: 1 }];
  }
  const SUB = [-1 / 3, 0, 1 / 3];
  for (let j = j0; j <= j1; j++) {
    for (let i = i0; i <= i1; i++) {
      let hits = 0;
      for (const dy of SUB) for (const dx of SUB) if (inside(i + dx, j + dy)) hits++;
      if (hits) cells.push({ k: j * w + i, cov: hits / 9 });
    }
  }
  return cells;
}

// Standing height a cell presents to the flow: the tallest structure that
// covers enough of it to block it, rubble height once that structure falls.
function obsAt(k) {
  const owners = cellOwners.get(k);
  if (!owners) return 0;
  let m = 0;
  for (const o of owners) {
    if (o.cov < BUILDING_SOLID_COVERAGE) continue;
    const b = buildings[o.b];
    const hEff = b.collapsed ? b.rubbleH : b.hgt;
    if (hEff > m) m = hEff;
  }
  return m;
}

function bfracAt(k) {
  const owners = cellOwners.get(k);
  if (!owners) return 0;
  let s = 0;
  for (const o of owners) s += o.cov * (buildings[o.b].collapsed ? RUBBLE_DRAG_FACTOR : 1);
  return Math.min(1, s);
}

// Commits every footprint into the solver. Which of the two regimes applies
// is decided once, from the grid's own cell size — see BUILDING_RESOLVE_CELL_M.
function rasterizeBuildings() {
  const resolve = sim.cell <= BUILDING_RESOLVE_CELL_M;
  cellOwners.clear();
  for (let bi = 0; bi < buildings.length; bi++) {
    for (const c of buildings[bi].cells) {
      let owners = cellOwners.get(c.k);
      if (!owners) cellOwners.set(c.k, (owners = []));
      owners.push({ b: bi, cov: c.cov });
    }
  }
  sim.obs.fill(0);
  sim.bfrac.fill(0);
  for (const k of cellOwners.keys()) {
    if (resolve) sim.obs[k] = obsAt(k);
    else sim.bfrac[k] = bfracAt(k);
  }
  sim.obsOn = resolve;
  sim.dragOn = !resolve;
  seedH();
  return resolve;
}

// Restores every structure to intact and puts its obstruction back.
function resetBuildings() {
  if (!buildingsMesh || !buildings.length) return;
  const posAttr = buildingsMesh.geometry.attributes.position;
  const colAttr = buildingsMesh.geometry.attributes.color;
  const [r, g, bl] = DMG_COLORS[0];
  for (const b of buildings) {
    if (b.collapsed) {
      for (let k = 1; k < b.count; k += 2) posAttr.setY(b.start + k, b.topY);
    }
    b.maxI = 0; b.maxD = 0; b.state = 0; b.collapsed = false;
    for (let k = 0; k < b.count; k++) {
      const roof = k % 2 === 1 ? 0.78 : 1.0;
      colAttr.setXYZ(b.start + k, r * b.tint * roof, g * b.tint * roof, bl * b.tint * roof);
    }
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  rasterizeBuildings();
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
  const resolved = buildBuildingsMesh(fc.features);
  return { n: buildings.length, sourceName, resolved };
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

      // The whole footprint, not just its centre cell: a structure that spans
      // several cells is damaged by the worst flow anywhere across it, and
      // obstructs across all of it.
      let cells = footprintCoverage(pts);
      if (!cells.length) {
        const ci = Math.max(0, Math.min(sim.w - 1, Math.round(((cx + extentX / 2) / extentX) * (sim.w - 1))));
        const cj = Math.max(0, Math.min(sim.h - 1, Math.round((1 - (cz + extentZ / 2) / extentZ) * (sim.h - 1))));
        cells = [{ k: cj * sim.w + ci, cov: 1 }];
      }
      const rubbleH = Math.max(1.2, hgt * 0.14);
      buildings.push({
        cells,
        start: start, count: pos.length / 3 - start,
        maxI: 0, maxD: 0, state: 0,
        hgt, rubbleH,
        tint, baseY: bottom, topY: top, rubbleY: gy + rubbleH, collapsed: false,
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

  return rasterizeBuildings();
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
    // Worst conditions anywhere under the footprint. Sampling only the centre
    // cell missed flow that clipped a building's edge, which at 8 m cells is
    // most of the ways a large structure actually gets hit.
    for (const c of b.cells) {
      const dd = d[c.k], v = spd[c.k];
      if (dd > b.maxD) b.maxD = dd;
      const I = dd * v * v;
      if (I > b.maxI) b.maxI = I;
    }
    const st = classifyDamage(b.maxI, b.maxD);
    if (st !== b.state) {
      b.state = st;
      const [r, g, bl] = DMG_COLORS[st];
      for (let k = 0; k < b.count; k++) {
        const roof = k % 2 === 1 ? 0.78 : 1.0;   // odd vertices are the top ring
        colAttr.setXYZ(b.start + k, r * b.tint * roof, g * b.tint * roof, bl * b.tint * roof);
      }
      // Destroyed buildings collapse to a rubble slab instead of standing
      // freshly painted red — the deformation IS the information. It also
      // stops obstructing: a structure that fails lets the flow through, which
      // is a real control on how far a surge reaches into a settlement, so the
      // cells it held drop to their rubble values.
      if (st === 4 && !b.collapsed) {
        b.collapsed = true;
        const posAttr = buildingsMesh.geometry.attributes.position;
        for (let k = 1; k < b.count; k += 2) posAttr.setY(b.start + k, b.rubbleY);
        posAttr.needsUpdate = true;
        for (const c of b.cells) {
          if (sim.obsOn) sim.obs[c.k] = obsAt(c.k);
          if (sim.dragOn) sim.bfrac[c.k] = bfracAt(c.k);
        }
      }
      dirty = true;
    }
    counts[st]++;
  }
  if (dirty) colAttr.needsUpdate = true;
  return counts;
}

// ---------------------------------------------------------------------------
// Pre-baked drape: one JPEG the backend already warped into this AOI's
// projected terrain rectangle at Esri's native zoom (see
// backend/scripts/bake_terrain_imagery.py). No stitching, no main-thread warp,
// and 4x the linear detail of the in-browser path — so it's tried first.
// ---------------------------------------------------------------------------
async function buildBakedTexture(info) {
  loadMsg(`Loading ${info.width}×${info.height} satellite drape…`);
  const tex = await new Promise((resolve, reject) => {
    new THREE.TextureLoader().load(
      `${API}${info.url}`,
      resolve,
      undefined,
      () => reject(new Error("baked drape failed to load")),
    );
  });

  // The bake registers uv 0..1 onto its own projected rectangle. That is
  // normally this exact mesh's rectangle, but a drape baked against a
  // different grid `size` lands a fraction of a cell off — map one rect onto
  // the other rather than assuming they coincide.
  const img = info.proj_rect, mesh = meta.proj_rect;
  if (img && mesh) {
    const iw = img.east - img.west, ih = img.north - img.south;
    const rx = (mesh.east - mesh.west) / iw, ry = (mesh.north - mesh.south) / ih;
    const ox = (mesh.west - img.west) / iw, oy = (mesh.south - img.south) / ih;
    if (Math.abs(rx - 1) > 1e-9 || Math.abs(ry - 1) > 1e-9 ||
        Math.abs(ox) > 1e-9 || Math.abs(oy) > 1e-9) {
      tex.repeat.set(rx, ry);
      tex.offset.set(ox, oy);
    }
  }
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.needsUpdate = true;
  return tex;
}

// ---------------------------------------------------------------------------
// Fallback satellite texture: stitch Esri World Imagery tiles in the browser,
// then warp per-pixel from web-mercator into the projected DEM grid (bilinear
// lon/lat across corners). Used only when no drape has been baked.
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
// Fly navigation — Unity-scene-view / flight-sim style free flight.
//
// OrbitControls dollies *multiplicatively toward a fixed target*, which is why
// zooming felt so inconsistent: each tick closes a fixed fraction of the
// remaining distance, so approaching is asymptotic (you stall, seemingly stuck
// in mid-air) while one fast scroll can close almost all of it at once and
// shoot through to the far side. Worse, the target sat at a fixed point
// floating above the terrain centre, so "zoom in" converged on empty sky
// kilometres up rather than on the ground.
//
// Free flight replaces that with a velocity: mouse aims, keys translate, and
// speed scales with height above ground so the *screen-space* rate of travel
// stays constant whether you are at 20 km or 20 m. That constant apparent rate
// is what makes it feel uniform.
// ---------------------------------------------------------------------------
const FLY_PITCH_LIMIT = Math.PI / 2 - 0.02;
const FLY_LOOK_SENS = 0.0022;        // radians per pixel of mouse movement
const FLY_DAMPING = 9.0;             // velocity smoothing, per second
const FLY_MIN_AGL = 3.0;             // never sink through the ground
const FLY_BASE_FRACTION = 0.55;      // speed as a fraction of height-above-ground

const fly = {
  active: false,
  yaw: 0, pitch: 0,
  vel: new THREE.Vector3(),
  keys: new Set(),
  speedScale: 1,
  lastTime: 0,
};

function flySpeedNow() {
  // Screen-space rate is what the eye judges, and that is governed by how far
  // you are from what you are looking at. Tying speed to height above ground
  // makes 20 km and 20 m feel identical to steer.
  const ground = heightAtWorld(camera.position.x, camera.position.z);
  const agl = Math.max(FLY_MIN_AGL, camera.position.y - (ground ?? 0));
  // Upper clamp sits above the default view height (~30 km) so the constant
  // apparent rate holds across the whole useful range; a 4000 m/s cap made
  // high-altitude flight feel sluggish exactly where you want to cover ground.
  const base = THREE.MathUtils.clamp(agl * FLY_BASE_FRACTION, 8, 18000);
  let s = base * fly.speedScale;
  if (fly.keys.has("shiftleft") || fly.keys.has("shiftright")) s *= 5;
  if (fly.keys.has("altleft") || fly.keys.has("altright")) s *= 0.2;
  return s;
}

function setFlyMode(on) {
  if (on === fly.active) return;
  if (on) {
    // Seed the fly angles from wherever OrbitControls left the camera, so
    // entering fly mode never snaps the view.
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    fly.yaw = Math.atan2(-dir.x, -dir.z);
    fly.pitch = Math.asin(THREE.MathUtils.clamp(dir.y, -1, 1));
    fly.vel.set(0, 0, 0);
    fly.lastTime = performance.now();
    controls.enabled = false;
    document.body.classList.add("flying");
    renderer.domElement.requestPointerLock?.();
  } else {
    controls.enabled = true;
    // Hand the orbit target a point in front of the camera rather than the
    // stale one, so switching back doesn't swing the view somewhere else.
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    const ahead = camera.position.clone().addScaledVector(dir, 400);
    controls.target.copy(ahead);
    controls.update();
    document.body.classList.remove("flying");
    if (document.pointerLockElement === renderer.domElement) document.exitPointerLock();
  }
  fly.active = on;
  $("flyBtn").classList.toggle("primary", on);
}

function setupFlyControls() {
  const el = renderer.domElement;

  $("flyBtn").addEventListener("click", () => setFlyMode(!fly.active));

  addEventListener("keydown", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if (e.code === "KeyF" && !e.ctrlKey && !e.metaKey) { setFlyMode(!fly.active); e.preventDefault(); return; }
    if (!fly.active) return;
    fly.keys.add(e.code.toLowerCase());
    // Arrows and space scroll the page otherwise, which fights the controls.
    if (e.code.startsWith("Arrow") || e.code === "Space") e.preventDefault();
  });
  addEventListener("keyup", (e) => fly.keys.delete(e.code.toLowerCase()));
  // A lost focus with keys held would leave the camera drifting forever.
  addEventListener("blur", () => fly.keys.clear());

  addEventListener("pointerlockchange", () => {
    if (fly.active && document.pointerLockElement !== el) setFlyMode(false);
  });

  addEventListener("mousemove", (e) => {
    if (!fly.active || document.pointerLockElement !== el) return;
    fly.yaw -= e.movementX * FLY_LOOK_SENS;
    fly.pitch = THREE.MathUtils.clamp(
      fly.pitch - e.movementY * FLY_LOOK_SENS, -FLY_PITCH_LIMIT, FLY_PITCH_LIMIT);
  });

  // In fly mode the wheel is a throttle, as in Unity's scene view — dollying
  // would just reintroduce the inconsistency this mode exists to remove.
  el.addEventListener("wheel", (e) => {
    if (!fly.active) return;
    e.preventDefault();
    fly.speedScale = THREE.MathUtils.clamp(
      fly.speedScale * (e.deltaY < 0 ? 1.15 : 1 / 1.15), 0.05, 20);
  }, { passive: false });

  // Re-entering the lock after an incidental click keeps flight continuous.
  el.addEventListener("mousedown", () => {
    if (fly.active && document.pointerLockElement !== el) el.requestPointerLock?.();
  });
}

function updateFly() {
  const now = performance.now();
  const dt = Math.min(0.1, (now - fly.lastTime) / 1000) || 0;
  fly.lastTime = now;
  if (!fly.active || dt <= 0) return;

  camera.quaternion.setFromEuler(new THREE.Euler(fly.pitch, fly.yaw, 0, "YXZ"));

  const k = fly.keys;
  const fwd = (k.has("keyw") || k.has("arrowup") ? 1 : 0) - (k.has("keys") || k.has("arrowdown") ? 1 : 0);
  const strafe = (k.has("keyd") || k.has("arrowright") ? 1 : 0) - (k.has("keya") || k.has("arrowleft") ? 1 : 0);
  const rise = (k.has("space") ? 1 : 0) - (k.has("keyc") || k.has("controlleft") ? 1 : 0);

  const wish = new THREE.Vector3();
  if (fwd || strafe) {
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    const right = new THREE.Vector3().crossVectors(dir, camera.up).normalize();
    wish.addScaledVector(dir, fwd).addScaledVector(right, strafe);
  }
  wish.y += rise;
  if (wish.lengthSq() > 0) wish.normalize().multiplyScalar(flySpeedNow());

  // Exponential approach to the wished velocity: accelerates and coasts to a
  // stop smoothly instead of starting and stopping on a frame boundary.
  const a = 1 - Math.exp(-FLY_DAMPING * dt);
  fly.vel.lerp(wish, a);
  camera.position.addScaledVector(fly.vel, dt);

  // Ground collision, against the *displayed* surface so it tracks the
  // vertical-exaggeration slider and any simulated deformation.
  const ground = heightAtWorld(camera.position.x, camera.position.z);
  if (ground !== null && camera.position.y < ground + FLY_MIN_AGL) {
    camera.position.y = ground + FLY_MIN_AGL;
    if (fly.vel.y < 0) fly.vel.y = 0;
  }

  const agl = Math.max(0, camera.position.y - (ground ?? 0));
  $("flySpeedRead").textContent =
    `${(flySpeedNow() * 3.6).toFixed(0)} km/h · ${agl < 1000 ? agl.toFixed(0) + " m" : (agl / 1000).toFixed(1) + " km"} AGL`;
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
    // Under pointer lock the cursor is parked and clientX/Y never change, so
    // aim from the reticle at screen centre — that is where the user is
    // actually pointing in fly mode.
    const ndc = fly.active
      ? new THREE.Vector2(0, 0)
      : new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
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
  $("riskBtn").onclick = () => { triggerFromRiskModel(Number($("horizon").value)); };
  $("horizon").addEventListener("change", async () => {
    const h = Number($("horizon").value);
    if (!h) { $("horizonInfo").textContent = ""; return; }
    $("horizonInfo").textContent = "checking forecast…";
    const fan = await fetchHazardFan();
    const { scale, info } = horizonScale(fan, h);
    $("horizonInfo").textContent = fan
      ? `magnitude ×${scale.toFixed(2)} vs. now${info}`
      : "no corridor forecast available — will trigger at 1× (live)";
  });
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
  // Single toggle drives both susceptibility layers together: the real
  // per-pixel raster underneath (loadSusceptibilityRaster) and the
  // vectorized segment-wash + hotspot-polygon overlay on top of it
  // (loadSusceptibilityOverlay). Each loads/reports independently -- one
  // layer failing (e.g. a corridor with no processed raster imagery yet)
  // doesn't block the other from showing -- and the status line reports
  // both outcomes by name so a partial failure is diagnosable rather than
  // a single ambiguous "nothing happened".
  $("suscToggle").addEventListener("change", async () => {
    const on = $("suscToggle").checked;
    if (!on) {
      if (susceptMesh) susceptMesh.visible = false;
      if (susceptRasterMesh) susceptRasterMesh.visible = false;
      return;
    }
    status("loading susceptibility overlay…");
    const needWash = susceptLoadState === "unloaded" || susceptLoadState === "unavailable";
    const needRaster = susceptRasterLoadState === "unloaded" || susceptRasterLoadState === "unavailable";
    const [washPainted, rasterInfo] = await Promise.all([
      needWash ? loadSusceptibilityOverlay() : Promise.resolve(null),
      needRaster ? loadSusceptibilityRaster() : Promise.resolve(null),
    ]);
    if (susceptMesh) susceptMesh.visible = true;
    if (susceptRasterMesh) susceptRasterMesh.visible = true;

    const washMsg = susceptLoadState === "not_corridor" ? "hotspot layer: needs &corridor=<code> in the URL (or the full corridor view)"
      : susceptLoadState === "unavailable" ? "hotspot layer failed (see console)"
      : susceptLoadState === "empty" ? "hotspot layer: no data yet"
      : washPainted != null ? `hotspot layer: ${washPainted} cell(s)` : "hotspot layer: cached";
    const rasterMsg = susceptRasterLoadState === "unavailable" ? "raster layer failed (see console)"
      : susceptRasterLoadState === "empty" ? "raster layer: no imagery processed for this AOI yet"
      : rasterInfo != null ? `raster layer: ${rasterInfo.painted} cell(s) from ${rasterInfo.succeeded}/${rasterInfo.attempted} image(s)`
      : "raster layer: cached";
    status(`susceptibility overlay — ${washMsg}; ${rasterMsg}`);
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
  $("resetBtn").onclick = () => {
    const alsoBuildings = pendingBuildingReset;
    resetFlow(alsoBuildings);
    pushStateToGPU();
    marker.visible = false;
    pendingBuildingReset = !alsoBuildings;
    status(alsoBuildings ? "flow reset — buildings restored" : "flow reset — building damage kept for review");
  };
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

  if (infraFeatures.length) {
    // Same 0.15 m "genuinely inundated" floor as the area/volume stats above
    // — a feature only counts as hit once real flow has reached one of its
    // real ingested cells, not on a stray near-zero residual.
    const hitNames = [];
    for (const f of infraFeatures) {
      if (f.cells.some((k) => d[k] >= 0.15)) hitNames.push(f.name);
    }
    setStat("stInfra", `${hitNames.length} / ${infraFeatures.length}`);
    const el = $("stInfraList");
    if (el) el.textContent = hitNames.length ? hitNames.slice(0, 6).join(", ") + (hitNames.length > 6 ? "…" : "") : "—";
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
      // peak intensities aren't missed in the damage classification — and so
      // structures stop obstructing near when they actually fail. Kept on a
      // step count rather than every step: warm is capped at 1800 s (7200
      // steps), and this path runs on the startup critical path.
      if (++step % DAMAGE_SAMPLE_STEPS === 0) assessBuildingDamage();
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
  seedH();   // so out-of-window reads (curvature stencil) see real standing ground

  initScene();

  // Imagery, best available first: the LOD quadtree is the only path that can
  // show native-resolution imagery over a 60 km corridor without loading a
  // gigapixel drape, so it wins whenever it has been baked.
  // meta only advertises the pyramid; the node index is a separate cacheable
  // document so it never sits on the startup critical path.
  let pyramid = null;
  if (meta.imagery_pyramid?.manifest_url) {
    try {
      loadMsg("Loading LOD drape index…");
      const r = await fetch(`${API}${meta.imagery_pyramid.manifest_url}`);
      if (!r.ok) throw new Error(r.statusText);
      const m = await r.json();
      if (m.nodes?.length) pyramid = m;
    } catch (err) {
      console.warn("pyramid manifest unavailable, falling back to flat drape:", err);
    }
  }
  let texture = null;
  let imageryLabel = "hypsometric tint";
  if (!pyramid && meta.imagery) {
    try {
      texture = await buildBakedTexture(meta.imagery);
      imageryLabel = `baked drape ${meta.imagery.resolution_m.toFixed(2)} m/px (z${meta.imagery.zoom})`;
    } catch (err) {
      console.warn("baked drape failed, falling back to browser tile stitch:", err);
    }
  }
  if (!pyramid && !texture) {
    try {
      texture = await buildSatelliteTexture();
      imageryLabel = "live tiles";
    } catch (err) {
      console.warn("satellite texture failed, using hypsometric fallback:", err);
      texture = buildFallbackTexture();
    }
  }
  buildDeformTexture();
  if (pyramid) {
    loadMsg("Building LOD drape…");
    buildTerrainQuadtree(pyramid);
    const finest = pyramid.levels[pyramid.levels.length - 1];
    imageryLabel = `LOD drape L0–L${lod.maxLevel} to ${finest.resolution_m.toFixed(2)} m/px`;
  } else {
    buildTerrainMesh(texture);
  }
  buildFlowMesh();
  setupPicking();
  setupFlyControls();
  setupUI();
  selectScenario("landslide");

  $("loadOverlay").style.opacity = "0";
  setTimeout(() => $("loadOverlay").remove(), 700);
  const srcLabel = meta.dem_source === "hma_8m" ? "HMA 8 m DEM" : "GLO-30 DEM";
  const readyMsg = `terrain ready — ${W}×${H} @ ${cell.toFixed(0)} m/cell (${srcLabel}), ` +
    `imagery ${imageryLabel}, physics ${sw2}×${sh2}` +
    (meta.lake_seed ? " · lake seed loaded" : "");
  status(readyMsg);

  // Debug handle. This file is an ES module, so nothing inside it is reachable
  // from the console or from a headless CDP session; without this, verifying
  // the LOD means driving OrbitControls blind with synthetic wheel events and
  // hoping the camera lands somewhere useful.
  window.__terrain3d = {
    THREE, lod, meta, camera, controls, terrainGroup, renderer, sim, fly,
    bedHeightAt, updateLodCut, heightAtWorld, updateFly, setFlyMode,
    get flying() { return fly.active; },
    get extent() { return { x: extentX, z: extentZ, minElev }; },
    // Place the eye at a slant range `dist` above the point (u, v) of the
    // terrain rectangle, looking down at it. u/v are 0..1, v from the north.
    look(u, v, dist, pitch = 0.85) {
      const sx = -extentX / 2 + u * extentX;
      const sz = -extentZ / 2 + v * extentZ;
      const sy = bedHeightAt(sx, sz) * terrainGroup.scale.y;
      controls.target.set(sx, sy, sz);
      camera.position.set(sx, sy + dist * pitch, sz + dist * Math.sqrt(Math.max(0, 1 - pitch * pitch)));
      camera.updateProjectionMatrix();
      controls.update();
      updateLodCut();
      return { sx, sy, sz, dist };
    },
    stats() {
      const byLevel = {};
      for (const k of lod.meshes.keys()) {
        const l = k.split("/")[0];
        byLevel[l] = (byLevel[l] || 0) + 1;
      }
      return {
        drawn: lod.meshes.size, resident: lod.textures.size,
        geometries: lod.geometries.size, inflight: lod.loading.size + lod.queue.length,
        byLevel, calls: renderer.info.render.calls, tris: renderer.info.render.triangles,
      };
    },
  };

  loadMsg("Loading buildings…");
  const bld = await loadBuildings().catch(() => 0);
  if (bld && bld.n) {
    const how = bld.resolved
      ? `obstructing flow at ${sim.cell.toFixed(0)} m cells`
      : `as sub-grid drag (${sim.cell.toFixed(0)} m cells can't resolve them)`;
    status(`${readyMsg} · ${bld.n} buildings (${bld.sourceName}) — ${how}`);
  }

  // Fire-and-forget: infrastructure impact tracking is a stats-panel extra,
  // not load-critical, and corridor-only anyway (no-op resolves to 0 for a
  // single AOI/lake). The susceptibility overlay is deliberately NOT
  // preloaded here — it's built lazily on first checkbox toggle-on since
  // most sessions never open it (see loadSusceptibilityOverlay).
  loadInfrastructure().catch(() => 0);

  await autoTrigger();

  let nanGuard = 0;
  renderer.setAnimationLoop(() => {
    if (fly.active) updateFly(); else controls.update();
    // Re-cut the drape a few times a second rather than every frame: the
    // traversal is cheap but not free, and the camera cannot outrun it.
    // Flight moves the camera far faster than orbiting, so cut more often
    // while flying or the drape visibly lags behind the view.
    if (lod.on && ++lod.tick % (fly.active ? 2 : 6) === 0) updateLodCut();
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
      // Damage sampling — and the obstruction feedback it drives — runs every
      // frame, not on the throttled stats tick. At 20-30 m/s a front covers
      // 150-900 m between stats ticks, so a structure that had already failed
      // went on walling the flow off for most of that distance. Skipped
      // outright when nothing is mobile, so an idle scene costs nothing.
      if (sim.bi1 >= sim.bi0) assessBuildingDamage();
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
