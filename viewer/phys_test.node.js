// Physics validation harness: evals the REAL solver code out of terrain3d.js
// (from "const G" through releaseSlab) with DOM bits stubbed, then runs
// controlled synthetic-terrain experiments. Run with: node phys_test.node.js
// Expected: massErr ~0, H/L within the Scheidegger band (0.4-0.6 for these
// volumes), peak speeds ~20-30 m/s (Voellmy terminal), maxSpd(end) ≈ 0.
const fs = require("fs");
const src = fs.readFileSync(require("path").join(__dirname, "terrain3d.js"), "utf8");

const start = src.indexOf("const G = 9.81");
const end = src.indexOf("// Flood-fills");
if (start < 0 || end < 0) throw new Error("markers not found");
let chunk = src.slice(start, end);
// stop before identifyLake; make sure chunk ends after releaseSlab
if (!chunk.includes("function releaseSlab")) throw new Error("releaseSlab missing");

// Stubs for the DOM-facing bits the chunk references.
const prelude = `
  const window = { API_BASE_URL: "", DEFAULT_AOI_CODE: "x" };
  const API = "";
  const location = { search: "" };
  const document = { getElementById: () => ({ textContent: "", value: 0 }) };
  function applyFriction() {}
  function updateStats() {}
`;
const fn = new Function(prelude + chunk + `
  return { sim, allocSim, resetFlow: null, simStep, coreStep, releaseSlab, growActive,
           seedH, setScenario: (s) => { scenario = s; }, SCENARIOS };
`);
const P = fn();
const { sim, allocSim, simStep, releaseSlab, seedH, SCENARIOS } = P;

function setup(w, h, cell, bedFn) {
  allocSim(w, h, cell);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) sim.bed[j * w + i] = bedFn(i, j);
  sim.bed0.set(sim.bed);
  sim.H.set(sim.bed);
  sim.muScheid = Infinity; sim.vmax = 0; sim.dmax = 0; sim.t = 0;
}

function stats(label) {
  const { w, h, d, ero, spd, area, cell } = sim;
  let dSum = 0, eSum = 0, maxSpd = 0, maxD = 0;
  let far = 0, lowE = Infinity, peakDepthI = -1;
  const src_ = sim.lastSource;
  for (let k = 0; k < w * h; k++) {
    dSum += d[k]; eSum += ero[k];
    if (spd[k] > maxSpd) maxSpd = spd[k];
    if (d[k] > maxD) { maxD = d[k]; peakDepthI = k % w; }
    if (d[k] > 0.15) {
      const i = k % w, j = (k / w) | 0;
      const se = sim.bed[k] + ero[k];
      if (se < lowE) lowE = se;
      if (src_) {
        const dist = Math.hypot(i - src_.i, j - src_.j) * cell;
        if (dist > far) far = dist;
      }
    }
  }
  const drop = src_ ? sim.bed0[src_.j * w + src_.i] - lowE : 0;
  console.log(`${label}: mobile=${(dSum * area / 1e3).toFixed(0)}k m3  massErr=${((dSum + eSum) * area).toExponential(2)} m3  runout=${far.toFixed(0)} m  H=${drop.toFixed(0)} m  H/L=${far > 0 ? (drop / far).toFixed(3) : "-"}  maxSpd(end)=${maxSpd.toFixed(2)}  maxD=${maxD.toFixed(1)} m  toe_i=${peakDepthI}`);
  return { far, drop, maxSpd, dSum, eSum };
}

function run(seconds) {
  let peak = 0;
  for (let t = 0; t < seconds; t += 0.25) { simStep(0.25); if (sim.vmax > peak) peak = sim.vmax; }
  return peak;
}

const W = 300, H = 120, CELL = 20;
// Terrain: 30° slope for i<100 (descending eastward), then flat valley floor.
const rampBed = (i) => i < 100 ? (100 - i) * CELL * Math.tan(30 * Math.PI / 180) : 0;

console.log("== T1: rain-triggered debris slide (mu 0.39, xi 450), 1e5 m3 on 30-deg slope ==");
P.setScenario("landslide");
setup(W, H, CELL, rampBed);
sim.mu = 0.39; sim.xi = 450; sim.Es = 0.003; sim.hmin = 0.05; sim.erosionOn = true;
releaseSlab(60, 60, 1e5);
let pk = run(600);
console.log("  peak face speed during run:", pk.toFixed(1), "m/s");
stats("  T1 final");

console.log("== T2: saturated mudflow (mu 0.14, xi 300), same release ==");
P.setScenario("mudflow");
setup(W, H, CELL, rampBed);
sim.mu = 0.14; sim.xi = 300; sim.Es = 0.005; sim.hmin = 0.03; sim.erosionOn = true;
releaseSlab(60, 60, 1e5);
pk = run(600);
console.log("  peak face speed during run:", pk.toFixed(1), "m/s");
stats("  T2 final");

console.log("== T3: momentum run-up — 30-deg slope into 10-deg COUNTER-slope at i=100 ==");
const vBed = (i) => i < 100 ? (100 - i) * CELL * Math.tan(30 * Math.PI / 180)
                            : (i - 100) * CELL * Math.tan(10 * Math.PI / 180);
P.setScenario("mudflow");
setup(W, H, CELL, vBed);
sim.mu = 0.14; sim.xi = 300; sim.Es = 0; sim.hmin = 0.03; sim.erosionOn = false;
releaseSlab(60, 60, 3e5);
pk = run(600);
// how far up the counter-slope did material get?
let maxI = 0;
for (let k = 0; k < W * H; k++) if (sim.d[k] > 0.15 && k % W > maxI) maxI = k % W;
console.log(`  peak speed ${pk.toFixed(1)} m/s; farthest wet column i=${maxI} (valley bottom at i=100 -> climbed ${Math.max(0, maxI - 100) * CELL} m horizontally, ${(Math.max(0, maxI - 100) * CELL * Math.tan(10 * Math.PI / 180)).toFixed(0)} m vertically up the adverse slope)`);
stats("  T3 final");

console.log("== T4: scar shape sanity — elongation along fall line ==");
setup(W, H, CELL, rampBed);
P.setScenario("landslide");
releaseSlab(60, 60, 1e5);
let iMin = W, iMax = 0, jMin = H, jMax = 0, cellsN = 0, peakT = 0, peakI = -1;
for (let k = 0; k < W * H; k++) if (sim.d[k] > 0.01) {
  const i = k % W, j = (k / W) | 0;
  if (i < iMin) iMin = i; if (i > iMax) iMax = i;
  if (j < jMin) jMin = j; if (j > jMax) jMax = j;
  cellsN++;
  if (sim.d[k] > peakT) { peakT = sim.d[k]; peakI = i; }
}
console.log(`  footprint ${iMax - iMin + 1} cells downslope x ${jMax - jMin + 1} across (aspect ${((iMax - iMin + 1) / (jMax - jMin + 1)).toFixed(2)}), area ${(cellsN * CELL * CELL / 1e4).toFixed(1)} ha, peak thickness ${peakT.toFixed(1)} m at i=${peakI} (release center i=60; head side is i<60 since downslope is +i)`);

console.log("== T5: water (GLOF params) on 2% grade — speed check vs Manning ==");
P.setScenario("glof");
const grade = (i) => (W - i) * CELL * 0.02;
setup(W, H, CELL, grade);
sim.mu = 0.001; sim.xi = 500; sim.Es = 0; sim.hmin = 0.02; sim.erosionOn = false;
// 2 m of water over a 20-cell block upstream
for (let j = 40; j < 80; j++) for (let i = 10; i < 30; i++) {
  const k = j * W + i; sim.d[k] = 2; P.growActive ? null : null; sim.qx[k] = 0;
}
sim.bi0 = 10; sim.bi1 = 30; sim.bj0 = 40; sim.bj1 = 80;
pk = run(120);
console.log(`  peak water speed ${pk.toFixed(1)} m/s (Manning n=0.05, S=0.02, h~1-2 m predicts ~2.8-4.5 m/s; old model would cap-crawl)`);

// --- Built environment ------------------------------------------------------
// sim.obs (resolved structures) and sim.bfrac (sub-grid built fraction) are
// filled from real footprints by rasterizeBuildings() in the viewer; here they
// are set directly to test the solver-side contract they feed.

// Volume that got past column i, inside a j band.
function passed(i0, j0, j1) {
  let v = 0;
  for (let j = j0; j <= j1; j++) for (let i = i0; i < W; i++) v += sim.d[j * W + i];
  return v * sim.area;
}

console.log("== T6: resolved buildings obstruct — 60 m wall across part of the path ==");
const WALL_I = 85, WJ0 = 50, WJ1 = 70;
P.setScenario("mudflow");
setup(W, H, CELL, rampBed);
sim.mu = 0.14; sim.xi = 300; sim.Es = 0; sim.hmin = 0.03; sim.erosionOn = false;
releaseSlab(60, 60, 3e5);
run(400);
const openBehind = passed(WALL_I + 2, WJ0 + 2, WJ1 - 2);
const openFlank = passed(WALL_I + 2, WJ1 + 3, WJ1 + 20);

setup(W, H, CELL, rampBed);
sim.mu = 0.14; sim.xi = 300; sim.Es = 0; sim.hmin = 0.03; sim.erosionOn = false;
for (let j = WJ0; j <= WJ1; j++) { sim.obs[j * W + WALL_I] = 60; sim.obs[j * W + WALL_I + 1] = 60; }
sim.obsOn = true;
seedH();
releaseSlab(60, 60, 3e5);
run(400);
const wallBehind = passed(WALL_I + 2, WJ0 + 2, WJ1 - 2);
const wallFlank = passed(WALL_I + 2, WJ1 + 3, WJ1 + 20);
const onWall = (() => { let v = 0; for (let j = WJ0; j <= WJ1; j++) v += sim.d[j * W + WALL_I]; return v; })();
console.log(`  behind wall: ${(openBehind / 1e3).toFixed(0)}k -> ${(wallBehind / 1e3).toFixed(0)}k m3 (${(100 * (1 - wallBehind / openBehind)).toFixed(0)}% blocked)`);
console.log(`  past the wall's flank: ${(openFlank / 1e3).toFixed(1)}k -> ${(wallFlank / 1e3).toFixed(1)}k m3 (diverted around, not through)`);
console.log(`  depth standing on the wall cells: ${onWall.toFixed(2)} m (should be ~0 — it is not a reservoir)`);
stats("  T6 final");

console.log("== T7: sub-grid building drag — bfrac band on the runout path ==");
P.setScenario("mudflow");
setup(W, H, CELL, rampBed);
sim.mu = 0.14; sim.xi = 300; sim.Es = 0; sim.hmin = 0.03; sim.erosionOn = false;
sim.dragOn = false;
releaseSlab(60, 60, 3e5);
run(600);
const bareRun = stats("  T7 bare ground");

setup(W, H, CELL, rampBed);
sim.mu = 0.14; sim.xi = 300; sim.Es = 0; sim.hmin = 0.03; sim.erosionOn = false;
// 40% of every cell built-up from the slope break onward (a valley-floor town)
for (let j = 0; j < H; j++) for (let i = 95; i < W; i++) sim.bfrac[j * W + i] = 0.4;
sim.dragOn = true;
seedH();
releaseSlab(60, 60, 3e5);
run(600);
const builtRun = stats("  T7 through town");
// Peak speed is not a useful comparison here: it occurs on the slope above
// i=95, outside the built band, so it is identical in both runs by construction.
console.log(`  runout ${bareRun.far.toFixed(0)} -> ${builtRun.far.toFixed(0)} m (${(100 * (1 - builtRun.far / bareRun.far)).toFixed(0)}% shorter), H/L ${bareRun.drop / bareRun.far > 0 ? (bareRun.drop / bareRun.far).toFixed(3) : "-"} -> ${(builtRun.drop / builtRun.far).toFixed(3)}`);
console.log(`  xi cut to 1/(1+8*0.4) = 1/4.2 in the built band. Modest by design: Voellmy drag is`);
console.log(`  u^2/(xi*h), so it acts on fast flow, while the distal tail is governed by Coulomb mu.`);
