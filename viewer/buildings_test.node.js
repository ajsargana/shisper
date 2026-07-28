// Built-environment validation harness: evals the REAL solver chunk plus the
// REAL footprint/obstruction helpers out of terrain3d.js (no THREE, no DOM),
// then checks what buildings actually do to the flow — including what happens
// to a structure's obstruction once it is destroyed.
// Run with: node buildings_test.node.js
const fs = require("fs");
const src = fs.readFileSync(require("path").join(__dirname, "terrain3d.js"), "utf8");

function slice(from, to, label) {
  const a = src.indexOf(from);
  const b = a < 0 ? -1 : src.indexOf(to, a + from.length);
  if (a < 0 || b < 0) throw new Error(`markers not found: ${label}`);
  return src.slice(a, b);
}

// Solver core (through releaseSlab) + the building rasterisation helpers.
const solver = slice("const G = 9.81", "// Flood-fills", "solver");
const bld = slice("const FOOTPRINT_MAX_CELLS", "function groundY", "buildings");
// BUILDING_RESOLVE_CELL_M / BUILDING_SOLID_COVERAGE / BUILT_DRAG_K already sit
// inside the solver slice (they precede the "// Flood-fills" marker).

const prelude = `
  const window = { API_BASE_URL: "", DEFAULT_AOI_CODE: "x" };
  const API = "";
  const location = { search: "" };
  const document = { getElementById: () => ({ textContent: "", value: 0 }) };
  function applyFriction() {}
  function updateStats() {}
  const buildings = [];
  const cellOwners = new Map();
  const RUBBLE_DRAG_FACTOR = 0.35;
  let buildingsMesh = null;
  let extentX = 0, extentZ = 0;
`;
const fn = new Function(prelude + solver + bld + `
  return { sim, allocSim, simStep, seedH, buildings, cellOwners,
           footprintCoverage, obsAt, bfracAt, rasterizeBuildings,
           setExtent: (x, z) => { extentX = x; extentZ = z; },
           setScenario: (s) => { scenario = s; },
           BUILDING_RESOLVE_CELL_M, BUILDING_SOLID_COVERAGE, RUBBLE_DRAG_FACTOR };
`);
const P = fn();
const { sim, allocSim, simStep, seedH, buildings, footprintCoverage,
        obsAt, rasterizeBuildings } = P;

let fails = 0;
function check(label, cond, detail) {
  console.log(`  ${cond ? "PASS" : "FAIL"}  ${label}${detail ? `  [${detail}]` : ""}`);
  if (!cond) fails++;
}

const W = 200, H = 120, CELL = 8;   // 8 m — the resolved regime
const EXT_X = (W - 1) * CELL, EXT_Z = (H - 1) * CELL;
const rampBed = (i) => i < 120 ? (120 - i) * CELL * Math.tan(32 * Math.PI / 180) : 0;

function setup() {
  allocSim(W, H, CELL);
  P.setExtent(EXT_X, EXT_Z);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) sim.bed[j * W + i] = rampBed(i);
  sim.bed0.set(sim.bed);
  sim.muScheid = Infinity; sim.vmax = 0; sim.dmax = 0; sim.t = 0;
  buildings.length = 0;
}

// Sim node (i,j) -> world (x,z), the inverse of what footprintCoverage does.
const wx = (i) => -EXT_X / 2 + (i / (W - 1)) * EXT_X;
const wz = (j) => EXT_Z / 2 - (j / (H - 1)) * EXT_Z;

// A rectangular building spanning sim cells [i0..i1] x [j0..j1].
function addBuilding(i0, i1, j0, j1, hgt) {
  const pts = [
    [wx(i0 - 0.5), wz(j0 - 0.5)], [wx(i1 + 0.5), wz(j0 - 0.5)],
    [wx(i1 + 0.5), wz(j1 + 0.5)], [wx(i0 - 0.5), wz(j1 + 0.5)],
  ];
  const cells = footprintCoverage(pts);
  buildings.push({ cells, hgt, rubbleH: Math.max(1.2, hgt * 0.14),
                   maxI: 0, maxD: 0, state: 0, collapsed: false });
  return buildings[buildings.length - 1];
}

// What assessBuildingDamage() does on collapse, without the THREE geometry.
function collapse(b) {
  b.collapsed = true;
  for (const c of b.cells) {
    if (sim.obsOn) sim.obs[c.k] = obsAt(c.k);
    if (sim.dragOn) sim.bfrac[c.k] = P.bfracAt(c.k);
  }
}

function releaseBlock(i0, i1, j0, j1, depth) {
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
    const k = j * W + i;
    sim.d[k] = depth; sim.ero[k] = -depth;
  }
  sim.bi0 = i0; sim.bi1 = i1; sim.bj0 = j0; sim.bj1 = j1;
}

function run(seconds) { for (let t = 0; t < seconds; t += 0.25) simStep(0.25); }

function volPast(i0, j0, j1) {
  let v = 0;
  for (let j = j0; j <= j1; j++) for (let i = i0; i < W; i++) v += sim.d[j * W + i];
  return v * sim.area;
}

console.log("== B1: footprint rasterisation ==");
setup();
const b1 = addBuilding(60, 63, 50, 53, 12);
const covered = b1.cells.filter((c) => c.cov >= P.BUILDING_SOLID_COVERAGE).length;
check("footprint covers its 4x4 cells", covered === 16, `${covered} cells at cov>=0.5, ${b1.cells.length} touched`);
check("spans >1 cell (centroid-only sampling would have used 1)", b1.cells.length > 1);

console.log("== B2: regime selection by cell size ==");
setup();
addBuilding(60, 63, 50, 53, 12);
let resolved = rasterizeBuildings();
check("8 m cells -> resolved as obstruction", resolved === true && sim.obsOn && !sim.dragOn);
check("obs carries the building height", Math.abs(sim.obs[51 * W + 61] - 12) < 1e-6, `obs=${sim.obs[51 * W + 61]}`);

allocSim(W, H, 81);            // corridor-scale cells
P.setExtent(EXT_X, EXT_Z);
resolved = rasterizeBuildings();
check("81 m cells -> sub-grid drag, no obstruction", resolved === false && sim.dragOn && !sim.obsOn);
check("obs left flat in the drag regime", sim.obs.every((v) => v === 0));

console.log("== B3: a STANDING building blocks; a DESTROYED one does not ==");
// Full-width so the only way past is over the top, not around the ends —
// otherwise flanking flow re-enters the measurement band and swamps the
// signal this test is trying to isolate.
const WI0 = 100, WI1 = 103, WJ0 = 0, WJ1 = H - 1;

function wallRun(mode) {
  setup();
  P.setScenario("mudflow");
  sim.mu = 0.14; sim.xi = 300; sim.Es = 0; sim.hmin = 0.03; sim.erosionOn = false;
  if (mode !== "none") {
    const b = addBuilding(WI0, WI1, WJ0, WJ1, 12);
    rasterizeBuildings();
    if (mode === "destroyed") collapse(b);
  }
  seedH();
  releaseBlock(40, 55, 55, 65, 6);
  run(300);
  let peakAtWall = 0;
  for (let j = 0; j < H; j++) peakAtWall = Math.max(peakAtWall, sim.d[j * W + WI0 - 1]);
  return { past: volPast(WI1 + 2, 40, 80), obs: sim.obs[60 * W + WI0 + 1], peakAtWall };
}

// Three-way: open ground vs a standing structure vs the same one destroyed.
// The meaningful question is not "does anything get past" — a 12 m building is
// overtopped by a surge this size, which is correct — but where "destroyed"
// falls between bare ground and an intact structure.
const none = wallRun("none");
const standing = wallRun("standing");
const destroyed = wallRun("destroyed");
console.log(`  obstruction height: standing ${standing.obs.toFixed(2)} m -> destroyed ${destroyed.obs.toFixed(2)} m (rubble)`);
console.log(`  volume past:  open ground ${(none.past / 1e3).toFixed(1)}k | standing ${(standing.past / 1e3).toFixed(1)}k | destroyed ${(destroyed.past / 1e3).toFixed(1)}k m3`);
console.log(`  ponded depth just upstream: open ${none.peakAtWall.toFixed(1)} m | standing ${standing.peakAtWall.toFixed(1)} m | destroyed ${destroyed.peakAtWall.toFixed(1)} m`);
check("destroyed drops to rubble height, not zero and not unchanged",
  destroyed.obs > 0 && destroyed.obs < standing.obs * 0.2, `${destroyed.obs.toFixed(2)} m of rubble vs ${standing.obs.toFixed(2)} m standing`);
check("ordering: open ground > destroyed > standing",
  none.past > destroyed.past && destroyed.past > standing.past);
check("destroyed behaves much more like open ground than like a standing building",
  (none.past - destroyed.past) < (destroyed.past - standing.past),
  `gap to open ${((none.past - destroyed.past) / 1e3).toFixed(1)}k vs gap to standing ${((destroyed.past - standing.past) / 1e3).toFixed(1)}k m3`);
check("a standing building still ponds material upstream of itself",
  standing.peakAtWall > none.peakAtWall * 1.3,
  `${standing.peakAtWall.toFixed(1)} m vs ${none.peakAtWall.toFixed(1)} m on open ground`);

console.log("== B4: collapse mid-run actually releases the blockage ==");
setup();
P.setScenario("mudflow");
sim.mu = 0.14; sim.xi = 300; sim.Es = 0; sim.hmin = 0.03; sim.erosionOn = false;
const bMid = addBuilding(WI0, WI1, WJ0, WJ1, 12);
rasterizeBuildings();
seedH();
releaseBlock(40, 55, 55, 65, 6);
run(150);
const beforeCollapse = volPast(WI1 + 2, 40, 80);
collapse(bMid);
run(150);
const afterCollapse = volPast(WI1 + 2, 40, 80);
console.log(`  past the wall: ${(beforeCollapse / 1e3).toFixed(1)}k m3 at t=150 s -> ${(afterCollapse / 1e3).toFixed(1)}k m3 at t=300 s`);
check("blocked material is released once the structure fails", afterCollapse > beforeCollapse + 1e3);

console.log("== B5: overlapping structures — one falls, the other still stands ==");
setup();
const tall = addBuilding(60, 63, 50, 53, 20);
const short_ = addBuilding(62, 65, 50, 53, 9);
rasterizeBuildings();
const kShared = 51 * W + 62;
check("shared cell takes the taller structure", Math.abs(sim.obs[kShared] - 20) < 1e-6, `obs=${sim.obs[kShared]}`);
collapse(tall);
check("tall one falls -> shared cell falls back to the shorter STANDING one",
  Math.abs(sim.obs[kShared] - 9) < 1e-6, `obs=${sim.obs[kShared].toFixed(2)} (expected 9)`);
collapse(short_);
check("both down -> cell is rubble only",
  Math.abs(sim.obs[kShared] - Math.max(1.2, 20 * 0.14)) < 1e-6, `obs=${sim.obs[kShared].toFixed(2)}`);

console.log("== B6: mass conservation with obstructions present ==");
setup();
P.setScenario("mudflow");
sim.mu = 0.14; sim.xi = 300; sim.Es = 0; sim.hmin = 0.03; sim.erosionOn = false;
addBuilding(WI0, WI1, WJ0, WJ1, 12);
rasterizeBuildings();
seedH();
releaseBlock(40, 55, 55, 65, 6);
run(300);
let dSum = 0, eSum = 0;
for (let k = 0; k < W * H; k++) { dSum += sim.d[k]; eSum += sim.ero[k]; }
const err = (dSum + eSum) * sim.area;
check("mass error negligible", Math.abs(err) < 1, `${err.toExponential(2)} m3 of ${(dSum * sim.area / 1e3).toFixed(0)}k m3 mobile`);

console.log(fails === 0 ? "\nALL PASS" : `\n${fails} FAILURE(S)`);
process.exit(fails === 0 ? 0 : 1);
