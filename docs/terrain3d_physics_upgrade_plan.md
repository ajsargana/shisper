# terrain3d physics upgrade plan — realistic landslide initiation, motion, and friction

> **Status (2026-07-16): implemented** in `viewer/terrain3d.js` + `terrain3d.html`.
> One deviation from the plan: the pure local-inertial scheme stalled surges at slope
> breaks (momentum is per-face and new front faces started from rest), so an upwind
> convective term u·∂q/∂x was added to the face update — validated on synthetic slopes
> (peak speeds ≈ Voellmy terminal, H/L inside the Scheidegger band, runup on adverse
> slopes, mass conserved to <1 m³ per 10⁵). Deferred: Phase-4 deposit freezing and
> diagonal faces (not yet needed). Validation harness: `node viewer/phys_test.node.js`
> (evals the solver chunk straight out of terrain3d.js, so it always tests live code).

Target: `viewer/terrain3d.js` (the depth-averaged solver, ~lines 40–350) plus its UI panel in
`viewer/terrain3d.html`. No backend changes required. All numbers below are from the July 2026
literature research (Sonnet agent report; key sources cited inline).

## Diagnosis of the current model

1. **"Deep well" initiation** — `releaseSlab()` excavates a radially symmetric cos²-weighted
   crater at the click point. Real landslide source zones are elongated **along the fall line**
   (teardrop/pear shape), fail along a **slope-parallel** rupture surface (thickness measured
   normal to the slope, not vertically), have a sharp **headscarp** at the top and a thin toe.
   RAMMS/DAN3D/r.avaflow all define release as a slope-normal thickness field over a polygon —
   never a pit.
2. **Gradient-chasing motion** — `simStep()` recomputes flow direction every step from the
   instantaneous head gradient. No momentum is carried, so the flow: cannot run up adverse
   slopes, never superelevates in channel bends, never overtops low ridges, and pools instantly
   at every slope break. Path selection looks "too smart" and diffusive.
3. **Single friction slider** — one `tanPhi` with arbitrary defaults (14°/6°), plus ad-hoc
   `cVisc/cTurb` drag and a hard 30 m/s pipe cap. No material basis, no wet/dry distinction,
   no volume-dependent mobility (large slides are empirically *more* mobile — Scheidegger 1973).

## Phase 1 — Realistic release scar (fixes the "well"; independent, highest visual payoff)

Rewrite `releaseSlab(ci, cj, volume)`:

- **Orientation**: compute the local downslope unit vector from `bed0` over a ~3-cell stencil
  at the click point (average gradient, not single-cell, to resist DEM noise).
- **Footprint**: ellipse with long axis along the fall line, aspect ratio ~2.5:1
  (length:width). Footprint area from inverting the volume–area scaling **V = ε·A^γ**
  (Larsen et al. 2010, *Nature Geoscience*): soil/shallow preset ε=0.146, γ=1.332; rock/deep
  preset ε=0.15, γ=1.45. So A = (V/ε)^(1/γ), then semi-axes from A and the aspect ratio.
- **Thickness field** (slope-normal, converted to vertical by dividing by cos(slope)):
  longitudinal profile skewed toward the head — max depth at ~65% of the way upslope,
  tapering to ~0 at the toe; transverse parabolic taper; **sharp headscarp**: at the upslope
  edge, depth falls from ~60% of max to 0 within one cell. Numerically renormalize weights so
  the excavated volume is exact (keep the existing `sumW` pattern).
- **Depth sanity caps**: soil/shallow scenarios mean depth ~1–3 m (95th percentile of global
  shallow slides ≈ 3 m); rock-avalanche scenarios may go tens of m at 10⁶–10⁷ m³.
- **Mass conservation unchanged**: same `ero[idx] -= t; d[idx] += t` pattern — surface is
  momentarily unchanged, scar revealed as the mass leaves.
- **Coherent-block start (DAN3D-FLEX-style)**: seed the new momentum field (Phase 2) with a
  small initial downslope velocity (~2 m/s) over the release footprint so the mass departs as
  a slab sliding downhill, not an isotropic splash.

## Phase 2 — Momentum-carrying solver (local-inertial scheme; fixes path realism)

Replace the four one-directional outflow arrays (`qN/qS/qE/qW`) with **two signed face-flux
arrays** `qX` (face between i,i+1) and `qY` (face between j,j+1) — the staggered-grid
**local-inertial scheme** of Bates, Horritt & Fewtrell (2010, *J. Hydrology*) with the
de Almeida et al. (2012, *WRR*) θ-weighting, which is the production-proven real-time raster
momentum scheme (national-scale flood models; precedent for gravity currents with basal
friction in VolcFlow-style lava/avalanche work). Per face, per substep:

```
h_f   = max(H_up, H_dn) - max(z_up, z_dn)          // effective flow depth at face (z = bed+ero)
S     = (H_dn - H_up) / cell                        // water/mass surface slope
u     = q / max(h_f, hmin)                          // face velocity
// Coulomb yield reduces the driving slope (material stays put below it):
Sdrive = sign(S) * max(0, |S| - μ_eff * χ)          // χ = curvature/normal-stress factor, Phase 4
// turbulent Voellmy drag treated implicitly (unconditionally stable):
q_new = (θ*q + g * h_f * dt * Sdrive) / (1 + g * dt * |u| / (ξ * max(h_f, hmin)))
```

- θ ≈ 0.8 damps the near-arrest oscillation ("chatter") that plagues explicit schemes.
- **Hard Coulomb arrest**: if `|S| ≤ μ_eff·χ` and `|u| < 0.15 m/s`, set the face flux to 0
  (true static equilibrium, per Iverson/George D-Claw practice) — no residual creep.
- Volume update = flux divergence, exactly as now (pass-2 volume clamp `K` kept verbatim).
- **Remove** the 30 m/s `qCap` hack and the `cVisc/cTurb` drag — replaced by the implicit
  Voellmy denominator. Add an **adaptive substep**: `dt = min(0.25, 0.7·cell/(vmax+√(g·hmax)))`
  recomputed from the active window each frame (CFL check: at 20 m cells and 30 m/s this
  allows ~0.5 s, so 0.25 s stays safe, but a 65 m/s Chamoli-scale surge needs the guard).
- `spd[]` for coloring/entrainment becomes `|u|` at the cell (max of adjacent face speeds) —
  render pipeline (`pushStateToGPU`, damage model I = d·v²) unchanged.
- Active-window sweep logic (`bi0..bj1`, grow-only) carries over unchanged; two flux arrays
  instead of four is a small memory win.

## Phase 3 — Voellmy-Salm rheology with material + wetness presets

Replace the single φ slider with **material presets (μ, ξ)** + a **wetness slider r_u**
(pore-pressure ratio). Physics: μ_eff = (1 − r_u) · tan(φ_dry). Calibrated ranges from
RAMMS back-analyses and rock-avalanche compilations:

| Preset | φ_dry | default r_u | → μ_eff | ξ (m/s²) |
|---|---|---|---|---|
| Dry rockslide / talus | 35° | 0.0 | 0.45 | 700 |
| Rain-triggered debris slide | 33° | 0.40 | ~0.30 | 450 |
| Saturated debris flow / mudflow | 30° | 0.75 | ~0.12 | 300 |
| Rock avalanche (>1 Mm³) | 32° | 0.0 + volume weakening | 0.05–0.15 | 700 |
| GLOF water | — | — | 0.001 | 250 (≈ Manning n 0.05) |

- Wetness slider 0 (dry) → 0.8 (near-liquefied); "rain-triggered" default 0.4 (back-analyzed
  r_u ≈ 0.33–0.36 for real rain-triggered failures). This makes the rain link physical: the
  risk-model trigger (`triggerFromRiskModel`) should pass r_u from antecedent-rain state when
  available rather than a fixed preset.
- **Volume-dependent mobility** (Scheidegger 1973): μ_ceiling = 10^(0.62419 − 0.15666·log₁₀V);
  use `μ_eff = min(μ_preset, μ_ceiling)` so 10⁶–10⁷ m³ releases get the empirically long
  runouts a constant-μ model can't produce.
- UI: preset dropdown + r_u slider + live μ/ξ readout replaces `#phi`; keep an "advanced"
  direct-μ override so old demos remain reproducible.

## Phase 4 — Second-order realism (each small, do after 1–3 verified)

- **Earth-pressure coefficient (Savage-Hutter)**: scale the *depth-gradient* part of Sdrive by
  K per cell — K_active (~0.8) where flow diverges, K_passive (~2.5) where it converges.
  Formula K = (2/cos²φ)(1 ∓ √(1−cos²φ/cos²δ)) − 1. Gives real lateral spreading, blunt
  compressive fronts, and levee-like margins.
- **Curvature normal-stress factor** χ = clamp(1 + u²·κ/g, 0.2, 3): κ = bed profile curvature
  along the flow direction (finite differences on `bed+ero`). More friction in gully bottoms
  and bends, less over convex ridge crests — this plus momentum is what makes bend
  superelevation (Δh = k·u²·w/(g·R)) emerge.
- **Entrainment**: replace the ad-hoc rule with McDougall–Hungr velocity·depth growth:
  `dh_ero = E_s · |u| · d · dt`, E_s per material (0.003–0.05 m⁻¹ at our cell sizes), rate
  capped at 0.025 m/s (Illgraben field measurement, Berger/Frank et al. 2015) and by the local
  erodible-depth budget (keep the `ero > -6` style cap, make it a per-preset constant).
- **Deposit freezing**: after a cell passes the Coulomb-arrest test for >5 s of sim time,
  transfer `d` into `bed` (deposit becomes terrain, obstructing later flow → levees/lobes)
  and shrink it out of the active window — realism *and* a perf win on long runs.
- **Thin-tail arrest**: cells with d < ~5 cm arrest unconditionally (depth-dependent yield
  proxy) so deposits end in a sharp edge instead of a smeared tail.
- **(Optional) diagonal faces**: 4-neighbour grids spread diamond-shaped. If grid artifacts
  remain visible after momentum is in, add the two diagonal face-flux pairs with √2 distance
  weighting (~2× flux cost — measure first).

## Phase 5 — Validation & calibration (accuracy gate)

1. **Scheidegger H/L check (automated)**: script releases 10⁴, 10⁵, 10⁶, 10⁷ m³ on a corridor
   slope via `?trigger=&warm=` headless-Chrome runs, measures drop H and runout L from
   `lastSource` → deposit centroid, and asserts H/L lands inside the empirical scatter band of
   log₁₀(H/L) = 0.62419 − 0.15666·log₁₀V.
2. **Attabad 2010 (in-region!)**: ~45 Mm³, runout ~1060 m, ~14 m/s average — Hunza is next
   door to Badsawat/Shisper terrain; replicate on real DEM if a Hunza AOI exists, else on the
   nearest similar slope.
3. **Chamoli 2021** (best-documented reconstruction, Shugar et al. 2021 *Science*): 27 Mm³,
   4300 m drop over 17.6 km, ~65 m/s peak — use as the velocity-scale sanity check (are peak
   speeds the right order of magnitude for a big release on a steep face?).
4. **Qualitative gates**: scar reads as an elongated slope-parallel scoop with headscarp (no
   well); a channel-bend run shows outer-bank superelevation; flow overtops a small ridge when
   fast; deposits form lobes with sharp edges, no infinite thin tail; mudflow (wet) runs
   visibly farther than dry landslide at equal volume.
5. Existing verification pattern: headless Chrome screenshots
   (`--headless=new --screenshot --virtual-time-budget`), aimed at building clusters.

## Order of work & risk

1. Phase 1 (scar) — isolated function rewrite, zero solver risk, immediately kills the "well".
2. Phase 2+3 together — the solver core and rheology are coupled (the Voellmy terms live in
   the flux update). Highest risk; verify GLOF still behaves (water = low-μ limit of the same
   scheme, and it *gains* surge-front realism from momentum).
3. Phase 4 items one at a time, screenshot-verified.
4. Phase 5 runs continuously from Phase 2 onward; final calibration pass at the end.

Perf envelope: same active-window sweep, similar per-cell op count (one sqrt per cell for
|u|, one div per face) — expect ≤1.3× current cost at 512² corridor grid; deposit freezing
claws much of that back on long runs.
