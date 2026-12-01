# Design decisions

Why the code is shaped the way it is. The README covers goals and research;
this file records the choices made while building, and the reasons for them.

## Platform

- **Native app, not web.** We generate one large world at once rather than in
  chunks, and need float32 fields everywhere. That needs more GPU memory and
  longer runs than a browser tab handles well.
- **WebGPU via wgpu-native (v29)**, with Metal underneath on macOS. Compute
  kernels are WGSL. The API matches the web, so kernels stay portable.
- **Dear ImGui (docking branch) through cimgui**, with the GLFW and WebGPU
  backends. The three panels are docked; `imgui.ini` is tracked in git so the
  chosen layout ships with the repo (`ui_backend_dockspace` builds a default
  layout when the file has none). The UI can start, pause and reset long runs and show live progress.
  `ImTextureID` is a `WGPUTextureView`, so render targets are drawn straight
  from GPU memory with `igImage`. There is no readback.
- **Zig 0.17.1 (latest stable, not nightly).** Packages live in the
  project-local `zig-pkg/`, which is git-ignored.
- **macOS arm64 only for now.** `build.zig` panics on other targets.

### Toolchain gotchas found so far

- Zig 0.17: `main(init: std.process.Init)`, `b.addTranslateC`, no `**` array
  repeat (use `@splat`), `std.fmt.bufPrintSentinel` (there is no `bufPrintZ`),
  and `std.math.atan` at comptime needs an `f64` argument.
- `imgui_impl_wgpu.cpp` must be compiled as Objective-C++ **without** ARC.
- cimgui's `docking_inter` commit `2a6a93f` is mislabelled: its generated
  bindings have no docking API. Use `8c41f4d` with imgui `d88f238`.
- cimgui's `"./imgui/imgui.h"` include needs imgui staged as a subdirectory.
  `build.zig` does this with `addWriteFiles().addCopyDirectory`.
- Zig's C translation cannot represent `ImGuiIO`, because it holds a pointer to
  an opaque type. Read what you need from it through small `extern "C"` shims in
  `src/c/ui_backend.cpp` (for example `ui_backend_mouse()`).
- wgpu automatic pipeline layouts drop bindings the entry point doesn't use.
  A bind group must list only the bindings that entry point uses. Pass
  `.none` to `Gpu.bindGroup` for a declared but unused binding number.
- WGSL fails to compile if any function refers to an undeclared global, even
  an unused function. So `icosphere.wgsl` binds only the topology, and scalar
  sampling (`field_bilinear`, `field_bicubic`) lives in `field_sampling.wgsl`
  for shaders that declare `field`.
- Use `std.mem.zeroInit` for every wgpu descriptor struct.
- WGSL: don't use `fwidth` or other derivatives in non-uniform control flow.
  Edge overlays use distances in texels instead.

## Data

- **float32 for all simulation fields.** Height needs about 0.5 m resolution
  over about ±11 km. Erosion and water also accumulate small deltas, which
  breaks with 16-bit storage. Quantise only on export.
- **Flat storage buffers (`array<f32>`, structure-of-arrays) rather than
  textures** for simulation state. A field is one buffer and every kernel
  indexes it the same way. Vector fields are stored as separate component
  buffers.

## Topologies

- Two kinds of world: **flat torus** (Minecraft-style, wrapping) and
  **icosphere**. Kernels are written against the `topo_*` interface and
  compiled once per topology (`plates.zig` `shader(kind, file)`), so the same
  physics runs on both.
- **Torus = chunks.** The torus is a T×T grid of square chunks with halos,
  not one big texture: the same storage, `field_index`, dispatch (z = tile)
  and halo handling as the icosphere's 10 tiles, and chunks are the unit a
  larger world would page. Halo texels need no seam tables: `topo_forward`
  with st outside [0, 1]² lands in the neighbouring chunk, wrapping at the
  world edge.
- **Torus scale.** World units are the torus width. Voronoi weights, warp and
  noise frequency are scaled by √(4π) (torus area 1 vs sphere area 4π) so the
  same settings give similar plates. Noise is periodic: each fBm octave wraps
  its lattice at a whole number of cells, doubling per octave.
- **Plate speeds are physical.** Speeds are drawn in km/Myr (0.15–1° of arc
  per Myr at Earth's radius, times the speed scale) and converted with the
  world's size, so `radius_km`/`width_km` change how fast plates cross the
  world, and the speed layer shows true cm/yr on both.
- **Window IDs.** The main and overview windows are `"…###main_view"` and
  `"…###overview"`: the title changes with the world (Globe/Map, Net/Whole
  world) but the ID — and so the docked layout in imgui.ini, which stores them
  as `[Window][main_view]` — stays put.

### Icosphere layout (`src/topology/icosphere.zig`, `src/shaders/icosphere.wgsl`)

- The 20 icosahedron faces are paired into **10 rhombic tiles**, each stored
  as an n×n grid. Tile corners: c00 (0,0), c10 (1,0), c01 (0,1), c11 (1,1).
  The diagonal s + t = 1 is the edge the two faces share.
  - North tile i: `{N, U_i, U_{i+1}, L_i}`. South tile i:
    `{U_{i+1}, L_i, L_{i+1}, S}`.
  - North pole is +z. Indices: N = 0, upper ring 1–5, lower ring 6–10 (offset
    36°), S = 11.
- **Gnomonic projection.** A point on the flat face is normalised onto the
  sphere: `p = q / |q|`. The inverse finds the face with the largest
  `dot(p, normal)`, projects onto that face's plane, and applies an affine map.
  Area distortion is mild and has no singularities.
- **Halo of 2 texels on every tile side.** Pitch = n + 4. The halo is filled
  *geometrically*: extend the face plane past the edge, normalise onto the
  sphere, inverse-map, and bilinearly sample the owning tile. Neighbouring
  tiles' texel grids don't line up across the 60° seams, so this is
  interpolation, not a copy. Two texels is enough for bicubic stencils.
- **Vectors are stored as 3D tangent vectors**, not as tile-local (s, t)
  vectors. There is no remapping at seams and no per-face rotation. Each texel
  can build a local frame `e_s`, `e_t` with `ico_frame` when a kernel needs
  derivatives in tile space. The extra bandwidth for 3D storage is small next
  to the simplicity.
- **Advection is semi-Lagrangian in 3D.** Trace the departure point on the
  sphere with the midpoint method, inverse-map it to (tile, s, t), then sample.
  This needs no seam handling. Sampling is Catmull-Rom, clamped to the central
  2×2 texels, to limit blur over repeated steps. Bilinear is available as a
  toggle.
- Area check: the frame areas integrate to 4π, verified in tests.

### Viewing

- **Globe view:** a full-screen triangle, with a ray cast per pixel against
  either the unit sphere or the convex 20-face polyhedron ("flat faces" mode).
  The hit point goes through `ico_inverse`, then the field is sampled. There is
  no mesh, so resolution is limited only by the field.
- **Net view:** the 20 triangles unfolded flat, 60 vertices with
  `(pos, st, tile)`. Because (s, t) is affine across a face, interpolating it
  is exact.
- Both views render into offscreen RGBA8 targets shown through ImGui. These
  targets also have CopySrc usage so `--capture DIR` can dump BMPs.
- **Views draw a display buffer, not a simulation field.** Each simulation
  colours its state into a packed-RGBA8 buffer laid out like any field, halos
  included (halo texels map to the interior texel that owns their point). The
  views just filter it bilinearly, so they know nothing about layers, and
  categorical data (plate ids) is never interpolated before colouring.

## Tectonic plates (`src/sim/plates.zig`, `src/shaders/plates_*.wgsl`)

- **Determinism.** A run is a pure function of `Config` (seed, plate count,
  warp, continent level, speed scale, Myr per iteration) and the iteration
  count. Plate centres, weights, Euler poles, speeds, colours and buoyancy
  ranks come from `std.Random.DefaultPrng(seed)` on the CPU. Noise on the GPU
  is a hash of the integer lattice and the seed. Iterations per frame do not
  change results. Verified by comparing captures from separate runs.
- **Generation.** Additively weighted spherical Voronoi, owner = argmax of
  `dot(p_warped, centre) + weight`, where `p_warped` is p displaced by fBm. The
  weights give a mix of large and small plates. Continental crust is fBm above
  `continent_level`, independent of plates, so continents can straddle them.
- **State.** `plate` (u32 id) and `crust` (vec4: continental 0/1, age in Myr,
  thickness in km, terrain offset in m) per texel, as a current copy and a
  keyframe copy, plus a boundary code.
- **Elevation** follows from the crust (`relief.wgsl`): continents by Airy
  isostasy (+500 m at 35 km, 0.15 km per extra km of crust), sea floor from
  age (−2.6 km at the ridge, −0.345 km·√age to 120 Myr), plus the terrain
  offset `crust.w`. Continents start 35 ± 6 km thick, oceans 7 km.
- **Mountain building.** Where plates overlap, a share of each subducting
  claimant's crust thickens the winner (`collision` for continental crust,
  `arc` for oceanic), capped at `max_thickness`. The overlap only persists at
  the keyframe, so each keyframe adds one band along the boundary; at each
  keyframe `plates_relax` (8 ping-pong passes) diffuses thickness within each
  plate, spreading the bands into a belt.
- **Motion: exact rotation from a keyframe.** Each iteration, each texel asks
  every plate k where its material was at the keyframe (rotate by `-|ω_k| t`
  about k's pole) and whether k owned that point then (nearest texel). No
  per-step re-sampling, so sub-texel motion is never lost. Nearest re-sampling
  only happens when the keyframe is renewed, which rounds each plate's motion
  by up to half a texel; renewing only after the *slowest* plate has moved 6
  texels keeps that bias to a few percent. (Renewing every couple of texels of
  the fastest plate made slow plates stick or speed up.)
- **Gaps (divergence)** stay unowned (`no_plate`, displayed as open rifts) until
  the keyframe, when deterministic ping-pong dilation passes split them
  between the plates either side, like a mid-ocean ridge. New crust is oceanic
  with age 0. (Giving gaps to the plate that used to be there left detached
  slivers.)
- **Overlaps (convergence)** go to the plate with the higher per-plate buoyancy
  rank; the other subducts. Continental crust from any claimant is kept on
  the winner (accretion). Deciding per texel by crust type or age made
  boundaries flip texel by texel (comb artefacts) and let continental
  fragments plough through other plates as islands.
- **Boundaries.** A texel is on a boundary if a point `boundary_width` texels
  away along ±s/±t belongs to another plate. With v_rel the neighbour's
  velocity minus ours and n the normal towards it: `|v_rel·n| <
  transform_ratio·|v_rel|` is transform, otherwise the sign gives divergent
  (> 0) or convergent (< 0). `classify` has a Zig mirror that is unit tested.
- **Known limits (next steps):** Euler poles never change, so the most
  buoyant plates slowly consume the others; thickening happens in steps at
  keyframes;
  sea-floor age is banded at keyframe intervals (gap crust starts at age 0 at
  the keyframe); continental collisions do not yet stop or merge plates.

## Terrain: hydrology and erosion (`src/sim/terrain.zig`, `src/shaders/terrain_*.wgsl`)

Off by default; the Hydrology tab (or `--erosion`) turns it on, and the
Height layer then shows it black (low) to white (high), with rivers and
lakes in blue.

- **Height = crust elevation + `crust.w` + `delta`.** `crust.w` is a terrain
  offset carried by the plate move kernel exactly like crust age, so erosion
  moves with the continents. It is sampled *bilinearly* at the departure
  point: nearest sampling made it jump by a texel's relief as plates crept,
  which on 20 km texels in mountains is hundreds of metres, and each jump
  dug a pit. `delta` is erosion since the keyframe, fixed in space, and is
  folded into `crust.w` (current and keyframe) at each keyframe
  (`terrain_fold`). Erosion offsets fixed in space alone tore the terrain as
  continents slid under them.
- **Coupled step** (per tectonic iteration): plates move → fold if keyframe →
  `terrain_compose` → `steps_per_iteration` erosion steps covering the same
  time. "Erosion only" freezes the plates and runs just the erosion steps.
- **Erosion step:** `terrain_erode`, then the hydrology is brought up to date
  with the new height, so the display and next step see a consistent state
  (filling before eroding showed every steep slope that had just eroded as a
  "lake").
  - **Depression filling** (Planchon–Darboux, Jacobi, 16 passes/step):
    `water = max(h, min_j water_j + min_slope·d_j)`. Land starts "unknown"
    (1e9) at reset and fills from the sea inward. A pit that must *rise*
    (uplift raised its rim) is reset to unknown and refilled from its outlet;
    rising one ε per pass took thousands of passes behind a new belt.
  - **Routing:** D8 steepest descent on the water surface (no cycles).
  - **Accumulation:** Jacobi scatter with integer atomics (fixed point, 64 per
    texel of rain), 8 passes/step, persisting between steps. Exact and
    order-independent, so deterministic.
  - **Erosion:** stream power `dh/dt = −K·A^m·S` (n = 1), implicit against the
    receiver's water surface: `h' = (h + F·base)/(1 + F)`, stable for any
    step and never below base level; lakes do not erode. Then linear
    hillslope diffusion (clamped stable). The whole change is scaled by
    `1 − rebound` (isostasy). Scaling only the lowering made diffusion add
    mass every step: heights reached 48 km.
- **Defaults** (K 5e-8, m 0.5, κ 50 m²/yr, rebound 0.75, 2 steps of 250 kyr
  per 0.5 Myr iteration) keep orogens for tens of Myr. K 2e-7 flattened the
  continents within ~20 Myr into plains with parallel D8 rivers.
- **Cost** (M1 Pro): ~1.2 ms per erosion step on the default torus
  (4 × 4 × 256²), ~4.6 ms on the sphere (10 × 512²). Coupled at 2 steps per
  iteration: 6 ms/iteration torus, 15 ms sphere.
- **Known limits:** uniform rain; no sediment transport or deposition (eroded
  rock vanishes, the sea floor never fills); `delta` smears by up to the
  keyframe distance (~6 texels) before it is folded; D8 routing.
  `--bench N --erosion --dump FILE` writes `FILE.height/.water/.flow/.crust`
  for offline checks.

## Performance (`--bench N`, `--dump FILE`)

`--bench` times GPU work directly (per-kernel dispatch times, then a full run;
no window loop or vsync). `--dump` writes the final plate ids so a change can
be checked texel for texel. Measured on an M1 Pro, seed 7, 400 iterations:

| | before | now |
|---|---|---|
| sphere 10 × 512², 14 plates | 15.3–16.3 ms/iteration | 4.2 |
| sphere 10 × 512², 40 plates | 36.2 | 5.2 |
| torus 3×3 × 512², 14 plates | 2.6 | 2.0 |

Both changes are exact (identical plate ids to the original code):

- **4-candidate face search** (`ico_face_of_fast`). The sphere's inverse map
  was testing all 20 faces, once per plate per texel in the move kernel and
  four times per texel in boundary/fill. Each face spans 72° of longitude, so
  only both triangles of one northern and one southern tile can contain a
  point. Within 1e-4 of a sector edge it falls back to the full search
  (without that, one texel in 2.6 M differed). Halves every sphere kernel.
  `faceOfFast` in icosphere.zig mirrors it and is tested against the full
  search.
- **Per-block plate culling.** At each keyframe, `plates_presence` marks the
  plates owning texels in each 16×16 block and `plates_reach` widens that to
  every plate within `reach_radius` (the furthest any plate moves before the
  next keyframe, +10% and 2 texels of slack). The move kernel only tests
  plates in its block's mask: 2–3 instead of all of them. Conservative, so
  exact. Costs ~1.6 ms per keyframe (~0.2 ms per iteration).
- **Tried and dropped:** per-plate rotation matrices built on the CPU each
  iteration, replacing the per-texel Rodrigues sin/cos. Only ~5% faster, and
  the f64 → f32 matrix changed 0.02% of texels.
- What remains on the sphere is mostly the inverse map itself (gnomonic
  projection + atan2): a sphere iteration still costs ~2× a torus one at the
  same texel count.

## Simulation plan (summary; see the README for details)

1. **Topology test (`--rotation-test`):** diagonal stripes rotated rigidly, 5 s
   west→east, then 5 s north→south, alternating. It checks the maps, halos,
   seams and advection by eye. North→south rotates about the axis
   `(−sin yaw, cos yaw, 0)` so the motion is southward on the side facing the
   camera.
2. **Milestone 1 (current):** Voronoi tectonic plates with drift, and
   divergent, convergent and transform boundaries.
3. **Hydrology and fluvial erosion (first pass, done):** depression filling,
   flow routing and accumulation, stream power and hillslope diffusion,
   coupled to tectonic uplift. Uniform rain for now.
4. Two-tier climate: pressure systems, moisture advection, orographic
   precipitation, Coriolis; then rain-driven erosion, sediment, glaciers and
   snow.

## Status / where things are

- `zig build test` covers the icosahedron and icosphere maths (round trips,
  frames vs finite differences, area, edge pairing, halo, net).
- The app runs the plate simulation by default (`zig build run`); see the
  README's Building section for flags. `--rotation-test` runs the topology
  test, which has been verified visually: stripes move west→east, then
  north→south, with no seams.
- `zig build test` also covers plate generation (determinism, ranges, sphere
  and torus), keyframe timing, boundary classification and the torus maths
  (round trips, wrapping across chunk and world edges, shortest deltas).
- The torus (`--torus`, or World tab) is verified visually: plates, continents
  and boundaries wrap seamlessly, and runs are byte-identical per seed.
