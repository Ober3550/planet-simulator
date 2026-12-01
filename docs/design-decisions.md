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
  warp, continental fraction, speed scale, Myr per iteration) and the iteration
  count. Plate centres, weights, Euler poles, speeds, colours and buoyancy
  ranks come from `std.Random.DefaultPrng(seed)` on the CPU. Noise on the GPU
  is a hash of the integer lattice and the seed. Iterations per frame do not
  change results. Verified by comparing captures from separate runs.
- **Generation.** Additively weighted spherical Voronoi, owner = argmax of
  `dot(p_warped, centre) + weight`, where `p_warped` is p displaced by fBm. The
  weights give a mix of large and small plates. Continental crust is fBm above
  `continent_level`, independent of plates, so continents can straddle them.
  The level is solved for `continental_fraction` (default 0.4, Earth's
  share including shelves) from a GPU histogram of that noise, read back
  once per generation: a raw threshold gave 20% continental crust on the
  sphere and 11% on the torus. Continents thin towards their edges (to
  24 km over ~150 km) into shelves and continental slopes. Sea-floor ages
  start skewed young like Earth's (area falling off linearly to 180 Myr,
  mean ~60 Myr).
- **State.** `plate` (u32 id) and `crust` (vec4: continental 0/1, age in Myr,
  thickness in km, terrain offset in m) per texel, as a current copy and a
  keyframe copy, plus a boundary code.
- **Elevation** follows from the crust (`relief.wgsl`): continents by Airy
  isostasy (+500 m at 35 km, 0.15 km per extra km of crust), sea floor from
  age (GDH1, Stein & Stein 1992: −2.6 km at the ridge, −0.365 km·√age to
  20 Myr, then levelling off towards −5.65 km), plus the terrain offset
  `crust.w`. Continents start 35 ± 6 km thick, oceans 7 km.
- **Mountain building.** Where plates overlap, continental crust always
  overrides oceanic crust (it is too buoyant to subduct); between crust of
  the same kind the plate's buoyancy rank decides. A share of each other
  claimant's crust thickens the winner (`collision`, default 1, for
  continental crust; `arc` for oceanic), capped at `max_thickness`. The
  overlap only persists at the keyframe, so each keyframe adds one band along
  the boundary; at each keyframe `plates_relax` (8 ping-pong passes) diffuses
  thickness within each plate and crust type, spreading the bands into a
  belt.
- **Continental crust budget** (measured with `tools/compare.py` dumps).
  Three sinks lost 40–57% of the continental volume in 100 Myr:
  `collision` 0.3 discarded 70% of colliding continents; plate rank let
  oceanic plates override continents, leaving 17 km "continental" crust 2 km
  under the sea; and relaxation across the continent–ocean edge bled crust
  into the ocean every keyframe. With those fixed, the remaining sink is the
  70 km cap (with no cap the volume is conserved, but belts reach 48 km
  high). Continental *area* still falls from 40% to ~26% in 100 Myr as
  collisions turn area into thickness. Since T3 (plan-tectonics.md),
  thickness above 45 km collapses sideways at keyframes at a set
  diffusivity, and spreads into oceanic crust on the same plate, which
  becomes continental. The cap stays: between keyframes a collision stacks a
  whole interval's convergence into one band, faster than keyframe-only
  spreading can remove it.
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
  dug a pit. `delta` is the surface change since the keyframe, fixed in
  space. At each keyframe (`terrain_fold`) it is folded into the crust
  (current and keyframe): the compensated load change since the keyframe
  (`delta_thick`) into the thickness, and the rest into `crust.w`, so the
  height does not jump. Erosion offsets fixed in space alone tore the terrain
  as continents slid under them.
- **Coupled step** (per tectonic iteration): plates move → fold if keyframe →
  `terrain_compose` → `steps_per_iteration` erosion steps covering the same
  time. "Erosion only" freezes the plates and runs just the erosion steps.
- **Erosion step:** `terrain_erode`, flexural isostasy (`terrain_flex`,
  `terrain_isostasy`), then the hydrology is brought up to date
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
    hillslope diffusion (clamped stable). The change is the step's load
    change L (metres of rock).
  - **Flexural isostasy:** with G(L) a Gaussian blur of L over the flexural
    length (`flexure_km`, sigma; default 60 km, an elastic thickness of
    ~25 km), the surface becomes `h + L − 0.85·G(L)` and G(L) is recorded as
    crust thickness change. A broad load is compensated like Airy isostasy
    (15% of the rock removed shows as lowering, and the crust thins), a
    narrow valley is cut at nearly full depth, and the regional unloading
    lifts the peaks beside it (Molnar & England 1990). 0 km is local Airy
    isostasy. G is a dilated ("à trous") 3×3 binomial blur with strides 1,
    2, 4, … plus one remainder pass: ~log4(3r²) passes for sigma r texels.
    Plain repeated passes needed 2r² passes, 25 ms/step at 512² on the
    sphere. This replaced a `rebound` factor that scaled every change by
    0.25; the earlier version scaled only the lowering, so diffusion added
    mass every step and heights reached 48 km.
    Because G is computed from each step's L and recorded, nothing drifts:
    the surface is always the isostatic response to the rock actually
    moved. Thickness change also spreads to sea texels within the flexural
    length of an eroding coast (the mass is conserved, its position only
    approximately).
- **Defaults** (K 5e-8, m 0.5, κ 50 m²/yr, flexure 60 km, 2 steps of 250 kyr
  per 0.5 Myr iteration) keep orogens for tens of Myr. K 2e-7 flattened the
  continents within ~20 Myr into plains with parallel D8 rivers.
- **Resolution:** the defaults are now a coarse 10 × 256² sphere (~28 km
  texels) and 4 × 4 × 128² torus (~39 km), since this grid is meant to carry
  the long coupled history; fine detail is the job of a later
  high-resolution pass (see the coupling notes below).
- **Cost** (M1 Pro, 2 steps per iteration): torus 4 × 4 × 128², 1.2 ms per
  erosion step, 2.7 ms/iteration; sphere 10 × 256², 3.1 ms per step,
  7.8 ms/iteration; sphere 10 × 512², 12.7 ms per step. Flexure is ~0.6 ms of
  the 256² sphere step, and ~2.7 ms at 512².
- **Known limits:** uniform rain; no sediment transport or deposition (eroded
  rock vanishes, the sea floor never fills); erosion keeps lowering coasts
  towards sea level, so with no deposition continents slowly shrink; `delta` smears by up to the
  keyframe distance (~6 texels) before it is folded; D8 routing.
  `--bench N --erosion --dump FILE` writes `FILE.height/.water/.flow/.crust`
  for offline checks.

## Coupling across timescales and resolutions (research notes, not yet built)

The terrain sim above couples erosion to every tectonic iteration at the
tectonic resolution. These notes record what the literature says about
coupling processes that run on different timescales, to guide the next
design. Nothing here is implemented yet.

### Response times, not raw speeds, decide what can be separated

A process can be treated as being in equilibrium with a slower one only if it
settles much faster than that slower one changes.

| Process | Settles in | Driven by |
|---|---|---|
| River and lake water, weather | days to centuries | climate, terrain |
| Climate pattern | decades to millennia | terrain, ice |
| Soil and hillslopes | 10 kyr to 1 Myr | erosion rate |
| River network and relief | 1–10+ Myr | uplift, climate, rock type |
| Plate configuration | 10–100 Myr | mantle |

- The response time of a stream-power river network is the time for a change
  in uplift to sweep up it: for n = 1, τ ≈ ∫ dx / (K·A(x)^m) from outlet to
  divide (Whipple & Tucker 1999; Whipple 2001). It comes out at about
  1–10 Myr, and longer for hard rock, dry climates or small rivers.
- With our default K (5e-8, m = 0.5), a large river's knickpoint moves about
  50 km/Myr, so a 1,000 km river takes ~20 Myr to adjust: the same order as
  plate motion. We are in the regime where the coupling matters.
- So erosion is **not** cleanly separable from tectonics. Collisions start and
  plates reorganise on comparable timescales, which is why real landscapes keep
  transients: knickpoints still moving upstream, uplifted plateaus not yet
  carved up (Tibet's interior, the Colorado Plateau), and rivers that held
  their course while a range rose across them.
- What *does* separate cleanly is the fast processes. Surface water and
  climate can be taken as being in equilibrium with the current terrain at
  every erosion step.

### Erosion feeds back into tectonics

- **Isostatic rebound:** cutting valleys removes mass, and the rebound can
  raise peaks even while the mean surface lowers (Molnar & England 1990).
  Implemented as flexural isostasy on the erosion step (see the terrain
  section above): the compensated part of the eroded load thins the crust.
- **Where rain falls controls where crust deforms:** windward erosion sets the
  asymmetry and growth of a range (Willett 1999; Whipple & Meade 2004;
  Beaumont et al. 2001 for the Himalaya). Whipple (2009) reviews how strong
  the coupling is: real, but hard to measure.
- **Sediment loading:** eroded rock piles up in foreland basins and on
  continental margins, bends the plate down, and over 100+ Myr builds
  continental shelves. At the moment our eroded rock simply disappears.

Running all the tectonics first and eroding afterwards loses these feedbacks.

### How coupled models do it

- **Geodynamics:** operator splitting at a shared time step. The tectonic
  model passes an uplift (velocity) field to the surface model, which erodes
  and deposits and passes back the change in surface load. This works
  because the erosion solver is implicit, linear-time and stable at large
  time steps (Braun & Willett 2013, FastScape). Cascade (Braun & Sambridge
  1997) moved the landscape's mesh points horizontally with the tectonics,
  the same problem our `crust.w` offset solves.
- **Graphics** simplifies:
  - Cordonnier et al. (2016) take an uplift map and erode to a steady state.
  - Cortial et al. (2019) run coarse plates, then add detail procedurally by
    tectonic setting, with no erosion simulation.
  - Schott et al. (2023) erode interactively under painted uplift.

  None of them models the transient history.
- **Climate and ice-sheet models** use *asynchronous coupling*: run the fast
  system to equilibrium for a snapshot of the slow one, advance the slow one
  over a long step with the fast system's averaged fluxes, and repeat. This
  is the README's "separating timescales" idea.

### Memory and scale: what needs the long history at high resolution

- **Long memory, coarse scale:** crust thickness, rock type, buried sediment
  layers, basins and shelves. They depend on the whole history but are broad
  features.
- **Short memory, fine scale:** valleys, river networks and ridgelines. They
  forget anything older than about one response time (1–10 Myr), so their
  detail depends mostly on recent uplift, climate and rock type.

This suggests a two-stage design:
1. **Coarse coupled run over the full history:** tectonics, erosion and
   deposition together on the coarse grid, with mass balance, isostasy,
   basin fill, sediment layers and rock exposure.
2. **High-resolution downscaling at the chosen epoch:** start from the coarse
   terrain plus procedural detail, and run fine-scale erosion through the
   last ~10–20 Myr using the recorded **uplift rate and climate over that
   period** (not just the final elevation: steady-state slope scales roughly
   as (U/K)^(1/n)). Older history needs no fine resolution, because the fine
   landscape would have forgotten it.

Cautions:
- **Rock type spans both scales.** It sets K, so a fine pass on the wrong rock
  map gets the wrong relief, and the rock map comes from the coarse run.
- **Climate is in the fast loop.** Rain controls where rock erodes, so the
  fine pass needs a climate in equilibrium with its *own* terrain, not the
  coarse one.

### Rock, soil and sediment

- **Layered materials:** Cordonnier et al. (2017), *Sculpting Mountains*, erode
  a layered, folded subsurface with per-layer erodibility, which produces
  hogbacks, cuestas and differential erosion. Benes & Forsbach (2001) and
  Peytavie et al. (2009, *Arches*) store a stack of material layers per
  texel: the practical data structure for a GPU heightfield.
- **Erodibility varies by orders of magnitude with rock type** (Stock &
  Montgomery 1999), which justifies a per-lithology K. A first mapping from
  tectonics: craton → granite/gneiss (hard), arc → volcanic, oceanic →
  basalt, accreted terrane → mixed, plus sedimentary rock where basins were
  filled and later uplifted.
- **Soil production:** bedrock turns into soil at P = P₀·e^(−h/h₀), which
  decays with soil depth h (Heimsath et al. 1997). Steep, fast-eroding
  mountains lose soil faster than it forms and end up as bare rock, while
  lowlands accumulate it, without having to paint that in.
- **Transport and deposition:** Davy & Lague (2009) and Yuan et al. (2019,
  FastScape with deposition, including marine) let eroded material settle in
  basins, deltas and on shelves.
- **Lithification:** the graphics papers mostly skip it. Basin models compact
  sediment with burial depth (Athy's law: porosity falls roughly exponentially
  with depth). A cheap version: each deposited layer records its age and
  becomes sedimentary rock (sand → sandstone, silt and clay → siltstone and
  shale) with an intermediate K once it is old or deep enough.

### Surface water steady state

- The current `water` field is the **spill level** (every depression filled
  to its outlet), which implicitly assumes unlimited rain and no evaporation.
- Real lakes balance within years: a lake rises until inflow equals
  evaporation from its surface plus overflow. Wet basins fill and spill; dry
  ones stop below the rim with no outlet (the Caspian, the Dead Sea, Great
  Salt Lake). Lakes cover roughly 2–4% of Earth's non-glaciated land; we
  measure ~1.6% of land with the current defaults.
- Options, in order of cost:
  1. Fill to the rim (current).
  2. **Per-basin balance:** label each lake and set its level where surface
     area × evaporation = inflow, never above the rim. It fits the fast-loop
     role above, and plugs into the climate stage later as rain minus
     evaporation per texel.
  3. Track actual water volume (pipe model, Mei et al. 2007; shallow water),
     run to equilibrium separately at each erosion step. Expensive; only
     worth it for high-resolution rivers.
- **Ocean volume** should be conserved and sea level solved for (one global
  sum per iteration) instead of fixing sea level at 0 m, so sea level rises
  and falls as sea floor ages and continents thicken.

### References for this section

- Whipple & Tucker 1999, *Dynamics of the stream-power river incision model*, JGR.
- Whipple 2001, *Fluvial landscape response time: how plausible is steady-state denudation?*, Am. J. Sci.
- Willett & Brandon 2002, *On steady states in mountain belts*, Geology.
- Molnar & England 1990, *Late Cenozoic uplift of mountain ranges and global climate change: chicken or egg?*, Nature.
- Willett 1999, *Orogeny and orography: the effects of erosion on the structure of mountain belts*, JGR.
- Beaumont et al. 2001, *Himalayan tectonics explained by extrusion of a low-viscosity crustal channel coupled to focused surface denudation*, Nature.
- Whipple & Meade 2004, *Controls on the strength of coupling among climate, erosion, and deformation in two-sided, frictional orogenic wedges at steady state*, JGR.
- Whipple 2009, *The influence of climate on the tectonic evolution of mountain belts*, Nature Geoscience.
- Braun & Sambridge 1997, *Modelling landscape evolution on geological time scales* (Cascade), Basin Research.
- Braun & Willett 2013, *A very efficient O(n), implicit and parallel method to solve the stream power equation*, Geomorphology.
- Cordonnier et al. 2016, *Large Scale Terrain Generation from Tectonic Uplift and Fluvial Erosion*, CGF.
- Cordonnier et al. 2017, *Sculpting Mountains: Interactive Terrain Modeling Based on Subsurface Geology*, IEEE TVCG.
- Cortial et al. 2019, *Procedural Tectonic Planets*, CGF.
- Schott et al. 2023, *Large-scale Terrain Authoring through Interactive Erosion Simulation*, ACM TOG.
- Benes & Forsbach 2001, *Layered Data Representation for Visual Simulation of Terrain Erosion*, SCCG.
- Peytavie et al. 2009, *Arches: a Framework for Modeling Complex Terrains*, CGF.
- Stock & Montgomery 1999, *Geologic constraints on bedrock river incision using the stream power law*, JGR.
- Heimsath et al. 1997, *The soil production function and landscape equilibrium*, Nature.
- Davy & Lague 2009, *Fluvial erosion/transport equation of landscape evolution models revisited*, JGR.
- Yuan et al. 2019, *A new efficient method to solve the stream power law model taking into account sediment deposition*, JGR Earth Surface.
- Mei, Decaudin & Hu 2007, *Fast Hydraulic Erosion Simulation and Visualization on GPU*, Pacific Graphics.

## Comparing with Earth (`tools/compare.py`)

Progress, measurements and open problems are summarised in
[terrain-progress.md](terrain-progress.md).

`--bench N --erosion --dump FILE` writes the fields plus `FILE.json` (layout,
texel size, time). `python3 tools/compare.py FILE` (numpy only) downloads
Earth's relief once (ETOPO1 at 0.25° from NOAA ERDDAP, 2 MB, cached in
`tools/.cache/`) and prints, side by side and area-weighted: land and shelf
fractions, elevation percentiles, land and ocean means, land slope
percentiles at texel scale (Earth block-averaged to our texel size), and
two summary distances (the Wasserstein-1 distance between the elevation
distributions, whole surface and land, and between the slope
distributions). It also writes a side-by-side image in the stretched grey
scale and a hypsometric curve (SVG). The sphere is shown as its 10 tiles,
not a map projection.

Sphere 10 × 256², 100 Myr, before → after the calibration above:

| measure | Earth | before | after |
|---|---:|---:|---:|
| land % | 29.0 | 10.5 | 21.3 |
| shelf % | 5.3 | 1.4 | 2.6 |
| ocean mean m | −3685 | −4897 | −4736 |
| land p50 / p90 / p99 m | 421 / 2118 / 4648 | 458 / 2916 / 6121 | 418 / 1992 / 6022 |
| hypsometry distance m | 0 | 1914 | 1218 |
| land hypsometry distance m | 0 | 262 | 228 |

Still off: too little land (collisional area loss, above); the ocean is too
deep and too old (median ~95 Myr after 100 Myr: subduction does not prefer
old sea floor, and nothing builds continental rises); too few shelves (no
sediment yet); the 1% highest land is too high, and coastal texels too
steep (the continental slope spans one or two texels).

## Heightmap grey scales

The Height layer has three mappings (`relief_grey` in `relief.wgsl`), sea
level always at mid-grey (or black with "land only"):
- **Linear:** [−range, +range] → black..white.
- **Stretched** (default): asinh with a knee (default 300 m): linear within
  about the knee of sea level and logarithmic beyond, so the plains and
  shelves where most of the surface sits get most of the grey levels. The
  sea stretches down to 10 km.
- **Equalised:** each height's rank, sea and land equalised separately. A
  GPU histogram (2048 bins of 10 m, with sea level on a bin edge; atomics),
  then a one-workgroup scan into a CDF (`height_cdf.wgsl`), only when this
  mode is shown. It shows the most structure, including artifacts (sea-floor
  age bands, straight plate edges, staircase coasts).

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
