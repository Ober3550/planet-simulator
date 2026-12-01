# Planet Simulator

A native desktop app written in **Zig** that uses **WebGPU** (via wgpu-native) to generate **one large, detailed planet at once**. Plate tectonics, a dynamic water cycle, erosion and glaciers all run as GPU compute kernels over flat float32 textures that wrap an icosphere. The finished world is detailed enough to fill a voxel or tile world in the spirit of Minecraft or Planetsmith.

The project deliberately trades generation speed for depth. A run may take hours, so the app is built around **watching it happen**: start, pause, scrub through checkpoints, and inspect any layer of the simulation live.

> Status: Milestone 1 (Voronoi tectonic plates) is under way. This document records the project's goals, its architecture and the research it draws on; `docs/design-decisions.md` records how the code is built.

---

## Goals

### Long-term
- **Whole-planet generation, not chunks.** Every stage runs over the entire surface. Detail comes from simulation time and resolution, not from noise added on demand.
- **Iterative GPU simulation.** World state lives in GPU buffers and textures. Each step is a compute pass that reads the current state and writes the next one.
- **Topology-independent kernels.** The same kernels run on:
  - a **flat world**: a bounded or wrapping 2D plane, like Minecraft;
  - an **icosphere world**: a sphere unfolded onto 10 flat texture tiles, which keeps distortion low.
- **Per-texel surface geometry.** Every texel knows its 3D position, its local east/north frame, and how a step across the texture maps to motion across the surface, including across the seams between tiles.
- **Coupled Earth systems.** Tectonics drives uplift. Uplift shapes climate. Climate drives rivers, snow and ice. Rivers and ice reshape the terrain, and the changed terrain changes the climate.
- **An interactive, observable app.** A long run is never a black box. Progress, live layers and diagnostics are always visible.

### Milestone 1: Voronoi tectonic plates
- Place N plate seeds and split the surface into plates with a Voronoi partition: geodesic distance on the sphere, Euclidean distance on the plane, with domain warping for natural outlines.
- Draw each plate in its own color.
- Give each plate its own motion:
  - **Flat world:** a 2D drift direction and speed.
  - **Sphere:** an **Euler pole** (rotation axis) and an angular speed, so the surface velocity at point `p` is `v = ω × p`.
- Find and classify plate boundaries from the relative velocity of the two plates at each boundary texel:
  - **Divergent:** the plates move apart (relative velocity along the boundary normal is > 0).
  - **Convergent:** the plates move together (< 0).
  - **Transform:** the motion is mostly tangential to the boundary.
- Show plate colors, velocity arrows and boundary types as overlays. Support step, run, pause and reseed, plus controls for plate count, speeds and topology.

---

## Architecture

```
┌─────────────────────────── Native app (Zig) ───────────────────────────┐
│                                                                        │
│  Window + input: GLFW or SDL3                                          │
│  UI: Dear ImGui (cimgui) + ImPlot, rendered with imgui_impl_wgpu       │
│   ├─ run controls: start / pause / step / speed budget                 │
│   ├─ layer picker: plates, elevation, temperature, pressure, wind,     │
│   │   humidity, precipitation, snow/ice, discharge, erosion rate       │
│   ├─ live plots: mean temperature, ice volume, sediment flux,          │
│   │   mass-conservation drift, geological and atmospheric clocks       │
│   └─ checkpoint browser: save, load, scrub                             │
│                                                                        │
│  3D viewport: renders the planet straight from simulation buffers      │
│  (zero copy, nothing read back to the CPU just to display progress)    │
│                                                                        │
│  Simulation core (Zig)                                                 │
│   ├─ topology: flat grid, icosphere tiles, seam tables                 │
│   ├─ pass scheduler: per-frame compute budget, pipeline stages         │
│   ├─ checkpoint I/O: compressed float32 snapshots on disk              │
│   └─ CPU reference kernels for tests                                   │
│                                                                        │
│  GPU: wgpu-native → Metal (macOS) / Vulkan (Linux) / D3D12 (Windows)   │
│   └─ WGSL compute shaders: tectonics, atmosphere, hydrology,           │
│      erosion, glaciers                                                 │
└────────────────────────────────────────────────────────────────────────┘
```

### Why native rather than the browser
The project started as a WebGL/wasm page. Generating a whole planet in float32 pushes past what browsers allow:

| Limit | Browser (WebGL2 / WebGPU + wasm) | Native WebGPU |
|---|---|---|
| GPU compute | WebGL2 has none. Browser WebGPU has it, but its default buffer limits are 128–256 MB. | Full compute, atomics, scatter writes, large buffers |
| Memory | wasm32 is capped at 4 GB, and tabs get killed under memory pressure | Most of the machine's VRAM or unified memory |
| Long runs | GPU watchdogs and context loss break multi-hour jobs | Hours-long runs with checkpoints on disk |
| Output | Multi-GB results are hard to save | Writes straight to disk |

Native **WebGPU** keeps a single portable API and shader language (WGSL). The same shaders could later drive a lightweight browser viewer for finished worlds.

### Keeping a long run interactive
- Each frame submits a **fixed budget of compute work** (for example about 12 ms of dispatches), then renders the UI and viewport. Pausing simply stops submitting work.
- Runs are **checkpointed** at regular intervals, so they can be resumed after a crash and scrubbed back through to review.
- Any field can be shown in the viewport, using colormaps that adapt to the field's range.

### Libraries (to be verified against Zig 0.16)
- **wgpu-native**: [shahwali/wgpu-zig](https://codeberg.org/shahwali/wgpu-zig) states Zig 0.16 support. The fallback is to `@cImport` `webgpu.h`/`wgpu.h` directly.
  - The alternative is [zgpu](https://github.com/zig-gamedev/zgpu), which is built on Dawn.
- **Dear ImGui** through cimgui. Its `imgui_impl_wgpu` backend supports wgpu-native via `IMGUI_IMPL_WEBGPU_BACKEND_WGPU`.
- **ImPlot** for time-series diagnostics.
- **GLFW** or **SDL3** for the window, surface and input.

---

## Data formats and precision

### Why float32
Earth's relief spans about **19.8 km**, from the Mariana Trench (−10,935 m) to Everest (+8,849 m).

| Format | Bytes per pixel | Precision near 8 km | Verdict |
|---|---|---|---|
| `uint8` | 1 | ~77 m steps | Unusable |
| `float16` | 2 | **4–8 m steps** | Terraces visibly; unusable for simulation |
| `uint16` + offset + scale | 2 | 0.5 m over −11,000 to +21,767 m | **Export and storage** |
| `float32` | 4 | ~1 mm | **Simulation** |

- Erosion, deposition, water depth and the water cycle all add up many tiny changes every step. In 16-bit formats those changes round away to nothing, so **simulation fields are float32**.
- Plate IDs and flags use small integer formats.
- **Precision caveat:** above 8 km, float32 cannot register a change smaller than about 1 mm per step. Bedrock and accumulated erosion and deposition are therefore kept as **separate fields** rather than summed into one height every step.
- **Export:** `uint16` with `height_m = raw × 0.5 − 11000` covers Earth-like relief at 0.5 m vertical precision. Finer local detail can use chunk-relative `uint16` deltas.

### Memory budget
A full float32 climate and erosion state needs about 16 fields:
- bedrock
- sediment
- water depth
- water velocity (2)
- pipe-model outflow flux (4)
- suspended sediment
- rock hardness
- temperature
- vapour
- cloud water
- ice thickness
- spares

That is about **64 bytes per texel**. Some fields need a second copy (ping-pong), which brings the total to **about 96 bytes per texel**.

| Icosphere tiles | Texels | Memory | Spacing, Earth radius | Spacing, 1000 km radius | Spacing, 500 km radius |
|---|---|---|---|---|---|
| 10 × 2048² | 42 M | ~4 GB | 3.5 km | 550 m | 275 m |
| **10 × 4096²** | **168 M** | **~16 GB** | **1.7 km** | **275 m** | **137 m** |
| 10 × 8192² | 671 M | ~64 GB | 870 m | 137 m | 70 m |

- **Planet radius is the biggest lever on detail.** A smaller world at the same memory cost resolves individual valleys and river networks.
- **Reference machine:** an M1 Pro with 32 GB of unified memory, about 20–24 GB of which the GPU can use, fits 10 × 4096².
- **Speed:** erosion steps are limited by memory bandwidth. At 168 M texels, a step moves about 30 GB of data, which is about 0.2 s at 200 GB/s.
  - 10k steps take about 30 minutes; 100k steps take about 5–6 hours.
- **Too-large worlds:** if a world doesn't fit in memory, the 10 icosphere tiles can be paged out and processed one at a time, swapping border (halo) texels with their neighbours.

---

## World topologies

Every topology exposes the same per-texel interface, so kernels never special-case geometry:

| Field | Contents |
|---|---|
| `position` | Unit-sphere `xyz` (sphere) or world `xy` (flat) |
| `tangent frame` | Local east/north basis. Converts between texture steps and surface directions, and supplies **local north and latitude for the Coriolis term** |
| `seam remap` | For texels at a tile edge: the destination tile, the texel coordinate, and the frame rotation across the seam |
| `area / metric` | Texel area and scale factors, used to correct the distortion that remains |

### Flat torus (Minecraft-style) — implemented
- A square world that wraps on both axes, stored as a **T×T grid of square chunks** of n×n texels (default 4×4 chunks of 128²). Chunks play the role of the icosphere's tiles: same halo, same storage and indexing, and the natural unit for paging a very large world later.
- Identity frame and uniform area, so it is the reference case for checking kernels.
- Noise is made periodic (the gradient lattice wraps), so plates, continents and boundaries continue seamlessly across the world's edge.
- Shape parameters are scaled by √(4π) so a torus of area 1 looks like the unit sphere for the same settings; `Width (km)` sets the physical size (plate speeds are in km/Myr on both worlds).
- `src/topology/flat.zig` (CPU, tested) and `src/shaders/flat_topology.wgsl` (GPU). Clamped (non-wrapping) edges are not implemented.

### Topology interface (`topo_*`)
Plate kernels only call `topo_forward`, `topo_inverse`, `topo_frame`, `topo_step`, `topo_delta`, `topo_normal`, rigid motion (`topo_rigid_velocity`, `topo_rigid_departure`), `topo_similarity` (Voronoi distance) and `topo_fbm`/`topo_warp`. `sphere_topology.wgsl` implements them over the icosphere (rotation about Euler poles), `flat_topology.wgsl` over the torus (straight-line drift). Each kernel is compiled once per topology.

### Icosphere
- The icosahedron's 20 faces are paired into **10 rhombic tiles**, each mapped to a square texture, in the style of Snyder and ISEA icosahedral grids.
- A texel's 3D position comes from barycentric interpolation over its face, normalised onto the sphere, with an optional equal-area correction.
- The seam tables keep scalar and vector fields (velocity, wind, ice flux) continuous across tile edges.
- There are no poles where texels pile up, and the 12 vertices where 5 faces meet are handled explicitly.

---

## Generation pipeline

```
 tectonics ──► uplift / crust ──► climate ◄──► hydrology & fluvial erosion
                                     ▲  │                 │
                                     │  ▼                 ▼
                                     └ snow & glaciers ── glacial erosion
                                              (terrain feeds back into climate)
```

### Coarse to fine, always the whole planet
1. Tectonics at low resolution (for example 10 × 1024²).
2. Upsample the result and run climate and erosion at full resolution.

Erosion converges much faster when it starts from plausible large-scale terrain, and every stage still covers the entire planet.

### Separating timescales
Weather settles in **days**; erosion and tectonics act over **10⁴–10⁶ years**. The two never share a time step. Instead the pipeline uses **asynchronous coupling**:
1. Run the atmosphere until it reaches an average climate: precipitation, temperature, snowfall and evaporation, optionally averaged over the seasons.
2. Run a large geological step (uplift, fluvial and glacial erosion) driven by that climate.
3. Repeat. The UI shows both clocks.

The atmosphere can also run on a coarser grid than the terrain (for example 10 × 512²).

---

## Techniques

### Tectonics
| Technique | Use |
|---|---|
| Spherical Voronoi (nearest seed by maximum `dot(p, seed)`) + domain warping | Initial plate assignment |
| Jump Flooding Algorithm (JFA) | GPU Voronoi and distance-to-boundary fields |
| Euler-pole rigid rotation, `v = ω × p` | Plate motion on the sphere |
| Relative-velocity boundary classification | Divergent / convergent / transform labeling |
| Semi-Lagrangian advection | Moving plate ownership and crust attributes each step |
| Crust attributes (oceanic / continental, age, thickness, density) | Subduction versus collision, rifting, ridges, uplift maps |

### Atmosphere and water cycle

**On rotation.** The atmosphere **co-rotates** with the planet; it does not stay still while the ground turns beneath it. Rotation's effect on weather comes from the **Coriolis effect**: in the rotating frame, moving air is deflected sideways by `f = 2Ω·sin(latitude)`. That deflection splits the equator-to-pole flow into Hadley, Ferrel and polar cells, which produce the trade winds, the westerlies, the wet equator and the deserts near 30°. **Rotation rate is exposed as a world parameter**: faster rotation gives more, narrower circulation bands.

**On "clouds drawn to hot areas".** Heated land does create **thermal lows** that draw in moist ocean air (monsoons). The great deserts, though, sit under **subtropical highs**, where air sinks and dries out. A model that computes pressure from temperature, with Coriolis included, produces both behaviours without special cases.

**Tier 1: wind patterns fixed by latitude, plus moisture transport (implement first)**
- Build a prevailing-wind field from latitude bands scaled by rotation rate, with lower wind speed over land to stand in for surface friction.
- Carry moisture along that wind with the **Linear Feedback Precipitation Model** (LFPM; Hergarten & Robl 2022):
  - Two vertically integrated moisture fields: vapour and cloud water.
  - Vapour converts to cloud water at a rate that depends on altitude; cloud water falls out as precipitation.
  - This produces windward rainfall, **rain shadows** and drying deep inside continents.
  - Its cost grows only linearly with texel count, and it was designed for coupling with landscape-evolution models.
- Smith & Barstad (2004) is the classic analytic alternative. It solves in Fourier space, which doesn't fit icosphere tiles well.

**Tier 2: a dynamic atmosphere**
- **Flow:** single-layer (or two-layer) **shallow-water equations on the sphere, with Coriolis**, validated against the Williamson et al. (1992) test suite.
- **Forcing:** Held–Suarez-style.
  - Temperature is pulled toward a radiative-equilibrium target set by latitude and season.
  - Rayleigh friction damps winds near the surface, more strongly over land and rough terrain.
- **Heat transport:** a **moist energy balance model**, with heat carried by diffusion (Frierson, Held & Zurita-Gotor).
- **Moisture physics:**
  - **Evaporation:** water evaporates from oceans and lakes at a rate that rises with temperature (Clausius–Clapeyron).
  - **Lapse rate:** air cools about 6.5 K per km of altitude.
  - **Condensation:** when vapour exceeds what the air can hold at the local temperature, it condenses. This is how orographic lift produces rain.
  - **Latent heat:** condensation releases heat, which warms the air and feeds back into the circulation.

### Snow and glaciers
- Precipitation below 0 °C falls as **snow**.
- Melt follows a **positive degree-day** model: melt is proportional to the sum of temperatures above freezing.
- Ice flows under the **shallow ice approximation**. This is nonlinear diffusion of ice thickness: for Glen's flow law with n = 3, the diffusivity grows as roughly `H⁵·|∇s|²`.
- **Glacial erosion** scales with how fast the ice slides over its bed. It carves U-shaped valleys, hanging valleys, fjords and glacial lakes (Cordonnier et al. 2023).
- **Ice–albedo feedback:** ice and snow reflect more sunlight, which cools the area further. This can produce ice ages when seasons or orbital cycles are enabled.

### Hydrology and fluvial erosion
A first pass is implemented (`src/sim/terrain.zig`; see `docs/design-decisions.md`, and `docs/terrain-progress.md` for measurements against Earth and open problems): depression filling, D8 routing, flow accumulation and implicit stream-power erosion with hillslope diffusion and flexural isostasy (eroded rock thins the crust), under uniform rain, on both topologies and coupled to tectonic uplift. The plan below goes further.
- **Discharge `Q`:** precipitation minus evaporation, routed downhill and added up along the way (flow accumulation, using atomics or a multi-pass approach).
- **Stream-power erosion:** `E = K · Q^m · S^n`, where `S` is slope, coupled to the tectonic uplift field (Cordonnier et al. 2016; Braun & Willett 2013).
- **Shallow water and suspended sediment:** the pipe model (Mei et al. 2007) handles lakes, rivers and sediment carried in the water.
- **Where erosion concentrates.** Erosion is strongest where terrain is both **wet and steep**, which means windward mountain flanks, not the whole planet evenly.
  - Topography and precipitation feed back on each other (Roe et al. 2003; Roe, Whipple & Fletcher 2008). Mountains make rain, rain carves mountains, and the carved shape moves the rain.
  - Realistic precipitation patterns measurably change ridge heights and shapes (Anders et al. 2008).

---

## References

### Tectonics and terrain
- Cortial et al., *Procedural Tectonic Planets*, Eurographics 2019.
- Viitanen, *PlaTec*, 2012: 2D plate tectonics for terrain generation.
- Carl Davidson, *Tectonics.js*: a plate tectonics simulator that runs in the browser.
- Rong & Tan, *Jump Flooding in GPU*, 2006.
- Cordonnier et al., *Large Scale Terrain Generation from Tectonic Uplift and Fluvial Erosion*, CGF 35(2), 2016. [PDF](https://www.cs.purdue.edu/homes/bbenes/papers/Cordonier16CGF.pdf)
- Braun & Willett, *A very efficient O(n), implicit and parallel method to solve the stream power equation*, Geomorphology, 2013.
- Génevaux et al., *Terrain Generation Using Procedural Models Based on Hydrology*, ACM TOG, 2013. [PDF](https://www.cs.purdue.edu/homes/bbenes/papers/Genevaux13ToG.pdf)
- Mei, Decaudin & Hu, *Fast Hydraulic Erosion Simulation and Visualization on GPU*, Pacific Graphics, 2007.
- Galin et al., *A Review of Digital Terrain Modeling*, CGF, 2019. [PDF](https://www.cs.purdue.edu/homes/bbenes/papers/Galin19CGF.pdf)

### Orographic precipitation and climate–erosion feedback
- Smith & Barstad, *A Linear Theory of Orographic Precipitation*, J. Atmos. Sci. 61, 2004. [Abstract](https://ams.confex.com/ams/10Meso/techprogram/paper_62756.htm)
- Hergarten & Robl, *The linear feedback precipitation model (LFPM 1.0)*, GMD 15, 2022. [Article](https://gmd.copernicus.org/articles/15/2063/2022/)
- Roe, Montgomery & Hallet, *Orographic precipitation and the relief of mountain ranges*, JGR, 2003. [PDF](https://earthweb.ess.washington.edu/roe/Web/GerardWeb/Publications_files/RoeEtal_Relief_JGR03.pdf)
- Roe, Whipple & Fletcher, *Feedbacks among climate, erosion, and tectonics in a critical wedge orogen*, 2008. [PDF](https://earthweb.ess.washington.edu/roe/Publications/RoeEtal_ClimateWedge_08.pdf)
- Anders, Roe, Durran & Minder, *Small-scale spatial gradients in climatological precipitation…*, Geology, 2008. [PDF](https://earthweb.ess.washington.edu/roe/Web/GerardWeb/Publications_files/AndersEtal_Phase_Geology08.pdf)

### Atmosphere
- Williamson et al., *A standard test set for numerical approximations to the shallow water equations in spherical geometry*, 1992. [OSTI](https://www.osti.gov/biblio/5232139)
- Held & Suarez, *A proposal for the intercomparison of the dynamical cores of atmospheric general circulation models*, 1994. [GFDL idealized models](https://www.gfdl.noaa.gov/idealized-models-with-spectral-dynamics/)
- Frierson, Held & Zurita-Gotor, moist energy balance models. [PDF](https://www.image.ucar.edu/pub/toyIV/frierson.pdf)
- Hädrich et al., *Stormscapes: Simulating Cloud Dynamics in the Now*, ACM TOG 39(6), 2020. [Google Research](https://research.google/pubs/stormscapes-simulating-cloud-dynamics-in-the-now/)
- Frozen Fractal, *Around the World, Part 4: Basic wind*. [Blog](https://frozenfractal.com/blog/2023/12/4/around-the-world-4-basic-wind/)
- science-and-fiction.org, *Global circulation* and *Changing Coriolis force*. [1](https://www.science-and-fiction.org/science/world18.html) · [2](https://science-and-fiction.org/science/world19.html)

### Ice
- Cordonnier et al., *Forming Terrains by Glacial Erosion*, ACM TOG 42(4), 2023. [PDF](https://www.cs.purdue.edu/homes/bbenes/papers/Cordonnier23ToG.pdf)
- Shallow ice approximation with mass balance on GPUs, J. Glaciology. [Cambridge](https://cambridge.org/core/services/aop-cambridge-core/content/view/S0022143021001209)
- *FastIceFlo*, GPU shallow-shelf ice-flow solver, GMD 17, 2024. [Article](https://gmd.copernicus.org/articles/17/899/2024/)

### Ecosystems (future)
- Pałubicki et al., *Ecoclimates: Climate-Response Modeling of Vegetation*, ACM TOG 41(4), 2022. [PDF](https://storage.googleapis.com/pirk.io/papers/Palubicki.etal-2022-Ecoclimates.pdf)

### Sphere grids and inspiration
- Snyder icosahedral equal-area projection and ISEA discrete global grids; Fuller's Dymaxion map.
- **Minecraft** (flat block worlds) and **Planetsmith** (planet-scale world building) as targets for export.

> Note: several of these were surveyed from their abstracts. Confirm the exact equations, especially LFPM's and the shallow ice approximation's, against the full papers before implementing them.

---

## Planned layout

```
planet-simulator/
├─ build.zig                 # native app + tests; fetches wgpu-native, cimgui, GLFW/SDL3
├─ src/
│  ├─ main.zig               # app loop: window, UI, frame budget
│  ├─ gpu/                   # device, buffers, pipelines, WGSL loading
│  ├─ ui/                    # ImGui panels, plots, viewport, layer colormaps
│  ├─ topology/
│  │  ├─ flat.zig
│  │  └─ icosphere.zig       # tiles, frames, seam tables
│  ├─ sim/
│  │  ├─ scheduler.zig       # stages, timescale coupling, checkpoints
│  │  ├─ plates.zig
│  │  ├─ climate.zig
│  │  ├─ hydrology.zig
│  │  └─ glaciers.zig
│  └─ shaders/               # WGSL compute + render shaders
└─ README.md
```

## Building

Requires **Zig 0.17.1**. Only **macOS on Apple Silicon** is wired up so far. Other platforms need their wgpu-native release added to `build.zig.zon` and their GLFW sources added in `build.zig`.

```sh
zig build run                                         # tectonic plates: seed 1, 14 plates, 400 iterations
zig build run -- --seed 42 --plates 20 --iterations 1000
zig build run -- --myr-per-iteration 1 --paused       # 1 Myr per iteration, start paused
zig build run -- --frames 300                         # smoke test: quit after 300 frames, log the run
zig build run -- --capture out --capture-every 25     # save globe/net BMPs every 25 Myr
zig build run -- --torus --chunks 4 --tile-size 128   # flat wrapping world of 4x4 chunks of 128^2 texels
zig build run -- --erosion                            # hydrology + erosion with the tectonics, heightmap view
zig build run -- --layer height                       # start on a layer: plates, crust, age, speed, height
zig build run -- --layer height --grey equalised      # height grey scale: linear, stretched (default), equalised
zig build run -- --erosion --bench 200 --dump out/w   # run 100 Myr, then dump the fields for:
python3 tools/compare.py out/w                        # compare with Earth's relief (ETOPO1, downloaded once)
zig build run -- --set slab_pull=0                    # set any numeric plate setting (here: speeds ignore plate type)
zig build run -- --rotation-test                      # icosphere topology check (rotating stripes)
zig build run -Doptimize=ReleaseFast -- --bench 400   # GPU timings per kernel and per iteration, then exit
zig build test                                        # pure-Zig unit tests (topology maths, plate generation)
```

Dependencies are pinned in `build.zig.zon` and fetched by `zig build`:

| Dependency | Version | Built as |
|---|---|---|
| wgpu-native | v29.0.1.1 (prebuilt static lib) | linked |
| GLFW | 3.5.1 | compiled from source (Cocoa) |
| Dear ImGui | docking @ `d88f238` (1.93.1 WIP) | compiled from source, with GLFW and WebGPU backends |
| cimgui | `8c41f4d` (docking, generated against the same ImGui commit) | compiled from source |

### Controls
Run controls (iterations, Run/Step/Restart, progress) sit above four tabs:
- **World:** seed, topology (sphere or flat torus), tile/chunk size, chunks per side, and planet radius or world width. Changing topology or resolution rebuilds the world.
- **Tectonics:** plate count, warp, continental crust %, speed scale, Myr per iteration, mountain building (collision, arc volcanism, belt spreading, max crust), and the layers (plates, crust, age, speed, height) and overlays.
- **Hydrology:** terrain Off / With tectonics / Erosion only, reset from crust, erosion settings (steps per iteration, erodibility K, area exponent m, hillslope diffusion, rain, flexure, roughness) and the heightmap display (grey scale: linear, stretched or equalised; white-at height, detail near sea level, land only, rivers and lakes). The Height layer shows the eroded terrain black (low) to white (high) whenever the terrain is on, and the crust's own elevation when it is off.
- **View:** globe shape and tile edges, or (torus) chunk edges and map reset; Reset layout.

On the torus, the main view is a map that wraps seamlessly: drag to pan, scroll to zoom. The bottom view shows the whole world with its chunk grid.

### Runs: seed and iteration count
A plate run is fully determined by its **world** (topology, resolution, size), its **seed**, its generation settings (plate count, warp, continental crust %, speed scale, Myr per iteration) and the **number of iterations** run. The same inputs always produce the same world, independent of how many iterations are run per frame. The app stops when it reaches the iteration count; raising the count continues the same run.

---

## Open questions
- Equal-area or simple gnomonic barycentric mapping for the icosphere tiles?
- Should tiles carry "gutter" texels so small stencils avoid seam lookups?
- Default plate count and warp strength? (Currently 14 plates, warp 0.3.)
- ~~Advect plate ownership each step, or recompute it from rotated seeds plus accumulated crust?~~ Neither: plates are rotated exactly from a periodically renewed keyframe (see `docs/design-decisions.md`).
- Single-layer or two-layer shallow-water atmosphere for Tier 2?
- Model seasons (axial tilt) from the start, or add them with ice-age cycles?
- Flow accumulation on the GPU: atomics-based, or iterative multi-pass?
- Checkpoint format and compression (zstd over float32 planes?).
