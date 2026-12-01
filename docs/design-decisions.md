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
  backends. The UI can start, pause and reset long runs and show live progress.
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
- cimgui's `"./imgui/imgui.h"` include needs imgui staged as a subdirectory.
  `build.zig` does this with `addWriteFiles().addCopyDirectory`.
- Zig's C translation cannot represent `ImGuiIO`, because it holds a pointer to
  an opaque type. Read what you need from it through small `extern "C"` shims in
  `src/c/ui_backend.cpp` (for example `ui_backend_mouse()`).
- wgpu automatic pipeline layouts drop bindings the entry point doesn't use.
  A bind group must list only the bindings that entry point uses.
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

- Two kinds of world: **flat** (Minecraft-style, with wrapping) and
  **icosphere**. Every kernel is written against a topology prelude, so the
  same physics runs on both.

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

## Simulation plan (summary; see the README for details)

1. **Topology test (current):** diagonal stripes rotated rigidly, 5 s
   west→east, then 5 s north→south, alternating. It checks the maps, halos,
   seams and advection by eye. North→south rotates about the axis
   `(−sin yaw, cos yaw, 0)` so the motion is southward on the side facing the
   camera.
2. **Milestone 1:** Voronoi tectonic plates with drift, and divergent,
   convergent and transform boundaries.
3. Two-tier climate: pressure systems, moisture advection, orographic
   precipitation, Coriolis.
4. Erosion concentrated where precipitation meets relief, plus glaciers and
   snow.

## Status / where things are

- `zig build test` covers the icosahedron and icosphere maths (round trips,
  frames vs finite differences, area, edge pairing, halo, net).
- The rotation-test app builds and runs cleanly: `zig build run`. Flags:
  - `--paused`
  - `--frames N` (smoke tests)
  - `--tile-size N`
  - `--capture DIR --capture-every SECONDS` (BMP dumps of the globe and net
    views)
- Visual verification of the rotation test is still pending. Screen capture
  needs macOS permission, which was just granted to the editor and needs an
  app restart.
