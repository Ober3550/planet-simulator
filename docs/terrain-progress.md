# Terrain progress: hydrology, erosion and calibration against Earth

A record of the terrain work since the tectonic plates (Milestone 1): what
was built, what was measured, what changed because of the measurements, and
where the result still falls short. The details of each mechanism are in
[design-decisions.md](design-decisions.md); this is the narrative and the
numbers.

All numbers are for the default sphere (10 × 256², ~28 km texels, 14 plates,
seed 1) after 100 Myr (200 iterations) with erosion coupled, measured with
`tools/compare.py` unless stated otherwise.

## 1. What was built

| Change | Commit | Summary |
|---|---|---|
| Hydrology and fluvial erosion | `684c53d` | Crust thickness and a carried terrain offset (vec4 crust); isostatic elevation; mountain building by crustal thickening; depression filling, D8 routing, flow accumulation, implicit stream-power erosion with hillslope diffusion; the Height layer with rivers and lakes. |
| Coupling research notes | `21f9da6` | What the literature says about coupling processes with different response times (design-decisions.md, "Coupling across timescales"). |
| Flexural isostasy | `4fe4965` | Eroded rock thins the crust; the crust floats up under the load removed, smoothed over a ~60 km flexural length, so valleys cut deep and their flanks rise. Replaced an ad hoc `rebound` factor. Default resolution lowered to 256² (sphere) and 128² (torus chunks) for the long coupled run. |
| Grey scales | uncommitted | Height layer: stretched (asinh, default), equalised (GPU histogram + CDF) and linear; `--grey`. |
| Earth comparison | uncommitted | `--dump` writes `FILE.json`; `tools/compare.py` compares a dump with ETOPO1 at 0.25°. |
| Calibration | uncommitted | Continental fraction as a setting (40%); GDH1 sea-floor depth; young starting sea floor; tapered continental margins; continental crust conserved in collisions. |

## 2. How we measure

`tools/compare.py` puts a dump next to Earth (ETOPO1, 0.25°, block-averaged
to our texel size, area-weighted):

- land and shelf (0 to −200 m) fractions;
- elevation percentiles over the whole surface and over land; land and
  ocean means;
- land slope percentiles at texel scale;
- **hypsometry distance**: the Wasserstein-1 distance between our elevation
  distribution and Earth's (m; 0 = the same mix of heights), for the whole
  surface and for land;
- slope distance, likewise;
- a side-by-side image in the stretched grey scale and a hypsometric curve.

These compare *distributions*, not maps: a world can match Earth's numbers
and still look wrong (straight coasts, uniform plateaus). The images and the
equalised grey scale are the qualitative check.

## 3. What the measurements changed

### Display: the black map

The Height layer looked almost entirely black. The values were in range; the
problem was a linear scale over ±6 km on a world that was 90% deep ocean.
The stretched scale gives most grey levels to the few hundred metres around
sea level, where most land sits; the equalised scale ranks heights and shows
every structure, including artifacts.

### Calibration

| Measure | Earth | Before | After |
|---|---:|---:|---:|
| Land % | 29.0 | 10.5 | 21.3 |
| Shelf % (0 to −200 m) | 5.3 | 1.4 | 2.6 |
| Ocean mean (m) | −3685 | −4897 | −4736 |
| Land p50 / p90 / p99 (m) | 421 / 2118 / 4648 | 458 / 2916 / 6121 | 418 / 1992 / 6022 |
| Hypsometry distance, whole surface (m) | 0 | 1914 | 1218 |
| Hypsometry distance, land (m) | 0 | 262 | 228 |

What changed, and why:

- **Ocean depth.** Sea floor followed √age down to 6.4 km; GDH1 (Stein &
  Stein 1992) levels off at 5.65 km. Starting sea-floor ages were 30–180 Myr
  (median ~105); now skewed young like Earth's (mean ~60 Myr).
- **Continental fraction.** A raw noise threshold gave 20% continental crust
  on the sphere and 11% on the torus. The threshold is now solved for a
  target fraction (default 40%, Earth's including shelves) from a GPU
  histogram of the noise.
- **Continental crust was being destroyed**: 41% of its volume (sphere) and
  57% (torus) in 100 Myr, against near-conservation on Earth. Three sinks:
  1. collisions kept only 30% of the colliding continent's thickness;
  2. a higher-ranked oceanic plate could override a continent, leaving thin
     "continental" crust 2 km under the sea;
  3. thickness relaxation diffused across the continent–ocean edge, bleeding
     margins into the ocean at every keyframe.

  Now continental crust always overrides oceanic, collisions keep all of it,
  and relaxation stays within one crust type. The one remaining sink is the
  70 km thickness cap; without it volume is conserved but belts reach 48 km.
- **Margins.** Fixing the relaxation leak exposed cliffs: continents dropped
  5 km in one texel to the ocean floor (the leak had been faking a shelf).
  Continents now thin towards their edges into shelves and slopes.

## 4. Where it still falls short

### More ocean than land

Earth is 71% ocean, so an ocean-dominated world is the target, not a defect.
But ours is 79% ocean (21.3% land vs 29.0%) and has too few shelves (2.6% vs
5.3%), so continents read as small islands in a deep sea. Causes:

- **Collisions turn continental area into thickness.** Continental crust
  falls from 40% to ~26% of the surface in 100 Myr. Real orogens also
  spread sideways (gravitational collapse, lateral extrusion), returning
  area; ours only spread within existing continental texels, and the cap
  throws away the rest.
- **Random plate speeds.** Continental and oceanic plates get speeds from
  the same distribution, so continents collide often. On Earth, plates with
  large continents move slower (no slab pull) — a likely contributor.
- **No sediment.** Shelves, continental rises and coastal plains are largely
  built by deposition, which is not modelled yet.
- **The ocean is too deep and old** (mean −4736 m vs −3685 m; median sea-floor
  age ~95 Myr after 100 Myr): subduction does not prefer old sea floor, so
  old ocean accumulates.

If a world with *more* land than Earth is wanted, Continental crust % is the
setting; but these causes affect the shape of the land as much as its amount.

### Erosion barely shapes the terrain

Measured by running the same world with erosion off (K = 0, κ = 0) and
comparing:

| Measure | Earth | Ours, eroded | Ours, no erosion |
|---|---:|---:|---:|
| Inland local relief, p50 (m, max−min over 5×5 texels ≈ 140 km) | 465 | 137 | 100 |
| Inland local relief, p10 / p90 / p99 (m) | 122 / 1630 / 3636 | 39 / 1824 / 5183 | 31 / 1336 / 5298 |
| Land slope p50 (m/km) | 2.7 | 1.0 | — |
| Mean land lowering (mm/yr) | ~0.05 (global denudation) | 0.0012 | 0 |

- Erosion changes half the land by more than 50 m and 15% by more than
  200 m, but adds only ~37 m to the typical local relief. Typical inland
  terrain is **3–4× smoother than Earth's** at the same resolution, while
  the steepest 1% is steeper (belt fronts that erosion has not worn down).
- The surface lowers ~120 m in 100 Myr (with isostasy, ~800 m of rock
  removed): **roughly 10–40× less than Earth's mean denudation.**

Why:

1. **Coarse texels and stream power.** At 28 km per texel there are no
   hillslopes or tributary valleys inside a texel; the slopes the stream
   power law sees are regional (a 500 m plateau over 1000 km is 0.5 m/km),
   so incision is tiny. Erodibility K is resolution-dependent, and 5e-8 was
   tuned to stop continents flattening within 20 Myr *under the old
   rebound factor*, which removed 75% of every change. Flexural isostasy
   now compensates 85% of broad lowering, so the effective erosion is
   different and K has not been re-tuned.
2. **No relief to amplify.** Erosion acts on relief that tectonics creates.
   Continent interiors are smooth 35 ± 6 km noise plus 150 m of roughness,
   with no fault blocks, rifts, basins or old orogens; stream power on a
   smooth plateau makes shallow, parallel D8 channels rather than valleys.
3. **Uniform rain, no deposition.** Without orographic rain there is no
   windward incision; without deposition there are no alluvial plains,
   fans or deltas to contrast with the uplands.
4. **D8 at 28 km** draws rivers as straight, axis- and diagonal-aligned
   lines on gentle slopes.

### Artifacts the equalised scale shows

- Sea-floor age bands at keyframe intervals.
- Dead-straight plate edges.
- Staircase coastlines (nearest-texel resampling at keyframes).

## 4a. Tectonics plan progress

T0 (measures) and T1 (plate speed by plate type) are done; results are in
[plan-tectonics.md](plan-tectonics.md). On the default sphere, continental
area at 100 Myr rose from 26% to 32.5%, land from 21% to 25%, and the
hypsometry distance fell from 1218 m to 992 m. Inland relief is now measured
by `compare.py`: Earth 333 m at the median by its definition (the 465 m above
came from an earlier ad hoc version), ours 143 m.

Since then: T2 (old sea floor subducts first), T5a (continents placed by
plate, with oceanic plates) and E2a (pelagic sediment, carried with the
plates) are done. Hypsometry distance on the default sphere is 658 m (from
1218 m before T1); 86% of what remains is ocean depth, mostly the missing
continental slopes, rises and submerged continental crust. See the two plans
for each step's numbers.

## 5. Next steps

Two plans, tectonics first, because erosion only reshapes the relief
tectonics gives it:

1. [plan-tectonics.md](plan-tectonics.md): measures for continental budget,
   sea-floor age and relief; plate speed by plate type; age-dependent
   subduction; orogenic spreading instead of the thickness cap; continental
   collision and suturing (with rifting); inherited continental structure;
   keyframe artifacts.
2. [plan-erosion.md](plan-erosion.md): denudation and decay measures; re-tuned,
   resolution-aware stream power; sediment transport and deposition;
   orographic rain; rock-type erodibility; sub-grid relief and routing;
   lake water balance and sea level; then the high-resolution pass.

## Reproducing

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/planet-simulator --erosion --bench 200 --dump out/w   # 100 Myr, sphere
python3 tools/compare.py out/w                                    # tables; out/w_compare/*.png, .svg, measures.json
./zig-out/bin/planet-simulator --erosion --layer height --grey equalised
```
