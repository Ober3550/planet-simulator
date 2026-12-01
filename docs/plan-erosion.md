# Plan: erosion and surface processes (after tectonics)

Status: planned, not started; begins once [plan-tectonics.md](plan-tectonics.md)
is done. Processes first, tuning last: E1's sweep of K, m and κ joins the
joint calibration after E6 (plan-tectonics.md, "Tuning, last"); only E1's
resolution scaling of K is done in order. The current state and its causes are in
[terrain-progress.md](terrain-progress.md).

## Starting point

The tectonics changes alter the landscape erosion works on: more continent,
gentler belts, inherited structure. So the first step re-measures; the
numbers below are today's and will move.

| Measure | Earth | Now | Target after this plan |
|---|---:|---:|---:|
| Inland local relief p50 / p90 (m, 5×5 texels ≈ 140 km) | 465 / 1630 | 137 / 1824 | 300–600 / 1200–2200 |
| Land slope p50 / p99 (m/km) | 2.7 / 44 | 1.0 / 153 | 2–3.5 / 40–70 |
| Mean land denudation (mm/yr) *(new measure)* | ~0.05 | 0.0012 | 0.02–0.1 |
| Relief left 50 Myr after uplift stops *(new test)* | most of it (Appalachians, Urals) | not tested | ≥ 40% |
| Shelf % (0 to −200 m) | 5.3 | 2.6 | ≥ 4.5 |
| Lakes, % of land | ~2–4 | 1.4 | 1.5–4 |
| Eroded mass deposited somewhere *(new measure)* | ~100% | 0% (it vanishes) | ≥ 95% |
| Hypsometry distance, land (m) | 0 | 228 | ≤ 150 |

Earth's denudation rate is the long-term continental mean (on the order of
0.05 mm/yr; active orogens 1–10 mm/yr, cratons < 0.01).

## Changes, in order

### E0. Measures and a decay test

- Add to `tools/compare.py`: inland local relief; mean denudation (the
  terrain records cumulative eroded rock, a new per-texel field dumped as
  FILE.eroded); eroded versus deposited mass; drainage measures (Hack's law
  exponent, L ∝ A^h with h ≈ 0.5–0.6; channel concavity θ ≈ 0.45).
- A decay test: run with tectonics for 50 Myr, freeze the plates (erosion
  only), and record relief every 10 Myr. Real orogens keep relief for
  100+ Myr after convergence ends, because isostatic rebound keeps lifting
  what erosion removes.

**Expected:** no simulation change; a table to tune against.

### E1. Re-tune stream power and diffusion

K, m and κ were tuned under the old `rebound` factor, which kept only 25%
of every change. Flexure now compensates 85% of broad lowering, but not of
narrow valleys, so the same K behaves differently. And at 28 km texels,
stream power sees only regional slopes.
- Sweep K (and m within 0.4–0.6) against the E0 table, with the decay test
  as a constraint: high enough to cut valleys to Earth's local relief, and
  low enough that belts survive the decay test.
- Make K resolution-aware. Slopes measured over a texel fall as texels grow,
  so scale K with the texel size relative to a reference (~(dx/dx_ref)^(1−m),
  calibrated by running 128², 256² and 512² to the same measures). Then the
  coarse run and the later fine pass use one physical setting.

**Expected:** inland relief p50 ~250–400 m and denudation within the target
band, without continents flattening within 50 Myr.

**Risk:** stream power alone at 28 km may not reach Earth's relief at any K
that keeps belts alive. E2–E5 add the missing processes rather than forcing
K.

**Done (resolution-aware K, decay test, fill fix, K = 1.5e-7).**
- K is set at a reference texel size (27.9 km) and scaled by
  (texel / 27.9 km)^−0.45. The exponent was measured, not assumed: at a
  fixed K, 100 Myr runs at 56, 28 and 14 km texels denuded 99, 52 and
  27 mm/kyr, so coarse texels erode faster (the implicit step cuts each
  texel towards its receiver whatever its size). The plan's +(1 − m) had
  the wrong sign. With the scaling, the three resolutions give 57, 52 and
  52 mm/kyr.
- `--bench N --freeze-after M` stops the plates after M iterations and
  only erodes: the decay test. From a 50 Myr world:

  | K | land p99 at freeze | +50 Myr | +100 Myr | shelf % at +100 |
  |---|---:|---:|---:|---:|
  | 4e-7 | 3646 m | 2491 m | 1939 m | 4.6 |
  | 5e-8 | 4453 m | 3967 m | 3664 m | 2.2 |

- K sweep (sphere, 100 Myr, deposition on):

  | K | denudation mm/kyr | land p99 | inland relief p50 | lakes % of land | river texels % | largest coastal basin |
  |---|---:|---:|---:|---:|---:|---:|
  | 0 | 0 | — | — | 8.9 | 2.0 | 1.43 M km² |
  | 5e-8 | 7 | 4602 m | 295 m | 3.2 | 1.6 | 0.89 M km² |
  | 1.5e-7 | 20 | — | — | 1.3 | 0.7 | 0.39 M km² |
  | 4e-7 | 52 | 3765 m | 284 m | 0.6 | 0.3 | 0.34 M km² |
  | 3.2e-6 | 463 | 3519 m | 730 m | 0.1 | — | — |

  Earth: ~50 mm/kyr; largest basins 3–6.6 M km² at 0.25° (priority-flood
  of ETOPO1), 43% of land in basins ≥ 1 M km².
- **The fill was cutting rivers short.** Our terrain, routed in Python
  with the same priority flood as Earth, holds Earth-sized basins (largest
  7.0 M km² on the torus vs Earth's 6.6), but the GPU's discharge never
  exceeded 0.5 M km². 1–3% of land texels were pits in the filled water
  surface, each the end of a river (one every ~36 texels at K = 4e-7). A
  depression that must *rise* (erosion deepened a pit, deposition or uplift
  raised an outlet) climbs only ε per pass under the fill equation, and
  the "unknown" reset meant to speed this up did not converge: it climbed
  every river draining into the pit, or refilled part of a lake from the
  rest of it, still too low. Faster erosion made more pits, which is why
  higher K seemed to fragment the drainage.
- **Fix:** the fill starts from "unknown" every step and lowers from above
  (terrain_fill.wgsl), with enough passes to drain 3000 km inland
  (`fill_reach_km`; 108 passes at 28 km). Texels the passes have not fully
  lowered still drain; they only stand a little high. No pits remain at any
  K. ε uses the mean texel size, so the pass needs no per-texel frame.
  Cost: 21 → 34 ms per iteration on the default sphere (torus 11.5 ms).
- K sweep again, with the fill fixed (sphere seed 1 / torus, 100 Myr):

  | K | denudation mm/kyr | inland relief p50 | largest basin | river texels % | lakes % of land |
  |---|---:|---:|---:|---:|---:|
  | 5e-8 | 7 / 10 | 315 / 564 m | 8.3 / 11.5 M km² | 3.9 / 3.1 | 5.4 / 9.0 |
  | 1.5e-7 | 24 / 34 | 365 / 618 m | 3.7 / 4.8 M km² | 3.6 / 3.1 | 4.1 / 6.6 |
  | 4e-7 | 72 / 98 | 442 / 710 m | 1.0 / 1.6 M km² | 2.1 / 1.9 | 4.7 / 5.3 |

  Earth: ~50 mm/kyr; relief 333 m; largest basins 3–6.6 M km².
- **K is now 1.5e-7:** Earth's relief and basin sizes, at half its
  denudation. Higher K still shrinks the basins, more gently than before;
  turning off flexure counters it (at K = 4e-7, before the fill fix), so
  erosion with flexural rebound reorganises the drainage, likely by
  lifting river mouths, which sit at base level, as the catchment above
  them unloads. Worth a look before raising K further.
- Our continents are not domes: elevation rises over the first ~300 km
  inland and then falls towards the interior, while Earth's keeps rising.
  Landmass sizes and distances to the coast match Earth's.

### E2. Sediment transport and deposition

Implement the erosion–deposition stream power law of Davy & Lague (2009) in
the implicit form of Yuan et al. (2019). Each texel carries a sediment flux
downstream, and deposits a share G of it per unit drainage (a dimensionless
deposition coefficient, ~1). At the coast, the remaining flux spreads onto
the shelf by marine diffusion (Yuan et al. 2019, marine domain). Deposition
adds load, so the flexure step makes basins subside under their sediment.
New field: sediment thickness, carried with the plates like crust age, and
eroded first (it has a higher K than bedrock).

**Expected:**
- the eroded mass is conserved (≥ 95% deposited somewhere);
- shelves and coastal plains grow (shelf ≥ 4.5%);
- interior basins fill flat, which makes the low tail of land local relief
  Earth-like;
- deltas form at large river mouths;
- lakes partly fill (lake % falls towards ~2%).

**Risk:** sediment flux needs one more accumulation-style pass per step
(flux scattered downstream), so expect ~+30% erosion step time.

**Done (fluvial and marine deposition; no sediment layer yet).**
- `deposition()` (terrain_common.wgsl) is applied in the erosion step:
  - land: a share G/drainage texels of the incoming flux is deposited;
    depressions trap it up to the filled surface;
  - sea: fill up to `shelf_m` (100 m) below sea level, no steeper than
    `marine_slope` from the downstream texel.
- Sea texels get a steepest-descent receiver, so the flux carries on down
  the shelf and slope.
- terrain_sediment.wgsl carries the flux downstream (Jacobi scatter, 8
  passes, fixed point) after the water. The next step deposits by the same
  rule, so mass is conserved: 99.5–101% of eroded rock is deposited.
- Deposits add load, so basins subside under them via flexure.
- `.eroded` and `.deposited` dumps (totals since reset); compare.py prints
  the sediment budget.
- Results at 100 Myr (sphere seeds 1–2 and torus, K = 5e-8):
  - lakes 6.6% → 3.2–4.4% of land (Earth's HydroLAKES 1.8%);
  - only 25–33% of the deposit reaches the sea, and the shelf does not
    grow (1.0% vs 5.3%): too much sediment stops on land at G = 1, and
    too little is eroded at this K;
  - time per iteration 16.2 → 21.0 ms.
- Not yet: the sediment thickness field with a higher K than bedrock, and
  diffusing marine sediment.

### E2a. Pelagic sediment (done ahead of the rest of E2)

The sediment field E2 needs is started early, fed only by pelagic settling
(plankton shells and wind-blown dust, a few m/Myr on all sea floor), because
the ocean is ~88% of the remaining hypsometry distance: our old sea floor
sits flat at the GDH1 asymptote (−5.6 km), and GDH1 is the depth of
sediment-free basement, while Earth's old sea floor carries 0.3–0.6 km of
sediment. See plan-tectonics.md / terrain-progress.md for the measurement.
River sediment (E2) and coastal sediment (E2b) feed the same field later.

**Done.** `key_sediment` / `cur_sediment` (m) are carried with the plates
like the crust: new sea floor starts bare, subducted sea floor takes its
sediment down (accretionary wedges are below the grid), and the surface
rises by 0.55 × the thickness (sediment ρ ≈ 2.0 replacing water over
mantle). Pelagic settling only: carbonate ooze 10 m/Myr above the CCD
(4.5 km), red clay 1 m/Myr below it, integrated along each floor's
subsidence; the starting ocean begins with what its age has collected.
`compare.py` reports sea-floor sediment; dumps write FILE.sediment. Cost
~0.3 ms/iteration (11.0 → 11.7 ms coupled).

| Run | Sea-floor sediment mean (m) | Ocean mean (m) | Hypsometry distance (m) |
|---|---|---|---|
| Seed 1 | 354 | −4824 → −4638 | 757 → 658 |
| Seed 2 | 334 | −4726 → −4550 | 740 → 646 |
| Seed 3 | 315 | −4626 → −4460 | 602 → 517 |
| Torus | 294 | −4575 → −4418 | 714 → 630 |

The ocean is still 567 m of the 658 m distance (seed 1), now in the middle
of the depth range: at the 50th and 60th percentiles of elevation we are at
−4.5 and −3.4 km, Earth at −3.3 and −1.9 km. That is continental slopes,
rises and submerged continental crust (~11% of Earth's surface; ~3% of ours),
which river and coastal sediment (E2, E2b) and thinned rifted margins (T5)
build.

### E2b. Coastal and wave erosion

Waves and storms erode coasts and the shallow sea bed and move the material
offshore and along the coast: cliff retreat and shore platforms (Sunamura
1992; Trenhaile 2000), headlands and bays (Limber & Murray 2011), longshore
drift building spits, barriers and capes (Ashton, Murray & Arnoult 2001), and,
with glacial sea-level swings of ~120 m, the planation of a band that makes
Earth's flat shelves breaking at ~−130 m.

At 28 km texels, what can be resolved is the large-scale part:
1. **Wave power per coastal texel**, from exposure (open-water fetch) times
   storminess by latitude (most in the 40–60° westerly storm belts; the wind
   bands of E3).
2. **Coastal erosion**: land and sea bed near sea level erode at a rate
   proportional to wave power ÷ rock strength, decaying with depth to storm
   wave base (~100–200 m) and with the width of shallow water in front
   (platforms that widen absorb wave energy, so retreat limits itself). A
   coastal land texel is cut back towards a platform just below sea level:
   cliff retreat, averaged over the texel.
3. **Offshore deposition**: the eroded material and river sediment (E2)
   move offshore by depth-dependent marine diffusion (fast in the surf zone,
   slow in deep water; Yuan et al. 2019, marine domain), building the shelf
   edge and slope outwards.
4. **Sea-level oscillation** (with E6): sea level swinging over ±120 m makes
   1–3 act across the whole band rather than on one line.

**Expected:** shelf area towards Earth's 5.3% with a flat top and a break
near −130 m; fewer coasts dropping straight into deep water; exposed coasts
cut back and sheltered ones built out, smoothing coastlines at large scale.

Not resolvable at 28 km and left to E7 (the high-resolution pass): cliffs,
headlands and bays from differential erodibility (E4), beaches, and capes
and spits from longshore drift (a one-line coastline model).

### E3. Orographic rain

Replace uniform rain with a simple orographic model. Fix a wind direction per
latitude band (trade winds, westerlies, polar easterlies on the sphere; one
direction on the torus). Rain rises with upwind ascent and falls in the lee
(a rain shadow from the moisture lost upwind). A cheap version marches
moisture along the wind for a fixed number of texels. The linear model of
Smith & Barstad (2004) is the reference if it needs to be better.

**Expected:** asymmetric ranges (steep, deeply cut windward flanks, drier
and higher lee sides), and arid interior basins with no outlet.
Willett (1999) predicts the asymmetry. Combined with per-lake water balance
(below), dry basins stop being permanent lakes.

**Done (moisture marched along the wind; terrain_rain.wgsl).**
- Wind (`wind_init`, once per reset):
  - sphere: trade winds below 30°, westerlies to 60°, polar easterlies
    beyond, with a 0.4 meridional part; the torus has one direction
    (`wind_deg`);
  - stored per texel: the two neighbours nearest upwind, picked in world
    space so tile skew does not matter, and their weights;
  - calm air where the bands meet takes its air from all neighbours.
- Moisture (`moisture`, 8 Jacobi passes a step, state kept between steps):
  - sea air has moisture 1; each land texel rains out a share
    `rain_base` (texel / `rain_length_km` = 1500 km), less in descending
    air, plus what lifting above the air's lift level condenses
    (`vapour_m` = 5000 m scale);
  - the lift level relaxes to the ground over `lift_relax_km` (500 km), so
    a range dries the air behind it until the ground rises again;
  - 30% of the air comes from all neighbours (`eddy`), and moisture never
    falls below 0.15 (`background_moisture`: air from aloft).
  - The sphere also scales rain by latitude: wet tropics and mid-latitude
    storm tracks, dry subtropics and poles (`climate_bands`).
- Runoff is normalised so its land mean is `rain`: the climate moves water
  around but does not change the total, so K needs no re-tuning.
- Results at 100 Myr (sphere seeds 1–2, torus):

  | | sphere s1 | sphere s2 | torus | Earth |
  |---|---|---|---|---|
  | arid land % (< 0.2 × mean) | 22.6 | 26.4 | 0.2 | ~20 |
  | dry land % (< 0.5 × mean) | 52 | 60 | 52 | ~41 |
  | largest drainage M km² (uniform rain) | 3.0 (3.7) | 6.1 (5.1) | 4.5 (4.8) | 6.6 |
  | lake area % of land (uniform rain) | 3.7 (4.1) | 4.2 (4.6) | 5.9 (6.6) | 1.8 |
  | inland relief p50 m (uniform rain) | 308 (365) | 311 (366) | 577 (618) | 333 |

  - Wet land (> 1.5 × mean, 17% of land) has lost 3465 m on average and
    dry land (< 0.5 × mean) 1541 m; above 1 km the wet flanks have lost
    7189 m and the dry ones 2476 m.
  - The torus has no latitude bands, so almost none of it is arid.
  - Time per iteration 34–35 → 37.8 ms (sphere), 11.5 → 12.4 ms (torus).
- Runoff follows the climate (Budyko, Fu's form, `runoff_pass`): runoff =
  P · ((1 + φ^w)^(1/w) − φ) with φ = PET / P, PET `pet_ratio` (2) × mean
  land rain at the equator, falling to 0.15 of that at the poles; w = 2.6.
  Lakes evaporate at PET where they lie, so desert lakes shrink and wet
  ones spill. Runoff is normalised as rain was. At 100 Myr (seeds 1–2,
  torus; before → after):
  - runoff / rain 0.39–0.41 (Earth ~0.35) without tuning; the wettest 20%
    of land yields 86–90% of the runoff;
  - lake area 4.6 / 6.3 / 5.9 → 3.0 / 3.6 / 4.3% of land; lakes ≥ 10^5 km²
    9 / 11 / 10 → 7 / 4 / 5; largest 564k / 1076k / 423k → 296k / 614k /
    461k km² (Caspian 371k);
  - the 10 largest basins' rivers (median) 3522 / 3928 / 3280 →
    3641 / 4034 / 3991 km (Earth 4779 km, same routing);
  - denudation 23.0 / 24.0 / 36.0 → 18.7 / 20.6 / 33.6 mm/kyr: with
    m = 0.5, concentrating the same water erodes less in total.
- What did not work:
  - Unnormalised rain: the land mean fell to 0.3–0.4, which cut discharge
    and with it erosion and basin size (largest 0.9–2.4 M km²).
  - A pure upwind march: half of land got no rain at all. The upwind
    neighbours were picked in tile coordinates, which on the skewed cube
    tiles pointed along the wind band rather than across it, and the
    calm air at band edges carried nothing in.

### E4. Rock type sets erodibility

Use the rock type the tectonics now provides (T5): cratons and old orogens
hard, sediment soft, volcanic arcs intermediate, and buried sediment older
than ~50 Myr hardened to sedimentary rock. K varies by 1–2 orders of
magnitude between them (Stock & Montgomery 1999).

**Expected:** differential erosion (resistant ridges, soft valleys, cuestas
where uplift tilts sedimentary basins), and higher local relief at the same
mean denudation. Cratons stay as low, slowly eroding shields.

### E5. Sub-grid relief and routing

- **Multiple-flow-direction routing** (Freeman 1991; or D∞, Tarboton 1997)
  for accumulation on gentle slopes, keeping D8 for the channel network. On
  a 28 km grid D8 draws parallel, axis-aligned rivers across plains.
- **Sub-grid hillslope relief:** keep a per-texel sub-grid relief value that
  grows with incision and decays with diffusion. Use it for erosion rates
  and as the starting detail for the high-resolution pass.

**Expected:** rivers that meander across plains instead of ruling straight
lines, and a land slope distribution closer to Earth's at the low end.

**Routing done** (terrain_route.wgsl): discharge is shared among all
downhill neighbours by slope^p, with p rising from 1.1 on unchannelled
ground to 8 at ~`river_texels` of drainage (flow-dependent MFD); erosion
still cuts towards the steepest neighbour. Weights are packed as 3 bits per
direction beside the D8 receiver. Its measured effect is small: after T5's
inherited structure, few plains are smooth enough to rule parallel lines
(river texels with a parallel river two texels away: 81% before T5, 70%
after, 71% with MFD; all Earth measures within ±10 m). Sub-grid relief is
still to do.

**Striped lakes, a depression-filling bug.** The solid-blue stripes on some
plains were not rivers: they were lakes whose water surface alternated
texel by texel between a level and "unknown" (1.5–2.3% of land never
drained). One fill pass both reset rising lakes to unknown and refilled
unknown texels, so a texel refilled from a neighbour that was about to be
reset, and the fronts locked into stripes. Now 8 reset passes run before
the 16 lowering passes each step: undrained land 0%, lakes solid. Lakes
cover 7.5–10% of land (Earth ~2–3%) because every closed basin fills to
its spill point; E6's water balance will lower them. Cost: 10.5 →
12.1 ms/iteration.

### E6. Surface water balance and sea level

- **Per-lake water balance:** label depressions, and set each lake's level
  where inflow equals evaporation over its area, never above the outlet
  (design-decisions.md, "Surface water steady state").
- **Conserved ocean volume:** sea level is solved each iteration from a
  fixed ocean volume, so it rises and falls as sea floor ages and
  continents thicken. That replaces the fixed 0 m.

**Expected:** terminal salt lakes in dry basins. Sea level moves by tens to
hundreds of metres over a run, which changes shelf area realistically.

**Lake water balance done** (terrain_lake.wgsl). Filled texels are
labelled by lake (min-label propagation with pointer jumping, 16 passes);
per lake, atomics gather the lowest bed, the spill level, the texel count
and the exact inflow (runoff on the lake plus every share of discharge sent
into it, as the accumulation shares it). The level is a fraction of the way
from bed to spill, moved each step towards the area where
`evaporation` × area = inflow; the accumulation removes the evaporated
share where water leaves the lake, all of it from a closed basin. Routing
still uses the filled surface; a `lake` field holds the wet part (display,
FILE.lake, compare.py). Evaporation is 4× land runoff (open water ~1.2 m/yr
against ~0.3 m/yr runoff).

compare.py now counts lakes (≥ 5 m deep) and sets them beside Earth's
terrain filled to its spill points at the same resolution:

| Sphere seed 1, 100 Myr | Earth's terrain, filled | Ours, no evaporation | Ours, evaporation 4 |
|---|---|---|---|
| Lakes | 5204 | 1607 | ~1500 |
| Lake area, % of land | 11.7 | 6.4 | 6.6 (seed 2 7.2, torus 8.5) |
| Land draining to closed lakes (within a tile; lower bound) | — | ~1% | 8–17% |

Real lakes cover 1.8% of land (HydroLAKES). **Evaporation barely shrinks
ours:** with uniform rain, most of our depressions get enough inflow to
stay full; only basins with a large floor for their catchment close. On
Earth, Earth-sized basins close because of climate (E3), and lakes in wet
regions are few because they are short-lived: rivers fill them with
sediment (E2) and cut down their outlets (E1). Those, not evaporation, are
what remove the many small lakes. (A first version that measured inflow as
the largest discharge at an exit undercounted it where flow leaves over
several texels, and closed half the land's drainage.) Cost: 12.7 →
16.2 ms/iteration. Sea level is still fixed.

### E7. High-resolution downscaling

Once the coarse run matches the table, add the fine pass from the coupling
notes (design-decisions.md, "Coupling across timescales"). Record the uplift
rate, rock type and rain over the last ~20 Myr. Upsample 4× with procedural
detail, and erode through that period on the fine grid. Valleys, hillslopes
and ridgelines form there. Coastal features too fine for the coarse grid form here: cliffs,
headlands and bays (E2b with E4's rock types), beaches, spits and capes
from longshore drift. Validate against Earth at the fine resolution,
using ETOPO at 1 arc-minute (or SRTM for land) in the same tool.

## Checkpoints

As in the tectonics plan: after each change, run both topologies, update
[terrain-progress.md](terrain-progress.md), keep the change only if it moves
its targets without breaking others, and commit separately. The decay test
(E0) runs after every change from E1 on.

## References

- Davy & Lague 2009, *Fluvial erosion/transport equation of landscape evolution models revisited*, JGR.
- Yuan et al. 2019, *A new efficient method to solve the stream power law model taking into account sediment deposition*, JGR Earth Surface.
- Smith & Barstad 2004, *A linear theory of orographic precipitation*, J. Atmos. Sci.
- Willett 1999, *Orogeny and orography*, JGR.
- Stock & Montgomery 1999, *Geologic constraints on bedrock river incision using the stream power law*, JGR.
- Freeman 1991, *Calculating catchment area with divergent flow based on a regular grid*, Computers & Geosciences.
- Tarboton 1997, *A new method for the determination of flow directions and upslope areas in grid digital elevation models*, WRR.
- Sunamura 1992, *Geomorphology of Rocky Coasts*, Wiley.
- Trenhaile 2000, *Modeling the development of wave-cut shore platforms*, Marine Geology.
- Limber & Murray 2011, *Beach and sea-cliff dynamics as a driver of long-term rocky coastline evolution and stability*, Geology.
- Ashton, Murray & Arnoult 2001, *Formation of coastline features by large-scale instabilities induced by high-angle waves*, Nature.
- Hack 1957, *Studies of longitudinal stream profiles in Virginia and Maryland*, USGS.
- Whipple & Tucker 1999, *Dynamics of the stream-power river incision model*, JGR.
