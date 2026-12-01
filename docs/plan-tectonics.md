# Plan: tectonics changes (before erosion)

Status: planned, not started. Follows [terrain-progress.md](terrain-progress.md),
which records the current numbers and why they fall short.

Tectonics comes first because erosion only reshapes the relief tectonics
gives it. Re-tuning erosion on the current tectonics would fit K to the
wrong landscape: continents that shrink too fast, smooth interiors, and
belt fronts that are cliffs. Once these changes land, the erosion plan
([plan-erosion.md](plan-erosion.md)) starts from a fresh baseline.

## Baseline and targets

Default sphere (10 × 256², seed 1), 100 Myr (200 iterations), erosion
coupled, measured with `tools/compare.py`. Items marked *new measure* need to
be added to the tool first (change T0).

| Measure | Earth | Now | Target after this plan |
|---|---:|---:|---:|
| Continental crust, % of surface (start 40%) | ~40 | 26 | ≥ 35 |
| Continental crust volume kept over 100 Myr *(new measure)* | ~100% | ~71% | ≥ 95% |
| Land % | 29.0 | 21.3 | 25–32 |
| Shelf % (0 to −200 m) | 5.3 | 2.6 | ≥ 3.5 (≥ 5 needs sediment) |
| Ocean mean (m) | −3685 | −4736 | −4300 to −3900 |
| Sea-floor age, median (Myr) *(new measure)* | ~55 | ~95 | 45–70 |
| Land p99 (m) | 4648 | 6022 | 4500–5500 |
| Inland local relief p50, before erosion (m) *(new measure)* | 465 (eroded) | 100 | ≥ 200 |
| Hypsometry distance, whole surface (m) | 0 | 1218 | ≤ 700 |
| Hypsometry distance, land (m) | 0 | 228 | ≤ 200 |

Earth's sea-floor age median is from Müller et al. (2008). Its local relief
includes erosion, so the tectonic target for relief before erosion is about
half of it. Both topologies are checked; the torus targets are the same.

## Changes, in order

### T0. Measures first

Add the measures marked *new* to `tools/compare.py`:
- continental area and volume (the dump already has the crust), and the
  volume at t = 0 (the dump records the run length, so the run is repeated at
  1 iteration, or a `--dump-start` option writes FILE.start.crust);
- sea-floor age percentiles (with Earth's from Müller et al. 2008, as
  reference constants);
- inland local relief (max − min over 5 × 5 texels where the whole window is
  above sea level), for both us and Earth.

**Expected:** no simulation change. Every later step is judged on this table.

### T1. Plate speed by plate type

At generation, measure each plate's continental fraction (a GPU count per
plate, read back once, like the continent histogram). Scale its speed down
with continental fraction: mostly-oceanic plates move 5–10 cm/yr, mostly
continental ones 1–3 cm/yr. That stands in for slab pull, which only oceanic
plates have (Forsyth & Uyeda 1975).

**Expected:** continents converge 2–3× less often. Continental area at
100 Myr rises from 26% to ~32%. The ocean still recycles, because fast oceanic
plates are what subduct.

**Risk:** continents become too static, with fewer mountain belts. Check that
land p90 stays above ~1500 m.

### T2. Sea floor subducts by age

At ocean–ocean convergence, the older (denser) crust subducts instead of
the lower-ranked plate's (the per-plate rank remains the tie-breaker within
a few Myr of age difference). Continental crust still always overrides.

**Expected:** the oldest sea floor is consumed first. The sea-floor age median
falls from ~95 to ~60 Myr, and the ocean mean rises by ~400 m (younger floor
is shallower under GDH1).

**Risk:** subduction polarity may flip along a boundary where ages cross,
which makes jagged arcs. Keep a hysteresis margin (e.g. 10 Myr) before
the age decides.

### T3. Orogenic spreading instead of a thickness cap

Replace the hard 70 km cap with lateral spreading. Thickness above a
threshold (~50 km) relaxes much faster than normal (gravitational collapse).
Where very thick continental crust meets oceanic crust on the same plate, the
excess pushes the continent's edge outwards: the oceanic texel becomes
continental, with the moved volume as its thickness. That is accretionary
growth and foreland widening. Volume is conserved exactly. Keep a cap only as
a safety limit (~90 km).

**Expected:** continental volume is conserved within ~5%, and continental
area recovers part of what collisions take (target ≥ 35% together with T1).
The highest 1% of land falls to 4.5–5.5 km. Belts widen into plateaus with
gentler fronts, which also cuts the steepest land slopes (p99 now 153 m/km,
Earth 44).

**Risk:** fast relaxation needs more passes, or a stable implicit step.
Watch the cost per keyframe.

### T4. Colliding continents slow down and suture

When two continental plates collide, record the collision (convergent
boundary length with continental crust on both sides). Damp the plates'
relative motion over ~10–20 Myr, until they move together or one changes
direction. This is what stopped India–Asia from sliding through. Plates
whose relative motion falls below a threshold are welded into one plate at
the next keyframe.

**Expected:** collisions build one belt and stop, instead of consuming
continents for the whole run. Area loss falls further. Plate count drops
over time, so it must be paired with rifting: split a large plate along its
thinnest continental crust when it exceeds a size limit, which gives the
supercontinent cycle.

**Risk:** this is the largest change. Plate motion stops being fixed per
plate, so the keyframe/rotation scheme must handle a plate whose rotation
changes at a keyframe (it already re-anchors at keyframes, so motion changes
are allowed only there).

### T5. Inherited continental structure

Start continents with structure, not just smooth 35 ± 6 km noise:
- **cratons:** thick (40–45 km), stable cores, low lying because they are
  cold and dense (a density term, not just thickness);
- **old orogens:** long belts of thickened crust (ridged noise along random
  great-circle arcs), partly worn down (thinner than active belts);
- **rifts and basins:** narrow thinned zones (25–30 km) inside continents,
  where sediment will later collect.

**Expected:** inland local relief before erosion rises from ~100 m to ≥ 200 m
at the median. The land hypsometry gets Earth's long tail of moderate
uplands. Erosion then has ridges and basins to carve into valleys and fill.

**Risk:** this is procedural, so it can look painted on. Keep the amplitudes
modest and let T3 and erosion reshape them.

### T6. Artifacts

- **Sea-floor age bands.** New crust in an opening gap gets age 0 at each
  keyframe, so ages step by the keyframe interval. Give gap texels the age
  implied by their distance from the ridge (distance ÷ spreading rate)
  instead.
- **Staircase coasts.** The continental flag is resampled to the nearest
  texel at each keyframe. Carry a continuous continental fraction (0–1,
  sampled bilinearly like `crust.w`) and threshold it at 0.5 when drawing and
  classifying.
- **Straight plate edges.** Rift edges follow the rigid motion, so they are
  straight where plates separate. This mostly resolves once rifting (T4)
  splits plates along continental weak zones (T5) rather than along the
  starting Voronoi edges.

**Expected:** the equalised grey scale shows no keyframe banding and smooth
coasts. The numbers barely move; this is a qualitative fix.

## Checkpoints

After each change: run the sphere and the torus, update the table in
[terrain-progress.md](terrain-progress.md), and keep the change only if it
moves its target measures without pushing others outside the target range.
Commit each change separately. Re-run the bench timings: T3 and T4 touch
every keyframe.

## References

- Forsyth & Uyeda 1975, *On the relative importance of the driving forces of plate motion*, GJI.
- Müller et al. 2008, *Age, spreading rates, and spreading asymmetry of the world's ocean crust*, G³.
- Stein & Stein 1992, *A model for the global variation in oceanic depth and heat flow with lithospheric age*, Nature.
- Rey, Vanderhaeghe & Teyssier 2001, *Gravitational collapse of the continental crust*, Tectonophysics.
- Cortial et al. 2019, *Procedural Tectonic Planets*, CGF (plate rifting and suturing in a terrain generator).
