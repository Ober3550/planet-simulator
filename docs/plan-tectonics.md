# Plan: tectonics changes (before erosion)

Status: T0–T3, T5a and T5 done (results under each); T4 next. All processes in
this plan and the erosion plan are implemented before any parameter tuning
(see "Tuning, last"). Follows [terrain-progress.md](terrain-progress.md),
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

| Measure | Earth | Before T1 | After T1 | Target after this plan |
|---|---:|---:|---:|---:|
| Continental crust, % of surface (start 40%) | ~40 | 26.4 | 32.5 | ≥ 35 |
| Continental crust volume kept over 100 Myr | ~100% | 70.7% | 85.3% | ≥ 95% |
| Land % | 29.0 | 21.3 | 25.4 | 25–32 |
| Shelf % (0 to −200 m) | 5.3 | 2.6 | 3.2 | ≥ 3.5 (≥ 5 needs sediment) |
| Ocean mean (m) | −3685 | −4736 | −4727 | −4300 to −3900 |
| Sea-floor age, median (Myr) | ~55 | 88 | 137 | 45–70 |
| Land p90 (m) | 2118 | 1992 | 1362 | 1500–2500 |
| Land p99 (m) | 4648 | 6021 | 5718 | 4500–5500 |
| Inland local relief p50 (m) | 333 | 131 | 143 | ≥ 200 before erosion |
| Hypsometry distance, whole surface (m) | 0 | 1218 | 992 | ≤ 700 |
| Hypsometry distance, land (m) | 0 | 228 | 213 | ≤ 200 |

Earth's sea-floor age median is from Müller et al. (2008). Inland local
relief is max − min over 5 × 5 texels (~140 km) where the whole window is
above sea level, between 80° S and 80° N for Earth. (An earlier ad hoc version
of this measure gave Earth 465 m; 333 m is the tool's definition.) Earth's
value includes erosion, so the tectonic target before erosion is lower. Both topologies are checked; the torus targets are the same.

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

**Done.** `compare.py` reports inland relief for both worlds, and a crust
table: continental area at the start and now, volume kept, mean continental
thickness and sea-floor age. It also writes `measures.json`. The erosion
bench writes FILE.start.crust. `--set NAME=VALUE` sets any numeric plate
setting from the command line, for experiments without rebuilding.

Measuring the start state exposed a bug: `regenerate` moved the plates
before rebuilding the per-block reach masks, so after a previous run the
starting world had holes (9% fresh sea floor in one case), and the terrain
was built from it. The masks are now rebuilt first.

The budget also showed where continental crust goes. Area is lost where
continental crust converges with continental crust (it becomes thickness),
and the 70 km cap then discards the volume: with the cap lifted, 94% of the
volume is kept but stacks reach 2000 km, because one keyframe band of
thickening is more than relaxation can spread. That is T3's problem.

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

**Done** (`slab_pull`, default 1; 0 restores the old speeds). A per-plate GPU
count of continental texels at generation sets each plate's speed. The
generated speed's place in its range is kept, so nothing else in the seed
changes. A linear mapping barely helped: continents are not aligned with
plates, so most plates are 30–55% continental and still moved 4–6 cm/yr.
As on Earth, the change is now sharp (a smoothstep from 10% to 35%
continental).

| Seed | Continental % (off → T1) | Volume kept % | Land % | Land p90 (m) | Sea-floor age p50 (Myr) | Hypsometry distance (m) |
|---|---|---|---|---|---|---|
| 1 | 26.4 → 32.5 | 70.7 → 85.3 | 21.3 → 25.4 | 1992 → 1362 | 88 → 137 | 1218 → 992 |
| 2 | 26.9 → 33.2 | 78.0 → 89.3 | 23.8 → 27.7 | 4698 → 1505 | 49 → 127 | 938 → 856 |
| 3 | 25.1 → 34.4 | 75.2 → 90.3 | 21.8 → 29.0 | 5420 → 1006 | 50 → 124 | 1067 → 816 |
| 1, torus | 21.6 → 29.8 | 65.5 → 83.1 | 18.7 → 24.7 | 4921 → 3930 | 66 → 81 | 1305 → 957 |

The continental budget and the hypsometry improve on every seed. Two side
effects:
- **The risk happened.** Land p90 swings widely between seeds; it was often
  far above Earth's and now falls to 1.0–1.5 km on the sphere. Fewer
  collisions build fewer belts, and the belts that form are capped (T3)
  and not sustained (T4).
- **Mountains narrowed partly for a numerical reason.** Keyframes come
  when the slowest plate has moved a few texels; T1 slowed the slowest
  plates, so keyframes halved (16 → 8 per 100 Myr). Relaxation runs a fixed
  number of passes per keyframe, so belts now get half the spreading per
  Myr, stay narrow and hit the cap. Fixed in T3 by making relaxation a rate
  per Myr.
- **Sea floor got older.** Slow continents mean less spreading overall,
  and the oldest sea floor is not consumed first. The ocean mean depth
  barely moves, because GDH1 levels off past ~100 Myr. This makes T2
  more important.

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

**Done.** Between oceans the score is rank − age / 10 Myr, so the younger
side overrides once ages differ by more than ~10 Myr; continental crust still
always wins. The effect is small:

| Run | Sea-floor age p50 (Myr) | Ocean mean (m) | Hypsometry distance (m) |
|---|---|---|---|
| Seed 1 | 137 → 135 | −4727 → −4709 | 992 → 973 |
| Seed 2 | 127 → 123 | −4681 → −4675 | 856 → 843 |
| Seed 3 | 124 → 86 | −4711 → −4685 | 816 → 789 |
| Torus | 81 → 62 | −4631 → −4563 | 957 → 907 |

Why: most old sea floor is starting ocean that never reaches a trench
(50–62% of the ocean at 100 Myr). Only 26–33% of the surface is sea floor
made during the run; Earth makes ~3 km²/yr, which would be ~60% in 100 Myr.
Spreading is half Earth's because continents are placed independently of
plates: nearly every plate is mixed, T1 slows them all, and only 2 of 14
plates (both small) are fast and oceanic. Earth has the Pacific (~20% of the
surface, almost all ocean) and several more fast oceanic plates. Addressed
by T5a.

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

**Done.** Only thickness above 45 km relaxes (with T5). Relaxation is a
collapse diffusivity, 1550 km²/Myr: passes per keyframe follow from it, the
interval and the texel size (on the default sphere, 10 passes/Myr instead of
~0.56 after T1 lengthened the intervals). A continental texel with excess
pushes it into an oceanic neighbour on the same plate, which becomes
continental. Volume is conserved by all of it.

**The cap could not go.** Without it, p99 rose to 6.9–8.7 km, and faster
spreading barely helped (6.6 km at 25 passes/Myr). The move pass rebuilds
the current crust from the keyframe every iteration, so a collision stacks
a whole interval's convergence (hundreds of km at 14 Myr) onto one band at
double thickness or more, and relaxation only runs at keyframes. The
70 km cap stays as the limit on that stacking. Removing it needs thickening
spread across the deforming zone in the move pass, or shorter keyframes
(T6).

| Run | Land p50 / p90 / p99 (m) | Volume kept % | Land % | Hypsometry distance, land / whole (m) |
|---|---|---|---|---|
| Seed 1 | 553 / 1304 / 4565 → 576 / 1478 / 4691 | 90.7 → 92.2 | 31.5 → 31.6 | 233 / 653 → 173 / 634 |
| Seed 2 | 551 / 1311 / 5840 → 574 / 1568 / 5346 | 89.0 → 90.4 | 30.6 → 30.9 | 225 / 641 → 173 / 625 |
| Seed 3 | 505 / 1446 / 5723 → 541 / 2067 / 5122 | 92.8 → 94.3 | 31.0 → 31.4 | 197 / 506 → 122 / 483 |
| Torus | 644 / 1903 / 5884 → 704 / 3017 / 5340 | 83.9 → 86.0 | 28.0 → 28.4 | 251 / 634 → 330 / 651 |

(Earth land: 421 / 2118 / 4648.) Belts widen into higher ground: land p90
moves towards Earth's on the sphere and p99 falls on two seeds of three.
The steepest slopes ease a little (p99 105 → 104 m/km sphere, 91 → 86
torus; Earth 44). Continental area barely moves: spreading into the ocean
only happens where a belt reaches a passive margin. The torus overshoots
(p90 3.0 km): it loses twice the sphere's volume at the cap, so it has
more thickened crust to spread, a collision rate T4 should reduce.
About 10% slower per iteration (more relaxation passes at keyframes).

Relaxation becomes a rate per Myr: passes scale with the keyframe interval,
so belt width no longer depends on how fast the slowest plate moves (see T1).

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

**Plate driving forces.** Once motion can change at keyframes, T1's proxy
(speed from continental share, fixed at generation) becomes the physical
version. On Earth, plate speed does not follow mass or area (Forsyth & Uyeda
1975: the large Pacific plate is fast and Eurasia slow; small Cocos is fast and
Caribbean slow). It follows slab pull: the share of the plate's edge where
its own oceanic lithosphere subducts, stronger for older, denser slabs,
minus basal drag from continental keels. At each keyframe, measure each
plate's subducting trench length (weighted by slab age) and continental
area, and ease its speed towards the speed they imply. Ridge push is a
smaller, second term.

**Risk:** this is the largest change. Plate motion stops being fixed per
plate, so the keyframe/rotation scheme must handle a plate whose rotation
changes at a keyframe (it already re-anchors at keyframes, so motion changes
are allowed only there).

### T5a. Continents placed by plate

Generate continents per plate rather than from global noise: choose plates
to be oceanic (no continent, or only small microcontinents) and place each
continent within a continental plate, offset from its centre, so its
margins are passive on one side and active on the other, as on Earth.
Target Earth's mix: about half the surface on mostly oceanic plates,
including at least one Pacific-sized one.

**Expected:** with T1, a few large fast oceanic plates, so spreading
approaches Earth's ~3 km²/yr, the starting ocean is recycled within the run
(sea-floor age median towards ~60 Myr, ocean mean shallower), and continents
collide less often (continental area kept rises further).

**Done** (`oceanic_plates` 0.35, `continent_focus` 0.1; `oceanic_plates=0`
restores global noise). A first GPU pass measures plate areas; the largest
plate and then random others become oceanic until they cover 35% of the
surface. The continent noise is lowered by a fixed 0.6 on oceanic plates and,
on continental plates, by up to `continent_focus` towards the plate's edge
from a continent centre offset 20–50% of the plate's radius from its seed.
The threshold is then solved for 40% continental crust as before.

Two things the first version got wrong:
- **The margin taper was in noise units**, and the bias steepens the
  value near coasts ~4×, so shelves became 4× narrower. The taper is now
  150 km, from the value's local gradient (an estimated distance to the
  coast).
- **One bias strength cannot do both jobs.** Clearing oceanic plates needs
  ≥ 0.2, but at 0.2 and above continents on continental plates become
  round and smooth-coasted (coastline per continental area 4.7% → 1.9%;
  continental crust below sea level at the start 16% → 5%). Oceanic plates
  now get a fixed 0.6; continental plates a mild 0.1.

| Run | Sea-floor age p50 (Myr) | Continental % / volume kept % | Land % | Shelf % | Land p90 (m) | Inland relief p50 (m) | Hypsometry distance (m) |
|---|---|---|---|---|---|---|---|
| Seed 1 | 135 → 86 | 32.5 / 85 → 35.5 / 91 | 25.5 → 32.4 | 3.2 → 1.9 | 1408 → 1012 | 144 → 97 | 973 → 757 |
| Seed 2 | 123 → 69 | 33.2 / 89 → 34.1 / 90 | 27.9 → 31.2 | 2.4 → 1.6 | 1504 → 1220 | 171 → 94 | 843 → 740 |
| Seed 3 | 86 → 67 | 34.4 / 91 → 35.4 / 94 | 29.1 → 32.7 | 2.6 → 1.5 | 1001 → 1223 | 139 → 106 | 789 → 602 |
| Torus | 62 → 43 | 29.8 / 83 → 31.3 / 85 | 24.8 → 29.2 | 2.3 → 1.3 | 3930 → 1563 | 236 → 180 | 907 → 714 |

What remains:
- **Too much land, too few shelves.** Merged continents have less coast,
  and only ~8% of continental crust starts below sea level (Earth ~27%:
  shelves, submerged plateaus, flooded interiors). Shelves are mostly built
  by sediment (E2); thinned rifted margins and submerged plateaus come with T5.
- **Smooth interiors.** Large continents are uniform noise inside: inland
  relief fell to ~100 m. T5 is the fix.
- **The ocean is still ~1 km too deep** although its age is now Earth-like.
  GDH1 is the depth of sediment-free basement; Earth's ocean floor carries up
  to ~1 km of sediment, plus shelves and slopes. Sediment is E2.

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

**Done** (`continental_interior_km` in plates_init.wgsl): broad swells and
sags (±5 km), cratons (a low-frequency mask; flat, low shields where the
rest fades out), old orogens (+8 km along ridged noise: sinuous belts
thousands of km long), rifts (−9 km, narrower, in some regions only) and
±1.5 km at ~100 km. No density term for cratons yet: they are made low by
thickness. The structure is recentred so the mean continental thickness
stays ~35 km: the first version added 2.3 km on average, raising all land
~340 m (land median 820 m against Earth's 421 m).

Relaxation would have erased the structure (every thickness difference
diffused at every keyframe), so T3's first part comes with it: only
thickness above 45 km flows (flux ∝ difference of excesses, so volume is
conserved). Over-thickened belts spread into their forelands; normal crust
keeps its structure.

| Run | Inland relief p50 (m) | Land p50 / p90 (m) | Land % | Hypsometry distance, land / whole (m) |
|---|---|---|---|---|
| Seed 1 | 97 → 308 | 460 / 1012 → 558 / 1308 | 32.4 → 31.5 | 288 / 658 → 233 / 654 |
| Seed 2 | 94 → 298 | 485 / 1220 → 554 / 1314 | 31.2 → 30.7 | 276 / 646 → 227 / 642 |
| Seed 3 | 106 → 340 | 484 / 1223 → 509 / 1448 | 32.7 → 31.1 | 258 / 517 → 197 / 507 |
| Torus | 180 → 492 | 565 / 1563 → 646 / 1925 | 29.2 → 28.1 | 246 / 630 → 255 / 635 |

Inland relief now matches Earth's (333 m). Rivers gather into fewer, larger
channels (river texels 4.0% → 1.7% of land), though parallel D8 channels
remain on the smoothest plains (E5). Land p90 is still under 1.5 km (T3's
spreading and T4).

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

## Tuning, last

No parameter is tuned until every process in this plan and in
[plan-erosion.md](plan-erosion.md) is in: erosion changes mountain heights,
and tuning `arc`, the speed curve or K against an incomplete model would fit
the settings to its gaps. Until then, each change is checked against its
target measures with the defaults, on three seeds.

The final calibration is one joint sweep: a script runs `--set`
combinations on several seeds and scores them against Earth (hypsometry
distance, plus a penalty for each measure outside its target). Settings
Earth constrains directly (plate speeds, continental fraction, collision 1)
are fixed; the free ones (`arc`, `relax`, the slab-pull law's constants,
erosion K, m, κ) are swept.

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
