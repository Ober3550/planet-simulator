#!/usr/bin/env python3
"""Compare a generated world with Earth.

    zig build run -- --torus --erosion --bench 200 --dump out/world
    python3 tools/compare.py out/world

Reads a dump (FILE.json, FILE.height, FILE.water, FILE.flow) and Earth's
relief (ETOPO1 via NOAA ERDDAP, 0.25° ≈ 28 km, ~2 MB, downloaded once into
tools/.cache/), and prints the measures side by side:

  - land fraction, shelf fraction (0 to −200 m)
  - elevation percentiles (whole surface, land), land and ocean means
  - hypsometry distance: the mean gap between the two sorted elevation
    distributions (the Wasserstein-1 distance, m): 0 means the same mix of
    heights
  - land slope percentiles at texel scale (m/km) and their distance; slope
    depends on resolution, so Earth is block-averaged to about our texel size
  - inland local relief: max − min over 5 × 5 texels (~140 km at 28 km
    texels) where the whole window is above sea level
  - crust (ours, with Earth reference values): continental area now and at
    the start (FILE.start.crust), continental volume kept, sea-floor age
  - lakes by size (ours vs Earth's real lakes and Earth's filled DEM) and
    river mainstem lengths by the same priority-flood routing on both, on
    one 0.25° grid (the sphere resampled; see `drainage`)

It also writes FILE_compare/side_by_side.png (both maps in the stretched grey
scale of the Height layer) and FILE_compare/hypsometry.svg. Area-weighted on
Earth (cos latitude); our texels are near equal-area. Needs only numpy.
"""

import argparse
import json
import os
import struct
import sys
import urllib.request
import zlib

import numpy as np

ETOPO_URL = (
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc"
    "?altitude%5B(-90):15:(90)%5D%5B(-180):15:(180)%5D"
)
ETOPO_SHAPE = (721, 1441)  # lat −90..90, lon −180..180, 0.25°
EARTH_DEG_KM = 111.195
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "etopo_0.25deg.nc")

# Must match relief.wgsl (stretched grey scale).
GREY_RANGE_M = 6000.0
GREY_KNEE_M = 300.0
RELIEF_DEEP_M = 10000.0


# ── Loading ──────────────────────────────────────────────────────────────────


def load_earth():
    """Earth's elevation (m) on a 0.25° grid, north up, and each cell's
    latitude (degrees)."""
    if not os.path.exists(CACHE):
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        print(f"downloading Earth relief (ETOPO1, 0.25°) to {CACHE}", file=sys.stderr)
        req = urllib.request.Request(ETOPO_URL, headers={"User-Agent": "planet-simulator-compare"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        with open(CACHE, "wb") as f:
            f.write(data)
    raw = open(CACHE, "rb").read()
    if not raw.startswith(b"CDF"):
        sys.exit(f"{CACHE} is not a NetCDF file; delete it to download again")
    ny, nx = ETOPO_SHAPE
    # NetCDF classic: `altitude` (big-endian int16) is the last variable, at
    # the end of the file, and needs no padding (ny·nx·2 is a multiple of 4).
    z = np.frombuffer(raw[len(raw) - ny * nx * 2 :], dtype=">i2").reshape(ny, nx)
    z = z[::-1, :-1].astype(np.float32)  # north up; drop the repeated 180° column
    if not (z[-1].mean() > 1000 and z.min() < -8000 and z.max() > 5000):
        sys.exit(f"{CACHE} did not decode as expected; delete it to download again")
    lat = np.linspace(90, -90, ny)
    return z, np.repeat(lat[:, None], nx - 1, axis=1)


def load_dump(path):
    meta = json.load(open(path + ".json"))
    n, halo, tiles = meta["n"], meta["halo"], meta["tiles"]
    pitch = n + 2 * halo

    def field(ext, dtype):
        a = np.fromfile(path + ext, dtype=dtype).reshape(tiles, pitch, pitch)
        return a[:, halo : halo + n, halo : halo + n]

    height = field(".height", np.float32)
    water = field(".water", np.float32) if os.path.exists(path + ".water") else None
    flow = field(".flow", np.uint32) / 64.0 if os.path.exists(path + ".flow") else None
    crust = None
    if os.path.exists(path + ".crust"):
        crust = np.fromfile(path + ".crust", dtype=np.float32).reshape(tiles, pitch, pitch, 4)[:, halo : halo + n, halo : halo + n]
    start = None
    if os.path.exists(path + ".start.crust"):
        start = np.fromfile(path + ".start.crust", dtype=np.float32).reshape(tiles, pitch, pitch, 4)[:, halo : halo + n, halo : halo + n]
    sediment = field(".sediment", np.float32) if os.path.exists(path + ".sediment") else None
    # Lake surfaces at their water balance (E6); older dumps: the filled surface.
    if os.path.exists(path + ".lake"):
        meta["lake_surface"] = field(".lake", np.float32)
    # Runoff per texel in units of flat coastal rain (E3).
    if os.path.exists(path + ".rain"):
        meta["rain"] = field(".rain", np.float32)
    # Runoff (Budyko, relative to the land mean of rain) and potential
    # evaporation per texel.
    if os.path.exists(path + ".runoff"):
        ro = np.fromfile(path + ".runoff", dtype=np.float32).reshape(tiles, pitch, pitch, 2)[:, halo : halo + n, halo : halo + n]
        meta["runoff"], meta["pet"] = ro[..., 0], ro[..., 1]
    # Rock eroded and deposited since the terrain reset (m, fixed in space; E2).
    if os.path.exists(path + ".eroded"):
        meta["eroded"] = field(".eroded", np.float32)
        meta["deposited"] = field(".deposited", np.float32)
    return meta, height, water, flow, crust, start, sediment


def tile_mosaic(meta, a):
    """Tiles as one image: the torus stitched as it wraps, the sphere's 10
    tiles in two rows of five."""
    n = meta["n"]
    if meta["kind"] == "torus":
        t = meta["tiles_per_side"]
        return a.reshape(t, t, n, n).transpose(0, 2, 1, 3).reshape(t * n, t * n)[::-1]
    return np.concatenate([np.concatenate(list(a[r * 5 : r * 5 + 5, ::-1]), axis=1) for r in range(2)], axis=0)


# ── Measures ─────────────────────────────────────────────────────────────────


def quantiles(x, w, q):
    order = np.argsort(x, kind="stable")
    cum = np.cumsum(w[order])
    cum /= cum[-1]
    idx = np.clip(np.searchsorted(cum, q), 0, len(x) - 1)
    return x[order][idx]


QGRID = np.linspace(0.0005, 0.9995, 2000)


def distance(a, wa, b, wb):
    """Wasserstein-1 distance between two weighted samples."""
    return float(np.mean(np.abs(quantiles(a, wa, QGRID) - quantiles(b, wb, QGRID))))


def local_relief(stack, r=2, wrap=False):
    """Max − min over (2r+1)² windows of each 2-D slice of `stack`, and the
    window minimum. Edges are clamped (or wrapped)."""
    t, ny, nx = stack.shape
    pad = np.pad(stack, ((0, 0), (r, r), (r, r)), mode="wrap" if wrap else "edge")
    hi = np.full(stack.shape, -np.inf, dtype=np.float32)
    lo = np.full(stack.shape, np.inf, dtype=np.float32)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            win = pad[:, dy : dy + ny, dx : dx + nx]
            hi = np.maximum(hi, win)
            lo = np.minimum(lo, win)
    return hi - lo, lo


def summary(h, w, slope, slope_w, relief, relief_w):
    land = h > 0
    tot = w.sum()
    s = {
        "land %": 100 * w[land].sum() / tot,
        "shelf % (0 to −200 m)": 100 * w[(h <= 0) & (h > -200)].sum() / tot,
        "land mean m": float((h * w)[land].sum() / w[land].sum()),
        "ocean mean m": float((h * w)[~land].sum() / w[~land].sum()),
    }
    for p, v in zip((5, 25, 50, 75, 95), quantiles(h.ravel(), w.ravel(), np.array([0.05, 0.25, 0.5, 0.75, 0.95]))):
        s[f"all p{p} m"] = float(v)
    for p, v in zip((10, 50, 90, 99), quantiles(h[land], w[land], np.array([0.1, 0.5, 0.9, 0.99]))):
        s[f"land p{p} m"] = float(v)
    for p, v in zip((50, 90, 99), quantiles(slope, slope_w, np.array([0.5, 0.9, 0.99]))):
        s[f"land slope p{p} m/km"] = float(v)
    for p, v in zip((10, 50, 90), quantiles(relief, relief_w, np.array([0.1, 0.5, 0.9]))):
        s[f"inland relief p{p} m"] = float(v)
    return s


def earth_measures(z, lat, texel_km):
    # Block-average to about our texel size (0.25° ≈ 27.8 km at the equator).
    k = max(1, int(round(texel_km / (0.25 * EARTH_DEG_KM))))
    ny, nx = (z.shape[0] // k) * k, (z.shape[1] // k) * k
    zc = z[:ny, :nx].reshape(ny // k, k, nx // k, k).mean(axis=(1, 3))
    latc = lat[:ny, :nx].reshape(ny // k, k, nx // k, k).mean(axis=(1, 3))
    w = np.cos(np.radians(latc))
    dy = 0.25 * k * EARTH_DEG_KM * 1000
    dx = dy * np.maximum(w, 1e-3)
    gy = (np.roll(zc, -1, 0) - np.roll(zc, 1, 0)) / (2 * dy)
    gx = (np.roll(zc, -1, 1) - np.roll(zc, 1, 1)) / (2 * dx)
    slope = np.hypot(gx, gy) * 1000
    ok = (zc > 0) & (np.abs(latc) < 80)
    ok[0], ok[-1] = False, False
    rel, lo = local_relief(zc[None], wrap=False)
    inland = (lo[0] > 0) & (np.abs(latc) < 80)
    return zc, w, slope[ok], w[ok], rel[0][inland], w[inland], k * 0.25 * EARTH_DEG_KM


def our_measures(meta, h):
    d = meta["texel_km"] * 1000
    if meta["kind"] == "torus":
        m = tile_mosaic(meta, h)
        gy = (np.roll(m, -1, 0) - np.roll(m, 1, 0)) / (2 * d)
        gx = (np.roll(m, -1, 1) - np.roll(m, 1, 1)) / (2 * d)
        slope, land = np.hypot(gx, gy) * 1000, m > 0
    else:  # within each tile only (the halos are not filled in dumps)
        gy = (h[:, 2:, 1:-1] - h[:, :-2, 1:-1]) / (2 * d)
        gx = (h[:, 1:-1, 2:] - h[:, 1:-1, :-2]) / (2 * d)
        slope, land = np.hypot(gx, gy) * 1000, h[:, 1:-1, 1:-1] > 0
    if meta["kind"] == "torus":
        rel, lo = local_relief(tile_mosaic(meta, h)[None], wrap=True)
    else:  # within tiles: windows at tile edges are clamped
        rel, lo = local_relief(h)
    inland = lo > 0
    return slope[land], np.ones(int(land.sum())), rel[inland], np.ones(int(inland.sum()))


def crust_measures(crust, start, sediment=None):
    """Continental area and volume (now, at the start), sea-floor age and
    sediment."""
    cont = crust[..., 0] > 0.5
    ocean_age = crust[..., 1][~cont]
    m = {
        "continental % now": 100 * cont.mean(),
        "sea-floor age mean Myr": float(ocean_age.mean()),
        "sea-floor age p50 Myr": float(np.percentile(ocean_age, 50)),
        "sea-floor age p90 Myr": float(np.percentile(ocean_age, 90)),
        "continental crust mean km": float(crust[..., 2][cont].mean()),
    }
    if sediment is not None:
        sed = sediment[~cont]
        m["sea-floor sediment mean m"] = float(sed.mean())
        m["sea-floor sediment p90 m"] = float(np.percentile(sed, 90))
    if start is not None:
        scont = start[..., 0] > 0.5
        m["continental % at start"] = 100 * scont.mean()
        m["continental volume kept %"] = 100 * float((crust[..., 2] * cont).sum() / (start[..., 2] * scont).sum())
    return m


# Earth reference values for the crust measures (not measured from data).
CRUST_EARTH = {
    "continental % now": "~40 (incl. shelves)",
    "continental % at start": "",
    "continental volume kept %": "~100 (slow growth)",
    "sea-floor age mean Myr": "~60–65 (Müller 2008)",
    "sea-floor age p50 Myr": "",
    "sea-floor age p90 Myr": "",
    "continental crust mean km": "~35–40",
    "sea-floor sediment mean m": "100s (abyssal); km on margins",
    "sea-floor sediment p90 m": "",
}


# ── Images ───────────────────────────────────────────────────────────────────


# ── Rivers and lakes on a regular grid ──────────────────────────────────────
#
# Rivers and lakes are measured on one grid for both worlds: the sphere is
# resampled onto Earth's 0.25° latitude-longitude grid (nearest texel), the
# torus is its own mosaic (wrapping both ways). Rivers come from a priority
# flood of the bare terrain (every depression filled, a 1 mm gradient across
# it), D8 steepest descent, and the longest flow path to each outlet, so they
# measure the valleys carved, not where the simulator's lakes stand. D8 at
# 0.25° misses meanders: the Nile measures ~5400 km against ~6650 km.

# Real lakes, natural (Earth's DEM cannot show them: it gives the water
# surface). Counts from lists of lakes by area; >= 1000 km² from the ~10×
# more lakes per size class down (Messager et al. 2016, HydroLAKES).
EARTH_REAL_LAKES = {"lake area % of land": "1.8", ">= 1000 km2": "~150", ">= 10^4 km2": "~15",
                    ">= 10^5 km2": "1", "largest (10^3 km2)": "371 (Caspian)"}

_RL = np.arctan(0.5)


def _ico_corners():
    """Tile corners (c00, c10, c01, c11), as icosphere.zig."""
    up = lambda i: np.array([np.cos(_RL) * np.cos(i * 2 * np.pi / 5), np.cos(_RL) * np.sin(i * 2 * np.pi / 5), np.sin(_RL)])
    lo = lambda i: np.array([np.cos(_RL) * np.cos(i * 2 * np.pi / 5 + np.pi / 5), np.cos(_RL) * np.sin(i * 2 * np.pi / 5 + np.pi / 5), -np.sin(_RL)])
    north, south = np.array([0, 0, 1.0]), np.array([0, 0, -1.0])
    return [(north, up(i), up(i + 1), lo(i)) for i in range(5)] + [(up(i + 1), lo(i), lo(i + 1), south) for i in range(5)]


def sphere_to_latlon(a, n, lat):
    """Nearest-texel resample of sphere tiles a[tile, t, s] onto the grid
    whose rows have latitudes `lat` (degrees, 1D) and Earth's longitudes."""
    W = 1440
    la = np.radians(lat)[:, None]
    lo = np.radians(-180 + (np.arange(W) + 0.5) * 360 / W)[None, :]
    p = np.stack(np.broadcast_arrays(np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la) + 0 * lo), -1)
    out = np.full(p.shape[:2], np.nan, np.float64)
    for tile, (c00, c10, c01, c11) in enumerate(_ico_corners()):
        # Lower triangle: c00 + s e1 + t e2; upper: c11 + (1 − s)(c01 − c11) + (1 − t)(c10 − c11).
        for o, e1, e2, upper in ((c00, c10 - c00, c01 - c00, False), (c11, c01 - c11, c10 - c11, True)):
            nrm = np.cross(e1, e2)
            k = p @ nrm
            ok = k > 1e-9
            q = p * ((nrm @ o) / np.where(ok, k, 1))[..., None] - o
            gi = np.linalg.inv(np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]]))
            a1, a2 = q @ e1, q @ e2
            u, v = gi[0, 0] * a1 + gi[0, 1] * a2, gi[1, 0] * a1 + gi[1, 1] * a2
            m = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & np.isnan(out)
            s_, t_ = (1 - u, 1 - v) if upper else (u, v)
            x = np.clip((s_ * n).astype(int), 0, n - 1)
            y = np.clip((t_ * n).astype(int), 0, n - 1)
            out[m] = a[tile, y[m], x[m]]
    return out


def grid_of(meta, a):
    """Our field on the measuring grid, and per-row cell height (km) and
    width (km) and whether rows wrap."""
    if meta["kind"] == "torus":
        g = tile_mosaic(meta, a).astype(np.float64)
        tk = meta["texel_km"]
        return g, tk, np.full(g.shape[0], tk), True
    lat = np.linspace(90, -90, ETOPO_SHAPE[0])
    g = sphere_to_latlon(a, meta["n"], lat)
    dy = EARTH_DEG_KM * 0.25
    return g, dy, dy * np.cos(np.radians(lat)), False


def drainage(z, sea, dy_km, dx_km, wrap_y):
    """Priority-flood D8 on a grid that wraps in x (and in y if wrap_y).
    Returns (outlet drainage areas km², outlet mainstem lengths km)."""
    import heapq
    H, W = z.shape
    fill = np.where(sea, 0.0, z).astype(np.float64)
    done = sea.copy()
    coast = np.zeros_like(sea)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            coast |= np.roll(np.roll(sea, dy, 0), dx, 1) if wrap_y else _shift_rows(np.roll(sea, dx, 1), dy)
    coast &= ~sea
    pq = [(float(z[y, x]), int(y), int(x)) for y, x in zip(*np.nonzero(coast))]
    done |= coast
    heapq.heapify(pq)
    order = []
    while pq:
        f, y, x = heapq.heappop(pq)
        order.append(y * W + x)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, (x + dx) % W
                if wrap_y:
                    yy %= H
                if 0 <= yy < H and not done[yy, xx]:
                    done[yy, xx] = True
                    v = max(float(z[yy, xx]), f + 1e-3)
                    fill[yy, xx] = v
                    heapq.heappush(pq, (v, yy, xx))
    flat, seaf = fill.ravel(), sea.ravel()
    ys, xs = np.divmod(np.arange(H * W), W)
    rec, dist, best = np.full(H * W, -1), np.zeros(H * W), np.zeros(H * W)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yy = (ys + dy) % H if wrap_y else np.clip(ys + dy, 0, H - 1)
            j = yy * W + (xs + dx) % W
            d = np.hypot(dy * dy_km, dx * dx_km[ys])
            slope = (flat - flat[j]) / d
            upd = (slope > best) & (wrap_y | (yy == ys + dy))
            best[upd], rec[upd], dist[upd] = slope[upd], j[upd], d[upd]
    acc = np.where(seaf, 0.0, (dy_km * dx_km)[ys])
    length = np.zeros(H * W)
    for i in reversed(order):  # highest first
        r = rec[i]
        if r >= 0 and not seaf[r]:
            acc[r] += acc[i]
            length[r] = max(length[r], length[i] + dist[i])
    outs = np.array([i for i in order if rec[i] >= 0 and seaf[rec[i]]], dtype=np.int64)
    return acc[outs], length[outs] + dist[outs]


def _shift_rows(a, dy):
    """a shifted by dy rows, without wrapping (vacated rows False)."""
    out = np.zeros_like(a)
    if dy > 0:
        out[dy:] = a[:-dy]
    elif dy < 0:
        out[:dy] = a[-dy:]
    else:
        out[:] = a
    return out


def river_measures(area, length):
    """Rivers: outlets draining >= 10^4 km², by mainstem length."""
    r = area >= 1e4
    top = np.argsort(area)[::-1][:10]
    return {
        "rivers (basin >= 10^4 km2)": int(r.sum()),
        "mean length km": float(length[r].mean()) if r.any() else 0.0,
        "median length km": float(np.median(length[r])) if r.any() else 0.0,
        ">= 1000 km": int((length[r] >= 1000).sum()),
        ">= 2000 km": int((length[r] >= 2000).sum()),
        ">= 4000 km": int((length[r] >= 4000).sum()),
        "longest km": float(length.max()) if len(length) else 0.0,
        "10 largest basins: median length km": float(np.median(length[top])) if len(top) else 0.0,
        "largest basin M km2": float(area.max() / 1e6) if len(area) else 0.0,
    }


def earth_rivers(z, lat):
    """Earth's rivers by `drainage`, without Antarctica."""
    el = lat[:, 0]
    dy = EARTH_DEG_KM * 0.25
    return river_measures(*drainage(z, (z <= 0) | (el[:, None] < -60), dy, dy * np.cos(np.radians(el)), False))


def our_rivers_and_lakes(meta, h, depth_m):
    g, dy, dx, wrap_y = grid_of(meta, h)
    rivers = river_measures(*drainage(g, g <= 0, dy, dx, wrap_y))
    surface = meta.get("lake_surface")
    lakes = None
    if surface is not None:
        d, *_ = grid_of(meta, surface - h)
        land = g > 0
        area = np.broadcast_to((dy * dx)[:, None], g.shape)
        lakes = lake_inventory(lake_labels(land & (d >= depth_m), wrap_x=True), area, area[land].sum())
    return rivers, lakes


def lake_labels(mask, wrap_x=False):
    """8-connected components of a 2D mask (union-find); -1 outside it."""
    H, W = mask.shape
    lab = -np.ones((H, W), np.int64)
    parent = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for y, x in zip(*np.nonzero(mask)):
        ns = []
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
            yy, xx = y + dy, (x + dx) % W if wrap_x else x + dx
            if 0 <= yy < H and 0 <= xx < W and lab[yy, xx] >= 0:
                ns.append(find(lab[yy, xx]))
        if ns:
            r = min(ns)
            lab[y, x] = r
            for q in ns:
                parent[q] = r
        else:
            lab[y, x] = len(parent)
            parent.append(len(parent))
    if wrap_x:
        for y in range(H):
            for yy in (y - 1, y, y + 1):
                if 0 <= yy < H and lab[y, 0] >= 0 and lab[yy, W - 1] >= 0:
                    a, b = find(lab[y, 0]), find(lab[yy, W - 1])
                    parent[max(a, b)] = min(a, b)
    m = lab >= 0
    lab[m] = [find(v) for v in lab[m]]
    return lab


def lake_inventory(labels, area, land_area):
    """Count and size classes (km²) of labelled lakes."""
    m = labels >= 0
    if not m.any():
        return {"lakes": 0, "lake area % of land": 0.0, ">= 1000 km2": 0, ">= 10^4 km2": 0, ">= 10^5 km2": 0, "largest (10^3 km2)": 0.0,
                "mean of >= 1000 km2 (10^3 km2)": 0.0}
    _, inv = np.unique(labels[m], return_inverse=True)
    sizes = np.bincount(inv, weights=area[m])
    return {
        "lakes": int(len(sizes)),
        "lake area % of land": float(100 * sizes.sum() / land_area),
        ">= 1000 km2": int(np.sum(sizes >= 1e3)),
        ">= 10^4 km2": int(np.sum(sizes >= 1e4)),
        ">= 10^5 km2": int(np.sum(sizes >= 1e5)),
        "largest (10^3 km2)": float(sizes.max() / 1e3),
        "mean of >= 1000 km2 (10^3 km2)": float(sizes[sizes >= 1e3].mean() / 1e3) if np.any(sizes >= 1e3) else 0.0,
    }


def earth_filled_lakes(z, lat, depth_m):
    """Earth's DEM with every depression filled to its spill point (priority
    flood from the coast; land below 0 m counts as sea, as in the simulator),
    so its "lakes" are what the simulator's no-evaporation fill would make on
    Earth's terrain. Land within 60° of the equator (no ice sheets)."""
    import heapq
    H, W = z.shape
    sea = z <= 0
    done = sea.copy()
    fill = np.where(sea, 0.0, z)
    coast = np.zeros_like(sea)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            coast |= np.roll(np.roll(sea, dy, 0), dx, 1)
    coast &= ~sea
    pq = [(float(z[y, x]), int(y), int(x)) for y, x in zip(*np.nonzero(coast))]
    done |= coast
    heapq.heapify(pq)
    while pq:
        f, y, x = heapq.heappop(pq)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, (x + dx) % W
                if 0 <= yy < H and not done[yy, xx]:
                    done[yy, xx] = True
                    v = max(float(z[yy, xx]), f)
                    fill[yy, xx] = v
                    heapq.heappush(pq, (v, yy, xx))
    cell_km = 6371.0 * np.radians(180.0 / H)
    area = cell_km * cell_km * np.cos(np.radians(lat))
    land = ~sea & (np.abs(lat) < 60)
    return lake_inventory(lake_labels(land & (fill - z >= depth_m), wrap_x=True), area, area[land].sum())


def our_lakes(meta, h, water, depth_m):
    """Lakes per tile (a lake crossing a tile edge counts once per tile)."""
    tk = meta["texel_km"]
    land = h > 0
    labels = np.full(h.shape, -1, np.int64)
    offset = 0
    for t in range(h.shape[0]):
        surface = meta.get("lake_surface")
        wet = (surface[t] - h[t] >= depth_m) if surface is not None else (water[t] < 1e8) & (water[t] - h[t] >= depth_m)
        lab = lake_labels(land[t] & wet)
        lab[lab >= 0] += offset
        offset = max(offset, int(lab.max()) + 1)
        labels[t] = lab
    return lake_inventory(labels, np.full(h.shape, tk * tk), land.sum() * tk * tk)


def stretched_grey(h):
    k = GREY_KNEE_M
    g = np.where(
        h > 0,
        np.arcsinh(h / k) / np.arcsinh(GREY_RANGE_M / k),
        -np.arcsinh(np.maximum(-h, 0) / k) / np.arcsinh(RELIEF_DEEP_M / k),
    )
    return np.clip(0.5 + 0.5 * g, 0, 1)


def resize_nearest(a, height):
    rows = np.minimum((np.arange(height) * a.shape[0] / height).astype(int), a.shape[0] - 1)
    width = int(round(a.shape[1] * height / a.shape[0]))
    cols = np.minimum((np.arange(width) * a.shape[1] / width).astype(int), a.shape[1] - 1)
    return a[rows][:, cols]


def write_png(path, grey):
    g = (np.clip(grey, 0, 1) * 255).astype(np.uint8)
    h, w = g.shape
    raw = b"".join(b"\x00" + g[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def write_hypsometry_svg(path, curves):
    """Elevation against the share of the surface above it, per curve."""
    W, H, L, B = 640, 400, 60, 40
    lo, hi = -11000, 9000

    def xy(p, z):
        return L + p * (W - L - 10), 10 + (hi - z) / (hi - lo) * (H - B - 10)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="11">']
    out.append(f'<rect width="{W}" height="{H}" fill="white"/>')
    for z in range(-10000, 9001, 2000):
        _, y = xy(0, z)
        out.append(f'<line x1="{L}" x2="{W - 10}" y1="{y:.1f}" y2="{y:.1f}" stroke="{"#888" if z == 0 else "#e4e4e4"}"/>')
        out.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{z // 1000} km</text>')
    for p in range(0, 101, 20):
        x, _ = xy(p / 100, lo)
        out.append(f'<text x="{x:.1f}" y="{H - B + 16}" text-anchor="middle">{p}%</text>')
    out.append(f'<text x="{(W + L) / 2}" y="{H - 6}" text-anchor="middle">share of surface higher than</text>')
    for i, (name, colour, h, w) in enumerate(curves):
        q = quantiles(h.ravel(), w.ravel(), 1 - QGRID)
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(p, z) for p, z in zip(QGRID, q)))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/>')
        out.append(f'<text x="{W - 20}" y="{30 + 16 * i}" text-anchor="end" fill="{colour}">{name}</text>')
    out.append("</svg>")
    open(path, "w").write("\n".join(out))


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", help="the FILE given to --dump (reads FILE.json, FILE.height, …)")
    ap.add_argument("--out", help="output directory (default FILE_compare)")
    args = ap.parse_args()

    meta, h, water, flow, crust, start, sediment = load_dump(args.dump)
    z, lat = load_earth()
    ez, ew, eslope, eslope_w, erel, erel_w, earth_km = earth_measures(z, lat, meta["texel_km"])
    oslope, oslope_w, orel, orel_w = our_measures(meta, h)
    ow = np.ones_like(h)

    earth = summary(ez, ew, eslope, eslope_w, erel, erel_w)
    ours = summary(h, ow, oslope, oslope_w, orel, orel_w)
    hyps = distance(h.ravel(), ow.ravel(), ez.ravel(), ew.ravel())
    land_hyps = distance(h[h > 0], ow[h > 0], ez[ez > 0], ew[ez > 0])
    slope_d = distance(oslope, oslope_w, eslope, eslope_w)

    print(f"{meta['kind']} {meta['tiles']} × {meta['n']}², {meta['texel_km']:.1f} km texels, "
          f"{meta['myr']:.0f} Myr; Earth at {earth_km:.1f} km")
    print()
    print(f"| {'measure':<24} | {'Earth':>8} | {'ours':>8} |")
    print(f"|{'-' * 26}|{'-' * 9}:|{'-' * 9}:|")
    for key in earth:
        print(f"| {key:<24} | {earth[key]:>8.1f} | {ours[key]:>8.1f} |")
    print()
    print(f"hypsometry distance:      {hyps:7.0f} m   (whole surface; 0 = Earth's mix of heights)")
    print(f"land hypsometry distance: {land_hyps:7.0f} m")
    print(f"land slope distance:      {slope_d:7.2f} m/km")

    measures = {"meta": meta, "earth": earth, "ours": ours,
                "hypsometry distance m": hyps, "land hypsometry distance m": land_hyps, "land slope distance m/km": slope_d}
    if crust is not None:
        cm = crust_measures(crust, start, sediment)
        measures["crust"] = cm
        print()
        print(f"| {'crust (ours)':<26} | {'ours':>8} | Earth reference |")
        print(f"|{'-' * 28}|{'-' * 9}:|-----------------|")
        for key, v in cm.items():
            print(f"| {key:<26} | {v:>8.1f} | {CRUST_EARTH.get(key, '')} |")

    land = h > 0
    if water is not None and flow is not None and land.any():
        # Lakes: water at least 5 m over the bed. "Earth, filled" is Earth's
        # terrain under the same rule (every depression full to its spill
        # point, no evaporation); real lakes are far fewer (HydroLAKES).
        rivers, ol = our_rivers_and_lakes(meta, h, 5.0)
        if ol is None:
            ol = our_lakes(meta, h, water, 5.0)
        el = earth_filled_lakes(z, lat, 5.0)
        er_rivers = earth_rivers(z, lat)
        if "eroded" in meta:
            er, dp = meta["eroded"], meta["deposited"]
            sea = h <= 0
            years = meta["myr"] * 1e6
            mass = {
                "denudation mm/kyr": float(er[land].sum() / land.sum() / years * 1e6),
                "deposited / eroded %": float(100 * dp.sum() / max(er.sum(), 1e-9)),
                "deposited at sea %": float(100 * dp[sea].sum() / max(dp.sum(), 1e-9)),
                "deposited in lakes/basins %": float(100 * dp[land & (water < 1e8) & (water > h + 0.01)].sum() / max(dp.sum(), 1e-9)),
            }
            measures["sediment budget"] = mass
            print("  sediment budget since reset: " + ", ".join(f"{k} {v:.1f}" for k, v in mass.items()))
            print("  (Earth: mean continental denudation ~50 mm/kyr)")
        if "rain" in meta:
            r = meta["rain"][land]
            mean = float(r.mean())
            rain = {
                "land mean": mean,
                "p10 / mean": float(np.percentile(r, 10) / mean),
                "p50 / mean": float(np.percentile(r, 50) / mean),
                "p90 / mean": float(np.percentile(r, 90) / mean),
                "arid % (< 0.2 × mean)": float(100 * (r < 0.2 * mean).mean()),
                "dry % (< 0.5 × mean)": float(100 * (r < 0.5 * mean).mean()),
            }
            measures["rain"] = rain
            print("  rain on land: " + ", ".join(f"{k} {v:.2f}" for k, v in rain.items()))
            print("  (Earth: arid and hyper-arid ~20% of land, drylands ~41%: aridity index < 0.2 and < 0.65, UNEP)")
        if "runoff" in meta:
            q, p = meta["runoff"][land], meta["rain"][land] / meta["rain"][land].mean()
            qs = np.sort(q)[::-1]
            ro = {
                "runoff / rain": float(q.mean() / p.mean()),
                "runoff from wettest 20% of land %": float(100 * qs[: len(qs) // 5].sum() / max(qs.sum(), 1e-9)),
                "land with runoff < 0.1 × mean %": float(100 * (q < 0.1 * q.mean()).mean()),
                "aridity index < 0.2 % (P / PET)": float(100 * (p / meta["pet"][land] < 0.2).mean()),
            }
            measures["runoff"] = ro
            print("  runoff on land: " + ", ".join(f"{k} {v:.2f}" for k, v in ro.items()))
            print("  (Earth: runoff / rain ~0.35 (Trenberth et al. 2007); arid and hyper-arid ~20% of land)")
        for key in ("lake_surface", "eroded", "deposited", "rain", "runoff", "pet"):
            meta.pop(key, None)  # not JSON
        measures["lakes"] = ol
        measures["earth filled lakes"] = el
        print()
        print(f"| {'lakes (>= 5 m deep)':<30} | {'Earth, real':>13} | {'Earth, filled':>13} | {'ours':>8} |")
        print(f"|{'-' * 32}|{'-' * 14}:|{'-' * 14}:|{'-' * 9}:|")
        for key in ol:
            print(f"| {key:<30} | {EARTH_REAL_LAKES.get(key, ''):>13} | {el[key]:>13.1f} | {ol[key]:>8.1f} |")
        print("  real lakes: natural; Earth, filled: every depression of Earth's DEM full to its spill point")
        measures["rivers"] = rivers
        measures["earth rivers"] = er_rivers
        print()
        print(f"| {'rivers (filled terrain, D8)':<38} | {'Earth':>8} | {'ours':>8} |")
        print(f"|{'-' * 40}|{'-' * 9}:|{'-' * 9}:|")
        for key in rivers:
            print(f"| {key:<38} | {er_rivers[key]:>8.1f} | {rivers[key]:>8.1f} |")
        print(f"  undrained land: {100 * ((water >= 1e8) & land).sum() / land.sum():.2f}%;"
              f" largest drainage: {flow[land].max() * meta['texel_km'] ** 2 / 1e6:.2f} M km²")

    out = args.out or args.dump + "_compare"
    os.makedirs(out, exist_ok=True)
    rows = 360
    e_img = resize_nearest(stretched_grey(ez), rows)
    o_img = resize_nearest(stretched_grey(tile_mosaic(meta, h)), rows)
    gap = np.ones((rows, 8))
    write_png(os.path.join(out, "side_by_side.png"), np.concatenate([e_img, gap, o_img], axis=1))
    write_hypsometry_svg(os.path.join(out, "hypsometry.svg"),
                         [("Earth", "#2b6cb0", ez, ew), ("ours", "#c05621", h, ow)])
    with open(os.path.join(out, "measures.json"), "w") as f:
        json.dump(measures, f, indent=1, default=float)
    print()
    print(f"wrote {out}/side_by_side.png, hypsometry.svg and measures.json")


if __name__ == "__main__":
    main()
