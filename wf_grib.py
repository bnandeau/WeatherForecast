"""
wf_grib.py - NOAA NOMADS GRIB2 downloads and decoding for point forecasts.

  * Rate-limited, multi-threaded downloads through NOMADS' "grib filter" (server-side cut
    to a small tile and only the variables needed), with a per-run on-disk cache.
  * Field: one GRIB2 message. Regular lat/lon grids (GFS, GEFS) use bilinear interpolation;
    any other grid (HRRR's Lambert conformal grid) uses inverse-distance weighting of the
    four nearest grid points.
  * Deaccum: NOAA stores precipitation as running totals and cloud cover as running
    averages over windows that reset at different times in different models. Deaccum turns
    whatever windows a file contains into the amount for exactly one forecast step.
"""

import math
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eccodes
import numpy as np
import requests

NOMADS = "https://nomads.ncep.noaa.gov"
REQUESTS_PER_MINUTE = 100             # NOAA blocks clients that go much over ~120/minute
CACHE_DIR = Path(__file__).resolve().parent / "gfs_cache"

HTTP = requests.Session()
HTTP.headers["User-Agent"] = "WeatherForcast.py (GRIB2 point forecast; personal use)"


# ---------------------------------------------------------------- downloading
class RateLimiter:
    """Spaces out requests from all threads so we stay under NOAA's limit."""

    def __init__(self, per_minute):
        self.interval, self.next, self.lock = 60 / per_minute, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next)
            self.next = slot + self.interval
        time.sleep(max(0.0, slot - now))


LIMIT = RateLimiter(REQUESTS_PER_MINUTE)


def region_tile(lat, lon, size=10):
    """size x size degree box around the point (at least 1 degree of margin), 0-360 longitudes.
    Asking NOAA for a whole tile keeps downloads small without sending your exact location."""
    lon360 = lon % 360
    south = math.floor((lat - 1) / size) * size
    north = math.ceil((lat + 1) / size) * size
    west = math.floor((lon360 - 1) / size) * size
    east = math.ceil((lon360 + 1) / size) * size
    return max(south, -90), min(north, 90), west, east


def needed_hours(run, end_utc, now_utc, step):
    """Forecast hours from the last step at/before now until end_utc."""
    first = max(step, int((now_utc - run).total_seconds() // 3600) // step * step)
    last = math.ceil((end_utc - run).total_seconds() / 3600 / step) * step
    return list(range(first, last + 1, step))


def file_url(model, run, fhour, member=""):
    name = model["file"].format(run=run, fhour=fhour, member=member)
    return f"{NOMADS}{model['pub']}{model['dir'].format(run=run)}/{name}"


def find_latest_run(model, end_utc, now_utc, step, probe_member="gep30"):
    """Newest 00/06/12/18 UTC cycle whose files already reach end_utc."""
    from datetime import timedelta
    run = now_utc.replace(hour=now_utc.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for _ in range(8):
        last = needed_hours(run, end_utc, now_utc, step)[-1]
        if last <= model.get("max_fhour", 384):
            try:
                LIMIT.wait()
                url = file_url(model, run, last, probe_member) + ".idx"
                if HTTP.head(url, timeout=15).status_code == 200:
                    return run
            except requests.RequestException:
                pass
        run -= timedelta(hours=6)
    raise RuntimeError(f"No complete {model['name'].upper()} run found on NOAA NOMADS "
                       "(is the internet up?)")


def download(model, run, jobs, tile, label, cache_dir=None, prune=True, allow_missing=False):
    """jobs: list of (member, fhour). Returns {(member, fhour): path or None}."""
    base = Path(cache_dir or CACHE_DIR) / model["name"]
    run_dir = base / f"{run:%Y%m%d%H}" / "_".join(str(t) for t in tile)
    run_dir.mkdir(parents=True, exist_ok=True)
    if prune:                                        # keep the cache small: drop older runs
        for old in base.iterdir():
            if old.is_dir() and re.fullmatch(r"\d{10}", old.name) and old.name < f"{run:%Y%m%d%H}":
                shutil.rmtree(old, ignore_errors=True)

    south, north, west, east = tile
    progress = {"done": 0, "fetched": 0}
    lock = threading.Lock()

    def fetch(job):
        member, fhour = job
        path = run_dir / f"{member + '_' if member else ''}f{fhour:03d}.grib2"
        if not (path.exists() and path.stat().st_size > 0):
            params = {"dir": model["dir"].format(run=run),
                      "file": model["file"].format(run=run, fhour=fhour, member=member),
                      "subregion": "", "toplat": north, "bottomlat": south,
                      "leftlon": west, "rightlon": east}
            params.update({f"var_{v}": "on" for v in model["vars"]})
            params.update({f"lev_{lev}": "on" for lev in model["levels"]})
            err = ""
            for attempt in range(2 if allow_missing else 4):
                LIMIT.wait()
                try:
                    r = HTTP.get(NOMADS + model["filter"], params=params, timeout=60)
                    if r.status_code == 200 and r.content[:4] == b"GRIB":
                        tmp = path.with_suffix(".part")
                        tmp.write_bytes(r.content)
                        tmp.replace(path)
                        break
                    err = f"HTTP {r.status_code}"
                    if r.status_code == 404 and allow_missing:
                        break
                except requests.RequestException as e:
                    err = str(e)
                time.sleep(3 * (attempt + 1))
            else:
                if not allow_missing:
                    raise RuntimeError(f"{label} download failed ({params['file']}): {err}")
            if not path.exists():
                path = None
            with lock:
                progress["fetched"] += path is not None
        with lock:
            progress["done"] += 1
            done = progress["done"]
            msg = f"  {label}: {done}/{len(jobs)} files ({progress['fetched']} downloaded, rest cached)"
            if sys.stdout.isatty():
                print("\r" + msg, end="", flush=True)
            elif done == len(jobs) or done % max(1, len(jobs) // 10) == 0:
                print(msg, flush=True)
        return path

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(fetch, jobs))
    if sys.stdout.isatty():
        print()
    return dict(zip(jobs, paths))


# ---------------------------------------------------------------- GRIB2 decoding
class Field:
    """One GRIB2 message. Regular lat/lon grids are stored south-to-north; other grids
    (e.g. HRRR Lambert conformal) keep eccodes' own per-point latitude/longitude arrays."""

    def __init__(self, h):
        g = lambda key: eccodes.codes_get(h, key)
        self.name, self.level_type, self.step_type = g("shortName"), g("typeOfLevel"), g("stepType")
        self.start, self.end = g("startStep"), g("endStep")
        self.grid = g("gridType")
        values = eccodes.codes_get_values(h).astype(float)
        if g("bitmapPresent"):
            values[values == g("missingValue")] = np.nan
        if self.grid == "regular_ll":
            ni, nj = g("Ni"), g("Nj")
            self.dlat, self.dlon = g("jDirectionIncrementInDegrees"), g("iDirectionIncrementInDegrees")
            values = values.reshape(nj, ni)
            lat0 = g("latitudeOfFirstGridPointInDegrees")
            if not g("jScansPositively"):
                values, lat0 = values[::-1], lat0 - (nj - 1) * self.dlat
            self.values, self.lat0 = values, lat0
            self.lon0 = g("longitudeOfFirstGridPointInDegrees") % 360
            self.lats = lat0 + np.arange(nj) * self.dlat
            self.lons = self.lon0 + np.arange(ni) * self.dlon            # 0-360
        else:
            self.values = values
            self.lats = np.asarray(eccodes.codes_get_array(h, "latitudes"), dtype=float)
            self.lons = np.asarray(eccodes.codes_get_array(h, "longitudes"), dtype=float) % 360

    def at(self, lat, lon):
        if self.grid != "regular_ll":
            return idw_point(self.values, self.lats, self.lons, lat, lon)
        nj, ni = self.values.shape
        x = ((lon - self.lon0) % 360) / self.dlon
        y = (lat - self.lat0) / self.dlat
        if not (0 <= x <= ni - 1 and 0 <= y <= nj - 1):
            raise RuntimeError(f"Point {lat},{lon} is outside the downloaded GRIB grid")
        i0, j0 = min(int(x), ni - 2), min(int(y), nj - 2)
        fx, fy = x - i0, y - j0
        v = self.values
        return float((1 - fx) * (1 - fy) * v[j0, i0] + fx * (1 - fy) * v[j0, i0 + 1]
                     + (1 - fx) * fy * v[j0 + 1, i0] + fx * fy * v[j0 + 1, i0 + 1])


def idw_point(values, lats, lons, lat, lon, k=4):
    """Inverse-distance weighted value of the k nearest grid points (any grid)."""
    dlon = (lons - lon % 360 + 180) % 360 - 180
    d = np.hypot(lats - lat, dlon * math.cos(math.radians(lat)))
    ok = np.isfinite(values)
    if not ok.any():
        return float("nan")
    d = np.where(ok, d, np.inf)
    idx = np.argpartition(d, min(k, d.size - 1))[:k]
    if d[idx].min() > 0.25:                          # > ~25 km from any grid point
        raise RuntimeError(f"Point {lat},{lon} is outside the downloaded GRIB grid")
    w = 1.0 / (d[idx] + 1e-6)
    return float(np.sum(w * values[idx]) / np.sum(w))


LEVEL_TYPES = ("heightAboveGround", "surface", "atmosphere", "entireAtmosphere", "meanSea")


def read_fields(path):
    fields = []
    if path is None:
        return fields
    with open(path, "rb") as f:
        while (h := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                if eccodes.codes_get(h, "typeOfLevel") in LEVEL_TYPES:
                    fields.append(Field(h))
            finally:
                eccodes.codes_release(h)
    return fields


def pick(fields, name, step_type=None, start=None):
    for f in fields:
        if f.name == name and step_type in (None, f.step_type) and start in (None, f.start):
            return f
    return None


def k_to_f(k):
    return (k - 273.15) * 9 / 5 + 32


# ---------------------------------------------------------------- accumulations / averages
class Deaccum:
    """Recovers the amount for one step (prev, now] from NOAA's accumulation windows.

    GFS, GEFS and HRRR each reset their precipitation totals and cloud averages on different
    schedules (0-N running totals, 3/6-hour buckets, hourly buckets...). Every window seen is
    remembered, so the step amount is found exactly when possible:
        window (prev, now]                      -> use it directly
        window (s, now] and (s, prev] known     -> difference
        otherwise                               -> spread the shortest window evenly
    One instance per time series (one per ensemble member)."""

    def __init__(self):
        self.known = {}

    def amount(self, windows, prev, now):
        """windows: [(start, end, total)] from the file valid at `now`. Totals, not averages."""
        for s, e, v in windows:
            if np.isfinite(v):
                self.known[(s, e)] = v
        cands = [(s, e, v) for s, e, v in windows if e == now and e > s and np.isfinite(v)]
        if not cands:
            return None
        for s, e, v in cands:
            if s == prev:
                return v
        for s, e, v in cands:
            if s < prev and (s, prev) in self.known:
                return v - self.known[(s, prev)]
        s, e, v = min(cands, key=lambda c: c[1] - c[0])
        return v * (now - prev) / (e - s)


def step_total(fields, name, lat, lon, acc, prev, now, average=False):
    """Amount (or average when average=True) of `name` over (prev, now] at one point."""
    windows = [(f.start, f.end, f.at(lat, lon) * ((f.end - f.start) if average else 1))
               for f in fields if f.name == name and f.end > f.start]
    total = acc.amount(windows, prev, now)
    if total is None:
        return None
    return total / (now - prev) if average else total
