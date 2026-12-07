"""
wf_models.py - NOAA model definitions (GFS, GEFS, HRRR), point time series, the ensemble
analysis and the nor'easter test.

Nor'easter test (after Hirsch et al. 2001, "An East Coast Winter Storm Climatology"):
  an ensemble run counts as a nor'easter when, at some step,
    - a closed low (lowest pressure within ~60 miles, <= 1008 hPa) sits on or off the
      East Coast between 30N and 46N,
    - it is the dominant low (no deeper low over the Great Lakes / Ohio Valley),
    - it lies south-south-west to east-north-east of you, within 900 km (~560 miles), and
    - north-to-east winds of at least 10.3 m/s (23 mph) blow over land or near-shore water
      within ~150 miles of you.
  Checked against archived GEFS runs: Jan 29 2022 blizzard (flagged in 10/10 runs) and the
  Dec 23 2022 Great Lakes storm (correctly not flagged).
"""

import math
from collections import Counter
from datetime import timedelta

import numpy as np

from wf_grib import Deaccum, k_to_f, pick, read_fields, step_total

# ---------------------------------------------------------------- model definitions
GFS = {   # NOAA's main global model, 0.25 deg; hourly output to 120 h, 3-hourly beyond
    "name": "gfs", "max_fhour": 384,
    "filter": "/cgi-bin/filter_gfs_0p25.pl",
    "pub": "/pub/data/nccf/com/gfs/prod",
    "dir": "/gfs.{run:%Y%m%d}/{run:%H}/atmos",
    "file": "gfs.t{run:%H}z.pgrb2.0p25.f{fhour:03d}",
    "vars": ["TMP", "DPT", "UGRD", "VGRD", "GUST", "APCP", "TCDC", "CAPE", "VIS",
             "CRAIN", "CSNOW", "CFRZR", "CICEP", "TMAX", "TMIN"],
    "levels": ["2_m_above_ground", "10_m_above_ground", "surface", "entire_atmosphere"],
}
GEFS = {  # 31-run ensemble, 0.5 deg; 3-hourly output to 240 h
    "name": "gefs", "max_fhour": 384,
    "filter": "/cgi-bin/filter_gefs_atmos_0p50a.pl",
    "pub": "/pub/data/nccf/com/gens/prod",
    "dir": "/gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5",
    "file": "{member}.t{run:%H}z.pgrb2a.0p50.f{fhour:03d}",
    "vars": ["PRMSL", "UGRD", "VGRD", "APCP", "TMP", "CSNOW", "CRAIN", "CFRZR", "CICEP"],
    "levels": ["2_m_above_ground", "10_m_above_ground", "surface", "mean_sea_level"],
}
HRRR = {  # 3 km storm-resolving model, CONUS only; 48 h forecasts at 00/06/12/18 UTC
    "name": "hrrr", "max_fhour": 48,
    "filter": "/cgi-bin/filter_hrrr_2d.pl",
    "pub": "/pub/data/nccf/com/hrrr/prod",
    "dir": "/hrrr.{run:%Y%m%d}/conus",
    "file": "hrrr.t{run:%H}z.wrfsfcf{fhour:02d}.grib2",
    "vars": ["TMP", "DPT", "UGRD", "VGRD", "GUST", "APCP", "TCDC", "CAPE", "VIS", "REFC",
             "CRAIN", "CSNOW", "CFRZR", "CICEP"],
    "levels": ["2_m_above_ground", "10_m_above_ground", "surface", "entire_atmosphere"],
}
HRRR_DOMAIN = (21.0, 53.0, -134.0, -60.0)            # rough CONUS box (S, N, W, E)
GEFS_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]   # control + 30 perturbed

# Nor'easter geometry
NOREASTER_TILE = (25, 52, 270, 305)        # S, N, W, E (0-360 lon) downloaded for the check
LOW_REGION = (30, 46, -82, -60)            # where the low centre must be
INLAND_REGION = (36, 50, -90, -74)         # a deeper low here means a Great Lakes "cutter"
USER_REGION = (35, 47.5, -80, -66.5)       # the check only makes sense for these locations
EAST_COAST = [(30, -81.4), (32, -80.8), (33, -79.0), (34, -77.9), (35, -75.6), (36, -75.8),
              (37, -75.8), (38, -75.1), (39, -74.4), (40, -74.0), (41, -71.9), (42, -70.6),
              (43, -70.2), (44, -68.9), (45, -67.0), (46, -66.0)]
NE_WIND_MS = 10.3                          # Hirsch et al. threshold (23 mph)
MAX_LOW_KM = 900                           # low centre must come within ~560 miles
MS_TO_MPH = 2.23694
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


# ---------------------------------------------------------------- deterministic point series
def point_timeline(model, run, hours, paths, lat, lon, tz, step):
    """Weather at the point for each forecast hour of a deterministic model (GFS or HRRR)."""
    rows = []
    precip_acc, cloud_acc = Deaccum(), Deaccum()
    for fhour, path in zip(hours, paths):
        fs = read_fields(path)
        if not fs:
            continue
        prev = fhour - step

        def val(name, default=0.0, **kw):
            f = pick(fs, name, **kw)
            if f is None:
                return default
            v = f.at(lat, lon)
            return v if np.isfinite(v) else default

        precip_mm = step_total(fs, "tp", lat, lon, precip_acc, prev, fhour) or 0.0
        cloud = step_total(fs, "tcc", lat, lon, cloud_acc, prev, fhour, average=True)
        if cloud is None:
            cloud = val("tcc")
        t2 = val("2t")
        tmax, tmin = pick(fs, "tmax"), pick(fs, "tmin")
        u, v = val("10u"), val("10v")
        vis = pick(fs, "vis")
        refc = pick(fs, "refc")
        rows.append({
            "time": (run + timedelta(hours=fhour)).astimezone(tz),
            "lead": fhour, "step": step,
            "temp_f": k_to_f(t2),
            "dew_f": k_to_f(val("2d", t2)),
            "tmax_f": k_to_f(tmax.at(lat, lon) if tmax else t2),
            "tmax_from": (run + timedelta(hours=tmax.start if tmax else fhour)).astimezone(tz),
            "tmin_f": k_to_f(tmin.at(lat, lon) if tmin else t2),
            "tmin_from": (run + timedelta(hours=tmin.start if tmin else fhour)).astimezone(tz),
            "wind_mph": math.hypot(u, v) * MS_TO_MPH, "u": u, "v": v,
            "gust_mph": val("gust") * MS_TO_MPH,
            "cloud_pct": min(max(cloud, 0.0), 100.0),
            "precip_in": max(precip_mm, 0.0) / 25.4,
            "cape": max(val("cape"), 0.0),
            "vis_mi": vis.at(lat, lon) / 1609.34 if vis else None,
            "refc_dbz": refc.at(lat, lon) if refc else None,
            "rain": val("crain", step_type="instant") >= 0.5,
            "snow": val("csnow", step_type="instant") >= 0.5,
            "freezing_rain": val("cfrzr", step_type="instant") >= 0.5,
            "sleet": val("cicep", step_type="instant") >= 0.5,
        })
    if rows and hours and hours[0] != step:
        rows[0]["precip_in"] = 0.0          # precip before 'now' isn't part of the forecast
    # Precip-type flags are snapshots; precip can fall between them with every flag at 0.
    # Then use the previous snapshot's flags, and failing that, the temperature.
    types = ("rain", "snow", "freezing_rain", "sleet")
    for i, r in enumerate(rows):
        if r["precip_in"] >= 0.003 and not any(r[t] for t in types):
            prev = rows[i - 1] if i else None
            if prev and any(prev[t] for t in types):
                r.update({t: prev[t] for t in types})
            elif r["temp_f"] <= 33:
                r["snow"] = True
            else:
                r["rain"] = True
    return rows


# ---------------------------------------------------------------- nor'easter geometry
def find_coastal_low(prmsl):
    """Deepest closed low on/off the East Coast: (lat, lon, hPa) or None.
    Ignored if a deeper low sits inland (Great Lakes / Ohio Valley): that's a "cutter" storm
    whose weak coastal wave gives east-southeast winds and rain, not a nor'easter."""
    p = prmsl.values / 100.0
    padded = np.pad(p, 2, constant_values=np.inf)
    window_min = np.min([padded[2 + dj:2 + dj + p.shape[0], 2 + di:2 + di + p.shape[1]]
                         for dj in range(-2, 3) for di in range(-2, 3)], axis=0)
    lat2, lon2 = np.meshgrid(prmsl.lats, np.where(prmsl.lons > 180, prmsl.lons - 360, prmsl.lons),
                             indexing="ij")
    coast = np.interp(lat2, [c[0] for c in EAST_COAST], [c[1] for c in EAST_COAST])
    s, n, w, e = LOW_REGION
    ok = ((p == window_min) & (p <= 1008) & (lat2 >= s) & (lat2 <= n)
          & (lon2 >= np.maximum(w, coast - 1.0)) & (lon2 <= e))
    if not ok.any():
        return None
    j, i = np.unravel_index(np.where(ok, p, np.inf).argmin(), p.shape)
    s, n, w, e = INLAND_REGION
    inland = (lat2 >= s) & (lat2 <= n) & (lon2 >= w) & (lon2 <= e) & (lon2 < coast - 2.0)
    if inland.any() and p[inland].min() < p[j, i]:
        return None
    return float(lat2[j, i]), float(lon2[j, i]), float(p[j, i])


def max_ne_wind(u, v, lat, lon):
    """Strongest north-to-east wind (m/s) over land or near-shore water within ~2.5 deg of the
    point. Open ocean is left out: winds there are always stronger, and a storm far out to sea
    shouldn't count as hitting you."""
    lat2, lon2 = np.meshgrid(u.lats, u.lons, indexing="ij")
    coast = np.interp(lat2, [c[0] for c in EAST_COAST], [c[1] for c in EAST_COAST]) % 360
    near = ((np.abs(lat2 - lat) <= 2.5) & (np.abs(lon2 - lon % 360) <= 3.5)
            & (lon2 <= coast + 0.75))
    direction = (270 - np.degrees(np.arctan2(v.values, u.values))) % 360
    ne = near & ((direction >= 345) | (direction <= 95))
    speed = np.hypot(u.values, v.values)
    return float(speed[ne].max()) if ne.any() else 0.0


def distance_bearing(lat1, lon1, lat2, lon2):
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    dist = 2 * 6371 * math.asin(math.sqrt(a))
    brg = math.degrees(math.atan2(math.sin(dl) * math.cos(p2),
                                  math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)))
    return dist, brg % 360


# ---------------------------------------------------------------- GEFS ensemble
def member_steps(run, hours, paths, lat, lon, check_storm, step):
    """Per step for one ensemble run: weather at the point + nor'easter test."""
    steps, prmsl_by_hour, acc = [], {}, Deaccum()
    for fhour, path in zip(hours, paths):
        fs = read_fields(path)
        if not fs:
            continue

        def val(name, default=0.0):
            f = pick(fs, name)
            return f.at(lat, lon) if f else default

        u, v = pick(fs, "10u"), pick(fs, "10v")
        uu, vv = u.at(lat, lon), v.at(lat, lon)
        mm = step_total(fs, "tp", lat, lon, acc, fhour - step, fhour) or 0.0
        s = {"time": run + timedelta(hours=fhour), "lead": fhour,
             "precip_in": max(mm, 0.0) / 25.4,                 # amount over this step
             "temp_f": k_to_f(val("2t", 273.15)),
             "wind_mph": math.hypot(uu, vv) * MS_TO_MPH,
             "frac": {k: val(k) for k in ("csnow", "crain", "cfrzr", "cicep")},
             "hit": False}
        if check_storm:
            prmsl = pick(fs, "prmsl")
            prmsl_by_hour[fhour] = prmsl
            low = find_coastal_low(prmsl)
            s["ne_wind_mph"] = max_ne_wind(u, v, lat, lon) * MS_TO_MPH
            if low:
                dist, brg = distance_bearing(lat, lon, low[0], low[1])
                s.update(low=low, low_dist_km=dist, low_bearing=brg)
                s["hit"] = (dist <= MAX_LOW_KM and 70 <= brg <= 215
                            and s["ne_wind_mph"] >= NE_WIND_MS * MS_TO_MPH)
                before = prmsl_by_hour.get(fhour - 24)
                if s["hit"] and before is not None:      # "bomb cyclone": fast deepening
                    lat2, lon2 = np.meshgrid(before.lats, before.lons, indexing="ij")
                    near = (np.abs(lat2 - low[0]) <= 8) & (np.abs(lon2 - low[1] % 360) <= 10)
                    drop = before.values[near].min() / 100 - low[2]
                    s["bomb"] = drop >= 24 * math.sin(math.radians(low[0])) / math.sin(math.radians(60))
        steps.append(s)
    return steps


def split_precip(s):
    """Split a step's precip amount into (snow, rain, freezing rain, sleet) liquid inches."""
    f = s["frac"]
    parts = [f["csnow"], f["crain"], f["cfrzr"], f["cicep"]]
    total = sum(parts)
    if total < 0.05:
        parts, total = ([1, 0, 0, 0] if s["temp_f"] <= 32 else [0, 1, 0, 0]), 1
    return [s["precip_in"] * x / total for x in parts]


def snow_ratio(temp_f):
    """Inches of snow per inch of melted water: ~10 near freezing, fluffier when cold.
    A simple temperature-based approximation (10:1 at 32F, 16:1 at 20F, capped at 20:1)."""
    return min(max(10 + 0.5 * (32 - temp_f), 10), 20)


def pct(values, q):
    return float(np.percentile(values, q)) if values else 0.0


def analyze_ensemble(run, hours, paths, lat, lon, tz, periods, now_utc, check_storm, step):
    """paths: {member: [path per hour]}. Returns per-period ensemble counts, every member's
    time series, and the nor'easter runs."""
    members = {m: member_steps(run, hours, p, lat, lon, check_storm, step) for m, p in paths.items()}
    members = {m: s for m, s in members.items() if s}
    n = len(members)
    if n == 0:
        raise RuntimeError("no usable GEFS member files")

    chance = {}
    for name, start, end, _ in periods:
        wet, type_totals = 0, np.zeros(4)
        for steps in members.values():
            sel = [s for s in steps if start < s["time"] <= end]
            if sum(s["precip_in"] for s in sel) >= 0.01:
                wet += 1
            for s in sel:
                type_totals += split_precip(s)
        labels = ["snow", "rain", "freezing rain", "sleet"]
        share = type_totals / type_totals.sum() if type_totals.sum() > 0 else type_totals
        chance[name] = {"wet": wet, "n": n, "pct": round(100 * wet / n),
                        "types": [labels[i] for i in np.argsort(-share) if share[i] >= 0.25]}
    result = {"members": n, "chance": chance, "member_steps": members, "step": step}
    if not check_storm:
        return result

    storms = []
    for m, steps in members.items():
        hits = [s for s in steps if s["hit"] and s["time"] > now_utc]
        if not hits:
            continue
        first, last = hits[0]["time"], hits[-1]["time"]
        window = [s for s in steps if first - timedelta(hours=12) < s["time"] <= last + timedelta(hours=12)]
        snow, rain, ice, sleet = np.sum([split_precip(s) for s in window], axis=0)
        snow_depth = sum(split_precip(s)[0] * snow_ratio(s["temp_f"]) for s in window)
        peak = max(hits, key=lambda s: s["ne_wind_mph"])
        storms.append({
            "member": m, "first": first, "last": last, "hit_times": [s["time"] for s in hits],
            "snow_in": snow_depth, "rain_in": rain, "ice_in": ice + sleet,
            "precip_in": snow + rain + ice + sleet,
            "max_wind_mph": max(s["wind_mph"] for s in window),
            "coastal_wind_mph": peak["ne_wind_mph"],
            "min_hpa": min(s["low"][2] for s in hits),
            "bomb": any(s.get("bomb") for s in hits),
            "pass_km": peak["low_dist_km"], "pass_bearing": peak["low_bearing"],
        })

    def count(hours_ahead):
        until = now_utc + timedelta(hours=hours_ahead)
        return sum(any(t <= until for t in s["hit_times"]) for s in storms)

    horizon_h = (periods[-1][2] - now_utc).total_seconds() / 3600
    counts = {"48h": count(48), "72h": count(72), "all": len(storms)}
    by_day = {name: sum(any(start < t <= end for t in s["hit_times"]) for s in storms)
              for name, start, end, _ in periods}
    result["storm"] = {"count": len(storms), "counts": counts, "by_day": by_day,
                       "horizon_h": horizon_h, "runs": storms}
    if storms:
        onset_days = Counter(f"{s['first'].astimezone(tz):%A}" for s in storms)
        col = lambda k: [s[k] for s in storms]
        result["storm"]["if_it_happens"] = {
            "most_likely_start": onset_days.most_common(1)[0][0],
            "earliest_start": f"{min(col('first')).astimezone(tz):%A %I %p}".replace(" 0", " "),
            "snow_in_low_typical_high": [round(pct(col("snow_in"), q), 1) for q in (10, 50, 90)],
            "rain_in_low_typical_high": [round(pct(col("rain_in"), q), 2) for q in (10, 50, 90)],
            "ice_in_typical": round(pct(col("ice_in"), 50), 2),
            "wind_at_you_mph_typical_high": [round(pct(col("max_wind_mph"), q)) for q in (50, 90)],
            "coastal_wind_mph_typical_high": [round(pct(col("coastal_wind_mph"), q)) for q in (50, 90)],
            "lowest_pressure_hpa_typical": round(pct(col("min_hpa"), 50)),
            "bomb_cyclone_pct_of_storm_runs": round(100 * sum(col("bomb")) / len(storms)),
            "centre_passes_miles": round(pct(col("pass_km"), 50) * 0.621),
            "centre_passes_direction": COMPASS[round(pct(col("pass_bearing"), 50) / 45) % 8],
            "snow_6in_runs": sum(x >= 6 for x in col("snow_in")),
            "snow_12in_runs": sum(x >= 12 for x in col("snow_in")),
            "rain_1in_runs": sum(x >= 1 for x in col("rain_in")),
            "ice_runs": sum(x >= 0.05 for x in col("ice_in")),
        }
    return result
