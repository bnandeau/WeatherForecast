"""
WeatherForcast.py - local forecast from NOAA GRIB2 data, a neural network that learns your
location, Bayesian probabilities, and a small local LLM (Raspberry Pi 5 + AI HAT+ 2).

Three forecast ranges:
  24h  In-depth next 24 hours: hourly GFS + the 3 km HRRR storm-scale model + 31-run GEFS
       ensemble (3-hourly). Hourly temperatures with 80% ranges, feels-like, humidity,
       precipitation timing and type, radar reflectivity, visibility, thunder potential,
       model agreement and confidence, 6-hour block forecast and a forecast discussion.
  3d   3 days in day/night periods: 3-hourly GFS + 3-hourly GEFS.
  7d   7 days by calendar day: 3-hourly GFS + 6-hourly GEFS, with the nor'easter outlook.

Pipeline
  1. GRIB2 from NOAA NOMADS (cut server-side to a small tile and the variables needed).
  2. Neural network (wf_learn.MOSNet): corrects GFS temperature, dew point and wind for your
     exact spot and predicts how big its error usually is. It trains on your nearest ASOS
     station's observations and keeps learning from every run.
  3. Bayesian layer (wf_bayes): beta-binomial ensemble probabilities with a climatology
     prior, reliability calibration from the local track record, HRRR as Bayesian evidence,
     and Bayesian model averaging for temperature ranges.
  4. Local LLM (wf_ai): hailo-ollama on the AI HAT+ 2, or Ollama on the CPU, turns the
     numbers into words. Every number it writes is checked against the data.
  The numbers all come from NOAA's models and your station; the AI only puts them into words.

Setup (Raspberry Pi 5, Raspberry Pi OS Trixie 64-bit; also runs on Windows with Ollama):
  pip install eccodes numpy requests
  AI HAT+ 2: install hailo-ollama (see README), run  hailo-ollama
  or CPU:    curl -fsSL https://ollama.com/install.sh | sh  &&  ollama pull gemma4:e2b

Usage
  python WeatherForcast.py                      asks 24h / 3d / 7d
  python WeatherForcast.py --range 24h          in-depth next 24 hours
  python WeatherForcast.py --range 3d | 7d
  python WeatherForcast.py --bootstrap          one-time: train the network right away (~10 min)
  python WeatherForcast.py --update             for a 6-hourly timer: log, verify, retrain
  python WeatherForcast.py --status             what the system has learned so far
  python WeatherForcast.py --lat 40.71 --lon -74.01 --place "New York, NY"
  python WeatherForcast.py --llm hailo | ollama | none     (default auto)
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

import wf_ai
import wf_bayes as bayes
import wf_learn as learn
from wf_grib import download, find_latest_run, needed_hours, region_tile
from wf_models import (COMPASS, GEFS, GEFS_MEMBERS, GFS, HRRR, HRRR_DOMAIN, NOREASTER_TILE,
                       USER_REGION, analyze_ensemble, point_timeline, snow_ratio, split_precip)

# ---------------------------------------------------------------- settings
DEFAULT_LAT = 42.2626
DEFAULT_LON = -71.8023
DEFAULT_PLACE = "Worcester, MA"
DEFAULT_TZ = "America/New_York"
UTC = timezone.utc


# ---------------------------------------------------------------- periods
def periods_7d(now_local, days=7):
    """Tonight (if it's already afternoon/evening) plus the next N calendar days."""
    midnight = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    periods, first_day = [], midnight
    if now_local.hour >= 12:
        first_day = midnight + timedelta(days=1)
        periods.append(("Tonight", now_local, first_day + timedelta(hours=7), True))
    for i in range(days):
        start = first_day + timedelta(days=i)
        end = start + timedelta(days=1)
        if i == 0:
            start = periods[0][2] if periods else now_local   # don't double count hours
        last = end - timedelta(hours=1)
        periods.append((f"{last:%A %b} {last.day}", start, end, False))
    return periods


def periods_3d(now_local):
    """NWS-style day (6 AM-6 PM) and night (6 PM-6 AM) periods for the next 72 hours."""
    def at(d, hour):
        return d.replace(hour=hour, minute=0, second=0, microsecond=0)
    today = now_local.date()
    periods, cur = [], now_local
    if 6 <= now_local.hour < 18:
        nxt = at(now_local, 18)
        periods.append(("Today" if now_local.hour < 12 else "This Afternoon", cur, nxt, False))
    else:
        nxt = at(now_local, 6) if now_local.hour < 6 else at(now_local + timedelta(days=1), 6)
        periods.append(("Tonight" if now_local.hour >= 18 else "Overnight", cur, nxt, True))
    cur = nxt
    end_target = now_local + timedelta(hours=72)
    while cur < end_target - timedelta(hours=3):
        if cur.hour < 12:
            nxt, night = at(cur, 18), False
            name = "Today" if cur.date() == today else f"{cur:%A}"
        else:
            nxt, night = at(cur + timedelta(days=1), 6), True
            name = "Tonight" if cur.date() == today else f"{cur:%A} Night"
        periods.append((name, cur, nxt, night))
        cur = nxt
    return periods


def periods_24h(now_local):
    """6-hour blocks (overnight / morning / afternoon / evening) covering the next 24 hours."""
    labels = {0: "overnight", 6: "morning", 12: "afternoon", 18: "evening"}
    end = (now_local + timedelta(hours=24)).replace(minute=0, second=0, microsecond=0)
    periods, cur = [], now_local
    while cur < end - timedelta(minutes=59):
        block = cur.hour // 6 * 6
        midnight = cur.replace(hour=0, minute=0, second=0, microsecond=0)
        nxt = min(midnight + timedelta(hours=block + 6) if block < 18
                  else (midnight + timedelta(days=1)), end)
        periods.append((f"{cur:%a} {labels[block]}", cur, nxt, block in (0, 18)))
        cur = nxt
    return periods


MODES = {
    "24h": {"label": "next 24 hours (in depth)", "periods": periods_24h,
            "gfs_step": 1, "gefs_step": 3, "hrrr": True},
    "3d": {"label": "3-day", "periods": periods_3d, "gfs_step": 3, "gefs_step": 3, "hrrr": False},
    "7d": {"label": "7-day", "periods": periods_7d, "gfs_step": 3, "gefs_step": 6, "hrrr": False},
}


# ---------------------------------------------------------------- weather words and formulas
def wind_from(u, v):
    deg = (270 - math.degrees(math.atan2(v, u))) % 360
    return COMPASS[round(deg / 45) % 8]


def sky_word(cloud, night):
    if cloud < 15:
        return "clear" if night else "sunny"
    if cloud < 40:
        return "mostly clear" if night else "mostly sunny"
    if cloud < 65:
        return "partly cloudy"
    if cloud < 85:
        return "mostly cloudy"
    return "cloudy"


def part_of_day(t):
    return ["overnight", "morning", "afternoon", "evening"][t.hour // 6]


def rel_humidity(t_f, td_f):
    t, td = (t_f - 32) * 5 / 9, (td_f - 32) * 5 / 9
    return 100 * math.exp(17.625 * td / (243.04 + td)) / math.exp(17.625 * t / (243.04 + t))


def feels_like(t, rh, wind):
    """NWS wind chill (<= 50F, wind > 3 mph) or Rothfusz heat index (>= 80F)."""
    if t <= 50 and wind > 3:
        w = wind ** 0.16
        return 35.74 + 0.6215 * t - 35.75 * w + 0.4275 * t * w
    if t >= 80:
        return (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
                - 0.00683783 * t * t - 0.05481717 * rh * rh + 0.00122874 * t * t * rh
                + 0.00085282 * t * rh * rh - 0.00000199 * t * t * rh * rh)
    return t


def clock(t):
    return f"{t:%I %p}".lstrip("0")


def join_words(words):
    words = list(words)
    if not words:
        return ""
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


# ---------------------------------------------------------------- deterministic summary
def summarise(rows, periods):
    out = []
    for name, start, end, night in periods:
        sel = [r for r in rows if start < r["time"] <= end]
        if not sel:
            continue
        precip = sum(r["precip_in"] for r in sel)
        wet = [r for r in sel if r["precip_in"] >= 0.003]
        types = [label for key, label in (("rain", "rain"), ("snow", "snow"),
                                          ("freezing_rain", "freezing rain"), ("sleet", "sleet"))
                 if any(r[key] for r in wet)]
        u = sum(r["u"] for r in sel) / len(sel)
        v = sum(r["v"] for r in sel) / len(sel)
        cloud = sum(r["cloud_pct"] for r in sel) / len(sel)
        # max/min windows that start before the period would leak in other hours' temps
        highs = [(r["tmax_f"] if r["tmax_from"] >= start else r["temp_f"], r) for r in sel]
        lows = [(r["tmin_f"] if r["tmin_from"] >= start else r["temp_f"], r) for r in sel]
        hi, hi_row = max(highs, key=lambda x: x[0])
        lo, lo_row = min(lows, key=lambda x: x[0])
        step = sel[0]["step"]
        out.append({
            "period": name, "start": start, "end": end, "night": night,
            "hours": (end - start).total_seconds() / 3600,
            "high_f": None if night else round(hi), "low_f": round(lo),
            "high_x": hi, "low_x": lo, "high_sd": hi_row.get("temp_sd"), "low_sd": lo_row.get("temp_sd"),
            "sky": sky_word(cloud, night),
            "precip_in": round(precip, 2),
            "precip_types": types,
            "precip_when": list(dict.fromkeys(
                part_of_day(max(r["time"] - timedelta(minutes=30 * step), start)) for r in wet)),
            "snow_in": round(sum(r["precip_in"] * snow_ratio(r["temp_f"]) for r in wet if r["snow"]), 1),
            "wind": f"{wind_from(u, v)} {round(sum(r['wind_mph'] for r in sel) / len(sel))} mph",
            "max_gust_mph": round(max(r["gust_mph"] for r in sel)),
            "max_cape": max(r.get("cape", 0) for r in sel),
            "pop": None, "ens_types": [], "high_range": None, "low_range": None, "events": {},
        })
    return out


# ---------------------------------------------------------------- Bayesian enrichment
def member_values(ens, start, end, fn):
    """fn(list of steps in window) for every ensemble run."""
    out = []
    for steps in ens["member_steps"].values():
        sel = [s for s in steps if start < s["time"] <= end]
        if not sel:
            sel = [min(steps, key=lambda s: abs((s["time"] - end).total_seconds()))]
        out.append(fn(sel))
    return out


def member_snow(sel):
    return sum(split_precip(s)[0] * snow_ratio(s["temp_f"]) for s in sel)


class Context:
    """Everything the Bayesian layer needs, gathered once per run."""

    def __init__(self, db, station, ens, hrows, mos, tz, mode):
        self.db, self.station, self.ens, self.hrows, self.tz = db, station, ens, hrows, tz
        pop_hist, hrrr_hist = learn.pop_history(db)
        self.cal = bayes.Calibrator(pop_hist)
        self.hrrr_ev = bayes.HrrrEvidence(hrrr_hist)
        self.hrrr_w, self.hrrr_sd, self.hrrr_n = 0.0, None, 0
        if hrows:
            self.hrrr_w, self.hrrr_sd, self.hrrr_n = bayes.fit_hrrr_weight(
                learn.hrrr_pairs(db, station, mos, tz))
        self.pop_log = []

    def prior(self, start, hours):
        return learn.clim_prior(self.db, self.station, start.astimezone(UTC).month, hours)

    def hrrr_window(self, start, end):
        sel = [r for r in self.hrows if start < r["time"] <= end]
        return sel or None

    def pop(self, start, end, k, n):
        hours = max((end - start).total_seconds() / 3600, 1)
        hsel = self.hrrr_window(start, end)
        hwet = None if hsel is None else sum(r["precip_in"] for r in hsel) >= 0.01
        prior = self.prior(start, hours)
        ev = bayes.event_probability(k, n, prior, self.cal,
                                     self.hrrr_ev if hsel else None, hwet)
        self.pop_log.append((start, end, ev["post"], hwet))
        return {"pct": round(100 * ev["p"]), "lo": round(100 * ev["lo"]), "hi": round(100 * ev["hi"]),
                "raw": ev["raw_pct"], "k": k, "n": n, "hrrr_wet": hwet,
                "steps": {"prior": "climatology" if prior else "jeffreys",
                          "prior_p": round(prior[0], 3) if prior else 0.5,
                          "prior_n": prior[1] if prior else 1.0,
                          "post_pct": round(100 * ev["post"], 1), "cal_pct": round(100 * ev["cal"], 1),
                          "calibrated_from": self.cal.cases, "hrrr_lr": round(ev["lr"], 2)}}


def temp_range(center, sigma, members, hrrr=None, ctx=None):
    hrrr_part = None
    if hrrr is not None and ctx and ctx.hrrr_w > 0:
        hrrr_part = (hrrr, ctx.hrrr_sd or sigma or 3.0)
    mix = bayes.ensemble_mixture(center, members, sigma, hrrr_part, ctx.hrrr_w if hrrr_part else 0)
    return mix


def enrich(summary, ctx):
    ens = ctx.ens
    for p in summary:
        start, end = p["start"], p["end"]
        hsel = ctx.hrrr_window(start, end)
        if hsel:
            p["hrrr"] = {"high_f": round(max(r["temp_f"] for r in hsel)),
                         "low_f": round(min(r["temp_f"] for r in hsel)),
                         "precip_in": round(sum(r["precip_in"] for r in hsel), 2),
                         "max_dbz": max((r["refc_dbz"] or -10) for r in hsel),
                         "min_vis_mi": min((r["vis_mi"] if r["vis_mi"] is not None else 10) for r in hsel),
                         "max_cape": max(r["cape"] for r in hsel)}
        cape = max(p["max_cape"], p.get("hrrr", {}).get("max_cape", 0))
        p["thunder"] = cape >= 500 and (p["precip_in"] >= 0.01 or p.get("hrrr", {}).get("precip_in", 0) >= 0.01)
        if not ens:
            continue
        c = ens["chance"].get(p["period"])
        if c:
            p["pop"] = ctx.pop(start, end, c["wet"], c["n"])
            p["ens_types"] = c["types"]
        n = ens["members"]
        mins = member_values(ens, start, end, lambda s: min(x["temp_f"] for x in s))
        maxs = member_values(ens, start, end, lambda s: max(x["temp_f"] for x in s))
        hh = p.get("hrrr")
        low_mix = temp_range(p["low_x"], p["low_sd"], mins, hh and hh["low_f"], ctx)
        p["low_range"] = (round(low_mix.quantile(0.1)), round(low_mix.quantile(0.9)))
        if p["high_f"] is not None:
            high_mix = temp_range(p["high_x"], p["high_sd"], maxs, hh and hh["high_f"], ctx)
            p["high_range"] = (round(high_mix.quantile(0.1)), round(high_mix.quantile(0.9)))
            hot = 1 - high_mix.cdf(90)
            if hot >= 0.05:
                p["events"]["90F or hotter"] = round(100 * hot)
        freeze = low_mix.cdf(32.5)
        if 0.05 <= freeze and p["low_f"] <= 45:
            p["events"]["freeze (32F or colder)"] = round(100 * freeze)
        for label, values, threshold in (
                ("1 in+ of snow", member_values(ens, start, end, member_snow), 1.0),
                ("0.5 in+ of precipitation", member_values(ens, start, end,
                                                           lambda s: sum(x["precip_in"] for x in s)), 0.5),
                ("sustained wind 25 mph+", member_values(ens, start, end,
                                                         lambda s: max(x["wind_mph"] for x in s)), 25)):
            k = sum(v >= threshold for v in values)
            if k:
                post = bayes.beta_posterior(k, n)
                if post["p"] >= 0.05:
                    p["events"][label] = round(100 * post["p"])


def hourly_detail(rows, ctx, now_local, step):
    """Hourly rows for the 24-hour view: BMA temperature range, 3-hour chance, HRRR."""
    end = now_local + timedelta(hours=24)
    sel = [r for r in rows if now_local < r["time"] <= end]
    ens = ctx.ens
    hmap = {r["time"]: r for r in ctx.hrows}
    member_series = []
    if ens:
        for steps in ens["member_steps"].values():
            member_series.append((np.array([s["time"].timestamp() for s in steps]),
                                  np.array([s["temp_f"] for s in steps])))
    pop_cache = {}
    out = []
    for r in sel:
        ts = r["time"].timestamp()
        h = hmap.get(r["time"])
        d = dict(r, hrrr=h)
        if member_series:
            members = [np.interp(ts, t, v) for t, v in member_series]
            mix = temp_range(r["temp_f"], r.get("temp_sd"), members, h and h["temp_f"], ctx)
            d["t_range"] = (round(mix.quantile(0.1)), round(mix.quantile(0.9)))
            # chance for the ensemble step window containing this hour
            any_steps = next(iter(ens["member_steps"].values()))
            win_end = next((s["time"] for s in any_steps if s["time"] >= r["time"]), None)
            if win_end is not None:
                if win_end not in pop_cache:
                    win_start = win_end - timedelta(hours=step)
                    k = sum(any(s["time"] == win_end and s["precip_in"] >= 0.01 for s in steps)
                            for steps in ens["member_steps"].values())
                    pop_cache[win_end] = ctx.pop(win_start, win_end, k, ens["members"])
                d["pop"] = pop_cache[win_end]
        rh = rel_humidity(r["temp_f"], r["dew_f"])
        d["rh"] = rh
        d["feels_f"] = feels_like(r["temp_f"], rh, r["wind_mph"])
        out.append(d)
    return out


# ---------------------------------------------------------------- tables
def fmt_range(value, rng):
    if value is None:
        return "  -"
    return f"{value:>3}F" + (f" ({rng[0]}-{rng[1]})" if rng else "")


def fmt_pop(pop):
    return "  -" if not pop else f"{pop['pct']:>3}% ({pop['lo']}-{pop['hi']})"


def ptype_of(p):
    types = p["precip_types"] or p["ens_types"]
    show = p["precip_in"] >= 0.01 or (p["pop"] and p["pop"]["pct"] >= 20)
    return ", ".join(types) if show and types else "-"


def print_period_table(summary):
    print(f"{'Period':<20}{'High (80% range)':<17}{'Low (80% range)':<17}{'Sky':<14}"
          f"{'Chance (range)':<16}{'Precip':>7}  {'Type':<14}{'Wind':<11}{'Gust':>5}")
    print("-" * 124)
    for p in summary:
        print(f"{p['period']:<20}{fmt_range(p['high_f'], p['high_range']):<17}"
              f"{fmt_range(p['low_f'], p['low_range']):<17}{p['sky']:<14}{fmt_pop(p['pop']):<16}"
              f"{p['precip_in']:>5.2f}in  {ptype_of(p):<14}{p['wind']:<11}{p['max_gust_mph']:>3}mph")
    extra = [(p["period"], p["events"]) for p in summary if p["events"]]
    if extra:
        print("\nOther probabilities (Bayesian, from the 31-run ensemble):")
        for name, ev in extra:
            print(f"  {name:<20}" + "   ".join(f"{k} {v}%" for k, v in ev.items()))


def print_hourly_table(hours):
    print(f"{'Time':<9}{'Temp (80%)':<14}{'Feels':>5}{'Dew':>5}{'RH':>5}  {'Wind':<10}{'Gust':>5}  "
          f"{'Sky':<14}{'Precip':>7}  {'Type':<13}{'Chance':<15}{'HRRR':<20}")
    print("-" * 131)
    for d in hours:
        rng = d.get("t_range")
        temp = f"{round(d['temp_f']):>3}F" + (f" ({rng[0]}-{rng[1]})" if rng else "")
        types = [label for key, label in (("rain", "rain"), ("snow", "snow"),
                                          ("freezing_rain", "frz rain"), ("sleet", "sleet")) if d[key]]
        ptype = ", ".join(types) if d["precip_in"] >= 0.003 else "-"
        h = d.get("hrrr")
        hrrr = "-"
        if h:
            hrrr = f"{round(h['temp_f'])}F {h['precip_in']:.2f}in"
            if h["refc_dbz"] is not None and h["refc_dbz"] >= 15:
                hrrr += f" {round(h['refc_dbz'])}dBZ"
        wind = f"{wind_from(d['u'], d['v'])} {round(d['wind_mph'])}"
        night = d["time"].hour < 6 or d["time"].hour >= 19
        thunder = " T" if d.get("cape", 0) >= 500 and d["precip_in"] >= 0.01 else ""
        print(f"{clock(d['time']):<9}{temp:<14}{round(d['feels_f']):>4}F{round(d['dew_f']):>4}F"
              f"{round(d['rh']):>4}%  {wind:<10}{round(d['gust_mph']):>3}mph  "
              f"{sky_word(d['cloud_pct'], night):<14}{d['precip_in']:>5.2f}in  {ptype + thunder:<13}"
              f"{fmt_pop(d.get('pop')):<15}{hrrr:<20}")
    print("T = thunder possible (CAPE >= 500 J/kg with precipitation).  HRRR column: the 3 km model's"
          " own temperature, precipitation and radar reflectivity.")


def confidence(summary, hours=None):
    widths = [p["high_range"][1] - p["high_range"][0] for p in summary if p["high_range"]]
    widths += [p["low_range"][1] - p["low_range"][0] for p in summary if p["low_range"]]
    pops = [p["pop"] for p in summary if p["pop"]]
    if not widths:
        return "unknown (no ensemble)"
    w = float(np.mean(widths))
    unsure = sum(25 <= x["pct"] <= 75 for x in pops)
    if w <= 6 and unsure == 0:
        return "high"
    if w <= 10 and unsure <= max(1, len(pops) // 3):
        return "moderate"
    return "low"


def model_agreement_stats(hours):
    both = [d for d in hours or [] if d.get("hrrr")]
    if not both:
        return None
    dt = float(np.mean([abs(d["temp_f"] - d["hrrr"]["temp_f"]) for d in both]))
    agree = float(np.mean([(d["precip_in"] >= 0.01) == (d["hrrr"]["precip_in"] >= 0.01) for d in both]))
    words = "close" if dt <= 2.5 else "fair" if dt <= 5 else "poor"
    return {"temp_diff_f": round(dt, 1), "wet_dry_agree_pct": round(100 * agree), "words": words,
            "hours": len(both)}


def model_agreement(hours):
    a = model_agreement_stats(hours)
    if not a:
        return None
    return (f"GFS and HRRR temperatures differ by {a['temp_diff_f']:.1f}F on average ({a['words']} agreement); "
            f"they agree on wet or dry in {a['wet_dry_agree_pct']} percent of hours")


def to_json(x):
    """json.dumps default: numpy numbers and booleans as plain values, everything else as text."""
    return x.item() if hasattr(x, "item") else str(x)


# ---------------------------------------------------------------- AI facts / rule-based text
def period_facts(summary):
    periods = []
    for p in summary:
        q = {"period": p["period"], "sky": p["sky"], "low_f": p["low_f"], "wind": p["wind"]}
        if p["low_range"]:
            q["low_range_f"] = f"{p['low_range'][0]} to {p['low_range'][1]}"
        if p["high_f"] is not None:
            q["high_f"] = p["high_f"]
            if p["high_range"]:
                q["high_range_f"] = f"{p['high_range'][0]} to {p['high_range'][1]}"
        if p["max_gust_mph"] >= 25:
            q["max_gust_mph"] = p["max_gust_mph"]
        chance = p["pop"]["pct"] if p["pop"] else None
        if p["precip_in"] < 0.01 and (chance is None or chance < 15):
            q["precip"] = "dry, no rain or snow"
        else:
            if chance is not None:
                q["chance_of_precip_pct"] = chance
            q["precip_types"] = p["precip_types"] or p["ens_types"] or ["rain"]
            if p["precip_in"] >= 0.01:
                q["precip_in"], q["precip_when"] = p["precip_in"], p["precip_when"]
            if p["snow_in"] >= 0.5:
                q["snow_in"] = p["snow_in"]
        if p.get("thunder"):
            q["thunder_possible"] = True
        for k, v in p["events"].items():
            q.setdefault("other_chances_pct", {})[k] = v
        periods.append(q)
    return periods


def takeaways(summary):
    days = [p for p in summary if p["high_f"] is not None] or summary
    wet = [p["period"] for p in summary
           if p["precip_in"] >= 0.01 or (p["pop"] and p["pop"]["pct"] >= 40)]
    warm = max(days, key=lambda p: p["high_f"] if p["high_f"] is not None else p["low_f"])
    cold = min(summary, key=lambda p: p["low_f"])
    return {
        "warmest": f"{warm['period']} ({warm['high_f'] if warm['high_f'] is not None else warm['low_f']}F)",
        "coldest_low": f"{cold['period']} ({cold['low_f']}F)",
        "rain_or_snow_likely": ", ".join(wet) if wet else "none - dry the whole time, no umbrella needed",
    }


def rule_based_forecast(summary):
    lines = []
    for p in summary:
        temps = f"low {p['low_f']}F" if p["high_f"] is None else f"high {p['high_f']}F, low {p['low_f']}F"
        if p["high_range"]:
            temps += f" (high likely {p['high_range'][0]}-{p['high_range'][1]}F)"
        s = f"{p['period']}: {p['sky'].capitalize()}, {temps}."
        if p["pop"] and p["pop"]["pct"] >= 15:
            s += (f" {p['pop']['pct']}% chance of {' or '.join(p['ens_types'] or ['precipitation'])}"
                  f" (likely {p['pop']['lo']}-{p['pop']['hi']}%).")
        if p["precip_in"] >= 0.01:
            s += (f" {join_words(p['precip_types']).capitalize()} in the "
                  f"{join_words(p['precip_when'])}, about {p['precip_in']:.2f} in.")
            if p["snow_in"] >= 0.5:
                s += f" Around {p['snow_in']:.0f} in of snow possible."
        if p.get("thunder"):
            s += " A thunderstorm is possible."
        s += f" Wind {p['wind']}" + (f", gusts to {p['max_gust_mph']} mph." if p["max_gust_mph"] >= 25 else ".")
        lines.append(s)
    return "\n".join(lines)


# ---------------------------------------------------------------- nor'easter section
def odds_word(pct_value):
    if pct_value < 10:
        return "very unlikely"
    if pct_value < 30:
        return "a low chance"
    if pct_value < 60:
        return "possible"
    if pct_value < 85:
        return "likely"
    return "very likely"


def storm_bayes(storm, n):
    """Ensemble counts -> Bayesian probabilities (Jeffreys prior) with 80% ranges."""
    post = {k: bayes.beta_posterior(v, n) for k, v in storm["counts"].items()}
    storm["odds"] = {k: {"pct": round(100 * v["p"]), "lo": round(100 * v["lo"]),
                         "hi": round(100 * v["hi"]), "k": v["k"]} for k, v in post.items()}
    storm["by_day_pct"] = {name: round(100 * bayes.beta_posterior(k, n)["p"])
                           for name, k in storm["by_day"].items()}
    w = storm.get("if_it_happens")
    if w:
        for runs_key, pct_key in (("snow_6in_runs", "chance_6in_snow_pct"),
                                  ("snow_12in_runs", "chance_12in_snow_pct"),
                                  ("rain_1in_runs", "chance_1in_rain_pct"),
                                  ("ice_runs", "chance_ice_pct")):
            w[pct_key] = round(100 * bayes.beta_posterior(w.pop(runs_key), n)["p"])


def relevant_storm_facts(w):
    """Drop facts that don't apply (no snow, no ice, no bomb) so they aren't printed or
    picked up by the AI as if they were a threat."""
    w = dict(w)
    kinds = [name for name, present in (
        ("snow", w["snow_in_low_typical_high"][2] >= 0.5),
        ("rain", w["rain_in_low_typical_high"][2] >= 0.05),
        ("ice", w["ice_in_typical"] >= 0.05 or w["chance_ice_pct"] >= 10)) if present]
    w = {"precipitation_type": (join_words(kinds) + " only") if len(kinds) == 1 else
         join_words(kinds) if kinds else "little or none", **w}
    if w["snow_in_low_typical_high"][2] < 0.5:
        for k in ("snow_in_low_typical_high", "chance_6in_snow_pct", "chance_12in_snow_pct"):
            w.pop(k)
    if w["rain_in_low_typical_high"][2] < 0.05:
        w.pop("rain_in_low_typical_high")
        w.pop("chance_1in_rain_pct")
    if w["ice_in_typical"] < 0.05 and w["chance_ice_pct"] < 10:
        w.pop("ice_in_typical")
        w.pop("chance_ice_pct")
    if w["bomb_cyclone_pct_of_storm_runs"] == 0:
        w.pop("bomb_cyclone_pct_of_storm_runs")
    return w


def prep_checklist(w):
    """Rule-based preparation list from the storm runs (kept out of the LLM on purpose)."""
    snow = w.get("snow_in_low_typical_high", [0, 0, 0])[1]
    wind_you, coast = w["wind_at_you_mph_typical_high"][1], w["coastal_wind_mph_typical_high"][0]
    snow6, ice = w.get("chance_6in_snow_pct", 0), w.get("chance_ice_pct", 0)
    items = []
    if snow6 >= 15 or snow >= 6:
        items += ["Heavy snow possible: have shovels, ice melt and snow-blower fuel ready.",
                  "Plan to stay off the roads during the storm; fill the car's gas tank beforehand.",
                  "Keep furnace and dryer vents clear of drifting snow."]
    elif snow >= 1:
        items += ["Plowable snow possible: ice melt for steps and driveway, allow extra travel time."]
    if ice >= 15:
        items += ["Ice (freezing rain/sleet) possible: expect slick roads and falling branches."]
    if wind_you >= 25 or coast >= 40 or ice >= 15 or snow6 >= 15:
        items += ["Power outages possible: charge phones and power banks, check flashlights and batteries.",
                  "Bring in or tie down outdoor furniture, trash bins and decorations."]
    if w.get("rain_in_low_typical_high", [0, 0, 0])[1] >= 1.5:
        items += ["Heavy rain possible: clear storm drains and gutters; avoid flooded roads."]
    if coast >= 40:
        items += ["If you're near the coast: coastal flooding and beach erosion are possible at high tide."]
    items += ["Keep 3 days of water, food and any medicines at home.",
              "Check again in 6 hours (each new model run sharpens the odds) and watch for "
              "National Weather Service watches and warnings."]
    return items


def print_storm(ens, place, llm, run):
    storm, n = ens["storm"], ens["members"]
    storm_bayes(storm, n)
    print(f"=== Nor'easter outlook for {place} (GEFS {n}-run ensemble, {run:%Y-%m-%d %HZ}) ===")
    horizon = storm["horizon_h"]
    windows = [(f"Next {h} hours", key) for h, key in ((48, "48h"), (72, "72h")) if horizon >= h + 6]
    windows.append((f"Next {round(horizon)} hours" if horizon < 48 else f"Next {horizon / 24:.0f} days", "all"))
    for label, key in windows:
        o = storm["odds"][key]
        bar = "#" * round(o["pct"] / 5)
        print(f"  {label:<14}{o['pct']:>4}%  (80% range {o['lo']}-{o['hi']}%, {o['k']} of {n} runs)"
              f"  {bar:<20} {odds_word(o['pct'])}")
    print("  By period: " + "  ".join(f"{name} {v}%" for name, v in storm["by_day_pct"].items()))
    print("  (Bayesian: a run count of 0 never becomes a false 0%; Jeffreys prior.)\n")
    if storm["odds"]["all"]["pct"] < 10:
        print(f"No nor'easter expected: {storm['count']} of {n} model runs show one.\n")
        return
    w = relevant_storm_facts(storm["if_it_happens"])
    print(f"If it happens ({storm['count']} of {n} runs show one):")
    for key, value in w.items():
        label = key.replace("_", " ").replace("pct", "%").replace(" low typical high", " (low/typical/high)") \
                   .replace(" typical high", " (typical/high)")
        print(f"  {label:<38} {'-'.join(map(str, value)) if isinstance(value, list) else value}")
    print()
    if llm:
        days_away = (min(r["first"] for r in storm["runs"]) - datetime.now(UTC)).days
        facts = {"town": place, "days_until_earliest_start": days_away,
                 "model_runs_total": n, "model_runs_with_noreaster": storm["count"],
                 "odds_pct": {k: v["pct"] for k, v in storm["odds"].items()},
                 "odds_by_period_pct": storm["by_day_pct"], "if_it_happens": w}
        print(f"--- AI storm briefing ({llm}) ---\n", flush=True)
        wf_ai.narrate(llm, wf_ai.STORM_PROMPT, facts, "(no AI briefing)")
        print()
    print("How to prepare:")
    for item in prep_checklist(w):
        print(f"  - {item}")
    print()


# ---------------------------------------------------------------- status / update
def learning_status(db, station, mos):
    lines = []
    if not station:
        return ["Learning: off (no observation station found; use --station KXXX)"]
    if mos:
        i = mos.info
        lines.append(f"Neural network: trained on {i['samples']} verified forecasts at {station}; "
                     f"temperature error {i['mae_raw'][0]}F raw GFS -> {i['mae_nn'][0]}F"
                     + ("" if i["use"][0] else " (raw kept: no gain yet)"))
    else:
        n = len(learn.training_set(db, station)[0])
        lines.append(f"Neural network: learning ({n}/{learn.MIN_SAMPLES} verified forecasts) - "
                     "run --bootstrap once to train it now")
    clim = db.execute("SELECT COUNT(*) FROM clim WHERE station=?", (station,)).fetchone()[0]
    ver = db.execute("SELECT COUNT(*) FROM pops WHERE outcome IS NOT NULL").fetchone()[0]
    lines.append(f"Bayes: {'climatology prior from ' + station if clim else 'Jeffreys prior (no climatology yet)'}; "
                 f"calibration from {ver} verified probabilities")
    return lines


def print_status(db, station, mos):
    print("\n".join(learning_status(db, station, mos)))
    q = lambda sql, *a: db.execute(sql, a).fetchone()[0]
    print(f"Archive: {q('SELECT COUNT(*) FROM forecasts')} forecast points, "
          f"{q('SELECT COUNT(*) FROM obs WHERE station=?', station)} hourly observations, "
          f"{q('SELECT COUNT(*) FROM pops')} probabilities issued")
    if mos:
        i = mos.info
        for k, name in enumerate(("temperature", "dew point", "wind")):
            print(f"  {name:<12} MAE raw {i['mae_raw'][k]} -> NN {i['mae_nn'][k]}, "
                  f"80% band coverage {i['coverage80'][k]:.0%}, used: {i['use'][k]}")
    hist, _ = learn.pop_history(db)
    if hist:
        cal = bayes.Calibrator(hist)
        print("Reliability (forecast bin -> observed frequency, cases):")
        for b in range(10):
            h, c = cal.bins[b]
            if c:
                print(f"  {b * 10:>3}-{b * 10 + 9}%  ->  {100 * h / c:5.1f}%   ({int(c)})")


def update(args, db, station, tz):
    """Unattended 6-hourly job: observations, verification, a fresh GFS log, retraining."""
    now = datetime.now(UTC)
    if station:
        print(f"observations: {learn.refresh_obs(db, station, days=3, min_gap_minutes=0)} hours")
        print(f"verified probabilities: {learn.verify_pops(db, station)}")
    end = now + timedelta(days=7)
    run = find_latest_run(GFS, end, now, 3, probe_member="")
    hours = needed_hours(run, end, now, 3)
    files = download(GFS, run, [("", h) for h in hours], region_tile(args.lat, args.lon), f"GFS {run:%Y-%m-%d %HZ}")
    rows = point_timeline(GFS, run, hours, [files[("", h)] for h in hours], args.lat, args.lon, tz, 3)
    learn.log_rows(db, "gfs", run, rows)
    learn.maybe_retrain(db, station, tz, learn.MOS.load())
    print("update done")


# ---------------------------------------------------------------- main
def choose_mode():
    print("Choose a forecast:\n  1) In-depth next 24 hours  (hourly; HRRR + GFS + 31-run ensemble)\n"
          "  2) 3 days                  (day / night periods)\n"
          "  3) 7 days                  (daily, with nor'easter outlook)")
    pick = input("Enter 1, 2 or 3 [3]: ").strip()
    return {"1": "24h", "2": "3d"}.get(pick, "7d")


def main():
    ap = argparse.ArgumentParser(description="Local forecast: NOAA GRIB2 + neural network + Bayes + local AI")
    ap.add_argument("--range", choices=list(MODES), help="24h (in depth), 3d or 7d")
    ap.add_argument("--lat", type=float, default=DEFAULT_LAT)
    ap.add_argument("--lon", type=float, default=DEFAULT_LON)
    ap.add_argument("--place", default=DEFAULT_PLACE)
    ap.add_argument("--tz", default=DEFAULT_TZ)
    ap.add_argument("--station", help="observation station, e.g. KORH (default: nearest)")
    ap.add_argument("--llm", choices=["auto", "hailo", "ollama", "none"], default="auto",
                    help="hailo = AI HAT+ 2, ollama = CPU (default %(default)s)")
    ap.add_argument("--model", help="LLM model name (default: qwen2:1.5b on hailo, gemma4:e2b on ollama)")
    ap.add_argument("--no-ai", action="store_true", help="same as --llm none")
    ap.add_argument("--no-storm", "--no-ensemble", dest="no_storm", action="store_true",
                    help="skip the GEFS ensemble (much faster, no probabilities)")
    ap.add_argument("--no-hrrr", action="store_true", help="skip HRRR in the 24h forecast")
    ap.add_argument("--json", metavar="FILE", help="also save the forecast as JSON")
    ap.add_argument("--bootstrap", action="store_true", help="one-time: fetch history and train the network")
    ap.add_argument("--update", action="store_true", help="unattended: log, verify and retrain (for a timer)")
    ap.add_argument("--retrain", action="store_true", help="retrain the network now")
    ap.add_argument("--status", action="store_true", help="show what has been learned")
    args = ap.parse_args()

    tz = ZoneInfo(args.tz)
    db = learn.connect()
    station = None
    try:
        station = learn.find_station(db, args.lat, args.lon, args.station)
    except Exception as e:
        print(f"[No observation station found ({e}); learning is off. Use --station KXXX]")
    mos = learn.MOS.load()
    if mos and mos.info.get("station") != station:
        mos = None                                   # trained for another location

    if args.status:
        return print_status(db, station, mos)
    if args.bootstrap:
        if not station:
            sys.exit("Bootstrap needs an observation station (use --station KXXX)")
        learn.bootstrap(db, station, args.lat, args.lon, tz)
        return
    if args.update:
        return update(args, db, station, tz)
    if args.retrain:
        learn.train_mos(db, station, tz)
        return

    mode = args.range or (choose_mode() if sys.stdin.isatty() else "7d")
    cfg = MODES[mode]
    llm = wf_ai.choose_llm("none" if args.no_ai else args.llm, args.model)
    now_utc = datetime.now(UTC)
    now_local = now_utc.astimezone(tz)
    periods = cfg["periods"](now_local)
    end_utc = periods[-1][2].astimezone(UTC)
    t0 = time.time()

    if station:
        try:
            learn.refresh_obs(db, station)
            learn.verify_pops(db, station)
            mos = learn.maybe_retrain(db, station, tz, mos)
        except Exception as e:
            print(f"[Observations unavailable right now: {e}]")

    # 1. GFS: detailed deterministic forecast, corrected by the neural network
    step = cfg["gfs_step"]
    print("Finding latest NOAA GFS run ...", flush=True)
    run = find_latest_run(GFS, end_utc, now_utc, step, probe_member="")
    hours = needed_hours(run, end_utc, now_utc, step)
    tile = region_tile(args.lat, args.lon)
    files = download(GFS, run, [("", h) for h in hours], tile, f"GFS {run:%Y-%m-%d %HZ}")
    rows = point_timeline(GFS, run, hours, [files[("", h)] for h in hours], args.lat, args.lon, tz, step)
    learn.log_rows(db, "gfs", run, rows)
    learn.apply_mos(mos, rows, run, tz)

    # 2. HRRR (24h only): 3 km storm-scale detail
    hrows, hrun, hf, e_files = [], None, {}, {}
    s_, n_, w_, e_ = HRRR_DOMAIN
    if cfg["hrrr"] and not args.no_hrrr and s_ <= args.lat <= n_ and w_ <= args.lon <= e_:
        try:
            print("Finding latest NOAA HRRR run ...", flush=True)
            hrun = find_latest_run(HRRR, end_utc, now_utc, 1, probe_member="")
            hh = needed_hours(hrun, end_utc, now_utc, 1)
            hf = download(HRRR, hrun, [("", h) for h in hh], region_tile(args.lat, args.lon, size=2),
                          f"HRRR {hrun:%Y-%m-%d %HZ}")
            hrows = point_timeline(HRRR, hrun, hh, [hf[("", h)] for h in hh], args.lat, args.lon, tz, 1)
            learn.log_rows(db, "hrrr", hrun, hrows)
        except RuntimeError as e:
            print(f"[HRRR skipped: {e}]")
            hrows, hrun = [], None

    # 3. GEFS: probabilities and nor'easter check
    ens, ens_run = None, None
    if not args.no_storm:
        check_storm = (USER_REGION[0] <= args.lat <= USER_REGION[1]
                       and USER_REGION[2] <= args.lon <= USER_REGION[3])
        estep = cfg["gefs_step"]
        try:
            print("Finding latest NOAA GEFS ensemble run ...", flush=True)
            ens_run = find_latest_run(GEFS, end_utc, now_utc, estep)
            e_hours = [h for h in needed_hours(ens_run, end_utc, now_utc, estep)
                       if ens_run + timedelta(hours=h) > now_utc]
            e_tile = NOREASTER_TILE if check_storm else region_tile(args.lat, args.lon)
            jobs = [(m, h) for m in GEFS_MEMBERS for h in e_hours]
            e_files = download(GEFS, ens_run, jobs, e_tile, f"GEFS {ens_run:%Y-%m-%d %HZ}")
            ens = analyze_ensemble(ens_run, e_hours,
                                   {m: [e_files[(m, h)] for h in e_hours] for m in GEFS_MEMBERS},
                                   args.lat, args.lon, tz, periods, now_utc, check_storm, estep)
            learn.log_ensemble(db, ens_run, ens["member_steps"])
        except RuntimeError as e:
            print(f"[Ensemble skipped: {e}]")
            ens = None

    # 4. Bayesian layer
    summary = summarise(rows, periods)
    ctx = Context(db, station, ens, hrows, mos, tz, mode)
    enrich(summary, ctx)
    hours_view = hourly_detail(rows, ctx, now_local, cfg["gefs_step"]) if mode == "24h" else None
    if ens_run and ctx.pop_log:
        learn.log_pops(db, ens_run, ctx.pop_log)
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.0f}s\n")

    # 5. Output
    print(f"=== {cfg['label'].capitalize()} forecast for {args.place}  ({args.lat:.3f}, {args.lon:.3f}) ===")
    print(f"Issued {now_local:%a %b %d %I:%M %p %Z} from GFS {run:%Y-%m-%d %HZ}"
          + (f" + HRRR {hrun:%Y-%m-%d %HZ}" if hrun else "")
          + (f" + GEFS {ens_run:%Y-%m-%d %HZ} ({ens['members']} runs)" if ens else ""))
    for line in learning_status(db, station, mos):
        print(line)
    if hrows and ctx.hrrr_n:
        print(f"BMA: HRRR weight {ctx.hrrr_w:.2f} learned from {ctx.hrrr_n} verified hours")
    print("Chance = Bayesian probability of at least 0.01 in of precipitation, with its 80% range\n")

    if mode == "24h":
        print_hourly_table(hours_view)
        print()
    print_period_table(summary)
    print()

    facts_common = {"town": args.place, "horizon_hours": round((end_utc - now_utc).total_seconds() / 3600)}
    if mode == "24h":
        agree = model_agreement(hours_view)
        conf = confidence(summary)
        if agree:
            print(f"Model agreement: {agree}.")
        print(f"Confidence: {conf}\n")
        facts = dict(facts_common, blocks=period_facts(summary), takeaways=takeaways(summary),
                     confidence=conf, model_agreement=agree or "HRRR not available")
        for b, p in zip(facts["blocks"], summary):
            b["time_range"] = f"{clock(p['start'])} to {clock(p['end'])}"
        print(f"--- Forecast discussion ({llm or 'rule-based'}) ---\n", flush=True)
        text = wf_ai.narrate(llm, wf_ai.DETAIL_PROMPT, facts, rule_based_forecast(summary))
    else:
        facts = dict(facts_common, periods=period_facts(summary), takeaways=takeaways(summary))
        print(f"--- Forecast ({llm or 'rule-based'}) ---\n", flush=True)
        text = wf_ai.narrate(llm, wf_ai.FORECAST_PROMPT, facts, rule_based_forecast(summary))
    print()

    if ens and "storm" in ens:
        print_storm(ens, args.place, llm, ens_run)

    if args.json:
        clean = lambda p: {k: v for k, v in p.items() if k not in ("start", "end")}
        got = lambda d: [sum(v is not None for v in d.values()), len(d)]
        verified = db.execute("SELECT COUNT(*) FROM pops WHERE outcome IS NOT NULL").fetchone()[0]
        clim = station and db.execute("SELECT COUNT(*) FROM clim WHERE station=?", (station,)).fetchone()[0]
        if mos:
            network = {"trained": True, **{k: mos.info.get(k) for k in
                                          ("samples", "mae_raw", "mae_nn", "coverage80", "use", "trained")}}
        else:
            network = {"trained": False, "needed": learn.MIN_SAMPLES,
                       "samples": len(learn.training_set(db, station)[0]) if station else 0}
        meta = {"issued": now_local.isoformat(), "place": args.place, "lat": args.lat, "lon": args.lon,
                "tz": args.tz, "station": station,
                "runs": {"gfs": f"{run:%Y-%m-%d %HZ}", "hrrr": hrun and f"{hrun:%Y-%m-%d %HZ}",
                         "gefs": ens_run and f"{ens_run:%Y-%m-%d %HZ}", "members": ens["members"] if ens else 0},
                "files": {"gfs": got(files), "hrrr": got(hf), "gefs": got(e_files)},
                "seconds": round(elapsed),
                "agreement": model_agreement_stats(hours_view),
                "confidence": confidence(summary),
                "network": network,
                "bayes": {"prior": "climatology" if clim else "jeffreys", "verified": verified,
                          "hrrr_weight": round(ctx.hrrr_w, 2), "hrrr_weight_from": ctx.hrrr_n},
                "ai": dict(wf_ai.LAST, backend=str(llm) if llm else None)}
        hourly_out = [dict({k: v for k, v in d.items() if k != "hrrr"},
                           hrrr_temp_f=d["hrrr"]["temp_f"] if d.get("hrrr") else None)
                      for d in hours_view or []]
        out = {"mode": mode, "meta": meta, "summary": [clean(p) for p in summary], "text": text,
               "hourly": hourly_out,
               "ensemble": {k: v for k, v in (ens or {}).items() if k != "member_steps"}}
        tmp = Path(args.json).with_suffix(".tmp")       # write then swap, so the HUD never reads half a file
        tmp.write_text(json.dumps(out, indent=2, default=to_json))
        tmp.replace(args.json)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, KeyError) as e:
        sys.exit(f"Error: {e}")
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
