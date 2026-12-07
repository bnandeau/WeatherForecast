"""
wf_learn.py - local learning: forecast archive, station observations, climatology and the
neural network that corrects the GFS for your exact location.

Everything is kept in one SQLite file (wf_data.sqlite) next to the script:
  forecasts  raw point forecasts from every run (GFS, HRRR, GEFS mean/spread)
  obs        hourly observations from the nearest ASOS station (Iowa Environmental Mesonet)
  pops       every precipitation probability issued, later marked right or wrong
  clim       how often measurable precipitation falls here, by month and window length

The neural network (MOSNet) is "model output statistics" done with a small multilayer
perceptron: it learns how the GFS at your grid point differs from what your station
actually measures (temperature, dew point, wind), and how large that error usually is for
the hour, season, lead time and weather situation. It outputs a correction AND an error
size (a Gaussian mean and standard deviation, trained by negative log-likelihood), which
the Bayesian layer uses as the width of its temperature distributions.

It is pure numpy and trains in seconds on a Pi 5 CPU. It is only switched on for a
variable after it beats the raw GFS on held-out, more recent forecasts.
"""

import csv
import io
import json
import math
import shutil
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from wf_grib import CACHE_DIR, HTTP, download, region_tile
from wf_models import GFS, MS_TO_MPH, point_timeline

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "wf_data.sqlite"
NET_PATH = HERE / "wf_mosnet.npz"
IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
UTC = timezone.utc
KT_TO_MPH = 1.15078
MIN_SAMPLES = 150                 # don't train the network on less than this
CLIM_WINDOWS = (1, 3, 6, 12, 24)  # hours
PRIOR_STRENGTH = 4.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
  model TEXT, run TEXT, member TEXT, valid TEXT, lead REAL, step REAL,
  t2 REAL, td REAL, wind REAL, u REAL, v REAL, gust REAL, cloud REAL, precip REAL,
  PRIMARY KEY (model, run, member, valid));
CREATE TABLE IF NOT EXISTS obs (
  station TEXT, time TEXT, tmpf REAL, dwpf REAL, wind REAL, gust REAL, precip REAL,
  PRIMARY KEY (station, time));
CREATE TABLE IF NOT EXISTS pops (
  run TEXT, start TEXT, "end" TEXT, p REAL, hrrr_wet INTEGER, outcome INTEGER,
  PRIMARY KEY (run, start, "end"));
CREATE TABLE IF NOT EXISTS clim (
  station TEXT, month INTEGER, hours INTEGER, freq REAL, n INTEGER,
  PRIMARY KEY (station, month, hours));
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def iso(t):
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")


def parse_iso(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)


def connect(path=DB_PATH):
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def meta_get(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def meta_set(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, str(value)))
    db.commit()


# ---------------------------------------------------------------- station + observations
def find_station(db, lat, lon, override=None):
    """Nearest NWS observation station (e.g. KORH) via api.weather.gov, cached."""
    if override:
        return override.upper()
    key = f"station:{lat:.3f},{lon:.3f}"
    if cached := meta_get(db, key):
        return cached
    headers = {"Accept": "application/geo+json"}
    r = HTTP.get(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}", headers=headers, timeout=20)
    r.raise_for_status()
    url = r.json()["properties"]["observationStations"]
    feats = HTTP.get(url, headers=headers, timeout=20).json()["features"]
    sid = feats[0]["properties"]["stationIdentifier"]
    meta_set(db, key, sid)
    return sid


def iem_id(station):
    return station[1:] if len(station) == 4 and station[0] == "K" else station


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fetch_iem(station, start, end, fields):
    """Raw ASOS/METAR reports from the Iowa Environmental Mesonet: [(time, {field: value})]."""
    params = [("station", iem_id(station))] + [("data", f) for f in fields] + [
        ("sts", start.strftime("%Y-%m-%dT%H:%MZ")), ("ets", end.strftime("%Y-%m-%dT%H:%MZ")),
        ("tz", "UTC"), ("format", "onlycomma"), ("latlon", "no"), ("elev", "no"),
        ("missing", "M"), ("trace", "0.0001"), ("direct", "no")]
    for attempt in range(3):
        try:
            r = HTTP.get(IEM_ASOS, params=params, timeout=180)
            if r.status_code == 200:
                break
            err = f"HTTP {r.status_code}"
        except Exception as e:                       # network hiccup: retry
            err = str(e)
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"observation download failed: {err}")
    out = []
    for row in csv.DictReader(io.StringIO(r.text)):
        try:
            t = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        except (KeyError, ValueError):
            continue
        out.append((t, {f: _num(row.get(f)) for f in fields}))
    return out


def hourly(reports):
    """METAR reports -> hourly values on the hour.
    Temperature/wind: the report closest to the top of the hour.
    Precipitation: p01i resets at the routine report (~:51-:56), so each report belongs to
    the hour ending at the next top of the hour; the largest p01i in that hour is its total.
    A report without a precipitation group counts as dry."""
    best, precip = {}, {}
    for t, v in reports:
        hr = (t + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
        off = abs((t - hr).total_seconds())
        slot = best.setdefault(hr, {})
        for f, x in v.items():                       # each field from the closest report that has it,
            if f == "p01i" or x is None:             # so a report missing temperature can't blank it
                continue
            if f not in slot or off < slot[f][0]:
                slot[f] = (off, x)
        if "p01i" in v:
            end = t.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1 if t.minute <= 58 else 2)
            precip[end] = max(precip.get(end, 0.0), v["p01i"] or 0.0)
    return [(h, {f: x for f, (_, x) in best.get(h, {}).items()}, precip.get(h))
            for h in sorted(set(best) | set(precip))]


def store_obs(db, station, rows):
    def mph(x):
        return None if x is None else x * KT_TO_MPH
    db.executemany(
        "INSERT OR REPLACE INTO obs VALUES (?,?,?,?,?,?,?)",
        [(station, iso(h), v.get("tmpf"), v.get("dwpf"), mph(v.get("sknt")), mph(v.get("gust")), p)
         for h, v, p in rows])
    db.commit()


def refresh_obs(db, station, days=3, min_gap_minutes=30):
    """Pull the last few days of observations (at most every 30 minutes)."""
    last = meta_get(db, f"obs_refresh:{station}")
    now = datetime.now(UTC)
    if last and now - parse_iso(last) < timedelta(minutes=min_gap_minutes):
        return 0
    reports = fetch_iem(station, now - timedelta(days=days), now + timedelta(hours=1),
                        ["tmpf", "dwpf", "sknt", "gust", "p01i"])
    rows = hourly(reports)
    store_obs(db, station, rows)
    meta_set(db, f"obs_refresh:{station}", iso(now))
    return len(rows)


# ---------------------------------------------------------------- climatology (Bayesian prior)
def build_climatology(db, station, years=10):
    """Fraction of 1/3/6/12/24-hour windows with >= 0.01 in of precipitation, by month."""
    if db.execute("SELECT COUNT(*) FROM clim WHERE station=?", (station,)).fetchone()[0]:
        return False
    now = datetime.now(UTC)
    precip = {}
    for y in range(years, 0, -1):
        start = now - timedelta(days=365 * y)
        end = start + timedelta(days=365)
        print(f"  climatology: year {years - y + 1}/{years} ...", flush=True)
        try:
            for h, _, p in hourly(fetch_iem(station, start, end, ["p01i"])):
                if p is not None:
                    precip[h] = p
        except RuntimeError as e:
            print(f"  [skipped one year: {e}]")
    if len(precip) < 24 * 200:
        print("  [not enough precipitation history for a climatology]")
        return False
    hours = sorted(precip)
    t0, n = hours[0], int((hours[-1] - hours[0]).total_seconds() // 3600) + 1
    arr = np.full(n, np.nan)
    for h in hours:
        arr[int((h - t0).total_seconds() // 3600)] = precip[h]
    ok = np.isfinite(arr)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, arr, 0.0))])
    cv = np.concatenate([[0], np.cumsum(ok)])
    base = np.datetime64(t0.replace(tzinfo=None), "h") + np.arange(n)
    months = base.astype("datetime64[M]").astype(int) % 12 + 1
    rows = []
    for length in CLIM_WINDOWS:
        sums, cnt = cs[length:] - cs[:-length], cv[length:] - cv[:-length]
        good = cnt >= 0.8 * length
        wet = sums >= 0.01
        m = months[: len(sums)]
        for month in range(1, 13):
            sel = good & (m == month)
            if sel.sum() > 50:
                rows.append((station, month, length, float(wet[sel].mean()), int(sel.sum())))
    db.executemany("INSERT OR REPLACE INTO clim VALUES (?,?,?,?,?)", rows)
    db.commit()
    return True


def clim_prior(db, station, month, hours):
    """(prior_p, prior_n) for a window of `hours` starting in `month`, or None."""
    if not station:
        return None
    length = next((L for L in CLIM_WINDOWS if L >= hours), CLIM_WINDOWS[-1])
    row = db.execute("SELECT freq FROM clim WHERE station=? AND month=? AND hours=?",
                     (station, month, length)).fetchone()
    return (row[0], PRIOR_STRENGTH) if row else None


# ---------------------------------------------------------------- forecast archive
def log_rows(db, model, run, rows, member=""):
    """Store raw (uncorrected) point forecasts so they can be verified later."""
    def g(r, k):
        return r.get("raw_" + k, r[k])
    db.executemany(
        "INSERT OR REPLACE INTO forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(model, iso(run), member, iso(r["time"]), r["lead"], r["step"],
          g(r, "temp_f"), g(r, "dew_f"), g(r, "wind_mph"), r["u"] * MS_TO_MPH, r["v"] * MS_TO_MPH,
          r["gust_mph"], r["cloud_pct"], r["precip_in"]) for r in rows])
    db.commit()


def log_ensemble(db, run, members):
    """Ensemble mean and spread of temperature / wind / precip at each step."""
    by_time = {}
    for steps in members.values():
        for s in steps:
            by_time.setdefault(s["time"], []).append(s)
    rows = []
    for t, ss in by_time.items():
        temp = np.array([s["temp_f"] for s in ss])
        wind = np.array([s["wind_mph"] for s in ss])
        pr = np.array([s["precip_in"] for s in ss])
        for member, f in (("mean", np.mean), ("sd", np.std)):
            rows.append(("gefs", iso(run), member, iso(t), ss[0]["lead"], None,
                         float(f(temp)), None, float(f(wind)), None, None, None, None, float(f(pr))))
    db.executemany("INSERT OR REPLACE INTO forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    db.commit()


def log_pops(db, run, items):
    """items: [(start, end, posterior p, hrrr_wet or None)]."""
    db.executemany(
        'INSERT OR REPLACE INTO pops (run, start, "end", p, hrrr_wet, outcome) VALUES (?,?,?,?,?,NULL)',
        [(iso(run), iso(s), iso(e), p, None if h is None else int(h)) for s, e, p, h in items])
    db.commit()


def verify_pops(db, station):
    """Mark issued probabilities right or wrong once the station has measured the window."""
    if not station:
        return 0
    cutoff = iso(datetime.now(UTC) - timedelta(hours=1))
    todo = db.execute('SELECT run, start, "end" FROM pops WHERE outcome IS NULL AND "end" < ?',
                      (cutoff,)).fetchall()
    done = 0
    for run, start, end in todo:
        hours = (parse_iso(end) - parse_iso(start)).total_seconds() / 3600
        got = db.execute("SELECT COUNT(precip), SUM(precip) FROM obs WHERE station=? AND time>? AND time<=?",
                         (station, start, end)).fetchone()
        if got[0] >= 0.8 * hours:
            db.execute('UPDATE pops SET outcome=? WHERE run=? AND start=? AND "end"=?',
                       (int((got[1] or 0) >= 0.01), run, start, end))
            done += 1
        elif parse_iso(end) < datetime.now(UTC) - timedelta(days=10):
            db.execute('DELETE FROM pops WHERE run=? AND start=? AND "end"=?', (run, start, end))
    db.commit()
    return done


def pop_history(db):
    rows = db.execute("SELECT p, hrrr_wet, outcome FROM pops WHERE outcome IS NOT NULL").fetchall()
    return [(p, o) for p, _, o in rows], [(h, o) for _, h, o in rows if h is not None]


def hrrr_pairs(db, station, mos, tz):
    """(observed, gfs_corrected, gfs_sigma, hrrr) temperature pairs for the BMA weight."""
    if not station:
        return []
    q = """SELECT g.run, g.valid, g.lead, g.step, g.t2, g.td, g.wind, g.u, g.v, g.gust, g.cloud,
                  g.precip, h.t2, o.tmpf
           FROM forecasts g
           JOIN forecasts h ON h.model='hrrr' AND h.member='' AND h.valid=g.valid AND h.run=g.run
           JOIN obs o ON o.station=? AND o.time=g.valid
           WHERE g.model='gfs' AND g.member='' AND o.tmpf IS NOT NULL AND g.lead<=48"""
    rows = db.execute(q, (station,)).fetchall()
    if not rows:
        return []
    recs = [dict(zip(REC_KEYS, r[:12])) for r in rows]
    if mos:
        mu, sd = mos.predict(recs, tz)
        centers, sigmas = [r["t2"] + m[0] for r, m in zip(recs, mu)], sd[:, 0]
    else:
        resid = np.array([r[13] - r[4] for r in rows])
        centers, sigmas = [r["t2"] for r in recs], np.full(len(recs), max(resid.std(), 1.0))
    return [(r[13], c, s, r[12]) for r, c, s in zip(rows, centers, sigmas)]


# ---------------------------------------------------------------- neural network (MOS)
REC_KEYS = ["run", "valid", "lead", "step", "t2", "td", "wind", "u", "v", "gust", "cloud", "precip"]
FEATURES = ["temp", "dew", "wind", "u", "v", "gust", "cloud", "precip_rate",
            "sin_hour", "cos_hour", "sin_doy", "cos_doy", "lead"]
TARGETS = ["temp_f", "dew_f", "wind_mph"]


def feature_matrix(recs, tz):
    X = []
    for r in recs:
        t = r["valid"] if isinstance(r["valid"], datetime) else parse_iso(r["valid"])
        loc = t.astimezone(tz)
        h = loc.hour + loc.minute / 60
        d = loc.timetuple().tm_yday
        X.append([r["t2"], r["td"], r["wind"], r["u"], r["v"], r["gust"] or 0.0,
                  (r["cloud"] or 0.0) / 100, (r["precip"] or 0.0) / max(r["step"] or 1, 1),
                  math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24),
                  math.sin(2 * math.pi * d / 365.25), math.cos(2 * math.pi * d / 365.25),
                  (r["lead"] or 0) / 168])
    return np.asarray(X, float)


class MOSNet:
    """13 -> 24 -> 24 -> (3 means, 3 log-std) multilayer perceptron, tanh, Gaussian NLL."""

    LS_MIN, LS_MAX = -4.0, 3.0

    def __init__(self, n_in, n_out, hidden=24, seed=0):
        rng = np.random.default_rng(seed)
        self.n_out = n_out
        self.p = {"W1": rng.normal(0, 1 / math.sqrt(n_in), (n_in, hidden)), "b1": np.zeros(hidden),
                  "W2": rng.normal(0, 1 / math.sqrt(hidden), (hidden, hidden)), "b2": np.zeros(hidden),
                  "W3": rng.normal(0, 0.1 / math.sqrt(hidden), (hidden, 2 * n_out)),
                  "b3": np.zeros(2 * n_out)}

    def forward(self, X):
        p = self.p
        h1 = np.tanh(X @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        out = h2 @ p["W3"] + p["b3"]
        mu, raw_ls = out[:, :self.n_out], out[:, self.n_out:]
        return mu, np.clip(raw_ls, self.LS_MIN, self.LS_MAX), (X, h1, h2, raw_ls)

    def loss_and_grads(self, X, Y, l2=1e-4):
        p = self.p
        mu, ls, (X, h1, h2, raw_ls) = self.forward(X)
        inv = np.exp(-2 * ls)
        r = Y - mu
        n = Y.size
        loss = float(np.mean(0.5 * r ** 2 * inv + ls)) + 0.5 * l2 * sum(
            np.sum(p[k] ** 2) for k in ("W1", "W2", "W3"))
        d_mu = -r * inv / n
        d_ls = (1 - r ** 2 * inv) / n
        d_ls *= (raw_ls > self.LS_MIN) & (raw_ls < self.LS_MAX)
        d_out = np.concatenate([d_mu, d_ls], axis=1)
        g = {"W3": h2.T @ d_out + l2 * p["W3"], "b3": d_out.sum(0)}
        d_h2 = d_out @ p["W3"].T * (1 - h2 ** 2)
        g["W2"], g["b2"] = h1.T @ d_h2 + l2 * p["W2"], d_h2.sum(0)
        d_h1 = d_h2 @ p["W2"].T * (1 - h1 ** 2)
        g["W1"], g["b1"] = X.T @ d_h1 + l2 * p["W1"], d_h1.sum(0)
        return loss, g

    def nll(self, X, Y):
        mu, ls, _ = self.forward(X)
        return float(np.mean(0.5 * (Y - mu) ** 2 * np.exp(-2 * ls) + ls))

    def train(self, X, Y, Xv, Yv, epochs=600, batch=64, lr=3e-3, patience=40, seed=1):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        best, best_p, wait, t = math.inf, None, 0, 0
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for i in range(0, len(X), batch):
                idx = order[i:i + batch]
                _, g = self.loss_and_grads(X[idx], Y[idx])
                t += 1
                for k in self.p:                               # Adam
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    self.p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            val = self.nll(Xv, Yv)
            if val < best - 1e-4:
                best, best_p, wait = val, {k: v.copy() for k, v in self.p.items()}, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_p:
            self.p = best_p
        return best


class MOS:
    """Trained network + scalers + per-variable 'is it better than raw GFS' flags."""

    def __init__(self, net, x_mean, x_std, y_mean, y_std, use, raw_sd, info):
        self.net, self.x_mean, self.x_std = net, x_mean, x_std
        self.y_mean, self.y_std, self.use, self.raw_sd, self.info = y_mean, y_std, use, raw_sd, info

    def predict(self, recs, tz):
        """-> (corrections [n,3], sigmas [n,3]) in F / F / mph."""
        X = (feature_matrix(recs, tz) - self.x_mean) / self.x_std
        mu, ls, _ = self.net.forward(X)
        corr = mu * self.y_std + self.y_mean
        sd = np.exp(ls) * self.y_std
        corr = np.where(self.use, corr, 0.0)
        sd = np.where(self.use, sd, self.raw_sd)
        return corr, sd

    def save(self, path=NET_PATH):
        np.savez(path, x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean, y_std=self.y_std,
                 use=self.use, raw_sd=self.raw_sd, info=json.dumps(self.info),
                 **{"p_" + k: v for k, v in self.net.p.items()})

    @classmethod
    def load(cls, path=NET_PATH):
        if not Path(path).exists():
            return None
        z = np.load(path, allow_pickle=False)
        net = MOSNet(len(FEATURES), len(TARGETS))
        net.p = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
        return cls(net, z["x_mean"], z["x_std"], z["y_mean"], z["y_std"], z["use"], z["raw_sd"],
                   json.loads(str(z["info"])))


def training_set(db, station, limit=60000):
    q = """SELECT f.run, f.valid, f.lead, f.step, f.t2, f.td, f.wind, f.u, f.v, f.gust, f.cloud,
                  f.precip, o.tmpf, o.dwpf, o.wind
           FROM forecasts f JOIN obs o ON o.station=? AND o.time=f.valid
           WHERE f.model='gfs' AND f.member='' AND o.tmpf IS NOT NULL AND o.dwpf IS NOT NULL
                 AND o.wind IS NOT NULL
           ORDER BY f.run DESC LIMIT ?"""
    rows = db.execute(q, (station, limit)).fetchall()[::-1]          # oldest first
    recs = [dict(zip(REC_KEYS, r[:12])) for r in rows]
    Y = np.array([[r[12] - r[4], r[13] - r[5], r[14] - r[6]] for r in rows], float)
    return recs, Y


def train_mos(db, station, tz, verbose=True):
    recs, Y = training_set(db, station)
    if len(recs) < MIN_SAMPLES:
        if verbose:
            print(f"  neural network: {len(recs)}/{MIN_SAMPLES} verified forecasts, not trained yet")
        return None
    X = feature_matrix(recs, tz)
    runs = sorted({r["run"] for r in recs})
    cut = runs[int(len(runs) * 0.8)] if len(runs) >= 5 else None   # newest 20% of runs held out
    val = np.array([r["run"] >= cut for r in recs]) if cut else np.arange(len(recs)) % 5 == 0
    x_mean, x_std = X[~val].mean(0), X[~val].std(0) + 1e-6
    y_mean, y_std = Y[~val].mean(0), Y[~val].std(0) + 1e-6
    Xs, Ys = (X - x_mean) / x_std, (Y - y_mean) / y_std
    net = MOSNet(X.shape[1], Y.shape[1])
    net.train(Xs[~val], Ys[~val], Xs[val], Ys[val])
    mu, ls, _ = net.forward(Xs[val])
    corr, sd = mu * y_std + y_mean, np.exp(ls) * y_std
    mae_raw = np.abs(Y[val]).mean(0)
    mae_nn = np.abs(Y[val] - corr).mean(0)
    cover = (np.abs(Y[val] - corr) <= 1.2816 * sd).mean(0)          # should be ~0.80
    use = mae_nn < mae_raw
    raw_sd = np.sqrt((Y ** 2).mean(0))
    info = {"trained": iso(datetime.now(UTC)), "samples": len(recs), "station": station,
            "mae_raw": mae_raw.round(2).tolist(), "mae_nn": mae_nn.round(2).tolist(),
            "coverage80": cover.round(2).tolist(), "use": use.tolist()}
    mos = MOS(net, x_mean, x_std, y_mean, y_std, use, raw_sd, info)
    mos.save()
    if verbose:
        print(f"  neural network trained on {len(recs)} verified forecasts (station {station})")
        for i, name in enumerate(("temperature F", "dew point F", "wind mph")):
            print(f"    {name:<14} error raw GFS {mae_raw[i]:.2f} -> network {mae_nn[i]:.2f}"
                  f"  80% band covers {cover[i]:.0%}  {'USED' if use[i] else 'not used (no gain)'}")
    return mos


def maybe_retrain(db, station, tz, mos, force=False):
    """Retrain when 10% more verified data exists, weekly, or on request."""
    if not station:
        return mos
    n = len(training_set(db, station)[0])
    if n < MIN_SAMPLES:
        return mos
    stale = mos is None or force or n >= 1.1 * mos.info["samples"] or \
        datetime.now(UTC) - parse_iso(mos.info["trained"]) > timedelta(days=7)
    return train_mos(db, station, tz) or mos if stale else mos


def apply_mos(mos, rows, run, tz):
    """Correct deterministic rows in place; adds temp_sd / dew_sd / wind_sd."""
    if not rows:
        return
    for r in rows:
        for k in ("temp_f", "dew_f", "wind_mph"):
            r["raw_" + k] = r[k]
    if mos is None:
        return
    recs = [{"run": iso(run), "valid": r["time"], "lead": r["lead"], "step": r["step"],
             "t2": r["temp_f"], "td": r["dew_f"], "wind": r["wind_mph"], "u": r["u"] * MS_TO_MPH,
             "v": r["v"] * MS_TO_MPH, "gust": r["gust_mph"], "cloud": r["cloud_pct"],
             "precip": r["precip_in"]} for r in rows]
    corr, sd = mos.predict(recs, tz)
    for r, c, s in zip(rows, corr, sd):
        r["temp_f"] += c[0]
        r["tmax_f"] += c[0]
        r["tmin_f"] += c[0]
        r["dew_f"] = min(r["dew_f"] + c[1], r["temp_f"])
        if r["raw_wind_mph"] > 0.1:
            scale = max(r["wind_mph"] + c[2], 0.0) / r["raw_wind_mph"]
            r["wind_mph"] *= scale
        r["temp_sd"], r["dew_sd"], r["wind_sd"] = float(s[0]), float(s[1]), float(s[2])


# ---------------------------------------------------------------- bootstrap
def bootstrap(db, station, lat, lon, tz, days=8, years=10):
    """One-time start-up: past observations, a 10-year precipitation climatology, and the
    last ~8 days of archived GFS runs on NOMADS, so the network can train immediately."""
    now = datetime.now(UTC)
    print(f"Bootstrapping learning data for station {station} ...")
    print("  recent observations ...", flush=True)
    store_obs(db, station, hourly(fetch_iem(station, now - timedelta(days=days + 2),
                                            now + timedelta(hours=1),
                                            ["tmpf", "dwpf", "sknt", "gust", "p01i"])))
    build_climatology(db, station, years)
    tile = region_tile(lat, lon)
    boot_dir = CACHE_DIR / "bootstrap"
    for d in range(days, 0, -1):
        for cycle in (0, 12):
            run = (now - timedelta(days=d)).replace(hour=cycle, minute=0, second=0, microsecond=0)
            age = (now - run).total_seconds() / 3600 - 2
            if age < 6 or db.execute("SELECT 1 FROM forecasts WHERE model='gfs' AND run=? LIMIT 1",
                                     (iso(run),)).fetchone():
                continue
            hours = list(range(3, int(min(120, age)) // 3 * 3 + 1, 3))
            files = download(GFS, run, [("", h) for h in hours], tile, f"archive GFS {run:%m-%d %HZ}",
                             cache_dir=boot_dir, prune=False, allow_missing=True)
            have = [h for h in hours if files[("", h)]]
            if have:
                rows = point_timeline(GFS, run, have, [files[("", h)] for h in have], lat, lon, tz, 3)
                log_rows(db, "gfs", run, rows)
            shutil.rmtree(boot_dir, ignore_errors=True)
    meta_set(db, "bootstrapped", iso(now))
    return train_mos(db, station, tz)
