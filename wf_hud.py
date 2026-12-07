"""WeatherForcast HUD: a full-screen dashboard for a screen on the Pi (or any browser).

Serves the hud/ page and the latest forecast JSON, and re-runs the 24-hour forecast on a
schedule so the screen stays current. Uses only the Python standard library.

    python wf_hud.py                        # refresh every 60 min, serve http://127.0.0.1:8080
    python wf_hud.py --no-refresh --data forecast.json --open   # desktop test with an existing file
    python wf_hud.py --host 0.0.0.0         # also reachable from other devices on your network
    python wf_hud.py --night 22:00-07:00    # dim between set hours (default: sunset to sunrise)

On the Pi, open it full screen with:
    chromium --kiosk --noerrdialogs --disable-infobars http://127.0.0.1:8080
"""

import argparse
import json
import math
import shlex
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime, timedelta, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE_DIR = HERE / "hud"
STATE = {"refreshing": False, "last_ok": None, "last_error": None, "next": None, "night": False,
         "night_mode": "off"}
DEFAULT_LATLON = (42.2626, -71.8023)            # Worcester, MA: used until a forecast names the place


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def refresh_once(data, forecast_args):
    """Run the 24-hour forecast once, writing the JSON the page reads."""
    cmd = [sys.executable, str(HERE / "WeatherForcast.py"), "--range", "24h", "--json", str(data)]
    cmd += forecast_args
    STATE["refreshing"] = True
    print(f"[hud] {datetime.now():%H:%M} refreshing: {' '.join(cmd[1:])}", flush=True)
    try:
        r = subprocess.run(cmd, cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=1800)
        if r.returncode == 0 and data.exists():
            STATE.update(last_ok=now_iso(), last_error=None)
            print(f"[hud] forecast updated", flush=True)
        else:
            tail = (r.stdout or "").strip().splitlines()[-1:] or [f"exit code {r.returncode}"]
            STATE.update(last_error=tail[0][:200])
            print(f"[hud] refresh failed: {tail[0]}", flush=True)
    except Exception as e:                          # keep serving the last good forecast
        STATE.update(last_error=str(e)[:200])
        print(f"[hud] refresh failed: {e}", flush=True)
    finally:
        STATE["refreshing"] = False


def refresh_loop(data, minutes, forecast_args):
    while True:
        refresh_once(data, forecast_args)
        STATE["next"] = datetime.fromtimestamp(time.time() + minutes * 60, timezone.utc).isoformat(
            timespec="seconds")
        time.sleep(minutes * 60)


# ---------------------------------------------------------------- night mode
def sun_times(lat, lon, day):
    """Sunrise and sunset (UTC) for a date, from NOAA's solar equations.
    Returns "night" or "day" when the sun stays below or above the horizon all day."""
    g = 2 * math.pi / 365 * (day.timetuple().tm_yday - 1)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    la = math.radians(lat)
    cos_h = math.cos(math.radians(90.833)) / (math.cos(la) * math.cos(decl)) - math.tan(la) * math.tan(decl)
    if cos_h > 1:
        return "night"
    if cos_h < -1:
        return "day"
    h = math.degrees(math.acos(cos_h))
    midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return (midnight + timedelta(minutes=720 - 4 * (lon + h) - eqtime),
            midnight + timedelta(minutes=720 - 4 * (lon - h) - eqtime))


def place_of(data):
    try:
        m = json.loads(data.read_text(encoding="utf-8")).get("meta") or {}
        return float(m["lat"]), float(m["lon"])
    except Exception:
        return DEFAULT_LATLON


def is_night(mode, data):
    if mode == "off":
        return False
    if mode == "on":
        return True
    if mode == "sun":
        now = datetime.now(timezone.utc)
        sun = sun_times(*place_of(data), now.date())
        if isinstance(sun, str):
            return sun == "night"
        return not (sun[0] <= now <= sun[1])
    start, end = mode.split("-")                    # "HH:MM-HH:MM" in this device's local time
    t = datetime.now().strftime("%H:%M")
    return start <= t < end if start < end else (t >= start or t < end)


def night_loop(mode, data, on_cmd, off_cmd):
    """Switch night mode on and off, and run the optional screen commands at each change."""
    while True:
        night = is_night(mode, data)
        if night != STATE["night"]:
            STATE["night"] = night
            print(f"[hud] {datetime.now():%H:%M} night mode {'on' if night else 'off'}", flush=True)
            cmd = on_cmd if night else off_cmd
            if cmd:
                try:
                    subprocess.run(shlex.split(cmd), timeout=30, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception as e:
                    print(f"[hud] screen command failed: {e}", flush=True)
        time.sleep(30)


def night_mode_arg(value):
    v = value.strip().lower()
    if v in ("sun", "off", "on"):
        return v
    try:
        a, b = v.split("-")
        for x in (a, b):
            datetime.strptime(x, "%H:%M")
        return f"{a}-{b}"
    except ValueError:
        raise argparse.ArgumentTypeError('use "sun", "off", "on" or hours like 22:00-07:00')


def make_handler(data):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(PAGE_DIR), **kw)

        def send_json(self, body, code=200):
            raw = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/forecast.json":
                if data.exists():
                    return self.send_json(data.read_text(encoding="utf-8"))
                return self.send_json(json.dumps({"error": "no forecast yet"}), 503)
            if path == "/status.json":
                return self.send_json(json.dumps(STATE))
            return super().do_GET()

        def log_message(self, *args):              # keep the terminal quiet
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="WeatherForcast HUD server")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this machine only (default)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--data", default="hud_forecast.json", help="forecast JSON to show and refresh")
    ap.add_argument("--refresh", type=float, default=60, metavar="MIN", help="minutes between forecasts")
    ap.add_argument("--no-refresh", action="store_true", help="only show the existing --data file")
    ap.add_argument("--forecast-args", default="", metavar='"ARGS"',
                    help='extra WeatherForcast.py options, e.g. "--no-ai"')
    ap.add_argument("--night", type=night_mode_arg, default="sun",
                    help='dim the screen: "sun" (sunset to sunrise, default), "22:00-07:00", "on" or "off"')
    ap.add_argument("--night-on", default="", metavar='"CMD"',
                    help='command to run when night starts, e.g. "ddcutil setvcp 10 10" (monitor brightness)')
    ap.add_argument("--night-off", default="", metavar='"CMD"', help='command to run when day starts')
    ap.add_argument("--open", action="store_true", help="open the page in your browser")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.is_absolute():
        data = HERE / data
    if not args.no_refresh:
        threading.Thread(target=refresh_loop, args=(data, args.refresh, shlex.split(args.forecast_args)),
                         daemon=True).start()
    elif not data.exists():
        sys.exit(f"{data} not found: run WeatherForcast.py --range 24h --json {data.name} first")

    STATE["night_mode"] = args.night
    threading.Thread(target=night_loop, args=(args.night, data, args.night_on, args.night_off),
                     daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(data))
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}"
    print(f"[hud] serving {url}  (data: {data.name}; Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
