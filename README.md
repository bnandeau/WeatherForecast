# WeatherForcast — Raspberry Pi 5 + AI HAT+ 2

A local forecast built from NOAA GRIB2 model data. A neural network learns your exact location, a Bayesian layer turns the model output into probabilities, and a small LLM on the AI HAT+ 2 writes the forecast in plain words.

```
python WeatherForcast.py            # asks: 1) in-depth 24 hours  2) 3 days  3) 7 days
python WeatherForcast.py --range 24h
```

## What each forecast range contains

| Range | Models (GRIB2 from NOAA NOMADS) | Output |
|---|---|---|
| **24h, in depth** | GFS hourly, **HRRR 3 km** hourly, GEFS 31 runs every 3 h | Hourly table: temperature with 80% range, feels-like, dew point, humidity, wind, gusts, sky, precipitation amount, type and chance, thunder flag, plus HRRR's own temperature, precipitation and radar reflectivity. 6-hour blocks, model agreement, confidence, forecast discussion, nor'easter check |
| **3d** | GFS 3-hourly, GEFS every 3 h | Day and night periods (6 AM to 6 PM, 6 PM to 6 AM) with 80% temperature ranges, Bayesian chances, other probabilities, forecast text, nor'easter outlook |
| **7d** | GFS 3-hourly, GEFS every 6 h | Daily periods, the same probability content, and the full nor'easter outlook |

HRRR covers the continental US only; outside it, the 24-hour view uses GFS and GEFS alone.

## How the pieces work

**1. GRIB2 (`wf_grib.py`, `wf_models.py`).** NOAA's grib filter cuts each file down on the server to a small tile and the needed variables. Regular lat/lon grids (GFS, GEFS) are interpolated bilinearly. HRRR's Lambert grid is handled by inverse-distance weighting of the four nearest points. Precipitation totals and cloud averages are rebuilt for each step from whatever accumulation windows a file holds, because GFS, GEFS and HRRR all reset them on different schedules.

**2. Neural network (`wf_learn.py`).** A 13→24→24→6 multilayer perceptron, written in numpy. Its inputs are the GFS values at your grid point, the hour, the season and the lead time. It predicts the correction to temperature, dew point and wind, **and** the typical size of the remaining error: each output is a Gaussian mean and standard deviation, trained by negative log-likelihood. It learns from your nearest ASOS station (found automatically through api.weather.gov; data from the Iowa Environmental Mesonet). Each variable is corrected only if the network beats raw GFS on held-out, more recent days. It keeps retraining as verified data accumulates.

**3. Bayesian layer (`wf_bayes.py`).**
- *Beta-binomial ensemble probabilities.* "k of 31 runs" is combined with a prior taken from your station's 10-year precipitation climatology for that month and window length. The prior counts as 4 runs, so 0 of 31 never shows as a false 0%. Each probability is reported with an 80% credible range.
- *Reliability calibration.* Every probability issued is logged and later checked against the station. A kernel-smoothed Beta update then corrects systematic over- or under-forecasting at your location.
- *HRRR as evidence (24h).* Whether HRRR shows precipitation enters as a likelihood ratio. Its hit and false-alarm rates are learned from verification, starting with no effect.
- *Bayesian model averaging for temperature.* A Gaussian mixture is centred on each GEFS run's anomaly around the network-corrected GFS value, with kernel width taken from the network's learned error. In the 24-hour view, HRRR is an additional component whose weight is fitted by MAP-EM.
- *Nor'easter odds* use the same posterior (Jeffreys prior), with ranges.

**4. Local LLM (`wf_ai.py`).** The model only phrases numbers it is given. Any reply containing a number that is not in the data is rejected and replaced by the rule-based text.

## Raspberry Pi 5 setup (Raspberry Pi OS Trixie, 64-bit)

```bash
python3 -m venv ~/wf-venv
~/wf-venv/bin/pip install -r requirements.txt
```

**AI HAT+ 2 (Hailo-10H) LLM.** First install the HAT's software as described in Raspberry Pi's AI documentation (raspberrypi.com/documentation/computers/ai.html). Then install hailo-ollama:

```bash
wget https://dev-public.hailo.ai/2025_12/Hailo10/hailo_gen_ai_model_zoo_5.1.1_arm64.deb
sudo dpkg -i hailo_gen_ai_model_zoo_5.1.1_arm64.deb
hailo-ollama                                              # serves on http://localhost:8000
curl --silent http://localhost:8000/hailo/v1/list         # models available for the HAT
curl --silent http://localhost:8000/api/pull -H 'Content-Type: application/json' \
     -d '{ "model": "qwen2:1.5b", "stream" : true }'
```

The script detects hailo-ollama automatically (`--llm auto`). To use a different model from the list, pass `--model name:tag`. To use the CPU instead, install Ollama (`curl -fsSL https://ollama.com/install.sh | sh`, then `ollama pull gemma4:e2b`) and run with `--llm ollama`. On Windows, Ollama works the same way.

**The neural network runs on the CPU, not the HAT.** It is about 1,500 parameters and finishes in microseconds. Running it on the Hailo-10H would require compiling it with Hailo's Dataflow Compiler on an x86 machine, with nothing gained. The HAT's value here is running the LLM in its own 8 GB, which leaves the Pi's CPU free for GRIB decoding.

## First run

```bash
~/wf-venv/bin/python WeatherForcast.py --bootstrap     # once, ~10 minutes
```

Bootstrap downloads the last ~8 days of archived GFS runs, recent observations and 10 years of station precipitation, then trains the network. Without it, the network starts learning from your own runs and switches on once it has 150 verified forecasts.

## Keep it learning: 6-hourly timer

```bash
sudo cp systemd/weatherforcast-update.* /etc/systemd/system/
sudo nano /etc/systemd/system/weatherforcast-update.service   # set User= and the paths
sudo systemctl daemon-reload
sudo systemctl enable --now weatherforcast-update.timer
```

`--update` pulls observations, scores past probabilities, logs a fresh GFS forecast and retrains when there is 10% more data, or weekly. `--status` shows what has been learned, including the reliability table.

## Screen dashboard (`wf_hud.py`, `hud/`)

A full-screen dashboard in the same style as the slides: current conditions, the 24-hour temperature chart with its 80% range and HRRR, rain and freeze probabilities, the five periods, and a **Breakdown** screen that shows how the rain chance was built (count, prior, calibration, HRRR), the freeze distribution, the network's accuracy and the data checks. It uses only the Python standard library and a browser.

**Test on the desktop** (Windows, macOS or Linux), using a forecast you already made:

```bash
python WeatherForcast.py --range 24h --json forecast.json
python wf_hud.py --no-refresh --data forecast.json --open
```

**Run it live** (re-runs the 24-hour forecast every 60 minutes and serves the page):

```bash
python wf_hud.py                                   # http://127.0.0.1:8080
python wf_hud.py --refresh 30 --forecast-args "--no-ai"
python wf_hud.py --host 0.0.0.0                    # also open it from another device on your network
```

**On the Pi, start it at boot and open it full screen:**

```bash
sudo cp systemd/weatherforcast-hud.service /etc/systemd/system/
sudo nano /etc/systemd/system/weatherforcast-hud.service      # set User= and the paths
sudo systemctl daemon-reload
sudo systemctl enable --now weatherforcast-hud.service
chromium --kiosk --noerrdialogs --disable-infobars "http://127.0.0.1:8080/?rotate=20"
```

To open the kiosk at login on Raspberry Pi OS's desktop, add the `chromium ... &` line to `~/.config/labwc/autostart` (older releases name the browser `chromium-browser`). `?rotate=20` switches between the two screens every 20 seconds, so no touch screen or mouse is needed. The page is designed at 1280×720 and scales to any screen.

**Night mode.** From sunset to sunrise at the forecast location, the HUD dims to about 45% brightness, mutes the colours and drops the background map. Change the schedule with `--night 22:00-07:00` (this device's clock), or `--night off`. To preview it any time, open the page with `?night=1`.

Dimming the page cannot turn down an HDMI monitor's own backlight. Many monitors accept brightness commands over the HDMI cable (DDC/CI). To use that, install `ddcutil` (`sudo apt install ddcutil`, then `sudo usermod -aG i2c pi` and reboot), check `ddcutil getvcp 10` reports a brightness, and add commands to the service's `ExecStart`:

```bash
wf_hud.py --night-on "ddcutil setvcp 10 10" --night-off "ddcutil setvcp 10 80"
```

The HUD reads the JSON written by `--json`: the `meta` block (model runs, file counts, model agreement, network accuracy, Bayesian prior, AI check) and each probability's `steps` exist only in JSON from this version of `WeatherForcast.py`. Older files still display, with fewer checks.

## Options

```
--range 24h|3d|7d        forecast range (asks when omitted in a terminal)
--lat --lon --place --tz location (default Worcester, MA)
--station KXXX           observation station (default: nearest)
--llm auto|hailo|ollama|none   --model NAME
--no-hrrr                24h view without HRRR
--no-storm               skip the ensemble (fast; no probabilities)
--json FILE              save the forecast as JSON (also what the HUD reads)
--bootstrap | --update | --retrain | --status
```

## Downloads per run (NOAA allows ~120 requests a minute; the script uses 100)

24h: ~330 files (~4 min) · 3d: ~800 files (~8 min) · 7d: ~900 files (~9 min). Later runs within the same 6-hour model cycle use the cache.

## Limits worth knowing

- ASOS heated rain gauges under-measure snow, so verification can count light snow events as dry.
- A METAR with no precipitation group is treated as dry.
- Calibration needs a few weeks of verified forecasts before it changes much; until then the climatology prior and the ensemble carry the probabilities.
- The nor'easter test is tuned for the Mid-Atlantic and New England (35–47.5° N, 80–66.5° W).
