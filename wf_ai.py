"""
wf_ai.py - the small local LLM that puts the numbers into words.

Backends (both speak the Ollama chat API):
  hailo   hailo-ollama on the Raspberry Pi AI HAT+ 2 (Hailo-10H NPU), default port 8000.
          The model runs on the HAT's own 8 GB, leaving the Pi's CPU and RAM free.
  ollama  regular Ollama on the CPU (Pi or Windows), default port 11434.
  auto    hailo if its server answers, otherwise ollama.

Small models occasionally make numbers up, so every reply is checked: any number in the
text that is not in the data given to the model rejects the reply, and the rule-based
forecast is printed instead. The model never sees anything it could get wrong silently.
"""

import json
import os
import re
import sys

import requests

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
HAILO_URL = os.environ.get("HAILO_OLLAMA_HOST", "http://localhost:8000").rstrip("/")
for _name in ("OLLAMA_URL", "HAILO_URL"):
    if not globals()[_name].startswith("http"):
        globals()[_name] = "http://" + globals()[_name]

DEFAULT_OLLAMA_MODEL = "gemma4:e2b"      # CPU: ~2B "edge" model, fits a Pi 5 (8 GB)
DEFAULT_HAILO_MODEL = "qwen2:1.5b"       # AI HAT+ 2: from the Hailo GenAI model zoo


class LLM:
    def __init__(self, backend, url, model):
        self.backend, self.url, self.model = backend, url, model

    def __str__(self):
        where = "AI HAT+ 2 (Hailo-10H)" if self.backend == "hailo" else "CPU (Ollama)"
        return f"{self.model} on {where}"


def hailo_models():
    """Model names hailo-ollama offers, or None if the server isn't running."""
    try:
        r = requests.get(f"{HAILO_URL}/hailo/v1/list", timeout=2)
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None
    return re.findall(r'"([A-Za-z0-9._\-]+:[A-Za-z0-9._\-]+)"', r.text)


def choose_llm(choice, model=None):
    """choice: auto | hailo | ollama | none. Returns an LLM or None."""
    if choice == "none":
        return None
    if choice in ("auto", "hailo"):
        names = hailo_models()
        if names is not None:
            pick = model or (DEFAULT_HAILO_MODEL if DEFAULT_HAILO_MODEL in names or not names
                             else names[0])
            return LLM("hailo", HAILO_URL, pick)
        if choice == "hailo":
            print(f"[hailo-ollama is not answering at {HAILO_URL}; start it with:  hailo-ollama]")
            return None
    return LLM("ollama", OLLAMA_URL, model or DEFAULT_OLLAMA_MODEL)


def chat(llm, system, user):
    """Full reply text (progress dots while it writes), or None on failure."""
    payload = {"model": llm.model, "stream": True,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}]}
    if llm.backend == "ollama":
        payload.update(think=False, options={"temperature": 0.3, "num_ctx": 4096})
    try:
        with requests.post(f"{llm.url}/api/chat", json=payload, stream=True, timeout=(5, 900)) as r:
            if r.status_code != 200:
                print(f"[{llm.backend} error {r.status_code}: {r.text.strip()[:200]}]")
                if r.status_code == 404:
                    hint = ("curl http://localhost:8000/api/pull -d '{\"model\": \"%s\"}'" % llm.model
                            if llm.backend == "hailo" else f"ollama pull {llm.model}")
                    print(f"[Install the model with:  {hint}]")
                return None
            text, stats, dots = [], None, 0
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text.append(chunk.get("message", {}).get("content", "")
                            or chunk.get("response", ""))
                dots += 1
                if sys.stdout.isatty() and dots % 8 == 0:
                    print(".", end="", flush=True)
                if chunk.get("done") and chunk.get("eval_duration"):
                    stats = (chunk.get("eval_count", 0), chunk["eval_duration"] / 1e9)
            if sys.stdout.isatty():
                print("\r" + " " * 60 + "\r", end="")
            if stats and stats[1] > 0:
                print(f"[{llm}: {stats[0]} tokens in {stats[1]:.1f}s = {stats[0] / stats[1]:.1f} tok/s]\n")
            return "".join(text).strip()
    except requests.RequestException:
        start = "hailo-ollama" if llm.backend == "hailo" else "ollama serve"
        print(f"[Could not reach {llm.backend} at {llm.url}; is it running?  {start}]")
        return None


NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def unsupported_numbers(text, facts_text):
    """Numbers in the reply that appear nowhere in the facts (allowing rounding)."""
    allowed = set()
    for x in NUM.findall(facts_text):
        v = float(x)
        allowed |= {v, round(v), round(v, 1), abs(v)}
    bad = []
    for x in NUM.findall(text.replace(",", "")):
        if float(x) not in allowed:
            bad.append(x)
    return bad


LAST = {"status": "off", "bad_numbers": []}     # outcome of the latest narrate() call


def narrate(llm, system, facts, fallback_text):
    """Ask the LLM; print its text if every number checks out, otherwise the fallback."""
    facts_text = json.dumps(facts, indent=1, default=str)
    LAST.update(status="off", bad_numbers=[])
    if llm is not None:
        text = chat(llm, system, facts_text)
        if text:
            bad = unsupported_numbers(text, facts_text)
            if not bad:
                LAST.update(status="ok")
                print(text)
                return text
            LAST.update(status="rejected", bad_numbers=bad[:5])
            print(f"[The AI used numbers that are not in the data ({', '.join(bad[:5])}); "
                  "showing the rule-based text instead]\n")
        else:
            LAST.update(status="no reply")
    print(fallback_text)
    return None


# ---------------------------------------------------------------- prompts
FORECAST_PROMPT = """You are a friendly local TV weather forecaster.
Write a forecast using ONLY the numbers and words in the data you are given. Never invent
temperatures, amounts, times, percentages or weather that are not in the data.
Rules:
- One short paragraph per period, starting with the period name in bold, e.g. **Tonight:**
- 1 or 2 sentences per period: sky, high and low, rain or snow, wind.
- If chance_of_precip_pct is given, use it, e.g. "a 40 percent chance of rain".
- If a range is given (e.g. high_range_f), you may say "between X and Y".
- Mention gusts only for periods that have max_gust_mph.
- Temperatures are in Fahrenheit; write them like "a high near 58".
- Finish with one line starting "**Bottom line:**" giving practical advice based on the takeaways.
- No tables, no lists, no headings other than the bold period names."""

DETAIL_PROMPT = """You write a detailed next-24-hours forecast discussion for one town.
Use ONLY the numbers and words in the data. Never invent numbers, times or weather.
- Paragraph 1, **Overview:** the big picture for the next 24 hours from the takeaways.
- Then one short paragraph per block (bold block name): sky, temperature, precipitation with
  its chance and timing, wind and gusts. Mention thunder only if thunder_possible is true.
- Paragraph **Confidence:** use the confidence words and model_agreement given.
- Last line starts with "**Bottom line:**" and gives practical advice.
- Fahrenheit, mph, inches. No tables, no lists. Under 250 words."""

STORM_PROMPT = """You write a short nor'easter briefing for people who live in the given town.
Use ONLY the facts given. Never invent numbers, places or times.
- Paragraph 1: how likely a nor'easter is, using the given percentages and the number of
  model runs (e.g. "9 of 31 model runs"), and when it would most likely arrive.
- Paragraph 2: what to expect IF it happens. Mention only the precipitation_type given (if it
  says "rain only", do not mention snow). Give amounts as ranges, then wind. Mention a "bomb
  cyclone" only if bomb_cyclone_pct_of_storm_runs is given.
- If days_until_earliest_start is 3 or more, say the details will change as it gets closer.
- Under 130 words. No lists, no headings, no preparation advice (that is printed separately)."""
