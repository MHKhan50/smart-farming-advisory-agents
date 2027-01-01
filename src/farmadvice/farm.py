"""Farm planning around the leaf check: weather (Open-Meteo, free, no key) with spray windows and frost, heat and
heavy-rain alerts; a Punjab crop calendar; an irrigation reminder by crop stage; fertiliser bags from a soil-lab
recommendation; mandi price trends; ushr; a district disease-report summary; and a one-page report in English,
Roman Urdu and Urdu.

Calendars and stage lists are general guidance for irrigated Punjab; the Punjab Agriculture Department's current
advice and your own agronomist come first.
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Dict, List, Optional

# --------------------------------------------------------------------------- weather

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"


def weather(lat: float, lon: float, days: int = 7, opener=None) -> dict:
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "forecast_days": days, "timezone": "auto",
        "hourly": "temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"})
    with (opener or urllib.request.urlopen)(f"{OPEN_METEO}?{q}") as r:
        return json.loads(r.read().decode())


def spray_windows(w: dict, hours: int = 3, max_wind: float = 15.0, rain_free_after: int = 6) -> List[dict]:
    """Stretches of daylight hours good for spraying: no rain now or in the next `rain_free_after` hours, wind under
    `max_wind` km/h, 10–30 °C. (Most labels give their own limits; follow the label.)"""
    h = w["hourly"]
    t, temp, rain, wind = h["time"], h["temperature_2m"], h["precipitation"], h["wind_speed_10m"]
    good = []
    for i in range(len(t)):
        hour = int(t[i][11:13])
        future_rain = sum(rain[i:i + rain_free_after + 1])
        good.append(6 <= hour <= 18 and wind[i] < max_wind and 10 <= temp[i] <= 30 and future_rain < 0.2)
    out, start = [], None
    for i, ok in enumerate(good + [False]):
        if ok and start is None:
            start = i
        if not ok and start is not None:
            if i - start >= hours:
                out.append({"from": t[start], "to": t[i - 1], "hours": i - start})
            start = None
    return out


def alerts(w: dict, frost: float = 2.0, heat: float = 40.0, heavy_rain: float = 50.0) -> List[dict]:
    d = w["daily"]
    out = []
    for i, day in enumerate(d["time"]):
        if d["temperature_2m_min"][i] <= frost:
            out.append({"day": day, "kind": "frost", "value": d["temperature_2m_min"][i],
                        "advice": "irrigate lightly the evening before; cover nursery and vegetables"})
        if d["temperature_2m_max"][i] >= heat:
            out.append({"day": day, "kind": "heat", "value": d["temperature_2m_max"][i],
                        "advice": "irrigate early morning or evening; avoid spraying in the heat"})
        if d["precipitation_sum"][i] >= heavy_rain:
            out.append({"day": day, "kind": "heavy rain", "value": d["precipitation_sum"][i],
                        "advice": "hold irrigation and spraying; open drains; harvest ripe crop first if you can"})
    return out


# --------------------------------------------------------------------------- calendar and irrigation

CALENDAR = {  # month ranges (start month, end month) for irrigated Punjab, general guidance
    "wheat": {"sow": (11, 11), "harvest": (4, 4)},
    "cotton": {"sow": (4, 5), "harvest": (9, 11)},
    "rice": {"nursery": (5, 6), "transplant": (6, 7), "harvest": (10, 11)},
    "maize (spring)": {"sow": (2, 3), "harvest": (6, 6)},
    "maize (autumn)": {"sow": (7, 8), "harvest": (11, 11)},
    "sugarcane (spring)": {"sow": (2, 3), "harvest": (11, 3)},
    "sugarcane (autumn)": {"sow": (9, 10), "harvest": (11, 3)},
    "potato (autumn)": {"sow": (10, 10), "harvest": (1, 2)},
}

STAGES = {  # crop stage name and days after sowing at which an irrigation is usually due (wheat, cotton: typical)
    "wheat": [("crown root", 21), ("tillering", 45), ("booting", 75), ("flowering", 95), ("grain filling", 115)],
    "cotton": [("first irrigation", 35), ("squaring", 55), ("flowering", 75), ("boll formation", 95),
               ("boll opening", 120)],
    "maize": [("knee high", 25), ("tasselling", 50), ("silking", 60), ("grain filling", 80)],
}


def this_month(month: int) -> List[str]:
    def inside(a, b):
        return a <= month <= b if a <= b else (month >= a or month <= b)
    out = []
    for crop, acts in CALENDAR.items():
        for act, (a, b) in acts.items():
            if inside(a, b):
                out.append(f"{crop}: {act}")
    return out


def irrigation_plan(crop: str, sown: date, today: date, rain_last_3_days_mm: float = 0.0) -> List[dict]:
    if crop not in STAGES:
        raise ValueError(f"no stage list for {crop}; known: {', '.join(STAGES)}")
    out = []
    for stage, das in STAGES[crop]:
        due = sown + timedelta(days=das)
        state = "done or passed" if due < today - timedelta(days=5) else "due" if due <= today + timedelta(days=5) \
            else "coming"
        note = "skip if the field is still wet (rain in the last 3 days)" if state == "due" and \
            rain_last_3_days_mm >= 25 else ""
        out.append({"stage": stage, "date": due.isoformat(), "state": state, "note": note})
    return out


# --------------------------------------------------------------------------- fertiliser, prices, ushr

FERTILISERS = {"urea": {"N": 0.46}, "DAP": {"N": 0.18, "P": 0.46}, "SOP": {"K": 0.50}, "MOP": {"K": 0.60},
               "CAN": {"N": 0.26}, "NP": {"N": 0.23, "P": 0.23}}


def fertiliser_bags(n: float, p: float, k: float, acres: float = 1.0, bag_kg: float = 50.0,
                    p_source: str = "DAP", k_source: str = "SOP", n_source: str = "urea") -> Dict[str, float]:
    """Bags for a recommendation in kg of nutrient per acre (N, P2O5, K2O) — take it from your soil lab or the
    Agriculture Department. Phosphorus first from DAP (which also gives some N), the rest of N from urea."""
    out = {}
    pk = FERTILISERS[p_source]
    p_kg = p / pk["P"] if p else 0.0
    n_left = max(0.0, n - p_kg * pk.get("N", 0.0))
    n_kg = n_left / FERTILISERS[n_source]["N"] if n_left else 0.0
    k_kg = k / FERTILISERS[k_source]["K"] if k else 0.0
    for name, kg in ((p_source, p_kg), (n_source, n_kg), (k_source, k_kg)):
        if kg:
            out[name] = round(kg * acres / bag_kg, 1)
    return out


def price_trend(prices: Sequence[tuple]) -> dict:
    """(date, price per 40 kg) rows from a mandi: the change over the last 4 weeks, the yearly high month."""
    rows = sorted(prices)
    if len(rows) < 2:
        return {"note": "too few prices"}
    last = rows[-1][1]
    month_ago = next((p for d, p in reversed(rows) if (rows[-1][0] - d).days >= 28), rows[0][1])
    by_month: Dict[int, List[float]] = {}
    for d, p in rows:
        by_month.setdefault(d.month, []).append(p)
    best = max(by_month, key=lambda m: sum(by_month[m]) / len(by_month[m]))
    return {"latest": last, "change_4_weeks_pct": round(100 * (last - month_ago) / month_ago, 1),
            "usually_highest_month": best}


def ushr(produce_kg: float, irrigation: str, nisab_kg: Optional[float] = None) -> dict:
    """Ushr on produce: a tenth when watered by rain, rivers or springs (barani), half a tenth (nisf ushr) when
    watered by tube-well, canal water bought, or other paid means. In the Hanafi school, Imam Abu Hanifa held that
    ushr is due on any amount; his two companions set a minimum of five wasq (pass nisab_kg to apply it). Ask your
    'alim for your own case."""
    rate = 0.10 if irrigation in ("rain", "barani", "river", "spring") else 0.05
    if nisab_kg is not None and produce_kg < nisab_kg:
        return {"due_kg": 0.0, "rate": rate, "note": "below the minimum you chose"}
    return {"due_kg": round(produce_kg * rate, 1), "rate": rate,
            "due_maunds": round(produce_kg * rate / 40, 2), "note": ""}


def disease_reports(rows: Sequence[dict], days: int = 14, today: Optional[date] = None) -> List[dict]:
    """From reports (district, disease, date): counts per district and disease in the last `days`, against the
    period before, to show what is spreading."""
    today = today or date.today()
    recent, before = {}, {}
    for r in rows:
        d = date.fromisoformat(str(r["date"])[:10])
        key = (r["district"], r["disease"])
        if today - timedelta(days=days) < d <= today:
            recent[key] = recent.get(key, 0) + 1
        elif today - timedelta(days=2 * days) < d <= today - timedelta(days=days):
            before[key] = before.get(key, 0) + 1
    out = [{"district": k[0], "disease": k[1], "recent": v, "before": before.get(k, 0),
            "rising": v >= 3 and v >= 2 * max(before.get(k, 0), 1)} for k, v in recent.items()]
    return sorted(out, key=lambda r: (-r["rising"], -r["recent"]))


# --------------------------------------------------------------------------- report

LABELS = {
    "en": {"title": "Farm report", "spray": "Good times to spray", "alerts": "Weather alerts", "irr": "Irrigation",
           "month": "This month", "none": "none", "note": "General guidance; follow product labels and your "
                                                           "agronomist."},
    "ur-roman": {"title": "Khet ki report", "spray": "Spray ka acha waqt", "alerts": "Mausam ke alert",
                 "irr": "Paani", "month": "Is mahine", "none": "koi nahi",
                 "note": "Aam rehnumai hai; dawa ke label aur agronomist ki baat maanein."},
    "ur": {"title": "کھیت کی رپورٹ", "spray": "اسپرے کا اچھا وقت", "alerts": "موسم کے الرٹ", "irr": "پانی",
           "month": "اس مہینے", "none": "کوئی نہیں", "note": "یہ عام رہنمائی ہے؛ دوا کے لیبل اور ماہرِ زراعت کی بات مانیں۔"},
}


def report(lang: str, month: int, windows: List[dict], warn: List[dict], irrigation: List[dict]) -> str:
    L = LABELS[lang]
    lines = [f"# {L['title']}", "", f"## {L['month']}", ""] + [f"- {x}" for x in this_month(month)]
    lines += ["", f"## {L['spray']}", ""] + ([f"- {w['from']} → {w['to']} ({w['hours']} h)" for w in windows[:6]]
                                             or [f"- {L['none']}"])
    lines += ["", f"## {L['alerts']}", ""] + ([f"- {a['day']}: {a['kind']} ({a['value']}) — {a['advice']}"
                                               for a in warn] or [f"- {L['none']}"])
    if irrigation:
        lines += ["", f"## {L['irr']}", ""] + [f"- {r['stage']}: {r['date']} ({r['state']}) {r['note']}".rstrip()
                                               for r in irrigation]
    lines += ["", L["note"]]
    return "\n".join(lines) + "\n"


def nearest_hours(w: dict) -> int:
    return len(w.get("hourly", {}).get("time", []))


__all__ = [
    "alerts",
    "disease_reports",
    "fertiliser_bags",
    "irrigation_plan",
    "math",
    "price_trend",
    "report",
    "spray_windows",
    "this_month",
    "ushr",
    "weather",
]
