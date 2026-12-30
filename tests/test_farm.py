import json
from datetime import date, timedelta

import pytest

from farmadvice import farm
from farmadvice.farm_cli import main


def fake_weather():
    times, temp, rain, wind = [], [], [], []
    for d in range(2):
        for h in range(24):
            times.append(f"2027-01-0{d + 1}T{h:02d}:00")
            temp.append(18.0)
            rain.append(2.0 if (d == 0 and h == 14) else 0.0)
            wind.append(8.0)
    return {"hourly": {"time": times, "temperature_2m": temp, "precipitation": rain, "wind_speed_10m": wind},
            "daily": {"time": ["2027-01-01", "2027-01-02"], "temperature_2m_max": [41, 20],
                      "temperature_2m_min": [1, 8], "precipitation_sum": [2, 60], "wind_speed_10m_max": [10, 12]}}


def test_weather_windows_and_alerts():
    w = fake_weather()
    win = farm.spray_windows(w)
    assert win and all("2027-01-01T14" not in x["from"] for x in win)
    assert win[-1]["from"].startswith("2027-01-01T15") or win[-1]["from"].startswith("2027-01-02")
    kinds = {a["kind"] for a in farm.alerts(w)}
    assert kinds == {"frost", "heat", "heavy rain"}

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(w).encode()
    seen = []
    farm.weather(29.4, 72.6, opener=lambda url: seen.append(url) or R())
    assert "latitude=29.4" in seen[0] and "open-meteo" in seen[0]


def test_calendar_irrigation_fertiliser_ushr():
    assert "wheat: sow" in farm.this_month(11) and "wheat: harvest" in farm.this_month(4)
    assert any("sugarcane" in x and "harvest" in x for x in farm.this_month(1))
    sown = date(2026, 11, 10)
    plan = farm.irrigation_plan("wheat", sown, sown + timedelta(days=22), rain_last_3_days_mm=30)
    assert plan[0]["state"] == "due" and "wet" in plan[0]["note"] and plan[1]["state"] == "coming"
    with pytest.raises(ValueError):
        farm.irrigation_plan("tea", sown, sown)
    bags = farm.fertiliser_bags(n=46, p=46, k=25, acres=1)
    assert bags == {"DAP": 2.0, "urea": 1.2, "SOP": 1.0}
    assert farm.ushr(24000, "tubewell")["due_kg"] == 1200.0
    assert farm.ushr(24000, "barani")["due_kg"] == 2400.0
    assert farm.ushr(500, "barani", nisab_kg=653)["due_kg"] == 0.0


def test_prices_reports_report_and_cli(tmp_path, capsys):
    rows = [(date(2026, m, 1), 3500 + 100 * m) for m in range(1, 13)]
    t = farm.price_trend(rows)
    assert t["usually_highest_month"] == 12 and t["change_4_weeks_pct"] > 0
    today = date(2027, 1, 15)
    reps = [{"district": "Bahawalnagar", "disease": "rust", "date": (today - timedelta(days=i)).isoformat()}
            for i in range(5)]
    r = farm.disease_reports(reps, today=today)
    assert r[0]["rising"]
    md = farm.report("ur", 11, farm.spray_windows(fake_weather()), farm.alerts(fake_weather()), [])
    assert "کھیت کی رپورٹ" in md
    wf = tmp_path / "w.json"
    wf.write_text(json.dumps(fake_weather()))
    assert main(["plan", "--lat", "29.4", "--lon", "72.6", "--weather-file", str(wf), "--out",
                 str(tmp_path / "r.md")]) == 0
    assert main(["ushr", "--kg", "1000", "--irrigation", "tubewell"]) == 0 and "50.0" in capsys.readouterr().out
    assert main(["fertiliser", "--n", "46", "--p", "46", "--k", "25"]) == 0


def test_advisor_urdu_message():
    from farmadvice.advisor import message
    d = {"urgent": False, "level": "sure", "class": "Apple Scab Leaf", "p_diseased": 0.9, "v2": False}
    text = message(d, "ur")
    assert "غالباً" in text and "Seb" in text
