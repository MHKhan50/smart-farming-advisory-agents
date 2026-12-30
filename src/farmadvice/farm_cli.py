"""python -m farmadvice.farm_cli plan --lat 29.4 --lon 72.6 [--crop wheat --sown 2026-11-10] [--lang ur]
python -m farmadvice.farm_cli fertiliser --n 50 --p 46 --k 25 --acres 12
python -m farmadvice.farm_cli ushr --kg 24000 --irrigation tubewell
python -m farmadvice.farm_cli prices mandi.csv          (date, price per 40 kg)
python -m farmadvice.farm_cli reports reports.csv       (district, disease, date)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

from . import farm


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="farmadvice.farm_cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="spray windows, weather alerts, irrigation and this month's work")
    pl.add_argument("--lat", type=float, required=True)
    pl.add_argument("--lon", type=float, required=True)
    pl.add_argument("--crop")
    pl.add_argument("--sown", help="YYYY-MM-DD")
    pl.add_argument("--lang", default="ur-roman", choices=list(farm.LABELS))
    pl.add_argument("--weather-file", type=Path, help="saved Open-Meteo JSON instead of fetching")
    pl.add_argument("--out", type=Path, default=Path("out/farm_report.md"))
    f = sub.add_parser("fertiliser", help="bags from a recommendation in kg nutrient per acre (soil lab)")
    f.add_argument("--n", type=float, default=0)
    f.add_argument("--p", type=float, default=0)
    f.add_argument("--k", type=float, default=0)
    f.add_argument("--acres", type=float, default=1)
    u = sub.add_parser("ushr")
    u.add_argument("--kg", type=float, required=True)
    u.add_argument("--irrigation", default="tubewell", help="tubewell, canal, rain/barani, river, spring")
    u.add_argument("--nisab-kg", type=float)
    pr = sub.add_parser("prices")
    pr.add_argument("file", type=Path)
    rp = sub.add_parser("reports")
    rp.add_argument("file", type=Path)
    rp.add_argument("--days", type=int, default=14)
    a = p.parse_args(argv)

    if a.cmd == "plan":
        w = json.loads(a.weather_file.read_text()) if a.weather_file else farm.weather(a.lat, a.lon)
        rain3 = sum(w.get("daily", {}).get("precipitation_sum", [0])[:1])
        irr = farm.irrigation_plan(a.crop, date.fromisoformat(a.sown), date.today(), rain3) if a.crop and a.sown \
            else []
        text = farm.report(a.lang, date.today().month, farm.spray_windows(w), farm.alerts(w), irr)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")
        print(text)
    elif a.cmd == "fertiliser":
        print(json.dumps(farm.fertiliser_bags(a.n, a.p, a.k, a.acres), indent=1))
    elif a.cmd == "ushr":
        print(json.dumps(farm.ushr(a.kg, a.irrigation, a.nisab_kg), indent=1))
    elif a.cmd == "prices":
        with open(a.file, encoding="utf-8") as fh:
            rows = [(date.fromisoformat(r["date"]), float(r["price"])) for r in csv.DictReader(fh)]
        print(json.dumps(farm.price_trend(rows), indent=1))
    elif a.cmd == "reports":
        with open(a.file, encoding="utf-8") as fh:
            for r in farm.disease_reports(list(csv.DictReader(fh)), a.days):
                print(f"{'RISING ' if r['rising'] else ''}{r['district']}: {r['disease']} {r['recent']} "
                      f"(before {r['before']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
