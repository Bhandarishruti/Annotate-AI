#!/usr/bin/env python3
"""Download freely licensed street-scene photos from Wikimedia Commons.

Writes images to data/raw/ and one row per image to data/SOURCES.csv
(filename, source page, author, license) so the dataset card can attribute every image.

Only CC BY / CC BY-SA / CC0 / public-domain files are kept (no NC / ND).
Uses only the standard library. Run on your own machine (needs internet):

    python3 scripts/fetch_commons.py            # all default queries
    python3 scripts/fetch_commons.py --per-query 12 --dry-run
"""
import argparse
import csv
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
# Wikimedia asks for a descriptive User-Agent with contact info -> put yours here.
UA = "annotate-ai-student-project/0.1 (university course project; contact: Shruti.Bhandari@stud.srh-university.de)"

# (class focus, search query). Edit freely; the script reports how many usable files each yields.
QUERIES = [
    ("e_scooter", "Elektro-Tretroller Berlin Straße"),
    ("e_scooter", "e-scooter Berlin sidewalk"),
    ("e_scooter", "Lime scooter Berlin"),
    ("cargo_bike", "Lastenrad Berlin"),
    ("cargo_bike", "cargo bike Germany street"),
    ("tram", "Straßenbahn Berlin Straße"),
    ("tram", "BVG tram Berlin street"),
    ("traffic_sign", "Verkehrszeichen Deutschland Straße"),
    ("traffic_sign", "German road sign street Berlin"),
    ("scene", "Berlin Straßenszene Fahrrad Auto Fußgänger"),
    ("scene", "Berlin Kreuzung Radweg Verkehr"),
    ("scene", "Berlin Kreuzberg street traffic bicycles"),
]

# Second round: aimed at the weak classes (e-scooters, bicycles with riders, cargo bikes, traffic lights, people).
MORE_QUERIES = [
    ("e_scooter", "Tier E-Scooter Berlin"), ("e_scooter", "Voi scooter Berlin"), ("e_scooter", "Bird scooter Berlin"),
    ("e_scooter", "E-Scooter parkend Gehweg Berlin"), ("e_scooter", "Elektroroller Fahrer Berlin Radweg"),
    ("e_scooter", "e-scooter rider Germany street"), ("e_scooter", "Leihroller Berlin Mitte"),
    ("cargo_bike", "Lastenfahrrad Berlin Kinder"), ("cargo_bike", "Lastenrad Transport Lieferung Berlin"),
    ("cargo_bike", "Long John Lastenrad"), ("cargo_bike", "cargo bike Berlin street"), ("cargo_bike", "Bakfiets Deutschland"),
    ("bicycle", "Radfahrer Berlin Straße"), ("bicycle", "Fahrradweg Berlin Radfahrer"), ("bicycle", "Fahrrad Berlin Kreuzung"),
    ("bicycle", "Fahrradständer Berlin Fahrräder"), ("bicycle", "Leihfahrrad Berlin"), ("bicycle", "cyclists Berlin street"),
    ("traffic_light", "Ampel Berlin Kreuzung"), ("traffic_light", "Fußgängerampel Berlin"), ("traffic_light", "traffic lights Berlin street"),
    ("person", "Fußgänger Berlin Straße"), ("person", "Fußgängerzone Berlin Menschen"), ("person", "pedestrians crossing Berlin"),
    ("tram", "Straßenbahn Haltestelle Berlin Fahrgäste"), ("tram", "Straßenbahn Leipzig Dresden Straße"),
    ("scene", "Hamburg Straße Radweg Verkehr"), ("scene", "München Straße Radfahrer Auto"), ("scene", "Köln Straße Verkehr Fahrrad"),
]

# Third round: weak-class terms x German cities (generated).
CITIES = ["Hamburg", "München", "Köln", "Leipzig", "Dresden", "Frankfurt am Main", "Düsseldorf", "Freiburg", "Münster", "Hannover",
          "Potsdam", "Stuttgart", "Nürnberg", "Bremen", "Karlsruhe", "Mannheim", "Heidelberg", "Bonn", "Essen", "Dortmund",
          "Augsburg", "Kiel", "Rostock", "Erfurt", "Mainz", "Wiesbaden", "Braunschweig", "Aachen", "Göttingen", "Darmstadt",
          "Magdeburg", "Chemnitz", "Würzburg", "Regensburg", "Lübeck", "Bielefeld", "Kassel", "Oldenburg"]
TERMS = [("e_scooter", "E-Scooter {c}"), ("e_scooter", "Elektroroller {c}"), ("cargo_bike", "Lastenrad {c}"), ("cargo_bike", "Lastenfahrrad {c}"),
         ("bicycle", "Radfahrer {c}"), ("bicycle", "Fahrrad {c} Straße"), ("traffic_light", "Ampel {c}"),
         ("traffic_sign", "Verkehrsschild {c}"), ("person", "Fußgänger {c} Straße"), ("tram", "Straßenbahn {c}"),
         ("scene", "Straßenverkehr {c}")]
CITY_QUERIES = [(f, t.format(c=c)) for c in CITIES for f, t in TERMS]

OK_LICENSES = re.compile(r"^(CC BY(-SA)? \d\.\d|CC0|Public domain|PD)", re.I)
BAD_LICENSE_PARTS = ("NC", "ND")


def get(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:  # rate limits / transient errors
            time.sleep(2 * (attempt + 1))
            last = e
    raise RuntimeError(f"request failed: {last}")


def strip_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def clean_author(raw: str) -> str:
    """Commons 'Artist' fields can contain whole paragraphs; keep just the name."""
    text = strip_html(raw)
    m = re.search(r"user (.+?)\. When", text)  # 'This image is a work by ... user NAME. When reusing...'
    if m:
        return m.group(1).strip()
    text = text.split("(if there is an issue")[0]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "unknown"
    # "Photograph taken by User:X" style: prefer the line that names a user if present
    for ln in lines:
        if "User:" in ln:
            return ln.split("by")[-1].strip()[:100]
    return lines[0][:100]


def license_ok(short: str) -> bool:
    if not short or not OK_LICENSES.match(short):
        return False
    return not any(part in short.upper().split() or f"-{part}" in short.upper() for part in BAD_LICENSE_PARTS)


def search(query: str, limit: int) -> list[dict]:
    data = get({
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6, "gsrlimit": min(limit * 4, 50),
        "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1600,
    })
    out = []
    for page in (data.get("query", {}).get("pages", {})).values():
        info = (page.get("imageinfo") or [None])[0]
        if not info or info.get("mime") != "image/jpeg" or info.get("width", 0) < 1000:
            continue
        meta = info.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if not license_ok(lic):
            continue
        out.append({
            "title": page["title"],
            "url": info.get("thumburl") or info["url"],
            "page": info.get("descriptionurl", ""),
            "author": clean_author(meta.get("Artist", {}).get("value", "")),
            "license": lic,
        })
    return out[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--per-query", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--set", choices=["first", "more", "cities"], default="first", help="query set (use 'more' for the second round)")
    ap.add_argument("--max-total", type=int, default=0, help="stop after this many new images (0 = no limit)")
    args = ap.parse_args()
    queries = {"more": MORE_QUERIES, "cities": CITY_QUERIES}.get(args.set, QUERIES)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sources = Path("data/SOURCES.csv")
    seen = set()
    if sources.exists():
        seen = {r["source_page"] for r in csv.DictReader(sources.open())}
    new_file = not sources.exists()
    f = sources.open("a", newline="")
    w = csv.writer(f)
    if new_file:
        w.writerow(["filename", "focus", "source_page", "author", "license"])

    total = 0
    for focus, q in queries:
        if args.max_total and total >= args.max_total:
            break
        hits = [h for h in search(q, args.per_query) if h["page"] not in seen]
        print(f"[{focus}] '{q}': {len(hits)} usable new files")
        for h in hits:
            seen.add(h["page"])
            # Unique name: truncated title + hash of the page URL (long titles used to collide).
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", h["title"].removeprefix("File:").rsplit(".", 1)[0])[:60]
            name = f"{stem}_{hashlib.sha1(h['page'].encode()).hexdigest()[:6]}.jpg"
            known = (out / name).exists() or (Path("data/raw_rejected") / name).exists()
            if known:
                continue
            if args.max_total and total >= args.max_total:
                break
            if not args.dry_run:
                req = urllib.request.Request(h["url"], headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    (out / name).write_bytes(r.read())
                w.writerow([name, focus, h["page"], h["author"], h["license"]])
                f.flush()
                time.sleep(1.0)  # be polite to Wikimedia
            total += 1
    f.close()
    print(f"\nDone: {total} images {'(dry run)' if args.dry_run else 'saved to ' + str(out)}")


if __name__ == "__main__":
    main()
