#!/usr/bin/env python3
"""
List every paper (title + venue) whose publication year is 2026 (or another
year), combining the .txt and .csv outputs of find_venues.py.

Inputs (defaults match find_venues.py):
  papers_venues.txt                 lines like:  Title - Venue (2026)
  papers_venues_needs_review.csv    columns: title, venue, year, ...

Usage:
    python extract_year.py
    python extract_year.py --year 2025
    python extract_year.py --txt papers_venues.txt --csv papers_venues_needs_review.csv
"""
import argparse
import csv
import json
import re
from pathlib import Path

LINE_RE = re.compile(r"^(?P<head>.+?)\s*\((?P<year>\d{4}|Unknown)\)\s*$")


def norm(title):
    """Normalise a title so the same paper from both files is de-duplicated."""
    return re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()


def known_titles(csv_path, json_path):
    """Exact titles from the CSV and JSON, used to split txt lines unambiguously."""
    titles = set()
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as f:
            titles |= {(r.get("title") or "").strip() for r in csv.DictReader(f)}
    if json_path.exists():
        try:
            titles |= {(p.get("title") or "").strip() for p in json.loads(json_path.read_text(encoding="utf-8"))}
        except ValueError:
            pass
    titles.discard("")
    return sorted(titles, key=len, reverse=True)   # longest first


def read_txt(path, known):
    """Parse 'Title - Venue (Year)'. If the line starts with a known exact title,
    use it; otherwise fall back to splitting on the LAST ' - '."""
    rows = []
    if not path.exists():
        print(f"(skipping, not found: {path})")
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        m = LINE_RE.match(line.strip())
        if not m or " - " not in m.group("head"):
            continue
        head = m.group("head")
        for t in known:
            if head.startswith(t + " - "):
                title, venue = t, head[len(t) + 3:]
                break
        else:
            title, venue = head.rsplit(" - ", 1)
        rows.append({"title": title.strip(), "venue": venue.strip(),
                     "year": m.group("year"), "source": path.name})
    return rows


def read_csv(path):
    rows = []
    if not path.exists():
        print(f"(skipping, not found: {path})")
        return rows
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"title": (r.get("title") or "").strip(),
                         "venue": (r.get("venue") or "").strip(),
                         "year": str(r.get("year") or "").strip(),
                         "source": path.name})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="2026")
    ap.add_argument("--txt", default="papers_venues.txt")
    ap.add_argument("--csv", default="papers_venues_needs_review.csv")
    ap.add_argument("--json", default="papers_venues.json", help="optional; improves title/venue splitting")
    ap.add_argument("--out", default=None, help="output CSV (default: papers_<year>.csv)")
    args = ap.parse_args()

    known = known_titles(Path(args.csv), Path(args.json))
    rows = read_txt(Path(args.txt), known) + read_csv(Path(args.csv))

    seen, hits = set(), []
    for r in rows:
        if r["year"] != args.year or not r["title"]:
            continue
        key = norm(r["title"])
        if key in seen:
            continue
        seen.add(key)
        hits.append(r)

    hits.sort(key=lambda r: (r["venue"].casefold(), r["title"].casefold()))

    out = Path(args.out or f"papers_{args.year}.csv")
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["title", "venue", "year", "source"])
        w.writeheader()
        w.writerows(hits)

    print(f"\nRead {len(rows)} rows; {len(hits)} unique papers with year {args.year}:\n")
    for r in hits:
        print(f"{r['title']}  |  {r['venue']}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()