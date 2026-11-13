#!/usr/bin/env python3
"""
Find where the papers on reproducedpapers.org were published.

Reads firestore_papers_cache.json (created by your earlier script) and resolves
venue + year using, in order:
  1. URL rules   - venue/year parsed from urlAbstract / urlPDF (no API calls)
  2. OpenAlex    - title search, free, no key
  3. Crossref    - title search, free, no key

Results are cached in venue_lookup_cache.json, so you can stop and re-run
without repeating work.

Usage:
    python find_venues.py --email you@example.com
    python find_venues.py --email you@example.com --refresh   # ignore lookup cache
    python find_venues.py --no-api                            # URL rules only
    python find_venues.py --email you@example.com --openalex-key YOUR_KEY
"""
import argparse
import csv
import html
import json
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import requests
from tqdm import tqdm

PAPERS_FILE = Path("firestore_papers_cache.json")
LOOKUP_CACHE = Path("venue_lookup_cache.json")
OUT_TXT = Path("papers_venues.txt")
OUT_JSON = Path("papers_venues.json")
OUT_CSV = Path("papers_venues_needs_review.csv")

SIMILARITY_THRESHOLD = 0.88
OPENALEX_URL = "https://api.openalex.org/works"
CROSSREF_URL = "https://api.crossref.org/works"

SESSION = requests.Session()
OPENALEX_KEY = os.getenv("OPENALEX_API_KEY", "").strip()
DISABLED = set()          # services switched off for this run (quota / auth problems)


# ----------------------------------------------------------------------------
# Title helpers
# ----------------------------------------------------------------------------
def strip_nul(obj):
    if isinstance(obj, str):
        return obj.replace("\x00", "")
    if isinstance(obj, list):
        return [strip_nul(x) for x in obj]
    if isinstance(obj, dict):
        return {k: strip_nul(v) for k, v in obj.items()}
    return obj

def clean_title(title):
    """Remove suffixes the site users added, e.g. '- Group 57', '(Group33)'."""
    t = re.sub(r"\s+", " ", str(title)).strip()
    t = re.sub(r"\s*[-–]\s*Group\s*\d+\s*$", "", t, flags=re.I)
    t = re.sub(r"\s*\(\s*Group\s*\d+\s*\)\s*$", "", t, flags=re.I)
    t = re.sub(r"^Reproduction of\s+", "", t, flags=re.I)
    return t.strip()


def normalize(title):
    t = html.unescape(str(title)).casefold()
    t = t.replace("–", "-").replace("—", "-").replace("’", "'")
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def similarity(a, b):
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    seq = SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jac = len(ta & tb) / len(ta | tb) if (ta or tb) else 0.0
    return max(seq, 0.65 * seq + 0.35 * jac)


# ----------------------------------------------------------------------------
# Layer 1: URL rules
# ----------------------------------------------------------------------------
NATURE_JOURNALS = {
    "s41598": "Scientific Reports",
    "s42256": "Nature Machine Intelligence",
    "s41540": "npj Systems Biology and Applications",
}


def venue_from_urls(paper):
    """Return (venue, year_or_None) if the links reveal it, else None."""
    for url in (paper.get("urlAbstract") or "", paper.get("urlPDF") or ""):
        low = url.strip().lower()
        if not low:
            continue

        m = re.search(r"proceedings\.neurips\.cc/paper(?:_files/paper)?/(\d{4})/", low)
        if m:
            return "NeurIPS", int(m.group(1))

        m = re.search(r"openaccess\.thecvf\.com/content/([a-z]+)(\d{4})(w)?/", low)
        if m:
            name = m.group(1).upper() + (" Workshops" if m.group(3) else "")
            return name, int(m.group(2))

        m = re.search(r"openaccess\.thecvf\.com/content_([a-z]+)_(\d{4})/", low)
        if m:
            return m.group(1).upper(), int(m.group(2))

        m = re.search(r"usenix\.org/.*sec(\d{2})", low)
        if m:
            return "USENIX Security", 2000 + int(m.group(1))

        m = re.search(r"bmvc(\d{4})-conference\.com", low)
        if m:
            return "BMVC", int(m.group(1))

        m = re.search(r"jmlr\.org/papers/(?:volume|v)(\d+)/", low)
        if m:
            return "JMLR", 1999 + int(m.group(1))

        m = re.search(r"nature\.com/articles/(s\d{5})-(\d{2,3})-", low)
        if m and m.group(1) in NATURE_JOURNALS:
            return NATURE_JOURNALS[m.group(1)], 2000 + int(m.group(2))

        m = re.search(r"mdpi\.com/1424-8220/(\d+)/", low)
        if m:
            return "Sensors", 2000 + int(m.group(1))

        m = re.search(r"hess\.copernicus\.org/articles/\d+/\d+/(\d{4})/", low)
        if m:
            return "Hydrology and Earth System Sciences", int(m.group(1))

        m = re.search(r"cs231n\.stanford\.edu/reports/(\d{4})", low)
        if m:
            return "Stanford CS231n course report", int(m.group(1))

        if "pnas.org/" in low:
            return "PNAS", None
        if "academic.oup.com/bioinformatics" in low:
            return "Bioinformatics", None
    return None


# ----------------------------------------------------------------------------
# HTTP helper
# ----------------------------------------------------------------------------
class Throttled(Exception):
    """Service is rate-limited, out of quota, or rejecting our key."""


def get_json(url, params, name, retries=3, max_wait=30):
    """
    GET and parse JSON. Returns None for 'no usable answer'.
    Raises Throttled when the service refuses us, instead of sleeping for
    minutes/hours in silence (this is what made the old version look frozen).
    """
    delay = 2.0
    for attempt in range(1, retries + 1):
        try:
            r = SESSION.get(url, params=params, timeout=(10, 30))
        except requests.RequestException as e:
            print(f"\n[{name}] {e.__class__.__name__}; retry {attempt}/{retries}", flush=True)
            time.sleep(delay)
            delay *= 2
            continue

        if r.status_code in (401, 402, 403):
            raise Throttled(f"{name}: HTTP {r.status_code} (bad key or daily budget used up)")
        if r.status_code == 429:
            try:
                wait = float(r.headers.get("Retry-After", delay))
            except ValueError:
                wait = delay
            if wait > max_wait:
                raise Throttled(f"{name}: HTTP 429, asked to wait {wait:.0f}s (quota used up)")
            print(f"\n[{name}] rate limited, waiting {wait:.0f}s...", flush=True)
            time.sleep(wait)
            delay *= 2
            continue
        if r.status_code >= 500:
            print(f"\n[{name}] HTTP {r.status_code}; retry {attempt}/{retries}", flush=True)
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code != 200:
            return None
        try:
            return r.json()
        except ValueError:
            return None
    raise Throttled(f"{name}: no usable response after {retries} attempts")


# ----------------------------------------------------------------------------
# Layer 2: OpenAlex
# ----------------------------------------------------------------------------
def openalex_venue(work):
    """Pick the best non-preprint venue from an OpenAlex work."""
    candidates = [work.get("primary_location")] + (work.get("locations") or [])
    preprint = None
    for loc in candidates:
        src = (loc or {}).get("source") or {}
        name = src.get("display_name")
        if not name:
            continue
        if src.get("type") in ("journal", "conference", "book series", "ebook platform"):
            return name, False
        if preprint is None:
            preprint = name
    if preprint:
        return preprint, True
    return None, False


def lookup_openalex(title, email):
    params = {
        "search": title,
        "per-page": 5,
        "select": "title,display_name,publication_year,doi,type,primary_location,locations",
    }
    if OPENALEX_KEY:
        params["api_key"] = OPENALEX_KEY
    elif email:
        params["mailto"] = email
    data = get_json(OPENALEX_URL, params, "OpenAlex")
    if not data:
        return None
    best, best_score = None, 0.0
    for work in data.get("results") or []:
        score = similarity(title, work.get("display_name") or work.get("title") or "")
        if score > best_score:
            best, best_score = work, score
    if not best or best_score < SIMILARITY_THRESHOLD:
        return {"status": "No confident match", "similarity": round(best_score, 3),
                "matchedTitle": (best or {}).get("display_name")}
    venue, is_preprint = openalex_venue(best)
    return {
        "status": "Matched (preprint only)" if is_preprint else "Matched",
        "venue": venue,
        "year": best.get("publication_year"),
        "similarity": round(best_score, 3),
        "matchedTitle": best.get("display_name"),
        "doi": best.get("doi"),
        "source": "openalex",
    }


# ----------------------------------------------------------------------------
# Layer 3: Crossref
# ----------------------------------------------------------------------------
def lookup_crossref(title, email):
    params = {"query.title": title, "rows": 5,
              "select": "title,container-title,issued,type,DOI"}
    if email:
        params["mailto"] = email
    data = get_json(CROSSREF_URL, params, "Crossref")
    items = ((data or {}).get("message") or {}).get("items") or []
    best, best_score = None, 0.0
    for item in items:
        t = (item.get("title") or [""])[0]
        score = similarity(title, t)
        if score > best_score:
            best, best_score = item, score
    if not best or best_score < SIMILARITY_THRESHOLD:
        return None
    container = (best.get("container-title") or [None])[0]
    parts = ((best.get("issued") or {}).get("date-parts") or [[None]])[0]
    if not container:
        return None
    return {
        "status": "Matched",
        "venue": container,
        "year": parts[0] if parts else None,
        "similarity": round(best_score, 3),
        "matchedTitle": (best.get("title") or [""])[0],
        "doi": best.get("DOI"),
        "source": "crossref",
    }


# ----------------------------------------------------------------------------
# Resolve one paper
# ----------------------------------------------------------------------------
def safe_lookup(service, fn, title, email):
    """Run one lookup. Returns (result, ok). ok=False means a transient failure."""
    if service in DISABLED:
        return None, False
    try:
        return fn(title, email), True
    except Throttled as e:
        print(f"\n!! {e}\n!! Skipping {service} for the rest of this run.", flush=True)
        DISABLED.add(service)
        return None, False


def resolve(paper, email, use_api):
    title = clean_title(paper["title"])
    rule = venue_from_urls(paper)
    result = {}
    if rule:
        venue, year = rule
        result.update(venue=venue, year=year, status="Matched",
                      source="url-rule", similarity=1.0)
        if year is not None or not use_api:
            return result

    if not use_api:
        return {"venue": "Unknown", "year": "Unknown",
                "status": "Lookup skipped", "source": None}

    oa, oa_ok = safe_lookup("openalex", lookup_openalex, title, email)
    time.sleep(0.2)
    if oa and oa["status"].startswith("Matched") and oa["status"] != "Matched (preprint only)":
        if rule:
            result["year"] = oa["year"]
            return result
        return oa

    cr, cr_ok = safe_lookup("crossref", lookup_crossref, title, email)
    time.sleep(0.2)
    if cr:
        if rule:
            result["year"] = cr["year"]
            return result
        return cr

    if rule:
        return result
    if oa and oa["status"] == "Matched (preprint only)":
        return oa

    base = oa or {"status": "No candidates"}
    base.setdefault("venue", "Unknown")
    base.setdefault("year", "Unknown")
    if not (oa_ok and cr_ok):
        # A service failed, so "no match" is not trustworthy: do NOT cache this.
        base["status"] = "Lookup incomplete"
        base["_incomplete"] = True
    return base


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", default="", help="contact email for OpenAlex/Crossref polite pool")
    ap.add_argument("--refresh", action="store_true", help="ignore lookup cache")
    ap.add_argument("--no-api", action="store_true", help="URL rules only")
    ap.add_argument("--openalex-key", default="", help="free key from openalex.org/settings/api")
    args = ap.parse_args()
    global OPENALEX_KEY
    OPENALEX_KEY = args.openalex_key or OPENALEX_KEY
    if not args.no_api and not OPENALEX_KEY:
        print("NOTE: no OpenAlex key set. Keyless use gets only ~$0.10/day of quota, "
              "which runs out after roughly a hundred lookups. Get a free key at "
              "https://openalex.org/settings/api and pass --openalex-key (or set OPENALEX_API_KEY).")

    papers = strip_nul(json.loads(PAPERS_FILE.read_text(encoding="utf-8")))
    cache = {}
    if LOOKUP_CACHE.exists() and not args.refresh:
        cache = json.loads(LOOKUP_CACHE.read_text(encoding="utf-8"))

    bar = tqdm(papers, desc="Resolving venues")
    for paper in bar:
        pid = paper["id"]
        if pid not in cache:
            bar.set_postfix_str(paper["title"][:40])
            res = resolve(paper, args.email, not args.no_api)
            if not res.pop("_incomplete", False):
                cache[pid] = res
                LOOKUP_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
            paper.update(res)
        else:
            paper.update(cache[pid])
        paper.setdefault("venue", "Unknown")
        paper.setdefault("year", "Unknown")
        if paper.get("year") is None:
            paper["year"] = "Unknown"

    with OUT_TXT.open("w", encoding="utf-8") as f:
        for p in papers:
            f.write(f"{p['title']} - {p['venue']} ({p['year']})\n")
    OUT_JSON.write_text(json.dumps(papers, ensure_ascii=False, indent=2), encoding="utf-8")

    review = [p for p in papers if p.get("status") != "Matched"]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "title", "matchedTitle", "venue", "year",
                                          "similarity", "status", "urlAbstract", "urlPDF"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(review)

    by_src = {}
    for p in papers:
        by_src[p.get("source")] = by_src.get(p.get("source"), 0) + 1
    print(f"\nTotal: {len(papers)} | confident: {len(papers) - len(review)} | review: {len(review)}")
    print("By source:", by_src)
    print(f"Wrote {OUT_TXT}, {OUT_JSON}, {OUT_CSV}")


if __name__ == "__main__":
    main()