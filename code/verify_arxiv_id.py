#!/usr/bin/env python3
"""
Verify that each arXiv ID in a CSV points to the paper title listed next to it.

Usage:
    python verify_arxiv_ids.py arxiv_ids.csv                  # writes arxiv_check.csv
    python verify_arxiv_ids.py arxiv_ids.csv -o check.csv

Input : CSV/TSV with columns "title" and "arxiv_id" (delimiter is auto-detected).
Output: CSV with title, arxiv_id (repaired), arxiv_title, similarity, status, arxiv_url.
        status is one of: MATCH, MISMATCH, ID_NOT_FOUND, MALFORMED_ID, MISSING_ID.

Requires: pip install requests pandas
"""
import argparse
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher

import pandas as pd
import requests

API_URL = "http://export.arxiv.org/api/query"
NS = {"atom": "http://www.w3.org/2005/Atom"}
THRESHOLD = 0.90       # similarity at/above this counts as a MATCH
BATCH_SIZE = 20        # IDs per API request
DELAY_SECONDS = 3.0    # arXiv API etiquette


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def repair_id(raw) -> tuple[str, bool]:
    """
    Clean an arXiv ID and repair trailing zeros lost when a spreadsheet/pandas
    read it as a number (e.g. 2412.15200 -> 2412.152, 2510.14630 -> 2510.1463).
    New-style IDs from 1501 onward have exactly 5 digits after the dot.
    Returns (id, was_repaired).
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "", False
    s = str(raw).strip()
    s = re.sub(r"^(arxiv:|https?://arxiv\.org/(abs|pdf)/)", "", s, flags=re.I)
    s = re.sub(r"(v\d+)?(\.pdf)?$", "", s)  # drop version / .pdf suffix
    m = re.fullmatch(r"(\d{4})\.(\d{1,5})", s)
    if not m:
        return s, False
    yymm, num = m.groups()
    if int(yymm) >= 1501 and len(num) < 5:
        return f"{yymm}.{num.ljust(5, '0')}", True
    return s, False


def fetch_titles(ids: list[str], retries: int = 3) -> dict[str, str]:
    """Return {arxiv_id: title} for the IDs that exist on arXiv."""
    params = {"id_list": ",".join(ids), "max_results": len(ids)}
    for attempt in range(retries):
        try:
            resp = requests.get(API_URL, params=params, timeout=30)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            found = {}
            for entry in root.findall("atom:entry", NS):
                url = entry.find("atom:id", NS).text or ""
                if "api/errors" in url:   # arXiv's way of reporting a bad ID
                    continue
                aid = re.sub(r"v\d+$", "", url.rsplit("/abs/", 1)[-1])
                title = re.sub(r"\s+", " ", entry.find("atom:title", NS).text or "").strip()
                found[aid] = title
            return found
        except (requests.RequestException, ET.ParseError) as e:
            print(f"  [warn] request failed ({e}); retry {attempt + 1}/{retries}")
            time.sleep(DELAY_SECONDS * (attempt + 2))
    return {}


def main():
    ap = argparse.ArgumentParser(description="Verify arXiv IDs against titles.")
    ap.add_argument("--input_csv", default="updated_arxiv_id.csv")
    ap.add_argument("-o", "--output", default="verify_arxiv.csv")
    ap.add_argument("--fixed-output", default="final_arxiv_ids.csv",
                    help="clean CSV (title, arxiv_id, status) with trailing zeros repaired")
    ap.add_argument("--title-col", default="title")
    ap.add_argument("--id-col", default="arxiv_id")
    args = ap.parse_args()

    # dtype=str is essential: it stops pandas turning "2412.15200" into 2412.152
    df = pd.read_csv(args.input_csv, sep=None, engine="python", dtype=str)
    for col in (args.title_col, args.id_col):
        if col not in df.columns:
            raise SystemExit(f"Column '{col}' not found. Columns: {list(df.columns)}")

    records = []
    for _, row in df.iterrows():
        aid, repaired = repair_id(row[args.id_col])
        records.append({
            "title": str(row[args.title_col]).strip(),
            "arxiv_id": aid,
            "id_repaired": repaired,
            "arxiv_title": "",
            "similarity": "",
            "status": "",
        })

    valid = [r for r in records if r["arxiv_id"]
             and re.fullmatch(r"\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7}", r["arxiv_id"])]
    unique_ids = sorted({r["arxiv_id"] for r in valid})

    lookup: dict[str, str] = {}
    for i in range(0, len(unique_ids), BATCH_SIZE):
        batch = unique_ids[i:i + BATCH_SIZE]
        print(f"Fetching {i + 1}-{i + len(batch)} of {len(unique_ids)} ...")
        lookup.update(fetch_titles(batch))
        time.sleep(DELAY_SECONDS)

    for r in records:
        aid = r["arxiv_id"]
        if not aid:
            r["status"] = "MISSING_ID"
        elif r not in valid:
            r["status"] = "MALFORMED_ID"
        elif aid not in lookup:
            r["status"] = "ID_NOT_FOUND"
        else:
            r["arxiv_title"] = lookup[aid]
            score = similarity(r["title"], lookup[aid])
            r["similarity"] = round(score, 3)
            r["status"] = "MATCH" if score >= THRESHOLD else "MISMATCH"
        r["arxiv_url"] = f"https://arxiv.org/abs/{aid}" if aid else ""

    out = pd.DataFrame(records)[
        ["title", "arxiv_id", "id_repaired", "arxiv_title", "similarity", "status", "arxiv_url"]
    ]
    out.to_csv(args.output, index=False)
    out[["title", "arxiv_id", "status"]].to_csv(args.fixed_output, index=False)

    print(f"\nSaved {len(out)} rows to {args.output}")
    print(f"Saved repaired IDs to {args.fixed_output} (use this for TeX extraction)")
    print(out["status"].value_counts().to_string())

    repaired = out[out["id_repaired"]]
    if len(repaired):
        print(f"\n{len(repaired)} ID(s) had lost trailing zeros and were repaired:")
        for _, r in repaired.iterrows():
            print(f"  {r['arxiv_id']}  <- {r['title']}")

    flagged = out[out["status"] != "MATCH"]
    if len(flagged):
        print(f"\n{len(flagged)} row(s) need manual verification:")
        for _, r in flagged.iterrows():
            print(f"\n  [{r['status']}] {r['arxiv_id']}  (similarity: {r['similarity']})")
            print(f"    CSV title  : {r['title']}")
            if r["arxiv_title"]:
                print(f"    arXiv title: {r['arxiv_title']}")
            print(f"    {r['arxiv_url']}")
    else:
        print("\nAll titles match their arXiv IDs.")


if __name__ == "__main__":
    main()