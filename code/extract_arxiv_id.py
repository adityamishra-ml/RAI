#!/usr/bin/env python3
"""
Map paper titles to arXiv IDs.

Usage:
    python get_arxiv_ids.py papers.csv                       # writes arxiv_ids.csv
    python get_arxiv_ids.py papers.csv -o out.csv -c Paper   # custom output / column

Input : CSV with a column (default "Paper") containing paper titles.
Output: CSV with columns "title" and "arxiv_id" (empty arxiv_id if not found).
        Titles not found on arXiv are also printed at the end.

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
MATCH_THRESHOLD = 0.90   # title similarity needed to accept a match
DELAY_SECONDS = 3.0      # arXiv API etiquette: ~1 request every 3 seconds


def normalize(text: str) -> str:
    """Lowercase, strip accents/punctuation/extra whitespace for comparison."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def query_arxiv(search_query: str, max_results: int = 5, retries: int = 3):
    """Call the arXiv API and return a list of (title, arxiv_id) tuples."""
    params = {"search_query": search_query, "start": 0, "max_results": max_results}
    for attempt in range(retries):
        try:
            resp = requests.get(API_URL, params=params, timeout=30)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            results = []
            for entry in root.findall("atom:entry", NS):
                title = entry.find("atom:title", NS).text or ""
                title = re.sub(r"\s+", " ", title).strip()
                url = entry.find("atom:id", NS).text or ""
                # e.g. http://arxiv.org/abs/2510.12586v2 -> 2510.12586
                arxiv_id = re.sub(r"v\d+$", "", url.rsplit("/abs/", 1)[-1])
                results.append((title, arxiv_id))
            return results
        except (requests.RequestException, ET.ParseError) as e:
            print(f"  [warn] request failed ({e}); retry {attempt + 1}/{retries}")
            time.sleep(DELAY_SECONDS * (attempt + 2))
    return []


def find_arxiv_id(title: str):
    """Return (arxiv_id, matched_title, score) or (None, None, best_score)."""
    clean = normalize(title)
    queries = [
        f'ti:"{clean}"',                                   # exact-ish title phrase
        " AND ".join(f"all:{w}" for w in clean.split()[:12]),  # keyword fallback
    ]
    best = (None, None, 0.0)
    for q in queries:
        for cand_title, cand_id in query_arxiv(q):
            score = similarity(title, cand_title)
            if score > best[2]:
                best = (cand_id, cand_title, score)
        time.sleep(DELAY_SECONDS)
        if best[2] >= MATCH_THRESHOLD:
            break
    if best[2] >= MATCH_THRESHOLD:
        return best
    return (None, None, best[2])


def main():
    parser = argparse.ArgumentParser(description="Find arXiv IDs from paper titles.")
    parser.add_argument("-input_csv", default="/home/aditya.m11/tcs/p1_rai/sample_set.csv", help="CSV file containing paper titles")
    parser.add_argument("-o", "--output", default="arxiv_ids.csv", help="output CSV path")
    parser.add_argument("-c", "--column", default="Paper", help="title column name")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.column not in df.columns:
        raise SystemExit(f"Column '{args.column}' not found. Columns: {list(df.columns)}")

    titles = df[args.column].dropna().astype(str).str.strip().drop_duplicates().tolist()
    rows, not_found = [], []

    for i, title in enumerate(titles, 1):
        arxiv_id, matched, score = find_arxiv_id(title)
        if arxiv_id:
            print(f"[{i}/{len(titles)}] {arxiv_id}  <- {title}  (match {score:.2f})")
        else:
            print(f"[{i}/{len(titles)}] NOT FOUND (best match {score:.2f}): {title}")
            not_found.append(title)
        rows.append({"title": title, "arxiv_id": arxiv_id or ""})

    pd.DataFrame(rows, columns=["title", "arxiv_id"]).to_csv(args.output, index=False)
    print(f"\nSaved {len(rows)} rows to {args.output}")

    if not_found:
        print(f"\n{len(not_found)} paper(s) not found on arXiv:")
        for t in not_found:
            print(f"  - {t}")
    else:
        print("\nAll papers were found on arXiv.")


if __name__ == "__main__":
    main()