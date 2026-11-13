#!/usr/bin/env python3
import csv
import html
import json
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urljoin
import requests
from tqdm import tqdm
# ============================================================
# CONFIGURATION
# ============================================================
WEBSITE_URL = "https://reproducedpapers.org/papers"
WEBSITE_ORIGIN = "https://reproducedpapers.org"
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "").strip()
SEMANTIC_SCHOLAR_API = (
    "https://api.semanticscholar.org/graph/v1/paper/search"
)
SEMANTIC_SCHOLAR_API_KEY = os.getenv(
    "SEMANTIC_SCHOLAR_API_KEY", ""
).strip()
OUTPUT_FILE = Path("reproduced_papers.txt")
JSON_OUTPUT_FILE = Path("reproduced_papers.json")
REVIEW_OUTPUT_FILE = Path("reproduced_papers_needs_review.csv")
FIRESTORE_CACHE_FILE = Path("firestore_papers_cache.json")
SIMILARITY_THRESHOLD = 0.88
REQUEST_DELAY = 1.2
MAX_RETRIES = 5
HEADERS = {
    "User-Agent": (
        "PaperMetadataResearch/1.0 "
        "(metadata collection for research)"
    )
}
if SEMANTIC_SCHOLAR_API_KEY:
    HEADERS["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY
# ============================================================
# FIREBASE CONFIG DISCOVERY
# ============================================================
def discover_script_urls():
    """Download the site HTML and find deployed JS bundles."""
    response = requests.get(WEBSITE_ORIGIN, headers=HEADERS, timeout=30)
    response.raise_for_status()
    source = response.text

    # Capture the src attribute of every <script> tag that points to a .js file
    script_paths = re.findall(
        r"""<script[^>]*\bsrc\s*=\s*["']([^"']+\.js[^"']*)["']""",
        source,
        flags=re.IGNORECASE,
    )
    # Also catch modulepreload links used by some bundlers
    script_paths += re.findall(
        r"""<link[^>]*\bhref\s*=\s*["']([^"']+\.js[^"']*)["']""",
        source,
        flags=re.IGNORECASE,
    )

    urls = []
    for path in script_paths:
        url = urljoin(WEBSITE_ORIGIN + "/", html.unescape(path))
        if url not in urls:
            urls.append(url)
    return urls


def extract_project_id_from_javascript(javascript):
    patterns = [
        r"""["']?projectId["']?\s*:\s*["']([a-z0-9][a-z0-9\-]+)["']""",
        r"""["']?authDomain["']?\s*:\s*["']([a-z0-9\-]+)\.firebaseapp\.com["']""",
        r"""["']?storageBucket["']?\s*:\s*["']([a-z0-9\-]+)\.(?:appspot\.com|firebasestorage\.app)["']""",
        r"""([a-z0-9\-]+)\.firebaseapp\.com""",
    ]
    for pattern in patterns:
        match = re.search(pattern, javascript)
        if match:
            return match.group(1).strip()
    return None
def discover_firebase_project_id():
    """
    Find the public Firebase project ID in the deployed JS bundle.
    Firebase web configuration is normally embedded in a deployed
    React application, even if the repository contains only
    environment-variable placeholders.
    """
    if FIREBASE_PROJECT_ID:
        print(
            "Using FIREBASE_PROJECT_ID from environment:",
            FIREBASE_PROJECT_ID,
        )
        return FIREBASE_PROJECT_ID
    print("Discovering Firebase project ID from deployed JS bundles...")
    script_urls = discover_script_urls()
    if not script_urls:
        raise RuntimeError(
            "No JavaScript bundles were found in the website HTML."
        )
    for script_url in script_urls:
        print(f"Checking: {script_url}")
        try:
            response = requests.get(
                script_url,
                headers=HEADERS,
                timeout=60,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            print(f"Could not read bundle: {error}")
            continue
        project_id = extract_project_id_from_javascript(response.text)
        if project_id:
            print(f"Discovered Firebase project ID: {project_id}")
            return project_id
    raise RuntimeError(
        "Could not discover the Firebase project ID.\n"
        "Set it manually before running the script:\n\n"
        "  export FIREBASE_PROJECT_ID='your-project-id'\n"
    )
# ============================================================
# FIRESTORE VALUE DECODING
# ============================================================
def decode_firestore_value(value):
    """
    Convert Firestore REST value objects into ordinary Python values.
    """
    if value is None:
        return None
    if "nullValue" in value:
        return None
    if "stringValue" in value:
        return value["stringValue"]
    if "integerValue" in value:
        return int(value["integerValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "booleanValue" in value:
        return bool(value["booleanValue"])
    if "timestampValue" in value:
        return value["timestampValue"]
    if "referenceValue" in value:
        return value["referenceValue"]
    if "geoPointValue" in value:
        return value["geoPointValue"]
    if "bytesValue" in value:
        return value["bytesValue"]
    if "arrayValue" in value:
        values = value["arrayValue"].get("values", [])
        return [
            decode_firestore_value(item)
            for item in values
        ]
    if "mapValue" in value:
        fields = value["mapValue"].get("fields", {})
        return {
            key: decode_firestore_value(item)
            for key, item in fields.items()
        }
    return value
def decode_firestore_document(document):
    fields = document.get("fields", {})
    decoded = {
        key: decode_firestore_value(value)
        for key, value in fields.items()
    }
    full_name = document.get("name", "")
    decoded["id"] = full_name.rsplit("/", 1)[-1]
    decoded["firestoreName"] = full_name
    decoded["createTime"] = document.get("createTime")
    decoded["updateTime"] = document.get("updateTime")
    return decoded
# ============================================================
# FIRESTORE QUERY
# ============================================================
def firestore_query_url(project_id):
    return (
        "https://firestore.googleapis.com/v1/"
        f"projects/{project_id}/databases/(default)/documents:runQuery"
    )
def build_papers_query():
    """
    The Firestore rules permit non-admin paper listing when the query
    cannot return rejected documents.
    The React code uses:
        status in ['pending', 'published']
        orderBy createdAt desc
    The REST query reproduces those constraints.
    """
    return {
        "structuredQuery": {
            "from": [
                {
                    "collectionId": "papers",
                    "allDescendants": False,
                }
            ],
            "where": {
                "fieldFilter": {
                    "field": {
                        "fieldPath": "status"
                    },
                    "op": "IN",
                    "value": {
                        "arrayValue": {
                            "values": [
                                {
                                    "stringValue": "pending"
                                },
                                {
                                    "stringValue": "published"
                                },
                            ]
                        }
                    },
                }
            },
            "orderBy": [
                {
                    "field": {
                        "fieldPath": "createdAt"
                    },
                    "direction": "DESCENDING",
                }
            ],
        }
    }
def query_firestore(project_id):
    print("Querying Firestore papers collection...")
    response = requests.post(
        firestore_query_url(project_id),
        headers={
            **HEADERS,
            "Content-Type": "application/json",
        },
        json=build_papers_query(),
        timeout=120,
    )
    if response.status_code != 200:
        try:
            details = response.json()
        except ValueError:
            details = response.text
        raise RuntimeError(
            "Firestore query failed.\n"
            f"HTTP status: {response.status_code}\n"
            f"Response: {json.dumps(details, indent=2)}"
        )
    rows = response.json()
    papers = []
    for row in rows:
        document = row.get("document")
        # Firestore can return metadata-only rows.
        if not document:
            continue
        paper = decode_firestore_document(document)
        title = str(paper.get("title") or "").strip()
        if not title:
            continue
        paper["title"] = re.sub(r"\s+", " ", title)
        papers.append(paper)
    # Defensive deduplication by Firestore document ID.
    deduplicated = {}
    for paper in papers:
        deduplicated[paper["id"]] = paper
    papers = list(deduplicated.values())
    print(f"Retrieved {len(papers)} papers from Firestore.")
    return papers
def load_papers(project_id, refresh=False):
    """
    Use a local cache unless --refresh is supplied.
    """
    if FIRESTORE_CACHE_FILE.exists() and not refresh:
        print(
            "Loading Firestore records from cache:",
            FIRESTORE_CACHE_FILE,
        )
        with FIRESTORE_CACHE_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)
    papers = query_firestore(project_id)
    with FIRESTORE_CACHE_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            papers,
            file,
            ensure_ascii=False,
            indent=2,
        )
    print("Firestore cache saved:", FIRESTORE_CACHE_FILE)
    return papers
# ============================================================
# TITLE MATCHING
# ============================================================
def normalize_title(title):
    title = html.unescape(str(title))
    title = title.casefold()
    # Normalize common punctuation before deleting symbols.
    title = title.replace("–", "-")
    title = title.replace("—", "-")
    title = title.replace("’", "'")
    title = re.sub(r"[^a-z0-9]+", " ", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip()
def title_tokens(title):
    return set(normalize_title(title).split())
def title_similarity(title1, title2):
    normalized1 = normalize_title(title1)
    normalized2 = normalize_title(title2)
    if not normalized1 or not normalized2:
        return 0.0
    sequence_score = SequenceMatcher(
        None,
        normalized1,
        normalized2,
    ).ratio()
    tokens1 = title_tokens(title1)
    tokens2 = title_tokens(title2)
    if tokens1 or tokens2:
        jaccard_score = (
            len(tokens1 & tokens2)
            / len(tokens1 | tokens2)
        )
    else:
        jaccard_score = 0.0
    # Sequence matching handles word order well. Jaccard matching
    # helps when punctuation or subtitles differ slightly.
    return max(
        sequence_score,
        0.65 * sequence_score + 0.35 * jaccard_score,
    )
# ============================================================
# SEMANTIC SCHOLAR
# ============================================================
def semantic_scholar_request(params):
    retry_delay = 2.0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                SEMANTIC_SCHOLAR_API,
                params=params,
                headers=HEADERS,
                timeout=30,
            )
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait_seconds = float(retry_after)
                except (TypeError, ValueError):
                    wait_seconds = retry_delay
                print(
                    "\nSemantic Scholar rate limit reached. "
                    f"Waiting {wait_seconds:.1f} seconds..."
                )
                time.sleep(wait_seconds)
                retry_delay *= 2
                continue
            if 500 <= response.status_code < 600:
                print(
                    "\nSemantic Scholar server error "
                    f"{response.status_code}. "
                    f"Retry {attempt}/{MAX_RETRIES}..."
                )
                time.sleep(retry_delay)
                retry_delay *= 2
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            if attempt == MAX_RETRIES:
                raise
            print(
                f"\nRequest failed: {error}. "
                f"Retry {attempt}/{MAX_RETRIES}..."
            )
            time.sleep(retry_delay)
            retry_delay *= 2
    raise RuntimeError("Semantic Scholar request exhausted retries.")
def candidate_venue(candidate):
    publication_venue = candidate.get("publicationVenue") or {}
    return (
        publication_venue.get("name")
        or candidate.get("venue")
        or "Unknown"
    )
def search_publication(paper_title):
    params = {
        "query": paper_title,
        "limit": 10,
        "fields": (
            "paperId,title,venue,year,publicationVenue,"
            "externalIds,url"
        ),
    }
    try:
        data = semantic_scholar_request(params)
    except requests.RequestException as error:
        print(f"\nAPI error for {paper_title}: {error}")
        return {
            "matchedTitle": None,
            "venue": "Unknown",
            "year": "Unknown",
            "similarity": 0.0,
            "semanticScholarPaperId": None,
            "semanticScholarUrl": None,
            "externalIds": {},
            "matchStatus": "API error",
        }
    candidates = data.get("data") or []
    scored_candidates = []
    for candidate in candidates:
        candidate_title = candidate.get("title") or ""
        score = title_similarity(
            paper_title,
            candidate_title,
        )
        scored_candidates.append(
            (score, candidate)
        )
    scored_candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )
    if not scored_candidates:
        return {
            "matchedTitle": None,
            "venue": "Unknown",
            "year": "Unknown",
            "similarity": 0.0,
            "semanticScholarPaperId": None,
            "semanticScholarUrl": None,
            "externalIds": {},
            "matchStatus": "No candidates",
        }
    best_score, best_match = scored_candidates[0]
    common_fields = {
        "matchedTitle": best_match.get("title"),
        "venue": candidate_venue(best_match),
        "year": best_match.get("year") or "Unknown",
        "similarity": round(best_score, 3),
        "semanticScholarPaperId": best_match.get("paperId"),
        "semanticScholarUrl": best_match.get("url"),
        "externalIds": best_match.get("externalIds") or {},
    }
    if best_score < SIMILARITY_THRESHOLD:
        return {
            **common_fields,
            "venue": "Unknown",
            "year": "Unknown",
            "matchStatus": "Needs manual verification",
        }
    common_fields["matchStatus"] = "Matched"
    return common_fields
# ============================================================
# OUTPUT
# ============================================================
def generate_outputs(papers):
    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        for paper in papers:
            title = paper["title"]
            venue = paper.get("venue", "Unknown")
            year = paper.get("year", "Unknown")
            file.write(f"{title} - {venue} ({year})\n")
    with JSON_OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            papers,
            file,
            ensure_ascii=False,
            indent=2,
        )
    unmatched = [
        paper
        for paper in papers
        if paper.get("matchStatus") != "Matched"
    ]
    with REVIEW_OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        fieldnames = [
            "firestoreId",
            "originalTitle",
            "candidateTitle",
            "similarity",
            "status",
            "urlAbstract",
            "urlPDF",
        ]
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        for paper in unmatched:
            writer.writerow(
                {
                    "firestoreId": paper.get("id"),
                    "originalTitle": paper.get("title"),
                    "candidateTitle": paper.get("matchedTitle"),
                    "similarity": paper.get("similarity"),
                    "status": paper.get("matchStatus"),
                    "urlAbstract": paper.get("urlAbstract"),
                    "urlPDF": paper.get("urlPDF"),
                }
            )
    print(f"\nText output: {OUTPUT_FILE}")
    print(f"Full JSON output: {JSON_OUTPUT_FILE}")
    print(f"Manual-review CSV: {REVIEW_OUTPUT_FILE}")
# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(
        description=(
            "Fetch reproducedpapers.org paper records from "
            "Firestore and identify their publication venues."
        )
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help=(
            "Ignore the Firestore cache and download the "
            "paper records again."
        ),
    )
    parser.add_argument(
        "--skip-semantic-scholar",
        action="store_true",
        help=(
            "Only retrieve Firestore records without looking "
            "up publication venues."
        ),
    )
    args = parser.parse_args()
    project_id = discover_firebase_project_id()
    papers = load_papers(
        project_id,
        refresh=args.refresh,
    )
    if not papers:
        print("No papers were returned by Firestore.")
        return
    if args.skip_semantic_scholar:
        for paper in papers:
            paper.update(
                {
                    "venue": "Unknown",
                    "year": "Unknown",
                    "similarity": 0.0,
                    "matchStatus": "Lookup skipped",
                }
            )
    else:
        for paper in tqdm(
            papers,
            desc="Finding publication venues",
        ):
            metadata = search_publication(
                paper["title"]
            )
            paper.update(metadata)
            tqdm.write(
                "\n"
                f"Title: {paper['title']}\n"
                f"Candidate: {paper.get('matchedTitle')}\n"
                f"Venue: {paper.get('venue')}\n"
                f"Year: {paper.get('year')}\n"
                f"Similarity: {paper.get('similarity')}\n"
                f"Status: {paper.get('matchStatus')}"
            )
            time.sleep(REQUEST_DELAY)
    generate_outputs(papers)
    matched = sum(
        paper.get("matchStatus") == "Matched"
        for paper in papers
    )
    print(f"\nTotal papers: {len(papers)}")
    print(f"Matched: {matched}")
    print(f"Needs review: {len(papers) - matched}")
if __name__ == "__main__":
    main()



# !/usr/bin/env python3

# import html
# import json
# import os
# import re
# from pathlib import Path
# from urllib.parse import urljoin

# import requests

# # ============================================================
# # CONFIGURATION
# # ============================================================

# WEBSITE_URL = "https://reproducedpapers.org/papers"
# WEBSITE_ORIGIN = "https://reproducedpapers.org"

# FIREBASE_PROJECT_ID = os.getenv(
#     "FIREBASE_PROJECT_ID", ""
# ).strip()

# JSON_OUTPUT_FILE = Path("papers_list.json")
# FIRESTORE_CACHE_FILE = Path("firestore_papers_cache.json")

# HEADERS = {
#     "User-Agent": (
#         "PaperMetadataResearch/1.0 "
#         "(metadata collection for research)"
#     )
# }


# # ============================================================
# # FIREBASE CONFIG DISCOVERY
# # ============================================================

# def discover_script_urls():
#     """Download the site HTML and find deployed JS bundles."""

#     response = requests.get(
#         WEBSITE_ORIGIN,
#         headers=HEADERS,
#         timeout=30
#     )
#     response.raise_for_status()

#     source = response.text

#     script_paths = re.findall(
#         r"""<script[^>]*\bsrc\s*=\s*["']([^"']+\.js[^"']*)["']""",
#         source,
#         flags=re.IGNORECASE,
#     )

#     script_paths += re.findall(
#         r"""<link[^>]*\bhref\s*=\s*["']([^"']+\.js[^"']*)["']""",
#         source,
#         flags=re.IGNORECASE,
#     )

#     urls = []

#     for path in script_paths:
#         url = urljoin(
#             WEBSITE_ORIGIN + "/",
#             html.unescape(path)
#         )

#         if url not in urls:
#             urls.append(url)

#     return urls


# def extract_project_id_from_javascript(javascript):

#     patterns = [
#         r"""["']?projectId["']?\s*:\s*["']([a-z0-9][a-z0-9\-]+)["']""",

#         r"""["']?authDomain["']?\s*:\s*["']([a-z0-9\-]+)\.firebaseapp\.com["']""",

#         r"""["']?storageBucket["']?\s*:\s*["']([a-z0-9\-]+)\.(?:appspot\.com|firebasestorage\.app)["']""",

#         r"""([a-z0-9\-]+)\.firebaseapp\.com""",
#     ]

#     for pattern in patterns:
#         match = re.search(pattern, javascript)

#         if match:
#             return match.group(1).strip()

#     return None


# def discover_firebase_project_id():
#     """
#     Discover the public Firebase project ID
#     from the deployed JavaScript bundles.
#     """

#     if FIREBASE_PROJECT_ID:
#         print(
#             "Using FIREBASE_PROJECT_ID from environment:",
#             FIREBASE_PROJECT_ID,
#         )

#         return FIREBASE_PROJECT_ID

#     print(
#         "Discovering Firebase project ID "
#         "from deployed JS bundles..."
#     )

#     script_urls = discover_script_urls()

#     if not script_urls:
#         raise RuntimeError(
#             "No JavaScript bundles were found in the website HTML."
#         )

#     for script_url in script_urls:

#         print(f"Checking: {script_url}")

#         try:
#             response = requests.get(
#                 script_url,
#                 headers=HEADERS,
#                 timeout=60,
#             )

#             response.raise_for_status()

#         except requests.RequestException as error:

#             print(f"Could not read bundle: {error}")

#             continue

#         project_id = extract_project_id_from_javascript(
#             response.text
#         )

#         if project_id:

#             print(
#                 f"Discovered Firebase project ID: {project_id}"
#             )

#             return project_id

#     raise RuntimeError(
#         "Could not discover the Firebase project ID.\n"
#         "Set it manually before running the script:\n\n"
#         "export FIREBASE_PROJECT_ID='your-project-id'\n"
#     )


# # ============================================================
# # FIRESTORE VALUE DECODING
# # ============================================================

# def decode_firestore_value(value):
#     """
#     Convert Firestore REST value objects
#     into ordinary Python values.
#     """

#     if value is None:
#         return None

#     if "nullValue" in value:
#         return None

#     if "stringValue" in value:
#         return value["stringValue"]

#     if "integerValue" in value:
#         return int(value["integerValue"])

#     if "doubleValue" in value:
#         return float(value["doubleValue"])

#     if "booleanValue" in value:
#         return bool(value["booleanValue"])

#     if "timestampValue" in value:
#         return value["timestampValue"]

#     if "referenceValue" in value:
#         return value["referenceValue"]

#     if "geoPointValue" in value:
#         return value["geoPointValue"]

#     if "bytesValue" in value:
#         return value["bytesValue"]

#     if "arrayValue" in value:

#         values = value["arrayValue"].get("values", [])

#         return [
#             decode_firestore_value(item)
#             for item in values
#         ]

#     if "mapValue" in value:

#         fields = value["mapValue"].get("fields", {})

#         return {
#             key: decode_firestore_value(item)
#             for key, item in fields.items()
#         }

#     return value


# def decode_firestore_document(document):

#     fields = document.get("fields", {})

#     decoded = {
#         key: decode_firestore_value(value)
#         for key, value in fields.items()
#     }

#     full_name = document.get("name", "")

#     decoded["id"] = full_name.rsplit("/", 1)[-1]

#     decoded["firestoreName"] = full_name

#     decoded["createTime"] = document.get("createTime")

#     decoded["updateTime"] = document.get("updateTime")

#     return decoded


# # ============================================================
# # FIRESTORE QUERY
# # ============================================================

# def firestore_query_url(project_id):

#     return (
#         "https://firestore.googleapis.com/v1/"
#         f"projects/{project_id}/databases/(default)/documents:runQuery"
#     )


# def build_papers_query():
#     """
#     Reproduce the website's Firestore query:

#         status in ['pending', 'published']
#         orderBy createdAt desc
#     """

#     return {
#         "structuredQuery": {

#             "from": [
#                 {
#                     "collectionId": "papers",
#                     "allDescendants": False,
#                 }
#             ],

#             "where": {

#                 "fieldFilter": {

#                     "field": {
#                         "fieldPath": "status"
#                     },

#                     "op": "IN",

#                     "value": {

#                         "arrayValue": {

#                             "values": [
#                                 {
#                                     "stringValue": "pending"
#                                 },
#                                 {
#                                     "stringValue": "published"
#                                 },
#                             ]
#                         }
#                     },
#                 }
#             },

#             "orderBy": [
#                 {
#                     "field": {
#                         "fieldPath": "createdAt"
#                     },

#                     "direction": "DESCENDING",
#                 }
#             ],
#         }
#     }


# def query_firestore(project_id):

#     print("Querying Firestore papers collection...")

#     response = requests.post(
#         firestore_query_url(project_id),

#         headers={
#             **HEADERS,
#             "Content-Type": "application/json",
#         },

#         json=build_papers_query(),

#         timeout=120,
#     )

#     if response.status_code != 200:

#         try:
#             details = response.json()

#         except ValueError:
#             details = response.text

#         raise RuntimeError(
#             "Firestore query failed.\n"
#             f"HTTP status: {response.status_code}\n"
#             f"Response: {json.dumps(details, indent=2)}"
#         )

#     rows = response.json()

#     papers = []

#     for row in rows:

#         document = row.get("document")

#         if not document:
#             continue

#         paper = decode_firestore_document(document)

#         title = str(
#             paper.get("title") or ""
#         ).strip()

#         if not title:
#             continue

#         paper["title"] = re.sub(
#             r"\s+",
#             " ",
#             title
#         )

#         papers.append(paper)

#     # Deduplicate using Firestore document ID.

#     deduplicated = {}

#     for paper in papers:
#         deduplicated[paper["id"]] = paper

#     papers = list(deduplicated.values())

#     print(
#         f"Retrieved {len(papers)} papers from Firestore."
#     )

#     return papers


# # ============================================================
# # LOAD PAPERS AND CACHE
# # ============================================================

# def load_papers(project_id, refresh=False):
#     """
#     Use the local Firestore cache unless --refresh is supplied.
#     """

#     if FIRESTORE_CACHE_FILE.exists() and not refresh:

#         print(
#             "Loading Firestore records from cache:",
#             FIRESTORE_CACHE_FILE,
#         )

#         with FIRESTORE_CACHE_FILE.open(
#             "r",
#             encoding="utf-8",
#         ) as file:

#             return json.load(file)

#     papers = query_firestore(project_id)

#     with FIRESTORE_CACHE_FILE.open(
#         "w",
#         encoding="utf-8",
#     ) as file:

#         json.dump(
#             papers,
#             file,
#             ensure_ascii=False,
#             indent=2,
#         )

#     print(
#         "Firestore cache saved:",
#         FIRESTORE_CACHE_FILE
#     )

#     return papers


# # ============================================================
# # SAVE JSON OUTPUT
# # ============================================================

# def save_json(papers):

#     with JSON_OUTPUT_FILE.open(
#         "w",
#         encoding="utf-8",
#     ) as file:

#         json.dump(
#             papers,
#             file,
#             ensure_ascii=False,
#             indent=2,
#         )

#     print(
#         f"\nJSON output saved: {JSON_OUTPUT_FILE}"
#     )


# # ============================================================
# # MAIN PIPELINE
# # ============================================================

# def main():

#     import argparse

#     parser = argparse.ArgumentParser(
#         description=(
#             "Fetch reproducedpapers.org paper records "
#             "from Firestore and save them as JSON."
#         )
#     )

#     parser.add_argument(
#         "--refresh",
#         action="store_true",
#         help=(
#             "Ignore the Firestore cache and download "
#             "the paper records again."
#         ),
#     )

#     args = parser.parse_args()

#     # Step 1: Discover Firebase project ID.

#     project_id = discover_firebase_project_id()

#     # Step 2: Retrieve papers from Firestore.

#     papers = load_papers(
#         project_id,
#         refresh=args.refresh,
#     )

#     if not papers:

#         print("No papers were returned by Firestore.")

#         return

#     # Step 3: Save all paper records to JSON.

#     save_json(papers)

#     print("\nPipeline completed successfully.")

#     print(f"Total papers retrieved: {len(papers)}")


# if __name__ == "__main__":

#     main()
