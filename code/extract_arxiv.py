
import requests
import feedparser
import tarfile
import zipfile
import os
import re
from tqdm import tqdm

BASE_DIR = "arxiv_papers"

os.makedirs(BASE_DIR, exist_ok=True)

def get_paper_metadata(arxiv_id):
    """Retrieve paper metadata from arXiv."""

    url = "https://export.arxiv.org/api/query"

    response = requests.get(
        url,
        params={"id_list": arxiv_id},
        timeout=30
    )
    response.raise_for_status()

    feed = feedparser.parse(response.text)

    if not feed.entries:
        raise ValueError(f"No paper found: {arxiv_id}")

    paper = feed.entries[0]

    return {
        "id": arxiv_id,
        "title": paper.title,
        "authors": [a.name for a in paper.authors],
        "abstract": paper.summary,
        "published": paper.published
    }


def download_source(arxiv_id, output_dir):
    """Download original LaTeX source from arXiv."""

    url = f"https://arxiv.org/src/{arxiv_id}"

    response = requests.get(url, timeout=120)
    response.raise_for_status()

    if not response.content:
        raise ValueError("Empty source archive")

    os.makedirs(output_dir, exist_ok=True)

    archive_path = os.path.join(
        output_dir, "source.tar"
    )

    with open(archive_path, "wb") as f:
        f.write(response.content)

    return archive_path


def extract_archive(archive_path, output_dir):
    """Extract tar or zip source archives."""

    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tar:
            tar.extractall(output_dir, filter="data")

    elif zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as z:
            z.extractall(output_dir)

    else:
        raise ValueError("Unknown archive format")


def download_paper(arxiv_id):
    """Complete download pipeline for one paper."""

    paper_dir = os.path.join(BASE_DIR, arxiv_id)

    os.makedirs(paper_dir, exist_ok=True)

    print(f"Processing {arxiv_id}")

    # 1. Metadata
    metadata = get_paper_metadata(arxiv_id)

    # 2. Source download
    archive = download_source(
        arxiv_id, paper_dir
    )

    # 3. Extract source
    extract_archive(archive, paper_dir)

    print("Downloaded:", metadata["title"])

    return metadata


# Example: Download multiple papers
paper_ids = [
    "2606.09250",
    "2510.12586"
]

for paper_id in tqdm(paper_ids):
    try:
        metadata = download_paper(paper_id)
    except Exception as e:
        print(f"Failed {paper_id}: {e}")
