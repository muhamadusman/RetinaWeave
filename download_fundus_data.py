#!/usr/bin/env python3
"""Download public fundus datasets for mosaicking.

  python3 download_fundus_data.py                  # FIRE + COph100 + RODREP
  python3 download_fundus_data.py fire             # just one
  python3 download_fundus_data.py ridirp_stack     # the photos COph100's labels refer to
  python3 download_fundus_data.py ridirp           # optional, all infant images (4 variants)

Files go to ./fundus_data. Safe to re-run: finished files are skipped and
partial ones resume. RODREP is for non-commercial use only, with no
redistribution, and its papers must be cited.
"""
import json, re, subprocess, sys, venv
from pathlib import Path
from urllib.parse import urljoin

OUT = Path("fundus_data")
FIRE_PAGE = "https://projects.ics.forth.gr/cvrl/fire/"
FIGSHARE = "https://api.figshare.com/v2"
RODREP = "744717095e59373186abec814c86de4831d889e9"


def text(url):
    return subprocess.run(["curl", "-fsSL", url], check=True,
                          capture_output=True, text=True).stdout


def fetch(url, dest):
    if dest.exists():
        print("already have", dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print("downloading", dest)
    subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(part), url], check=True)
    part.rename(dest)


def fire():
    links = re.findall(r'href=["\']([^"\']+\.(?:7z|zip|rar|tar\.gz))["\']', text(FIRE_PAGE), re.I)
    if not links:
        raise RuntimeError(f"no download link found; open {FIRE_PAGE} and click Download")
    for link in dict.fromkeys(links):
        fetch(urljoin(FIRE_PAGE, link), OUT / "FIRE" / Path(link).name)


def article(article_id, folder):
    page = 1
    while True:
        files = json.loads(text(f"{FIGSHARE}/articles/{article_id}/files?page={page}&page_size=100"))
        for f in files:
            fetch(f["download_url"], folder / Path(f["name"]).name)
        if len(files) < 100:
            return
        page += 1


def coph100():
    article(27061084, OUT / "COph100")


def ridirp():
    items = json.loads(text(f"{FIGSHARE}/collections/6626162/articles?page_size=100"))
    for a in items:
        article(a["id"], OUT / "RIDIRP" / str(a["id"]))


def ridirp_stack():
    """Only the single-folder RIDIRP archive (2.7 GB, CC0). COph100 ships labels and
    vessel-painted overlays but not the photos themselves; they are in this archive."""
    article(24565762, OUT / "RIDIRP")


def rodrep():
    dest = OUT / "RODREP"
    dest.mkdir(parents=True, exist_ok=True)
    env = OUT / ".venv"
    if not (env / "bin" / "python").exists():
        venv.create(env, with_pip=True)
    py = str(env / "bin" / "python")
    subprocess.run([py, "-m", "pip", "install", "-q", "academictorrents"], check=True)
    code = "import sys, academictorrents as at; print(at.get(sys.argv[1], datastore=sys.argv[2]))"
    subprocess.run([py, "-c", code, RODREP, str(dest.resolve())], check=True)


JOBS = {"fire": fire, "coph100": coph100, "rodrep": rodrep, "ridirp": ridirp,
        "ridirp_stack": ridirp_stack}

if __name__ == "__main__":
    names = [n.lower() for n in sys.argv[1:]] or ["fire", "coph100", "rodrep"]
    unknown = [n for n in names if n not in JOBS]
    if unknown:
        sys.exit(f"unknown: {unknown}; choose from {list(JOBS)}")
    failed = []
    for n in names:
        print(f"\n=== {n} ===")
        try:
            JOBS[n]()
        except Exception as e:
            print("FAILED:", e)
            failed.append(n)
    print("\nFailed:" if failed else "\nAll done.", *failed)
    sys.exit(bool(failed))
