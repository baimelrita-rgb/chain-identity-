"""Parallel, resumable download of the LANL 2015 dataset (csr.lanl.gov/data/cyber1).

LANL issues a download token after you submit an email and an intended use on the dataset page
(the form calls /data-fence/token). Pass that token here; it is never stored in the repository.

    LANL_TOKEN=... python scripts/download_lanl.py --out data/raw/lanl [--files auth proc ...] [--workers 8]

Each file is fetched in 64 MB byte ranges by a pool of workers; finished ranges are kept as .part files,
so an interrupted run resumes where it stopped. Ranges are concatenated and size-checked at the end.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://csr.lanl.gov/data-fence/{token}/cyber1/{name}.txt.gz"
CHUNK = 64 << 20


def content_length(url: str) -> int:
    out = subprocess.run(["curl", "-sSfI", url], capture_output=True, text=True, check=True).stdout
    return int(next(l.split(":")[1] for l in out.splitlines() if l.lower().startswith("content-length")))


def fetch_range(url: str, start: int, end: int, part: Path) -> None:
    want = end - start + 1
    if part.exists() and part.stat().st_size == want:
        return
    tmp = part.with_suffix(".tmp")
    for _ in range(6):
        r = subprocess.run(["curl", "-sSf", "--retry", "3", "-r", f"{start}-{end}", "-o", str(tmp), url])
        if r.returncode == 0 and tmp.stat().st_size == want:
            tmp.rename(part)
            return
    raise RuntimeError(f"range {start}-{end} failed")


def download(name: str, token: str, out: Path, workers: int) -> None:
    url = BASE.format(token=token, name=name)
    dst = out / f"{name}.txt.gz"
    size = content_length(url)
    if dst.exists() and dst.stat().st_size == size:
        print(f"{name}: already complete ({size:,} bytes)")
        return
    parts_dir = out / f".{name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(s, min(s + CHUNK, size) - 1) for s in range(0, size, CHUNK)]
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_range, url, s, e, parts_dir / f"{i:05d}.part") for i, (s, e) in enumerate(ranges)]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 10 == 0 or done == len(ranges):
                print(f"{name}: {done}/{len(ranges)} chunks", flush=True)
    with open(dst.with_suffix(".gz.tmp"), "wb") as w:
        for i in range(len(ranges)):
            with open(parts_dir / f"{i:05d}.part", "rb") as r:
                shutil.copyfileobj(r, w)
    dst.with_suffix(".gz.tmp").rename(dst)
    assert dst.stat().st_size == size
    shutil.rmtree(parts_dir)
    print(f"{name}: complete ({size:,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/lanl")
    ap.add_argument("--files", nargs="+", default=["redteam", "dns", "auth", "proc", "flows"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    token = os.environ.get("LANL_TOKEN")
    if not token:
        sys.exit("set LANL_TOKEN (from the form on https://csr.lanl.gov/data/cyber1/)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.files:
        download(name, token, out, args.workers)


if __name__ == "__main__":
    main()
