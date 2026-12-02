"""Streaming parsers for the LANL 2015 multi-source dataset (csr.lanl.gov/data/cyber1).

All files are comma-separated with no header; time is seconds since the start of the collection.
"""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Iterator

import pandas as pd

COLUMNS = {
    "auth": ["time", "src_user", "dst_user", "src_host", "dst_host",
             "auth_type", "logon_type", "orientation", "outcome"],
    "proc": ["time", "user", "host", "process", "action"],
    "flows": ["time", "duration", "src_host", "src_port", "dst_host", "dst_port",
              "protocol", "packets", "bytes"],
    "dns": ["time", "src_host", "resolved_host"],
    "redteam": ["time", "user", "src_host", "dst_host"],
}

DAY = 86_400


def _open(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def read_chunks(path: str | Path, kind: str, chunksize: int = 5_000_000,
                max_time: int | None = None) -> Iterator[pd.DataFrame]:
    """Yield DataFrame chunks of one LANL file, stopping after ``max_time`` seconds."""
    path = Path(path)
    with _open(path) as fh:
        for chunk in pd.read_csv(fh, header=None, names=COLUMNS[kind], chunksize=chunksize,
                                 dtype={"time": "int64"}, low_memory=False):
            if max_time is not None:
                chunk = chunk[chunk["time"] <= max_time]
                if chunk.empty:
                    return
            yield chunk


def to_parquet_by_day(path: str | Path, kind: str, out_dir: str | Path, max_day: int = 30) -> None:
    """Convert a raw LANL file into ``out_dir/{kind}/day=XX.parquet`` partitions."""
    out = Path(out_dir) / kind
    out.mkdir(parents=True, exist_ok=True)
    buffers: dict[int, list[pd.DataFrame]] = {}
    for chunk in read_chunks(path, kind, max_time=max_day * DAY):
        chunk["day"] = chunk["time"] // DAY + 1
        for day, part in chunk.groupby("day"):
            buffers.setdefault(int(day), []).append(part)
        # flush completed days (file is time-ordered)
        last = int(chunk["day"].max())
        for day in [d for d in buffers if d < last]:
            pd.concat(buffers.pop(day)).to_parquet(out / f"day={day:02d}.parquet", index=False)
    for day, parts in buffers.items():
        pd.concat(parts).to_parquet(out / f"day={day:02d}.parquet", index=False)


def strip_domain(name: pd.Series) -> pd.Series:
    """'U123@DOM1' -> 'U123'."""
    return name.astype(str).str.split("@").str[0]


def is_machine_account(user: pd.Series) -> pd.Series:
    return strip_domain(user).str.endswith("$") | user.astype(str).str.startswith("ANONYMOUS")
