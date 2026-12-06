"""Convert raw LANL files into per-day parquet partitions (days 1..max_day) and print basic stats.

    python scripts/prepare_lanl.py --raw data/raw/lanl --out data/processed/lanl --max-day 30 [--kinds auth proc ...]

Streaming with pyarrow (constant memory); the files are time-ordered, so reading stops after max_day.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from chainid.lanl import COLUMNS, DAY

INT_COLS = {"time", "duration", "protocol", "packets", "bytes"}


def convert(raw: Path, kind: str, out: Path, max_day: int, min_day: int = 1) -> dict:
    out_dir = out / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = COLUMNS[kind]
    types = {c: (pa.int64() if c in INT_COLS else pa.string()) for c in cols}
    reader = pacsv.open_csv(
        gzip.open(raw / f"{kind}.txt.gz", "rb"),
        read_options=pacsv.ReadOptions(column_names=cols, block_size=64 << 20),
        convert_options=pacsv.ConvertOptions(column_types=types))
    writers: dict[int, pq.ParquetWriter] = {}
    rows_per_day: dict[int, int] = {}
    t0, total = time.time(), 0
    done = False
    for batch in reader:
        tbl = pa.Table.from_batches([batch])
        day = pc.add(pc.divide(pc.subtract(tbl["time"], 1), DAY), 1)  # time epoch starts at 1
        tbl = tbl.append_column("day", day)
        if pc.max(day).as_py() > max_day:
            tbl = tbl.filter(pc.less_equal(tbl["day"], max_day))
            done = True
        for d in pc.unique(tbl["day"]).to_pylist():
            if d < min_day:
                continue
            part = tbl.filter(pc.equal(tbl["day"], d)).drop_columns(["day"])
            if d not in writers:
                writers[d] = pq.ParquetWriter(out_dir / f"day={d:02d}.parquet", part.schema, compression="zstd")
            writers[d].write_table(part)
            rows_per_day[d] = rows_per_day.get(d, 0) + part.num_rows
        total += tbl.num_rows
        if total and total % 50_000_000 < tbl.num_rows:
            print(f"  {kind}: {total:,} rows, day {pc.max(tbl['day']).as_py()}, {time.time() - t0:.0f}s", flush=True)
        if done:
            break
    for w in writers.values():
        w.close()
    return {"kind": kind, "rows": total, "rows_per_day": rows_per_day, "seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/lanl")
    ap.add_argument("--out", default="data/processed/lanl")
    ap.add_argument("--max-day", type=int, default=30)
    ap.add_argument("--min-day", type=int, default=1, help="only write days >= min-day (file is still read from the start)")
    ap.add_argument("--kinds", nargs="+", default=["redteam", "dns", "auth", "proc", "flows"])
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    stats_path = out / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    for kind in args.kinds:
        print(f"converting {kind} ...", flush=True)
        new = convert(raw, kind, out, args.max_day, args.min_day)
        if kind in stats and args.min_day > 1:          # merge per-day counts with earlier runs
            new["rows_per_day"] = {**stats[kind]["rows_per_day"], **new["rows_per_day"]}
            new["rows"] = sum(new["rows_per_day"].values())
        stats[kind] = new
        stats_path.write_text(json.dumps(stats, indent=1))
        print(f"  done: {stats[kind]['rows']:,} rows in {stats[kind]['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
