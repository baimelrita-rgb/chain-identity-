"""Stream one day of the corrected DARPA OpTC dataset (Inria, doi:10.57745/UXCWOC) and keep only the events that
the identity graph needs, without storing the ~100 GB raw archive.

The day archive is a plain tar of per-host gzip'd eCAR JSON files. We read it over HTTP, parse the tar headers
ourselves and pipe each member through `zcat | grep -E` (fast C filters), writing a small gzip'd JSONL per host.
Progress (the byte offset after the last finished member) is stored, so an interrupted run resumes with an HTTP
range request from the next member.

Kept events:
  USER_SESSION (all actions: LOGIN, LOGOUT, REMOTE, INTERACTIVE, GRANT, ...)
  FLOW START towards the lateral-movement ports (SMB/RPC/RDP/WinRM/SSH)
  PROCESS CREATE
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

API = "https://entrepot.recherche.data.gouv.fr/api/access/datafile/{}"
DAYS = {"2019-09-16": 713542, "2019-09-17": 713556, "2019-09-18": 713566, "2019-09-19": 713570,
        "2019-09-20": 713571, "2019-09-21": 713572, "2019-09-22": 713573, "2019-09-23": 713574,
        "2019-09-24": 713575, "2019-09-25": 713576}
PORTS = "445|135|139|3389|5985|5986|22"
FILTER = ("zcat | LC_ALL=C grep -E "
          f"'^\\{{\"action\": \"START\".*\"dest_port\": \"({PORTS})\"|\"object\": \"USER_SESSION\"|"
          "^\\{\"action\": \"CREATE\".*\"object\": \"PROCESS\"' | gzip -1")


def signed_url(fid):
    r = requests.get(API.format(fid), allow_redirects=False, timeout=60)
    r.raise_for_status()
    return r.headers["location"]


def run(day, out_root, chunk=1 << 20):
    out = Path(out_root) / day
    out.mkdir(parents=True, exist_ok=True)
    prog = out / "_progress.json"
    state = json.loads(prog.read_text()) if prog.exists() else {"offset": 0, "done": False}
    if state["done"]:
        print(day, "already done"); return
    url = signed_url(DAYS[day])
    resp = requests.get(url, headers={"Range": f"bytes={state['offset']}-"}, stream=True, timeout=120)
    resp.raise_for_status()
    it = resp.iter_content(chunk)
    buf = bytearray()
    pos = state["offset"]
    t0, nbytes = time.time(), 0

    def need(n):
        nonlocal buf
        while len(buf) < n:
            b = next(it, None)
            if b is None:
                return False
            buf += b
        return True

    while True:
        if not need(512):
            break
        hdr = bytes(buf[:512]); del buf[:512]
        if hdr == b"\0" * 512:
            state["done"] = True; break
        name = hdr[:100].rstrip(b"\0").decode()
        prefix = hdr[345:500].rstrip(b"\0").decode()
        if prefix:
            name = prefix + "/" + name
        size = int(hdr[124:136].rstrip(b"\0 ").decode() or "0", 8)
        typ = hdr[156:157]
        padded = (size + 511) // 512 * 512
        if typ in (b"0", b"\0") and name.endswith(".json.gz"):
            target = out / (Path(name).name.replace(".json.gz", ".jsonl.gz"))
            with open(target, "wb") as fo:
                p = subprocess.Popen(["bash", "-c", FILTER], stdin=subprocess.PIPE, stdout=fo)
                left = size
                while left:
                    if not buf and not need(1):
                        raise IOError("stream ended inside a member")
                    take = min(left, len(buf))
                    p.stdin.write(buf[:take]); del buf[:take]; left -= take
                p.stdin.close(); p.wait()
            pad = padded - size
            need(pad); del buf[:pad]
        else:
            left = padded
            while left:
                if not buf and not need(1):
                    break
                take = min(left, len(buf)); del buf[:take]; left -= take
        pos += 512 + padded
        nbytes += 512 + padded
        state["offset"] = pos
        prog.write_text(json.dumps(state))
        if typ in (b"0", b"\0"):
            dt = time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {day} {Path(name).name} {pos/1e9:.1f} GB  {nbytes/dt/1e6:.1f} MB/s",
                  flush=True)
    prog.write_text(json.dumps(state))
    print(day, "done" if state["done"] else "stream ended", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("days", nargs="+")
    ap.add_argument("--out", default="data/optc/filtered")
    a = ap.parse_args()
    for d in a.days:
        for attempt in range(1000):
            try:
                run(d, a.out); break
            except Exception as e:  # signed URL expiry, connection reset: resume from the saved offset
                print("retry", d, repr(e)[:200], file=sys.stderr, flush=True); time.sleep(10)
