"""Convert the filtered OpTC eCAR events (scripts/optc_extract.py) into the LANL schema used by the point
detectors, so that the same causal rarity scores, evidence and Path-GLR engine run unchanged on real data.

Identity-level events (only domain user accounts, SYSTEMIACOM\\<name>, as in LANL where computer and system
accounts are excluded):
  auth  1. USER_SESSION LOGIN / REMOTE / INTERACTIVE on host B for user u. The source host is resolved from
           the session's src_ip (IP -> host map learned from outbound flows); local sessions have src = dst.
        2. outbound FLOW START from host A to a lateral-movement port (SMB, RPC/WMI, RDP, WinRM, SSH) whose
           process belongs to a domain user (pid -> user from PROCESS CREATE on the same host).
  proc  PROCESS CREATE by a domain user: (user, host, process basename).

Time is seconds since 2019-09-16 00:00 EDT plus one (LANL convention); day 1 = 2019-09-16, day 10 = 2019-09-25.
Users are renamed U_<name> and hosts C<number> so the LANL filters (user like 'U%') apply.
"""
import argparse
import gzip
import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

EPOCH = datetime(2019, 9, 16, tzinfo=timezone(timedelta(hours=-4)))
FILT = Path("data/optc/filtered")
OUT = Path("data/processed/optc")
PORT_TYPE = {"445": "SMB", "139": "SMB", "135": "RPC", "3389": "RDP", "5985": "WinRM", "5986": "WinRM", "22": "SSH"}
DOMAIN = re.compile(r"^SYSTEMIA(?:COM|\.COM)\\(.+)$", re.I)


def ts(s):
    return int((datetime.fromisoformat(s) - EPOCH).total_seconds()) + 1


def host(h):
    m = re.search(r"sysclient(\d+)", h, re.I)
    return f"C{int(m.group(1))}" if m else (h.split(".")[0].upper() if h else None)


def user(u):
    m = DOMAIN.match(u or "")
    if not m or m.group(1).endswith("$"):
        return None
    return "U_" + m.group(1).lower()


def proc_name(p):
    return (p or "").replace("\\", "/").rsplit("/", 1)[-1].lower() or None


def read_lines(f):
    try:
        with gzip.open(f, "rt") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    return
    except (EOFError, OSError):
        return


def ip_map(days):
    """IP -> host from outbound flows (each client keeps its address over the exercise)."""
    cnt = {}
    for d in days:
        for f in sorted((FILT / d).glob("*.jsonl.gz")):
            for e in read_lines(f):
                if e["object"] == "FLOW" and e["properties"].get("direction") == "outbound":
                    k = (e["properties"].get("src_ip"), host(e["hostname"]))
                    cnt[k] = cnt.get(k, 0) + 1
    best = {}
    for (ip, h), n in cnt.items():
        if ip and (ip not in best or n > best[ip][1]):
            best[ip] = (h, n)
    return {ip: h for ip, (h, n) in best.items()}


def convert_day(d, ipm):
    auth, proc, flows = [], [], []
    for f in sorted((FILT / d).glob("*.jsonl.gz")):
        pid_user = {}
        for e in read_lines(f):
            o, a, p = e["object"], e["action"], e["properties"]
            h = host(e["hostname"])
            t = ts(e["timestamp"])
            if o == "PROCESS":
                u = user(p.get("user"))
                pid_user[e["pid"]] = u
                if u:
                    proc.append((t, u, h, proc_name(p.get("image_path")), "Start"))
            elif o == "USER_SESSION" and a in ("LOGIN", "REMOTE", "INTERACTIVE"):
                u = user(p.get("user"))
                if u:
                    src = ipm.get(p.get("src_ip"), h) if a == "REMOTE" else h
                    auth.append((t, u, u, src, h, f"SESSION_{a}", proc_name(p.get("image_path")) or "?",
                                 "Success", "LogOn"))
            elif o == "FLOW" and p.get("direction") == "outbound":
                dst = ipm.get(p.get("dest_ip"))
                if dst and dst != h:
                    flows.append((t, e["pid"], h, dst, PORT_TYPE.get(p.get("dest_port"), "OTHER"),
                                  proc_name(p.get("image_path")) or "?"))
        for t, pid, h, dst, typ, img in flows:
            u = pid_user.get(pid)
            if u:
                auth.append((t, u, u, h, dst, typ, img, "Success", "LogOn"))
        flows.clear()
    day = (datetime.fromisoformat(d + "T12:00:00-04:00") - EPOCH).days + 1
    A = pd.DataFrame(auth, columns=["time", "src_user", "dst_user", "src_host", "dst_host", "auth_type",
                                    "logon_type", "outcome", "orientation"]).sort_values("time")
    P = pd.DataFrame(proc, columns=["time", "user", "host", "process", "action"]).sort_values("time")
    for name, df in (("auth", A), ("proc", P)):
        (OUT / name).mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT / name / f"day={day:02d}.parquet", index=False)
    print(d, f"day={day}", len(A), "auth", len(P), "proc", A.src_user.nunique(), "users", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("days", nargs="+")
    ap.add_argument("--ipmap-days", nargs="*", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mp = OUT / "ipmap.json"
    if mp.exists() and a.ipmap_days is None:
        ipm = json.loads(mp.read_text())
    else:
        ipm = ip_map(a.ipmap_days or a.days)
        mp.write_text(json.dumps(ipm))
    print(len(ipm), "ip -> host entries")
    for d in a.days:
        convert_day(d, ipm)
