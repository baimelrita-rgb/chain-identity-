"""Score the clean LANL streams with the causal point detectors.

    PYTHONPATH=src python scripts/score_lanl.py --kind auth   # -> data/processed/lanl/scores/
    PYTHONPATH=src python scripts/score_lanl.py --kind proc   # -> data/processed/lanl/proc_scores/
"""
import argparse
import shutil
import time
from pathlib import Path

from chainid.point_detector import ProcRarityDetector, RarityDetector

LANL = Path("data/processed/lanl")
DETECTORS = {"auth": (RarityDetector, "auth", "scores"), "proc": (ProcRarityDetector, "proc", "proc_scores")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(DETECTORS), required=True)
    ap.add_argument("--max-day", type=int, default=58)
    args = ap.parse_args()
    cls, src, dst = DETECTORS[args.kind]
    tmp = LANL / f"{dst}.tmp"                    # write next to the old scores, swap when complete
    shutil.rmtree(tmp, ignore_errors=True)
    cls(LANL / src, tmp).run(1, args.max_day, log=lambda r: print(time.strftime("%H:%M:%S"), r, flush=True))
    shutil.rmtree(LANL / dst, ignore_errors=True)
    tmp.rename(LANL / dst)


if __name__ == "__main__":
    main()
