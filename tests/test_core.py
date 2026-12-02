import numpy as np
import pandas as pd

from chainid.injector import ChainSpec, Template, inject_chain, user_time_profile
from chainid.metrics import ChainResult, detection_progress_ratio, summarize


def test_dpr():
    r = ChainResult("c", [10, 20, 30, 40], alert_time=25)
    assert detection_progress_ratio(r) == 0.5
    assert detection_progress_ratio(ChainResult("c", [10, 20], None)) == np.inf
    s = summarize([r, ChainResult("d", [1, 2], None)])
    assert s["chain_recall"] == 0.5 and s["recall@50%"] == 0.5


def _pools(n=500, seed=0):
    rng = np.random.default_rng(seed)
    auth = pd.DataFrame({
        "time": np.sort(rng.integers(0, 30 * 86400, n)),
        "src_user": rng.choice(["U1@D", "U2@D", "U3@D"], n), "dst_user": "U1@D",
        "src_host": rng.choice(["C1", "C2"], n), "dst_host": rng.choice(["C3", "C4"], n),
        "auth_type": rng.choice(["NTLM", "Kerberos"], n), "logon_type": "Network",
        "orientation": "LogOn", "outcome": "Success"})
    proc = pd.DataFrame({"time": rng.integers(0, 30 * 86400, n), "user": "U1@D",
                         "host": "C1", "process": rng.choice(["P1", "P2"], n), "action": "Start"})
    flow = pd.DataFrame({"time": rng.integers(0, 30 * 86400, n), "duration": 1, "src_host": "C1",
                         "src_port": "N1", "dst_host": "C9", "dst_port": "445", "protocol": 6,
                         "packets": 10, "bytes": 1000})
    pools = {"auth": auth, "proc": proc, "flow": flow}
    scores = {k: rng.random(len(v)) for k, v in pools.items()}
    return pools, scores


def test_injection_ordered_and_replayed():
    pools, scores = _pools()
    tpl = Template.load("templates/AF_conti_ransomware.yaml")
    spec = ChainSpec(tpl, start_time=86400, gap_hours=48, signal_pct=70, length=5,
                     users=["U7@D", "U8@D"], hosts=["C10", "C11", "C12", "C13"], seed=1)
    ev, meta = inject_chain(spec, pools, scores, user_time_profile(pools["auth"], "U1@D"))
    ts = [l["t"] for l in meta["links"]]
    assert ts == sorted(ts) and meta["length"] == 5 == len(ev)
    assert all(l["source"].startswith("attack-flow:") for l in meta["links"])
    # replayed auth links keep real field values
    assert set(ev.loc[ev["kind"] == "auth", "auth_type"]) <= {"NTLM", "Kerberos"}


def test_drafts_refused():
    pools, scores = _pools()
    tpl = Template("X", "draft", [{"technique": "T1078", "event_kind": "auth", "source": "TODO"}])
    spec = ChainSpec(tpl, 0, 24, 70, ["U7@D"], ["C10", "C11"], seed=0)
    try:
        inject_chain(spec, pools, scores, np.ones(168) / 168)
        assert False
    except ValueError:
        pass


def test_library_consistent():
    import yaml
    lib = yaml.safe_load(open("templates/library.yaml"))
    assert 8 <= len(lib["core"]) <= 12 and set(lib["held_out_test_only"]) <= set(lib["core"])
    for tid in lib["core"]:
        tpl = Template.load(f"templates/{tid}.yaml")
        assert tpl.verified and len(tpl.steps) >= 4
