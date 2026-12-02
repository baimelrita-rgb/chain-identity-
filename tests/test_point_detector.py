import pandas as pd

from chainid.point_detector import RarityDetector


def _day(path, rows):
    cols = ["time", "src_user", "dst_user", "src_host", "dst_host", "auth_type", "logon_type", "orientation", "outcome"]
    pd.DataFrame(rows, columns=cols).to_parquet(path, index=False)


def test_rarity_is_causal(tmp_path):
    auth = tmp_path / "auth"
    auth.mkdir()
    base = ["U1@D", "U1@D", "C1", "C2", "Kerberos", "Network", "LogOn", "Success"]
    day1 = [[100 + i] + base for i in range(50)]
    _day(auth / "day=01.parquet", day1)
    new = ["U1@D", "U1@D", "C1", "C9", "NTLM", "Network", "LogOn", "Success"]
    day2 = [[86_500] + base, [86_600] + new, [86_700] + new,
            [86_800] + ["U1@D", "U1@D", "C1", "C2", "Kerberos", "Network", "LogOff", "Success"]]
    _day(auth / "day=02.parquet", day2)
    RarityDetector(auth, tmp_path / "scores").run(1, 2)
    s = pd.read_parquet(tmp_path / "scores" / "day=02.parquet")
    assert len(s) == 3                                     # LogOff is out of scope
    habitual, first_new, repeat_new = s.sort_values("time")["score"].tolist()
    assert first_new > repeat_new > habitual               # first occurrence is rarest; history only
    assert s.sort_values("time")["s_ctx"].iloc[1] > s.sort_values("time")["s_ctx"].iloc[0]  # NTLM is unusual
