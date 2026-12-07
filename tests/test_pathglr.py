import numpy as np

from chainid.pathglr import PATH, POINT, USER_CUSUM, Engine

# nodes: users 0..2, hosts 3..6
U0, U1, U2, H_WS, H_SRV, H_X, H_Y = 0, 1, 2, 3, 4, 5, 6


def ev(rows):
    r = np.array(rows, dtype=np.float64)
    t, u, a, b, du, lam, ch, pos = r.T
    return (t.astype(np.int64), u.astype(np.int64), a.astype(np.int64), b.astype(np.int64),
            du.astype(np.int64), lam, ch.astype(np.int64), pos.astype(np.int64))


def engine(mode=PATH, alpha=1.0, beta=0.0, n_chains=1, n_ev=3, hs=()):
    return Engine(n_nodes=7, n_users=3, n_days=5, n_chains=n_chains, n_chain_events=n_ev, hs=hs,
                  mode=mode, alpha=alpha, beta=beta, selfnorm=False)


def test_path_accumulates_across_host_move_and_identity():
    # chain: U0 logs WS->X (lam 2), then from X as U0 to Y (lam 2), then U1 acts from Y (lam 2)
    e = engine()
    e.feed(*ev([[100, U0, H_WS, H_X, -1, 2.0, 0, 0],
                [200, U0, H_X, H_Y, -1, 2.0, 0, 1],
                [300, U1, H_Y, H_Y, -1, 2.0, 0, 2]]))
    L2 = np.log(2.0)                                     # cheapest hop: log((0+1)(0+2))
    assert np.allclose(e.out_W, [2.0, 4.0 - L2, 6.0 - 2 * L2])
    assert np.allclose(e.out_base, [2.0, 2.0, 2.0])      # without its own history each link is lam only


def test_busy_node_pays_branching_penalty():
    e = engine()
    benign = [[100 + i, U2, H_SRV, H_SRV, -1, -3.0, -1, 0] for i in range(99)]   # 99 events touch SRV
    e.feed(*ev([[50, U0, H_WS, H_SRV, -1, 5.0, 0, 0]] + benign + [[500, U1, H_SRV, H_Y, -1, 1.0, 0, 1]]))
    # the chain wrote 5.0 on SRV; 99 benign events touched SRV since -> penalty log(100 * 101) > 5
    assert np.isclose(e.out_W[1], max(0.0, 5.0 - np.log(100 * 101)) + 1.0)


def test_chain_events_never_touch_clean_memory():
    a, b = engine(), engine()
    clean = [[100, U2, H_WS, H_X, -1, 1.0, -1, 0], [400, U2, H_X, H_Y, -1, 1.0, -1, 0]]
    chain = [[200, U2, H_WS, H_X, -1, 9.0, 0, 0]]
    a.feed(*ev(sorted(clean + chain)))
    b.feed(*ev(clean))
    assert np.allclose(a.Mval, b.Mval) and np.array_equal(a.C, b.C)
    assert np.allclose(a.umax, b.umax, equal_nan=True)


def test_modes_point_and_user_cusum():
    rows = [[100, U0, H_WS, H_X, -1, 2.0, 0, 0], [200, U0, H_X, H_Y, -1, -1.0, 0, 1],
            [300, U0, H_Y, H_Y, -1, 2.0, 0, 2]]
    p = engine(mode=POINT)
    p.feed(*ev(rows))
    assert np.allclose(p.out_W, [2.0, -1.0, 2.0])
    c = engine(mode=USER_CUSUM)
    c.feed(*ev(rows))
    assert np.allclose(c.out_W, [2.0, 1.0, 3.0])          # path skips nothing: 2, 2-1, 1+2


def test_first_alert_per_user_day():
    e = engine(hs=[2.0])
    e.feed(*ev([[100, U2, H_WS, H_X, -1, 1.5, -1, 0], [150, U2, H_X, H_Y, -1, 1.5, -1, 0]]))
    assert e.first_alert[U2, 1, 0] == 150                       # 1.5, then 1.5 + 1.5 - log 2 >= 2
    assert np.isclose(e.umax[U2, 1], 3.0 - np.log(2.0))


def test_selfnorm_silences_always_anomalous_user():
    rows = [[100 + 10 * i, U2, H_WS, H_X, -1, 4.0, -1, 0] for i in range(2000)]       # scanner: lam=4 always
    on = Engine(7, 3, 5, 1, 1, mode=PATH, beta=np.log(3), selfnorm=True)
    off = Engine(7, 3, 5, 1, 1, mode=PATH, beta=np.log(3), selfnorm=False)
    on.feed(*ev(rows))
    off.feed(*ev(rows))
    # without normalization the best 8-event path collects 8 * 4 minus 7 hops of log(2) + log(3)
    assert np.isclose(off.umax[U2, 1], 32 - 7 * (np.log(2) + np.log(3)))
    assert on.umax[U2, 1] < 6


def test_path_length_is_bounded():
    rows = [[100 + 10 * i, U0, H_WS, H_X, -1, 1.0, -1, 0] for i in range(50)]
    e = Engine(7, 3, 5, 1, 1, mode=PATH, beta=0.0, selfnorm=False, max_hops=3)
    e.feed(*ev(rows))
    assert np.isclose(e.umax[U0, 1], 3.0 - 2 * np.log(2))
