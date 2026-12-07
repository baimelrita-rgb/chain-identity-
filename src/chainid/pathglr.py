"""Path-GLR: degree-penalized sequential likelihood-ratio accumulation along temporal identity paths.

Events (auth LogOn and process starts) arrive in time order. Each event e carries a calibrated
log-likelihood ratio lam(e) = log p1(x_e) / p0(x_e) (attack vs benign, learned from point-detector
components, see ``chainid.evidence``). A *path* is a time-ordered sequence of events in which each event
continues from an entity touched by its predecessor:
  * same identity      e.user == e'.user (or e'.dst_user)
  * host continuation  e.src_host == e'.dst_host (the attacker acts from where it logged on)
The path statistic is a CUSUM-style generalized likelihood ratio, maximized over all paths ending at e:

    W(e) = lam(e) + max(0, max_{n in {user(e), src(e)}} [ M_n - alpha * log((1 + k_n)(2 + k_n)) - beta ])

where M_n is the best path value written to node n within the horizon H, and k_n is the number of events
that touched n since that write. The penalty is the log of an inverse transition prior: under the benign
hypothesis a path could have continued through any of the events touching n, and giving the (k+1)-th of
them prior mass 1/((k+1)(k+2)) (which sums to 1) makes the path likelihood ratio, summed over all
continuations, a supermartingale whenever E_0[e^lam] <= 1 (enforced by ``EvidenceModel`` normalization).
With alpha >= 1, Ville's inequality then gives P(any benign path from a given start reaches W >= h)
<= e^{-h} (the paper's false-alarm bound; alerts/day <= events/day * e^{-h}). Busy entities
(the failure mode of per-entity accumulation, see docs/RESULTS_GO_NOGO.md) pay a large hop cost; quiet
workstations a small one. After e, if W(e) > 0, W(e) is written to user(e), dst_host(e) and dst_user(e).

Node memory is O(1) per node, processing is O(1) per event (numba kernel below).

Isolated evaluation (the protocol of docs/RESULTS_GO_NOGO.md): injected chain events READ the clean
memory but never write it; each chain keeps a private shadow memory, so a chain only ever accumulates
its own evidence on top of the benign background. A chain alert is attributable when W >= h and the
alerting user has not already alerted on the clean stream earlier that day.

Modes (ablations): 0 = point (W = lam), 1 = per-user CUSUM on lam (M_u = max(0, M_u + lam)),
2 = path-GLR (this method).
"""
from __future__ import annotations

import numpy as np
from numba import njit

POINT, USER_CUSUM, PATH = 0, 1, 2
NEVER = np.iinfo(np.int32).max


@njit(cache=True)
def _pen(k):
    """Successor-choice cost log((k+1)(k+2)): k = events that touched the node since the path reached it.
    sum_k 1/((k+1)(k+2)) = 1, so the transition likelihood ratios of all possible continuations sum to <= 1
    (needed for the Ville bound; log(1+k) alone is not summable and lets benign paths grow without bound)."""
    return np.log((k + 1.0) * (k + 2.0))


@njit(cache=True)
def _read(n, t, Mval, Mt, Mcnt, C, alpha, beta, H):
    if n < 0 or Mval[n] <= 0.0 or t - Mt[n] > H:
        return 0.0
    return Mval[n] - alpha * _pen(C[n] - Mcnt[n]) - beta


@njit(cache=True)
def _write(n, W, t, Mval, Mt, Mcnt, C, alpha, beta, H):
    if n >= 0 and W >= _read(n, t, Mval, Mt, Mcnt, C, alpha, beta, H):
        Mval[n] = W
        Mt[n] = t
        Mcnt[n] = C[n]


@njit(cache=True)
def _sh_read(c, n, t, sh_node, sh_val, sh_t, sh_cnt, sh_len, C, alpha, beta, H):
    best = 0.0
    for i in range(sh_len[c]):
        if sh_node[c, i] == n and sh_val[c, i] > 0.0 and t - sh_t[c, i] <= H:
            v = sh_val[c, i] - alpha * _pen(C[n] - sh_cnt[c, i]) - beta
            if v > best:
                best = v
    return best


@njit(cache=True)
def _sh_write(c, n, W, t, sh_node, sh_val, sh_t, sh_cnt, sh_len, C):
    if n < 0:
        return
    for i in range(sh_len[c]):
        if sh_node[c, i] == n:
            if W >= sh_val[c, i]:
                sh_val[c, i] = W
                sh_t[c, i] = t
                sh_cnt[c, i] = C[n]
            return
    i = sh_len[c]
    if i < sh_node.shape[1]:
        sh_node[c, i] = n
        sh_val[c, i] = W
        sh_t[c, i] = t
        sh_cnt[c, i] = C[n]
        sh_len[c] = i + 1


@njit(cache=True)
def _sh_set(c, n, W, t, sh_node, sh_val, sh_t, sh_len):
    """Overwrite the chain's private value at node n (CUSUM update M = max(0, W))."""
    for i in range(sh_len[c]):
        if sh_node[c, i] == n:
            sh_val[c, i] = W
            sh_t[c, i] = t
            return
    i = sh_len[c]
    if i < sh_node.shape[1]:
        sh_node[c, i] = n
        sh_val[c, i] = W
        sh_t[c, i] = t
        sh_len[c] = i + 1


@njit(cache=True)
def run_chunk(t, u, a, b, du, lam, chain, pos, day0,
              Mval, Mt, Mcnt, C, ucusum,
              umax, hs, first_alert,
              sh_node, sh_val, sh_t, sh_cnt, sh_len, sh_cus,
              out_W, out_base,
              mode, alpha, beta, H):
    """Process one time-sorted chunk.

    Event arrays: t (int), u (user node), a (src host node), b (dst host node; == a for process starts),
    du (dst user node or -1), lam, chain (-1 = clean event, else chain index), pos (output slot of a
    chain event). Clean events update the clean memory, ``umax[u, day]`` (max W per user-day) and, for
    thresholds ``hs``, ``first_alert[u, day, j]`` (time of the user's first clean alert that day).
    Chain events read clean memory + their own shadow memory and write only the shadow.
    """
    nb = hs.shape[0]
    for i in range(t.shape[0]):
        ti, ui, ai, bi, di, li, ci = t[i], u[i], a[i], b[i], du[i], lam[i], chain[i]
        d = (ti - 1) // 86400 + 1 - day0                      # LANL day number (1-based) - day0
        if ci < 0:                                            # ---- clean event
            if mode == POINT:
                W = li
            elif mode == USER_CUSUM:
                W = max(0.0, ucusum[ui]) + li
                ucusum[ui] = max(0.0, W)
            else:
                inn = max(0.0, max(_read(ui, ti, Mval, Mt, Mcnt, C, alpha, beta, H),
                                   _read(ai, ti, Mval, Mt, Mcnt, C, alpha, beta, H)))
                W = inn + li
            if W > umax[ui, d]:
                umax[ui, d] = W
            for j in range(nb):
                if W >= hs[j] and first_alert[ui, d, j] > ti:
                    first_alert[ui, d, j] = ti
            C[ui] += 1
            C[ai] += 1
            if bi != ai:
                C[bi] += 1
            if di >= 0 and di != ui:
                C[di] += 1
            if mode == PATH and W > 0.0:
                _write(ui, W, ti, Mval, Mt, Mcnt, C, alpha, beta, H)
                _write(bi, W, ti, Mval, Mt, Mcnt, C, alpha, beta, H)
                if di != ui:
                    _write(di, W, ti, Mval, Mt, Mcnt, C, alpha, beta, H)
        else:                                                 # ---- injected chain event (isolated)
            if mode == POINT:
                base = 0.0
                own = 0.0
            elif mode == USER_CUSUM:
                base = max(0.0, ucusum[ui])
                own = _sh_read(ci, ui, ti, sh_node, sh_val, sh_t, sh_cnt, sh_len, C, 0.0, 0.0, 1 << 30)
            else:
                base = max(0.0, max(_read(ui, ti, Mval, Mt, Mcnt, C, alpha, beta, H),
                                    _read(ai, ti, Mval, Mt, Mcnt, C, alpha, beta, H)))
                own = max(_sh_read(ci, ui, ti, sh_node, sh_val, sh_t, sh_cnt, sh_len, C, alpha, beta, H),
                          _sh_read(ci, ai, ti, sh_node, sh_val, sh_t, sh_cnt, sh_len, C, alpha, beta, H))
            W = max(base, own) + li
            out_W[pos[i]] = W
            out_base[pos[i]] = base + li                      # same event without the chain's history
            if mode == USER_CUSUM:
                _sh_set(ci, ui, max(0.0, W), ti, sh_node, sh_val, sh_t, sh_len)
            elif mode == PATH and W > 0.0:
                _sh_write(ci, ui, W, ti, sh_node, sh_val, sh_t, sh_cnt, sh_len, C)
                _sh_write(ci, bi, W, ti, sh_node, sh_val, sh_t, sh_cnt, sh_len, C)
                if di != ui:
                    _sh_write(ci, di, W, ti, sh_node, sh_val, sh_t, sh_cnt, sh_len, C)


class Engine:
    """Holds clean memory + per-chain shadow memory across day chunks."""

    def __init__(self, n_nodes: int, n_users: int, n_days: int, n_chains: int, n_chain_events: int,
                 hs=(), mode: int = PATH, alpha: float = 1.0, beta: float = 0.0, horizon_days: float = 22.0,
                 day0: int = 0, shadow_slots: int = 32):
        self.mode, self.alpha, self.beta, self.H, self.day0 = mode, float(alpha), float(beta), int(horizon_days * 86400), day0
        self.Mval = np.zeros(n_nodes)
        self.Mt = np.zeros(n_nodes, np.int64)
        self.Mcnt = np.zeros(n_nodes, np.int64)
        self.C = np.zeros(n_nodes, np.int64)
        self.ucusum = np.zeros(n_users)
        self.umax = np.full((n_users, n_days), -np.inf, np.float32)
        self.hs = np.asarray(hs, dtype=np.float64)
        self.first_alert = np.full((n_users, n_days, max(len(self.hs), 1)), NEVER, np.int32)
        m = max(n_chains, 1)
        self.sh_node = np.full((m, shadow_slots), -1, np.int64)
        self.sh_val = np.zeros((m, shadow_slots))
        self.sh_t = np.zeros((m, shadow_slots), np.int64)
        self.sh_cnt = np.zeros((m, shadow_slots), np.int64)
        self.sh_len = np.zeros(m, np.int64)
        self.sh_cus = np.zeros(m)
        self.out_W = np.full(max(n_chain_events, 1), np.nan)
        self.out_base = np.full(max(n_chain_events, 1), np.nan)

    def feed(self, t, u, a, b, du, lam, chain, pos):
        run_chunk(t, u, a, b, du, lam, chain, pos, self.day0,
                  self.Mval, self.Mt, self.Mcnt, self.C, self.ucusum,
                  self.umax, self.hs, self.first_alert,
                  self.sh_node, self.sh_val, self.sh_t, self.sh_cnt, self.sh_len, self.sh_cus,
                  self.out_W, self.out_base,
                  self.mode, self.alpha, self.beta, self.H)
