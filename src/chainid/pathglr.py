"""Path-GLR: degree-penalized sequential likelihood-ratio accumulation along temporal identity paths.

Events (auth LogOn and process starts) arrive in time order. Each event e carries a calibrated
log-likelihood ratio lam(e) = log p1(x_e) / p0(x_e) (attack vs benign, learned from point-detector
components, see ``chainid.evidence``). A *path* is a time-ordered sequence of events in which each event
continues from an entity touched by its predecessor:
  * same identity      e.user == e'.user (or e'.dst_user)
  * host continuation  e.src_host == e'.dst_host (the attacker acts from where it logged on)
The statistic is a generalized likelihood ratio maximized over all paths of at most L events ending at e
(exact layered dynamic programming; layer h = paths with h+1 events):

    W_0(e) = lam'(e)
    W_h(e) = lam'(e) + max_{n in {user(e), src(e)}} [ M_n^{h-1} - alpha * log((1 + k_n)(2 + k_n)) - beta ]
    W(e)   = max_h W_h(e)

M_n^h is the best layer-h path value written to node n within the horizon H, and k_n the number of events
that touched n since that write. The penalty is the log of an inverse transition prior: the (k+1)-th event
touching n after the path reached it gets prior mass 1/((k+1)(k+2)) (which sums to 1); beta >= log(3)
pays for writing each path end to up to three nodes (user, dst host, dst user). With E_0[e^lam' | past]
<= 1 the path likelihood ratios summed over all continuations form a supermartingale, so by Ville's
inequality P(any benign path from a given start reaches W >= h) <= e^{-h} (false-alarm bound:
alerts/day <= events/day * e^{-h}). Busy entities - the failure mode of per-entity accumulation, see
docs/RESULTS_GO_NOGO.md - pay a large hop cost; quiet workstations a small one. The bound L on the path
length (the threat model's number of stages) keeps the statistic stationary: unbounded paths collect
small calibration errors over weeks and the benign maximum drifts upward.

Conditional calibration (``selfnorm``): lam is divided (in likelihood-ratio terms) by the largest of the
time-decayed averages of e^lam of the event's user, source host and destination host, each shrunk toward
1: lam' = lam - max_n log((S_n + c0) / (N_n + c0)). The marginal condition E_0[e^lam] = 1 is not enough on
real data: scanners, software updaters and newly deployed servers produce positive evidence on every
event. The normalizer is predictable (past only), so E_0[e^lam' | history] ~ 1 per entity.

Isolated evaluation (the protocol of docs/RESULTS_GO_NOGO.md): injected chain events READ the clean
memory and normalizers but never write them; each chain keeps a private shadow memory, so a chain only
accumulates its own evidence on top of the benign background. A chain alert is attributable when W >= h
and the alerting user has not already alerted on the clean stream earlier that day.

Modes (ablations): 0 = point (W = lam'), 1 = per-user CUSUM on lam' (M_u = max(0, M_u + lam')),
2 = path-GLR (this method). Memory O(nodes * L), time O(L) per event (numba kernel).
"""
from __future__ import annotations

import numpy as np
from numba import njit

POINT, USER_CUSUM, PATH = 0, 1, 2
NEVER = np.iinfo(np.int32).max
NEG = -1e18


@njit(cache=True)
def _pen(k):
    """Successor-choice cost log((k+1)(k+2)); sum_k 1/((k+1)(k+2)) = 1."""
    return np.log((k + 1.0) * (k + 2.0))


@njit(cache=True)
def _read(n, h, t, Mval, Mt, Mcnt, C, alpha, beta, H):
    if n < 0 or Mval[n, h] <= 0.0 or t - Mt[n, h] > H:
        return NEG
    return Mval[n, h] - alpha * _pen(C[n] - Mcnt[n, h]) - beta


@njit(cache=True)
def _write(n, h, W, t, Mval, Mt, Mcnt, C, alpha, beta, H):
    if n >= 0 and W >= _read(n, h, t, Mval, Mt, Mcnt, C, alpha, beta, H):
        Mval[n, h] = W
        Mt[n, h] = t
        Mcnt[n, h] = C[n]


@njit(cache=True)
def _sh_read(c, n, h, t, sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len, C, alpha, beta, H):
    best = NEG
    for i in range(sh_len[c]):
        if sh_node[c, i] == n and sh_layer[c, i] == h and sh_val[c, i] > 0.0 and t - sh_t[c, i] <= H:
            v = sh_val[c, i] - alpha * _pen(C[n] - sh_cnt[c, i]) - beta
            if v > best:
                best = v
    return best


@njit(cache=True)
def _sh_put(c, n, h, W, t, cnt, overwrite, sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len):
    """Store W for (chain c, node n, layer h): keep the max, or overwrite (CUSUM update)."""
    if n < 0:
        return
    for i in range(sh_len[c]):
        if sh_node[c, i] == n and sh_layer[c, i] == h:
            if overwrite or W >= sh_val[c, i]:
                sh_val[c, i] = W
                sh_t[c, i] = t
                sh_cnt[c, i] = cnt
            return
    i = sh_len[c]
    if i < sh_node.shape[1]:
        sh_node[c, i] = n
        sh_layer[c, i] = h
        sh_val[c, i] = W
        sh_t[c, i] = t
        sh_cnt[c, i] = cnt
        sh_len[c] = i + 1


@njit(cache=True)
def _norm(ti, ui, ai, bi, Su, Nu, Tu, tau_norm, c0):
    zmax = 0.0
    for k in range(3):
        n = ui if k == 0 else (ai if k == 1 else bi)
        dec = np.exp(-(ti - Tu[n]) / tau_norm) if Tu[n] > 0 else 0.0
        z = np.log((Su[n] * dec + c0) / (Nu[n] * dec + c0))
        if z > zmax:
            zmax = z
    return zmax


@njit(cache=True)
def _norm_update(ti, ui, ai, bi, x, Su, Nu, Tu, tau_norm):
    for k in range(3):
        if k == 2 and bi == ai:                               # process start / local logon: one host
            break
        n = ui if k == 0 else (ai if k == 1 else bi)
        dec = np.exp(-(ti - Tu[n]) / tau_norm) if Tu[n] > 0 else 0.0
        Su[n] = Su[n] * dec + x
        Nu[n] = Nu[n] * dec + 1.0
        Tu[n] = ti


@njit(cache=True)
def run_chunk(t, u, a, b, du, lam, chain, pos, day0,
              Mval, Mt, Mcnt, C, ucusum,
              umax, hs, first_alert,
              sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len,
              out_W, out_base,
              mode, alpha, beta, H,
              selfnorm, Su, Nu, Tu, tau_norm, c0, lam_cap,
              fa_feat, fa_ab, out_lam, out_hop):
    """Process one time-sorted chunk.

    Event arrays: t, u (user node), a (src host node), b (dst host node; == a for process starts),
    du (dst user node or -1), lam, chain (-1 = clean event, else chain index), pos (output slot of a chain
    event). Clean events update the clean memory, ``umax[u, day]`` and, for thresholds ``hs``,
    ``first_alert[u, day, j]``. Chain events read clean memory + their own shadow and write only the shadow.
    For post-alert triage, the alerting (first-crossing) clean event of each user-day and threshold is
    described in ``fa_feat[u, day, j] = (W, lam', best path length, identity switch)`` and
    ``fa_ab[u, day, j] = (src host, dst host)``; chain events get ``out_lam`` and ``out_hop``.
    """
    nb = hs.shape[0]
    L = Mval.shape[1]
    Wh = np.empty(L)
    Bh = np.empty(L)
    for i in range(t.shape[0]):
        ti, ui, ai, bi, di, ci = t[i], u[i], a[i], b[i], du[i], chain[i]
        li = lam[i]
        hop = 1
        if selfnorm:
            li = li - _norm(ti, ui, ai, bi, Su, Nu, Tu, tau_norm, c0)
            if ci < 0:
                _norm_update(ti, ui, ai, bi, np.exp(min(lam[i], lam_cap)), Su, Nu, Tu, tau_norm)
        d = (ti - 1) // 86400 + 1 - day0                      # LANL day number (1-based) - day0
        if ci < 0:                                            # ---------------- clean event
            if mode == POINT:
                W = li
            elif mode == USER_CUSUM:
                W = max(0.0, ucusum[ui]) + li
                ucusum[ui] = max(0.0, W)
            else:
                W = li
                Wh[0] = li
                for h in range(1, L):
                    inn = max(_read(ui, h - 1, ti, Mval, Mt, Mcnt, C, alpha, beta, H),
                              _read(ai, h - 1, ti, Mval, Mt, Mcnt, C, alpha, beta, H))
                    Wh[h] = inn + li if inn > 0.0 else NEG
                    if Wh[h] > W:
                        W = Wh[h]
                        hop = h + 1
            if W > umax[ui, d]:
                umax[ui, d] = W
            for j in range(nb):
                if W >= hs[j] and first_alert[ui, d, j] > ti:
                    first_alert[ui, d, j] = ti
                    fa_feat[ui, d, j, 0] = W
                    fa_feat[ui, d, j, 1] = li
                    fa_feat[ui, d, j, 2] = hop
                    fa_feat[ui, d, j, 3] = 1.0 if (di >= 0 and di != ui) else 0.0
                    fa_ab[ui, d, j, 0] = ai
                    fa_ab[ui, d, j, 1] = bi
            C[ui] += 1
            C[ai] += 1
            if bi != ai:
                C[bi] += 1
            if di >= 0 and di != ui:
                C[di] += 1
            if mode == PATH:
                for h in range(L - 1):                        # the last layer cannot be extended
                    if Wh[h] > 0.0:
                        _write(ui, h, Wh[h], ti, Mval, Mt, Mcnt, C, alpha, beta, H)
                        _write(bi, h, Wh[h], ti, Mval, Mt, Mcnt, C, alpha, beta, H)
                        if di != ui:
                            _write(di, h, Wh[h], ti, Mval, Mt, Mcnt, C, alpha, beta, H)
        else:                                                 # ---------------- chain event (isolated)
            if mode == POINT:
                W = li
                base = li
            elif mode == USER_CUSUM:
                own = _sh_read(ci, ui, 0, ti, sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len, C,
                               0.0, 0.0, 1 << 40)
                base = max(0.0, ucusum[ui]) + li
                W = max(max(0.0, ucusum[ui]), own) + li
                _sh_put(ci, ui, 0, max(0.0, W), ti, 0, True,
                        sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len)
            else:
                W = li
                base = li
                Wh[0] = li
                for h in range(1, L):
                    cl = max(_read(ui, h - 1, ti, Mval, Mt, Mcnt, C, alpha, beta, H),
                             _read(ai, h - 1, ti, Mval, Mt, Mcnt, C, alpha, beta, H))
                    sh = max(_sh_read(ci, ui, h - 1, ti, sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len, C,
                                      alpha, beta, H),
                             _sh_read(ci, ai, h - 1, ti, sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len, C,
                                      alpha, beta, H))
                    inn = max(cl, sh)
                    Wh[h] = inn + li if inn > 0.0 else NEG
                    Bh[h] = cl + li if cl > 0.0 else NEG
                    if Wh[h] > W:
                        W = Wh[h]
                        hop = h + 1
                    if Bh[h] > base:
                        base = Bh[h]
                for h in range(L - 1):
                    if Wh[h] > 0.0:
                        _sh_put(ci, ui, h, Wh[h], ti, C[ui], False, sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len)
                        _sh_put(ci, bi, h, Wh[h], ti, C[bi], False, sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len)
                        if di != ui:
                            _sh_put(ci, di, h, Wh[h], ti, C[di], False,
                                    sh_node, sh_layer, sh_val, sh_t, sh_cnt, sh_len)
            out_W[pos[i]] = W
            out_base[pos[i]] = base                           # same event without the chain's own history
            out_lam[pos[i]] = li
            out_hop[pos[i]] = hop


class Engine:
    """Holds clean memory + per-chain shadow memory across day chunks."""

    def __init__(self, n_nodes: int, n_users: int, n_days: int, n_chains: int, n_chain_events: int,
                 hs=(), mode: int = PATH, alpha: float = 1.0, beta: float = float(np.log(3)),
                 horizon_days: float = 22.0, day0: int = 0, max_hops: int = 8, shadow_slots: int = 256,
                 selfnorm: bool = True, norm_half_life_days: float = 7.0, norm_prior: float = 20.0,
                 lam_cap: float = 10.0):
        self.mode, self.alpha, self.beta = mode, float(alpha), float(beta)
        self.H, self.day0 = int(horizon_days * 86400), day0
        L = max_hops if mode == PATH else 1
        self.Mval = np.zeros((n_nodes, L))
        self.Mt = np.zeros((n_nodes, L), np.int64)
        self.Mcnt = np.zeros((n_nodes, L), np.int64)
        self.C = np.zeros(n_nodes, np.int64)
        self.ucusum = np.zeros(n_users)
        self.umax = np.full((n_users, n_days), -np.inf, np.float32)
        self.hs = np.asarray(hs, dtype=np.float64)
        self.first_alert = np.full((n_users, n_days, max(len(self.hs), 1)), NEVER, np.int32)
        m = max(n_chains, 1)
        self.sh_node = np.full((m, shadow_slots), -1, np.int64)
        self.sh_layer = np.zeros((m, shadow_slots), np.int64)
        self.sh_val = np.zeros((m, shadow_slots))
        self.sh_t = np.zeros((m, shadow_slots), np.int64)
        self.sh_cnt = np.zeros((m, shadow_slots), np.int64)
        self.sh_len = np.zeros(m, np.int64)
        self.out_W = np.full(max(n_chain_events, 1), np.nan)
        self.out_base = np.full(max(n_chain_events, 1), np.nan)
        self.selfnorm, self.c0, self.lam_cap = bool(selfnorm), float(norm_prior), float(lam_cap)
        self.tau_norm = norm_half_life_days * 86400 / np.log(2)
        self.Su = np.zeros(n_nodes)
        self.Nu = np.zeros(n_nodes)
        self.Tu = np.zeros(n_nodes, np.int64)
        nb = max(len(self.hs), 1)
        self.fa_feat = np.zeros((n_users, n_days, nb, 4), np.float32)
        self.fa_ab = np.full((n_users, n_days, nb, 2), -1, np.int32)
        self.out_lam = np.full(max(n_chain_events, 1), np.nan)
        self.out_hop = np.zeros(max(n_chain_events, 1), np.int64)

    def feed(self, t, u, a, b, du, lam, chain, pos):
        run_chunk(t, u, a, b, du, lam, chain, pos, self.day0,
                  self.Mval, self.Mt, self.Mcnt, self.C, self.ucusum,
                  self.umax, self.hs, self.first_alert,
                  self.sh_node, self.sh_layer, self.sh_val, self.sh_t, self.sh_cnt, self.sh_len,
                  self.out_W, self.out_base,
                  self.mode, self.alpha, self.beta, self.H,
                  self.selfnorm, self.Su, self.Nu, self.Tu, self.tau_norm, self.c0, self.lam_cap,
                  self.fa_feat, self.fa_ab, self.out_lam, self.out_hop)
