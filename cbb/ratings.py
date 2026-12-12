"""Tempo-free team ratings, solved walk-forward.

For every game day, on that season's finished games before the day:

    100 * points / possessions = mu + home/2 + Off(team) + Def(opponent)
    possessions                = tempo_mu + Tempo(home) + Tempo(away)

weighted by possessions and an exponential decay, and ridge-penalised toward
each team's preseason prior (so the prior fades as games pile up instead of
being switched off on a date). Def is points allowed above average: lower is
better. A game's forecast is the two expected efficiencies times the expected
possessions.

Leak-free by construction: a day's ratings use only games finished before it.
tests/test_offline.py deletes the future and demands identical numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cbb.data import NOND1


def _accumulate(n_par, rows, w, y):
    """A'WA and A'Wy for a design where every row has a few unit-ish entries.
    rows: list of (index_array, value_array)."""
    AtA = np.zeros(n_par * n_par)
    Atb = np.zeros(n_par)
    for ia, va in rows:
        Atb += np.bincount(ia, weights=w * va * y, minlength=n_par)
        for ib, vb in rows:
            AtA += np.bincount(ia * n_par + ib, weights=w * va * vb, minlength=n_par * n_par)
    return AtA.reshape(n_par, n_par), Atb


def luck_adjusted(g: pd.DataFrame, share: float) -> tuple[np.ndarray, np.ndarray]:
    """Points with `share` of the made-threes above the season's league rate
    removed: opponent three-point percentage is mostly luck."""
    hp = g["home_pts"].to_numpy(float).copy()
    ap = g["away_pts"].to_numpy(float).copy()
    if not share:
        return hp, ap
    for s in g["season"].unique():
        k = (g["season"] == s).to_numpy()
        m = np.r_[g.loc[k, "home_3pm"], g.loc[k, "away_3pm"]].astype(float)
        a = np.r_[g.loc[k, "home_3pa"], g.loc[k, "away_3pa"]].astype(float)
        if np.nansum(a) <= 0:
            continue
        rate = np.nansum(m) / np.nansum(a)
        for side, arr in (("home", hp), ("away", ap)):
            dm = g.loc[k, f"{side}_3pm"].to_numpy(float) - g.loc[k, f"{side}_3pa"].to_numpy(float) * rate
            arr[k] -= share * 3 * np.nan_to_num(dm)
    return hp, ap


class Prior:
    """Preseason prior: last season (shrunk), two seasons ago, and the roster.

    roster: {(season, team): (returning_share, transfer_share)}
    transfers: {season: [(team, previous_team, previous_minutes_share), ...]}"""

    def __init__(self, cfg: dict, coef: dict | None = None, roster=None, transfers=None, unknown_net=-15.0):
        self.shrink, self.shrink2 = cfg["prior_shrink"], cfg["prior2"]
        self.coef, self.roster, self.transfers = coef, roster or {}, transfers or {}
        self.unknown = unknown_net

    def __call__(self, season, teams, last, last2):
        po = self.shrink * last["off"] + self.shrink2 * last2["off"]
        pd_ = self.shrink * last["def"] + self.shrink2 * last2["def"]
        pt = self.shrink * last["tempo"] + self.shrink2 * last2["tempo"]
        if not self.coef:
            return po, pd_, pt
        c = self.coef
        ix = {t: i for i, t in enumerate(teams)}
        n1 = last["off"] - last["def"]
        n2 = last2["off"] - last2["def"]
        xv = np.zeros(len(teams))
        for t, pt_, sh in self.transfers.get(season, []):
            i, j = ix.get(t), ix.get(pt_)
            if i is not None:
                xv[i] += sh * (n1[j] if j is not None else self.unknown)
        for t, i in ix.items():
            r = self.roster.get((season, t))
            if r is None or t == NOND1:
                continue
            ret, xs = r
            target = (c["n1"] * n1[i] + c["n2"] * n2[i] + c["n1ret"] * n1[i] * ret + c["xv"] * xv[i]
                      + c["ret"] * ret + c["xfer"] * xs + c["c"])
            delta = target - (po[i] - pd_[i])
            po[i] += delta / 2
            pd_[i] -= delta / 2
        return po, pd_, pt


def rate(g: pd.DataFrame, cfg: dict, prior: Prior | None = None, fit_mask: np.ndarray | None = None,
         min_games: int = 50) -> tuple[pd.DataFrame, dict]:
    """g: one row per game with home_key/away_key, date, season, scores,
    possessions. Returns (per-game pre-game projections, latest ratings)."""
    g = g.sort_values(["date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(g["home_key"]) | set(g["away_key"]))
    ix = {t: i for i, t in enumerate(teams)}
    nT = len(teams)
    hi = g["home_key"].map(ix).to_numpy()
    ai = g["away_key"].map(ix).to_numpy()
    neu = g["neutral"].astype(bool).to_numpy()
    day = pd.to_datetime(g["date"]).to_numpy("datetime64[D]")
    season = g["season"].astype(int).to_numpy()
    fit = fit_mask if fit_mask is not None else np.ones(len(g), bool)
    poss = ((g["home_poss"] + g["away_poss"]) / 2).to_numpy(float)
    hp, ap = luck_adjusted(g, cfg.get("luck3", 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        ho, ao = 100 * hp / poss, 100 * ap / poss
    zero = {"off": np.zeros(nT), "def": np.zeros(nT), "tempo": np.zeros(nT)}
    out = np.full((len(g), 4), np.nan)
    finals: dict[int, dict] = {}
    prior_o = prior_d = prior_t = np.zeros(nT)
    cur, last = None, None
    P = 2 + 2 * nT
    for d in np.unique(day):
        idx = np.where(day == d)[0]
        s = season[idx[0]]
        if s != cur:
            if last is not None:
                finals[cur] = last
            l1 = finals.get(s - 1, zero)
            l2 = finals.get(s - 2, l1)
            if prior is not None:
                prior_o, prior_d, prior_t = prior(s, teams, l1, l2)
            else:
                prior_o, prior_d, prior_t = l1["off"] * 0, l1["def"] * 0, l1["tempo"] * 0
            cur = s
            last = None
        m = np.where((day < d) & (season == s) & fit)[0]
        if len(m) >= min_games and (last is None or last["games"] != len(m)):
            age = (d - day[m]).astype(float)
            w = np.exp(-np.log(2) * age / cfg["halflife"]) * poss[m] / 70.0
            n = len(m)
            hcol = np.where(neu[m], 0.0, 0.5)
            one, zer = np.ones(n), np.zeros(n, int)
            A1, b1 = _accumulate(P, [(zer, one), (zer + 1, hcol), (2 + hi[m], one), (2 + nT + ai[m], one)], w, ho[m])
            A2, b2 = _accumulate(P, [(zer, one), (zer + 1, -hcol), (2 + ai[m], one), (2 + nT + hi[m], one)], w, ao[m])
            lam = np.r_[0.0, 0.0, np.full(2 * nT, cfg["ridge"])]
            beta = np.linalg.solve(A1 + A2 + np.diag(lam + 1e-9), b1 + b2 + lam * np.r_[0, 0, prior_o, prior_d])
            At, bt = _accumulate(1 + nT, [(zer, one), (1 + hi[m], one), (1 + ai[m], one)], w, poss[m])
            lt = np.r_[0.0, np.full(nT, cfg["tempo_ridge"])]
            bt_ = np.linalg.solve(At + np.diag(lt + 1e-9), bt + lt * np.r_[0, prior_t])
            last = {"mu": beta[0], "hca": beta[1], "off": beta[2:2 + nT], "def": beta[2 + nT:],
                    "tmu": bt_[0], "tempo": bt_[1:], "games": n, "date": str(d)}
        r = last
        if r is None:
            prev = finals.get(s - 1)
            if prev is None:
                continue
            # before this season's first solve: last season's league constants, this season's priors
            r = {**prev, "off": prior_o, "def": prior_d, "tempo": prior_t}
        e = np.where(neu[idx], 0.0, r["hca"] / 2)
        pp = r["tmu"] + r["tempo"][hi[idx]] + r["tempo"][ai[idx]]
        out[idx, 0] = (r["mu"] + e + r["off"][hi[idx]] + r["def"][ai[idx]]) * pp / 100
        out[idx, 1] = (r["mu"] - e + r["off"][ai[idx]] + r["def"][hi[idx]]) * pp / 100
        out[idx, 2] = pp
        played = np.bincount(np.r_[hi[m], ai[m]], minlength=nT) if len(m) else np.zeros(nT)
        out[idx, 3] = np.minimum(played[hi[idx]], played[ai[idx]])
    if last is not None:
        finals[cur] = last
    res = g[["game_id"]].copy()
    res["r_home"], res["r_away"], res["r_poss"], res["r_games"] = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    latest = finals[max(finals)] if finals else None
    table = None
    if latest is not None:
        table = pd.DataFrame({"team": teams, "off": latest["mu"] + latest["off"], "def": latest["mu"] + latest["def"],
                              "tempo": latest["tmu"] + latest["tempo"]})
        table["net"] = table["off"] - table["def"]
    return res, {"finals": finals, "teams": teams, "table": table}


def roster_inputs(minutes: dict[int, pd.DataFrame], roster_games: int = 3):
    """(roster, transfers) for Prior from per-season player minutes."""
    roster, transfers = {}, {}
    share = {}
    for s, m in minutes.items():
        if len(m) == 0:
            continue
        tot = m.groupby("team_id")["minutes"].transform("sum")
        share[s] = dict(zip(zip(m["athlete_id"].astype(str), m["team_id"].astype(str)), 5 * m["minutes"] / tot))
    prev_of = {}
    for s in share:
        by_player = {}
        for (p, t), v in share[s].items():
            by_player.setdefault(p, []).append((t, v))
        prev_of[s] = by_player
    for s, m in minutes.items():
        if s - 1 not in prev_of or len(m) == 0:
            continue
        ros = m[m["team_rank_of_first"] <= roster_games]
        acc: dict = {}
        xs: list = []
        for p, t in zip(ros["athlete_id"].astype(str), ros["team_id"].astype(str)):
            ret, xf = acc.get(t, (0.0, 0.0))
            for pt, v in prev_of[s - 1].get(p, []):
                if pt == t:
                    ret += v / 5
                else:
                    xf += v / 5
                    xs.append((t, pt, v / 5))
            acc[t] = (ret, xf)
        for t, v in acc.items():
            roster[(s, t)] = v
        transfers[s] = xs
    return roster, transfers
