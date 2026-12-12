"""From ratings to forecasts: stage two, the market layer, probabilities.

Stage two is a small linear model over the ratings, refit for each season on
the five before it (walk-forward: a season is never fitted on itself):

  margin: rating margin, its early-season version, rest difference,
          non-D1 opponent, neutral site, conference game, postseason
  total:  rating total, early-season terms, pace vs league, the same flags

The market layer learns the market's correction to our ratings: a ridge
solve, per team, on (closing line - our forecast) over this season's earlier
games with a saved line. On 2026-27 games (Nov 1 - Dec 11, 626 with lines)
it took margin MAE 9.57 -> 9.38 and its gap to the opening number
correlated +0.14 with where the line closed. It is used only where a team
has line history; otherwise the fair line is the model's.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression, Ridge

import config as C

FM = ["r_margin", "m_early", "rest_diff", "nond1", "neu", "conf", "post"]
FT = ["r_total", "t_early", "early", "nond1", "conf", "post", "poss_dev", "neu"]


def features(g: pd.DataFrame) -> pd.DataFrame:
    """g needs: game_id, date, season, home_key/away_key, neutral, conf_game,
    postseason, rm_home/rm_away (margin engine), rt_home/rt_away/rt_poss (total engine)."""
    x = g.copy()
    x["d"] = pd.to_datetime(x["date"])
    x["r_margin"] = x["rm_home"] - x["rm_away"]
    x["r_total"] = x["rt_home"] + x["rt_away"]
    long = pd.concat([x[["game_id", "d", "home_key"]].set_axis(["game_id", "d", "t"], axis=1),
                      x[["game_id", "d", "away_key"]].set_axis(["game_id", "d", "t"], axis=1)])
    long = long[long["t"] != "NOND1"].sort_values(["t", "d"])
    long["rest"] = long.groupby("t")["d"].diff().dt.days.clip(upper=7).fillna(7)
    rest = long.set_index(["game_id", "t"])["rest"]
    hr = np.array([rest.get((gid, t), 7) for gid, t in zip(x["game_id"], x["home_key"])], float)
    ar = np.array([rest.get((gid, t), 7) for gid, t in zip(x["game_id"], x["away_key"])], float)
    x["home_rest"], x["away_rest"] = hr, ar
    x["rest_diff"] = np.clip(hr, 0, 4) - np.clip(ar, 0, 4)
    x["nond1"] = ((x["home_key"] == "NOND1") | (x["away_key"] == "NOND1")).astype(float)
    x["neu"] = x["neutral"].astype(float)
    x["conf"] = x["conf_game"].astype(float)
    x["post"] = x["postseason"].astype(float)
    start = x.groupby("season")["d"].transform("min")
    x["early"] = np.exp(-(x["d"] - start).dt.days / 30.0)
    x["m_early"] = x["r_margin"] * x["early"]
    x["t_early"] = x["r_total"] * x["early"]
    x["poss_dev"] = x["rt_poss"] - x.groupby("season")["rt_poss"].transform("mean")
    x["y_margin"] = x["home_pts"] - x["away_pts"]
    x["y_total"] = x["home_pts"] + x["away_pts"]
    return x


def _ok(x):
    return x["r_margin"].notna() & x["r_total"].notna()


def fit(x: pd.DataFrame) -> dict:
    k = _ok(x) & x["y_margin"].notna()
    mm = Ridge(C.STAGE2_RIDGE).fit(x.loc[k, FM], x.loc[k, "y_margin"])
    mt = Ridge(C.STAGE2_RIDGE).fit(x.loc[k, FT], x.loc[k, "y_total"])
    pm = mm.predict(x.loc[k, FM])
    try:
        lr = LogisticRegression(alpha=1e-6)
    except TypeError:                                          # scikit-learn < 1.10
        lr = LogisticRegression(C=1e6)
    lr = lr.fit(pm.reshape(-1, 1) / 10, (x.loc[k, "y_margin"] > 0).astype(int))
    return {"m": mm, "t": mt, "lr": lr, "n": int(k.sum())}


def predict(f: dict, x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    k = _ok(x)
    for c in ("pred_margin", "pred_total", "home_win_prob"):
        x[c] = np.nan
    if k.any():
        x.loc[k, "pred_margin"] = f["m"].predict(x.loc[k, FM])
        x.loc[k, "pred_total"] = f["t"].predict(x.loc[k, FT])
        x.loc[k, "home_win_prob"] = f["lr"].predict_proba(x.loc[k, ["pred_margin"]].to_numpy() / 10)[:, 1]
    return x


def walk_forward(x: pd.DataFrame, first_eval: int) -> pd.DataFrame:
    """Each season predicted by a stage two fitted on the STAGE2_YEARS before it."""
    done = x["y_margin"].notna()
    out = []
    for s in sorted(x["season"].unique()):
        if s < first_eval:
            continue
        tr = x[done & (x["season"] < s) & (x["season"] >= s - C.STAGE2_YEARS)]
        if len(tr) < 2000:
            continue
        out.append(predict(fit(tr), x[x["season"] == s]))
    return pd.concat(out, ignore_index=True) if out else x.iloc[0:0]


def fit_final(x: pd.DataFrame, season: int) -> dict:
    tr = x[x["y_margin"].notna() & (x["season"] < season) & (x["season"] >= season - C.STAGE2_YEARS)]
    return fit(tr)


# ------------------------------------------------------------- market layer
def market_layer(hist: pd.DataFrame, target: pd.DataFrame, lam: float = 2.0, min_games: int = 100) -> pd.DataFrame:
    """Add `fair_margin` to target: the model plus the market's per-team
    correction learned from hist (earlier games with a closing line, same
    season, with pred_margin and line_margin). Teams with no line history get
    no correction."""
    target = target.copy()
    target["fair_margin"] = target["pred_margin"]
    target["mkt_adj"] = 0.0
    h = hist[hist["line_margin"].notna() & hist["pred_margin"].notna()]
    if len(h) < min_games:
        return target
    teams = sorted(set(h["home_key"]) | set(h["away_key"]))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    X = np.zeros((len(h), n + 1))
    r = np.arange(len(h))
    X[r, h["home_key"].map(ix).to_numpy()] += 1
    X[r, h["away_key"].map(ix).to_numpy()] -= 1
    X[:, n] = (~h["neutral"].astype(bool)).astype(float)
    y = (h["line_margin"] - h["pred_margin"]).to_numpy(float)
    beta = np.linalg.solve(X.T @ X + np.diag(np.r_[np.full(n, lam), 1.0]), X.T @ y)
    seen = set(teams)
    adj = []
    for hk, ak, neu in zip(target["home_key"], target["away_key"], target["neutral"].astype(bool)):
        if hk in seen or ak in seen:
            a = (beta[ix[hk]] if hk in ix else 0) - (beta[ix[ak]] if ak in ix else 0) + (0 if neu else beta[n])
        else:
            a = 0.0
        adj.append(a)
    target["mkt_adj"] = adj
    target["fair_margin"] = target["pred_margin"] + target["mkt_adj"]
    return target


def market_walk_forward(v: pd.DataFrame, lam: float = 2.0) -> pd.DataFrame:
    """fair_margin for every game in v, each day from earlier days only."""
    v = v.sort_values("date")
    parts = [market_layer(v[(v["date"] < d) & (v["season"] == grp["season"].iloc[0])], grp, lam)
             for d, grp in v.groupby("date")]
    return pd.concat(parts) if parts else v


# ------------------------------------------------------------ probabilities
def cover_prob(pred: float, line: float, sd: float) -> float:
    """P(home margin > line) under a scaled Student-t: college margins have
    fat tails. Half-point lines have no push; whole numbers split it."""
    return float(1 - student_t.cdf((line - pred) / (sd * np.sqrt((C.T_DOF - 2) / C.T_DOF)), C.T_DOF))


def total_over_prob(pred: float, line: float, sd: float) -> float:
    return cover_prob(pred, line, sd)


# ----------------------------------------------- calibrated cover chances
def side_calibration(gap, won, strength: float = 1.0) -> dict:
    """How often the model's side of the line has actually won, by gap:
    P(model's side wins) = 1 / (1 + exp(-b |gap| / 5)), with no intercept (a
    zero gap is a coin flip) and an L2 pull toward b = 0. The Student-t
    probability assumes the model is as good as the market, and it is not
    (9.2 vs 8.8 MAE against this season's closing spreads), so the page shows
    this instead: the chance the model's side has really had at that gap. It
    rises above 50% only as fast as the graded record earns it."""
    gap = np.abs(np.asarray(gap, float))
    won = np.asarray(won, bool)
    if len(gap) < 30 or won.all() or not won.any():
        return {"b": 0.0, "n": int(len(gap))}
    X = (gap / 5.0).reshape(-1, 1)
    try:
        lr = LogisticRegression(fit_intercept=False, alpha=1.0 / strength)
    except TypeError:                                          # scikit-learn < 1.10
        lr = LogisticRegression(fit_intercept=False, C=strength)
    lr.fit(X, won.astype(int))
    return {"b": round(float(lr.coef_[0, 0]), 4), "n": int(len(gap))}


def side_prob(cal: dict, gap: float) -> float:
    return float(1 / (1 + np.exp(-(cal or {}).get("b", 0.0) * abs(gap) / 5.0)))
