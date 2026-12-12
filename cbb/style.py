"""Team style, and the line model built on it.

Style: each team's season-to-date four factors, shooting, pace and recent form,
from its earlier finished games only (the row for a game never sees that game).

The line model predicts where the closing spread misses, i.e. y_margin -
closing line, from the model's gap to that line plus the style differences
between the teams (a ridge on z-scored features, refitted each season on the
seasons before it). Research (README, "line model"): over 2020-2026 walk-forward
its side of the closing spread won 55.1% where its edge was 2+ points (1,311
games, every season 50%+). The market overrates three-point shooting, which is
mostly luck, and underrates offensive rebounding. Pace adds nothing: the
market prices tempo well. The totals version is fitted the same way but is
shown only; it has not held up in 2026-27.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

STYLE = ["efg", "d_efg", "tov", "d_tov", "orb", "d_orb", "ftr", "d_ftr", "tpar", "d_tpar", "tp", "d_tp",
         "two", "d_two", "pace", "ortg", "drtg", "form4", "luck4", "dluck4", "rest"]
RAW = ["pts", "poss", "fgm", "fga", "3pm", "3pa", "ftm", "fta", "orb", "drb", "tov"]
MIN_GAMES = 5
ALPHA = 50.0
CLIP = 30.0


def _long(g: pd.DataFrame, fit_mask) -> pd.DataFrame:
    """One row per team per game, own and opponent box totals."""
    parts = []
    for me, op in (("home", "away"), ("away", "home")):
        d = pd.DataFrame({"game_id": g["game_id"].to_numpy(), "season": g["season"].to_numpy(),
                          "d": pd.to_datetime(g["date"]).to_numpy(), "t": g[f"{me}_key"].to_numpy(),
                          "side": me, "ok": np.asarray(fit_mask, bool)})
        for c in RAW:
            d[c] = g[f"{me}_{c}"].to_numpy(float)
            d["o_" + c] = g[f"{op}_{c}"].to_numpy(float)
        parts.append(d)
    x = pd.concat(parts, ignore_index=True)
    x = x[x["t"] != "NOND1"]
    stat = RAW + ["o_" + c for c in RAW]
    x["ok"] &= x[stat].notna().all(axis=1).to_numpy()
    x.loc[~x["ok"], stat] = 0.0
    return x.sort_values(["season", "t", "d", "game_id"]).reset_index(drop=True)


def team_style(g: pd.DataFrame, fit_mask) -> pd.DataFrame:
    """game_id, side, n, and STYLE as of tip-off. g needs home_key/away_key and
    the box columns; fit_mask marks finished, sane rows."""
    x = _long(g, fit_mask)
    grp = x.groupby(["season", "t"], sort=False)
    S = {c: grp[c].cumsum() - x[c] for c in RAW + ["o_" + c for c in RAW]}   # earlier games only
    n = grp["ok"].cumsum() - x["ok"].astype(int)
    f = pd.DataFrame({"game_id": x["game_id"], "side": x["side"], "n": n})
    with np.errstate(divide="ignore", invalid="ignore"):
        f["efg"] = (S["fgm"] + .5 * S["3pm"]) / S["fga"]
        f["d_efg"] = (S["o_fgm"] + .5 * S["o_3pm"]) / S["o_fga"]
        f["tov"], f["d_tov"] = S["tov"] / S["poss"], S["o_tov"] / S["o_poss"]
        f["orb"] = S["orb"] / (S["orb"] + S["o_drb"])
        f["d_orb"] = S["o_orb"] / (S["o_orb"] + S["drb"])
        f["ftr"], f["d_ftr"] = S["fta"] / S["fga"], S["o_fta"] / S["o_fga"]
        f["tpar"], f["d_tpar"] = S["3pa"] / S["fga"], S["o_3pa"] / S["o_fga"]
        f["tp"], f["d_tp"] = S["3pm"] / S["3pa"], S["o_3pm"] / S["o_3pa"]
        f["two"] = (S["fgm"] - S["3pm"]) / (S["fga"] - S["3pa"])
        f["d_two"] = (S["o_fgm"] - S["o_3pm"]) / (S["o_fga"] - S["o_3pa"])
        f["pace"] = (S["poss"] + S["o_poss"]) / 2 / n.replace(0, np.nan)
        f["ortg"], f["drtg"] = 100 * S["pts"] / S["poss"], 100 * S["o_pts"] / S["o_poss"]
        net = np.where(x["ok"], 100 * (x["pts"] - x["o_pts"]) / x["poss"].replace(0, np.nan), np.nan)
        tpd = np.where(x["ok"], x["3pm"] - x["3pa"] * f["tp"], np.nan)
        dtpd = np.where(x["ok"], x["o_3pm"] - x["o_3pa"] * f["d_tp"], np.nan)
    key = [x["season"], x["t"]]
    f["form4"] = _recent(pd.Series(net), key, "mean") - (f["ortg"] - f["drtg"])
    f["luck4"] = _recent(pd.Series(tpd), key, "sum")
    f["dluck4"] = _recent(pd.Series(dtpd), key, "sum")
    f["rest"] = grp["d"].diff().dt.days.clip(upper=7).to_numpy()
    return f


def _recent(v: pd.Series, key, how: str) -> pd.Series:
    """Over the last four finished games before each row (three at least)."""
    def one(s):
        done = s.dropna()
        r = done.rolling(4, min_periods=3)
        r = r.mean() if how == "mean" else r.sum()
        return r.reindex(s.index).ffill().shift(1)
    return v.groupby(key, sort=False, group_keys=False).apply(one)


def attach(x: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Home-minus-away (D_) and home-plus-away (S_) style columns on x."""
    h = f[f["side"] == "home"].drop(columns="side").set_index("game_id")
    a = f[f["side"] == "away"].drop(columns="side").set_index("game_id")
    out = x.copy()
    hh, aa = h.reindex(out["game_id"]), a.reindex(out["game_id"])
    out["style_n"] = np.fmin(hh["n"].to_numpy(float), aa["n"].to_numpy(float))
    for c in STYLE:
        out["D_" + c] = hh[c].to_numpy() - aa[c].to_numpy()
        out["S_" + c] = hh[c].to_numpy() + aa[c].to_numpy()
    return out


# ------------------------------------------------------------ the line model
SPREAD_COLS = ["gap"] + ["D_" + c for c in STYLE] + ["neu"]
TOTAL_COLS = ["gap_t"] + ["S_" + c for c in STYLE] + ["neu"]


def _frame(x: pd.DataFrame, margin_col="pred_margin", total_col="pred_total") -> pd.DataFrame:
    z = x.copy()
    z["gap"] = z[margin_col] - z["line_margin"]
    z["gap_t"] = z[total_col] - z["line_total"]
    z["neu"] = z["neutral"].astype(float)
    return z


class LineModel:
    """Ridge on z-scored features: each feature centred on its season's mean,
    scaled by its pooled sd from training."""

    def __init__(self, cols, target):
        self.cols, self.target = cols, target

    def _z(self, z):
        m = z[self.cols].groupby(z["season"]).transform("mean")
        return ((z[self.cols] - m) / self.sd).fillna(0.0)

    def fit(self, z: pd.DataFrame):
        k = (z["style_n"] >= MIN_GAMES) & z[self.target].notna() & z[self.cols[0]].notna()
        z = z[k]
        self.n = int(len(z))
        if self.n < 500:
            self.m = None
            return self
        self.sd = z[self.cols].std().replace(0, 1.0)
        self.m = Ridge(alpha=ALPHA).fit(self._z(z), z[self.target].clip(-CLIP, CLIP))
        return self

    def predict(self, z: pd.DataFrame, ref: pd.DataFrame | None = None) -> np.ndarray:
        """Predicted miss of the line (home cover margin / points over). ref:
        rows of the same seasons used for the season means (defaults to z)."""
        out = np.full(len(z), np.nan)
        if self.m is None or not len(z):
            return out
        ok = ((z["style_n"] >= MIN_GAMES) & z[self.cols[0]].notna()).to_numpy()
        if not ok.any():
            return out
        ref = z[ok] if ref is None else ref[(ref["style_n"] >= MIN_GAMES) & ref[self.cols[0]].notna()]
        both = pd.concat([ref[self.cols + ["season"]], z.loc[ok, self.cols + ["season"]]], ignore_index=True)
        zz = self._z(both).iloc[len(ref):]
        out[ok] = self.m.predict(zz)
        return out


def prepare(x: pd.DataFrame) -> pd.DataFrame:
    z = _frame(x)
    z["ats"] = z["y_margin"] - z["line_margin"]
    z["ou"] = z["y_total"] - z["line_total"]
    return z


def walk_forward(z: pd.DataFrame, first: int) -> pd.DataFrame:
    """lm_cover / lm_over for every season from `first`, fitted on earlier seasons."""
    parts = []
    for s in sorted(z["season"].unique()):
        if s < first:
            continue
        tr, te = z[z["season"] < s], z[z["season"] == s].copy()
        te["lm_cover"] = LineModel(SPREAD_COLS, "ats").fit(tr).predict(te)
        te["lm_over"] = LineModel(TOTAL_COLS, "ou").fit(tr).predict(te)
        parts.append(te)
    return pd.concat(parts, ignore_index=True) if parts else z.iloc[0:0]
