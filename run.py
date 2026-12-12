"""The daily job: today's and tomorrow's games (Pacific time), forecast and
published to docs/index.html.

    python run.py              # fetch, rate, forecast, grade, publish
    python run.py --offline    # use only data/cache (no network) - for tests

Steps
  1. history from sportsdataverse (cached), gaps filled from ESPN summaries
  2. the slate from ESPN's scoreboard, lines from ESPN + the sportslines feed
  3. two rating solves (margin, total), stage two, the market layer
  4. grade every finished game this season against its closing line
  5. write docs/index.html, docs/cbb.json, docs/ratings.html, data/metrics.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from cbb import data as D
from cbb import lines as L
from cbb import model as M
from cbb import ratings as R
from cbb import style as S
from cbb import render as P
from cbb import vs_line as V

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("run")


def rate_all(g: pd.DataFrame, today: dt.date, offline: bool) -> tuple[pd.DataFrame, dict]:
    seasons = sorted(g["season"].astype(int).unique())
    mins = {}
    for s in seasons:
        try:
            mins[s] = D.season_roster_minutes(s, today) if not offline else pd.read_csv(D.CACHE / f"minutes_{s}.csv.gz")
        except Exception as exc:                               # noqa: BLE001
            log.warning("minutes %s: %s", s, exc)
    roster, transfers = R.roster_inputs(mins, C.ROSTER_GAMES)
    out = g.sort_values(["date", "game_id"]).reset_index(drop=True)
    info = {}
    for name, cfg in (("rm", C.MARGIN_RATING), ("rt", C.TOTAL_RATING)):
        pr = R.Prior(cfg, C.ROSTER_PRIOR, roster, transfers, C.UNKNOWN_TRANSFER_NET)
        res, inf = R.rate(out, cfg, pr, fit_mask=D.sane(out).to_numpy(), min_games=C.MIN_GAMES_TO_SOLVE)
        out[f"{name}_home"], out[f"{name}_away"] = res["r_home"].to_numpy(), res["r_away"].to_numpy()
        out[f"{name}_poss"], out["r_games"] = res["r_poss"].to_numpy(), res["r_games"].to_numpy()
        info[name] = inf
    return out, info


def closing(today: dt.date, games: pd.DataFrame, offline: bool) -> pd.DataFrame:
    """This season's closing lines: the run archive, plus the sportslines
    moves log rebuilt into per-game medians (cached, refreshed for recent days)."""
    arch = L.closing_lines()
    path = L.LINES / "sportslines_closing.csv"
    have = pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame()
    if not offline:
        season_start = dt.date(D.season_of(today) - 1, 11, 1)
        start = season_start if have.empty else max(season_start, today - dt.timedelta(days=4))
        mv = L.sportslines_moves(start, today)
        cur = games[games["season"] == D.season_of(today)]
        new = L.closing_from_moves(mv, cur)
        if len(new):
            have = pd.concat([have, new]).drop_duplicates("game_id", keep="last") if len(have) else new
            L.LINES.mkdir(parents=True, exist_ok=True)
            have.to_csv(path, index=False)
    if len(have) and len(arch):
        return pd.concat([have, arch[~arch["game_id"].isin(have["game_id"])]], ignore_index=True)
    return have if len(have) else arch


def line_model(oos: pd.DataFrame, cl: pd.DataFrame, style: pd.DataFrame, season: int):
    """Grade the line model walk-forward (every season from C.LINE_MODEL_FROM,
    fitted on the seasons before it) and return (metrics, slate predictor)."""
    lines = L.espn_history()
    if len(cl):
        now = cl[["game_id", "line_margin", "line_total"]].dropna(subset=["line_margin"])
        lines = pd.concat([now, lines[~lines["game_id"].isin(now["game_id"])]], ignore_index=True)
    h = oos[(oos["nond1"] == 0) & oos["y_margin"].notna()].merge(lines, on="game_id", how="inner")
    z = S.prepare(S.attach(h, style))
    w = S.walk_forward(z, C.LINE_MODEL_FROM)
    w = w.assign(lm_margin=w["line_margin"] + w["lm_cover"], lm_total=w["line_total"] + w["lm_over"])
    rep = lambda d: V.report(d, "lm_margin", "lm_total", C.LINE_GAPS, C.LINE_TOTAL_GAPS)   # noqa: E731
    past, cur = w[w["season"] < season], w[w["season"] == season]
    out = {"seasons": f"{C.LINE_MODEL_FROM}-{season - 1}", "history": rep(past), "season": rep(cur),
           "all": rep(w), "by_season": {}}
    for s, d in past.groupby("season"):
        r = rep(d).get("spread") or []
        big = [x for x in r if x["lo"] >= 2]
        won, lost = sum(x["won"] for x in big), sum(x["lost"] for x in big)
        out["by_season"][str(int(s))] = {"won": won, "lost": lost}
    out["flags"] = V.flag_table({"spread": out["all"].get("spread") or []})
    out["leans"] = V.lean_record(cur, "lm_margin", "lm_total", min_gap=1.5)
    sp = S.LineModel(S.SPREAD_COLS, "ats").fit(z[z["season"] < season])
    tt = S.LineModel(S.TOTAL_COLS, "ou").fit(z[z["season"] < season])
    ref = z[z["season"] == season]
    print(f"line model: {len(w):,} graded games, fitted on {sp.n:,} for {season}")

    def predict(pred: pd.DataFrame) -> pd.DataFrame:
        if not len(pred):
            return pred
        q = pred.assign(line_margin=pred["mkt_margin"], line_total=pred["mkt_total"], season=season)
        q = S.prepare(S.attach(q, style))
        pred = pred.copy()
        pred["lm_cover"], pred["lm_over"] = sp.predict(q, ref), tt.predict(q, ref)
        return pred
    return out, predict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    now = dt.datetime.now(C.PT)
    today_pt = now.date()
    today_et = now.astimezone(C.ET).date()
    season = D.season_of(today_et)

    hist = D.all_games(today_et, C.FIRST_SEASON, a.offline)
    horizon = (today_et + dt.timedelta(days=1)).isoformat()
    hist = hist[hist["done"] | (hist["date"] <= horizon)]
    print(f"history: {len(hist):,} games, {hist['done'].sum():,} finished, through {hist.loc[hist['done'], 'date'].max()}")
    slate = pd.DataFrame()
    if not a.offline:
        days = [today_et - dt.timedelta(days=d) for d in (3, 2, 1)] + [today_et, today_et + dt.timedelta(days=1)]
        slate, fill = D.live_games(days, set(hist.loc[hist["done"], "game_id"].astype(str)))
        if len(fill):
            hist = pd.concat([hist, fill], ignore_index=True).drop_duplicates("game_id", keep="first")
            print(f"filled {len(fill)} finished games from ESPN summaries")
    # upcoming games join the table as unplayed rows so they get pre-game ratings
    if len(slate):
        up = slate[~slate["game_id"].isin(hist.loc[hist["done"], "game_id"])].copy()
        up["season"] = season
        up["done"] = False
        up = D._finish(up)
        g = pd.concat([hist[~hist["game_id"].isin(up["game_id"])], up], ignore_index=True)
    else:
        g = hist
    d1 = D.d1_teams(g)
    if len(slate):
        for side in ("home", "away"):
            k = slate[f"{side}_conf"].notna()
            d1 |= {(season, t) for t in slate.loc[k, f"{side}_id"].astype(str)}
    g = D.label_teams(g, d1)
    g = g[D.sane(g) | ~g["done"]]

    rated, info = rate_all(g, today_et, a.offline)
    x = M.features(rated)
    x.loc[~x["done"], ["y_margin", "y_total"]] = np.nan
    oos = M.walk_forward(x, C.EVAL_FROM)
    d1g = oos[(oos["nond1"] == 0) & oos["y_margin"].notna()]
    metrics = {"generated_at": now.isoformat(), "season": season,
               "walk_forward": {"games": int(len(d1g)), "seasons": f"{C.EVAL_FROM}-{season}",
                                "margin_mae": round(float((d1g["y_margin"] - d1g["pred_margin"]).abs().mean()), 3),
                                "total_mae": round(float((d1g["y_total"] - d1g["pred_total"]).abs().mean()), 3),
                                "winners": round(float(((d1g["pred_margin"] > 0) == (d1g["y_margin"] > 0)).mean()), 4)}}

    # ---- grade this season against its closing lines
    cl = closing(today_et, g, a.offline)
    cur = oos[oos["season"] == season].merge(cl, on="game_id", how="left") if len(cl) else oos[oos["season"] == season].assign(line_margin=np.nan, line_total=np.nan)
    graded = cur[cur["y_margin"].notna()]
    if graded["line_margin"].notna().sum():
        graded = M.market_walk_forward(graded)
    rep = V.report(graded)
    rep_fair = V.report(graded, margin_col="fair_margin") if "fair_margin" in graded else {}
    metrics["vs_line"] = rep
    metrics["vs_line_fair"] = rep_fair
    metrics["flags"] = V.flag_table(rep)
    metrics["leans"] = V.lean_record(graded, "fair_margin" if "fair_margin" in graded else "pred_margin", "pred_total")

    # ---- the line model: model gap + team style -> where the closing line misses
    style = S.team_style(rated, D.sane(rated).to_numpy())
    lm_hist, lm_now = line_model(oos, cl, style, season)
    metrics["line_model"] = lm_hist
    print(json.dumps({k: v for k, v in metrics["walk_forward"].items()}, indent=1))
    print("vs closing line:", rep.get("spread_mae"), rep.get("total_mae"), "fair:", rep_fair.get("spread_mae"))

    # ---- the slate
    fit = M.fit_final(x, season)
    pred = pd.DataFrame()
    if len(slate):
        sl = slate.copy()
        st = pd.to_datetime(sl["start_utc"], utc=True)
        sl["date_pt"] = st.dt.tz_convert(C.PT).dt.date.astype(str)
        sl = sl[sl["date_pt"].isin([today_pt.isoformat(), (today_pt + dt.timedelta(days=1)).isoformat()])]
        sl = L.best_lines(sl, L.match_feed(sl, L.sportslines_feed()))
        L.snapshot(sl, now)
        cols = [c for c in x.columns if c not in sl.columns or c == "game_id"]
        pred = sl.merge(x[cols], on="game_id", how="left")
        pred = M.predict(fit, pred)
        hist_lines = graded if "fair_margin" in graded else graded.assign(fair_margin=graded.get("pred_margin"))
        pred = M.market_layer(hist_lines, pred.assign(neutral=pred["neutral"].astype(bool)))
        pred = lm_now(pred)
    payload = P.payload(pred, metrics, now)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "cbb.json").write_text(json.dumps(payload, indent=1, default=str))
    (ROOT / "docs" / "index.html").write_text(P.page(payload))
    table = info["rm"]["table"]
    if table is not None:
        names = pd.concat([g[["home_key", "home_name"]].set_axis(["team", "name"], axis=1),
                           g[["away_key", "away_name"]].set_axis(["team", "name"], axis=1)]).dropna().drop_duplicates("team", keep="last")
        table = table.merge(names, on="team", how="left")
        (ROOT / "docs" / "ratings.html").write_text(P.ratings_page(table, now))
    (ROOT / "data" / "metrics.json").write_text(json.dumps(P.clean(metrics), indent=1, default=str))
    if len(pred):
        keep = ["game_id", "date_pt", "start_utc", "home_name", "away_name", "pred_margin", "fair_margin",
                "pred_total", "home_win_prob", "mkt_margin", "mkt_total", "mkt_source", "lm_cover", "lm_over"]
        out = ROOT / "data" / "forecasts" / f"{today_pt}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pred[[c for c in keep if c in pred]].to_csv(out, index=False)
    print(f"wrote docs/index.html with {len(payload['games'])} games")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
