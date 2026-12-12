"""Offline checks. No network.

    python tests/test_offline.py
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C                                              # noqa: E402
from cbb import data as D                                       # noqa: E402
from cbb import lines as L                                      # noqa: E402
from cbb import model as M                                      # noqa: E402
from cbb import ratings as R                                    # noqa: E402
from cbb import render as P                                     # noqa: E402
from cbb import style as S                                      # noqa: E402
from cbb import vs_line as V                                    # noqa: E402

PASSED = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"FAIL {name} {detail}")
    PASSED.append(name)


# ---------------------------------------------------------------- fixtures
def espn_event(gid, start, home, away, details=None, ou=None, spread=None, hfav=None, neutral=False, done=False,
               hs=None, as_=None, hrank=None):
    def comp(t, side, score, rank):
        return {"homeAway": side, "score": score, "curatedRank": {"current": rank or 99},
                "records": [{"summary": "5-2"}],
                "team": {"id": t[0], "abbreviation": t[1], "displayName": t[2], "shortDisplayName": t[2].split()[0],
                         "conferenceId": "2"}}
    odds = []
    if details is not None or spread is not None:
        odds = [{"provider": {"name": "ESPN BET"}, "details": details, "overUnder": ou, "spread": spread,
                 "homeTeamOdds": {"favorite": hfav, "moneyLine": -300 if hfav else 250},
                 "awayTeamOdds": {"favorite": (not hfav) if hfav is not None else None, "moneyLine": 250 if hfav else -300}}]
    return {"id": gid, "date": start, "season": {"type": 2},
            "status": {"period": 2, "type": {"completed": done, "state": "post" if done else "pre", "shortDetail": "Final" if done else "7:00 PM"}},
            "competitions": [{"neutralSite": neutral, "conferenceCompetition": False, "odds": odds, "venue": {"fullName": "Arena"},
                              "broadcasts": [{"names": ["ESPN2"]}],
                              "competitors": [comp(home, "home", hs, hrank), comp(away, "away", as_, None)]}]}


def synthetic_league(n_teams=40, days=110, seed=7, seasons=(2024, 2025)):
    """A league with planted offence / defence / tempo; scores and box-score
    possessions generated from them."""
    rng = np.random.default_rng(seed)
    off = rng.normal(0, 7, n_teams)
    de = rng.normal(0, 7, n_teams)
    tempo = rng.normal(0, 3, n_teams)
    rows, gid = [], 1
    for s in seasons:
        start = dt.date(s - 1, 11, 5)
        for d in range(days):
            day = start + dt.timedelta(days=d)
            order = rng.permutation(n_teams)
            for i in range(0, n_teams - 1, 2):
                h, a = order[i], order[i + 1]
                poss = 68 + tempo[h] + tempo[a] + rng.normal(0, 4)
                hp = (105 + 1.5 + off[h] + de[a] + rng.normal(0, 11)) * poss / 100
                ap = (105 - 1.5 + off[a] + de[h] + rng.normal(0, 11)) * poss / 100
                rows.append({"game_id": str(gid), "season": s, "date": day.isoformat(),
                             "start_utc": pd.Timestamp(day.isoformat() + "T23:00Z"),
                             "home_id": str(h), "away_id": str(a), "home": str(h), "away": str(a),
                             "home_key": str(h), "away_key": str(a), "home_name": f"Team {h}", "away_name": f"Team {a}",
                             "home_conf": 1, "away_conf": 1, "neutral": False, "conf_game": False, "postseason": False,
                             "done": True, "periods": 2, "home_pts": round(hp), "away_pts": round(ap),
                             "home_poss": poss, "away_poss": poss, "home_3pm": 8, "home_3pa": 24, "away_3pm": 8, "away_3pa": 24})
                gid += 1
    return pd.DataFrame(rows), off, de, tempo


CFG = dict(ridge=4.0, halflife=90.0, prior_shrink=0.7, prior2=0.25, tempo_ridge=4.0, luck3=0.0)


# ------------------------------------------------------------------- data
def test_possessions():
    check("possessions formula", abs(D.possessions(60, 10, 12, 20) - 71.5) < 1e-9)


def test_scoreboard_parse(monkey_get):
    events = [
        espn_event("1", "2026-12-12T20:00Z", ("150", "DUKE", "Duke Blue Devils"), ("153", "UNC", "North Carolina Tar Heels"),
                   details="DUKE -7.5", ou=151.5, hfav=True, hrank=4),
        espn_event("2", "2026-12-12T22:00Z", ("2", "AUB", "Auburn Tigers"), ("57", "FLA", "Florida Gators"),
                   details="FLA -3", ou=160, hfav=False, neutral=True),
        espn_event("3", "2026-12-12T23:00Z", ("9", "ASU", "Arizona State Sun Devils"), ("12", "ARIZ", "Arizona Wildcats"),
                   details="EVEN", ou=148),
        espn_event("4", "2026-12-13T01:00Z", ("5", "UAB", "UAB Blazers"), ("6", "MEM", "Memphis Tigers"),
                   details="", spread=4.5, hfav=False, ou=150),
        espn_event("5", "2026-12-12T18:00Z", ("7", "AA", "Alpha A"), ("8", "BB", "Beta B"), done=True, hs="70", as_="64"),
    ]
    monkey_get(lambda url, params=None, **k: {"events": events})
    rows = {r["game_id"]: r for r in D.scoreboard_day(dt.date(2026, 12, 12))}
    check("home favourite -> positive line", rows["1"]["line_margin"] == 7.5, rows["1"]["line_margin"])
    check("away favourite -> negative line", rows["2"]["line_margin"] == -3.0)
    check("EVEN -> 0", rows["3"]["line_margin"] == 0.0)
    check("spread fallback signed by favourite flags", rows["4"]["line_margin"] == -4.5, rows["4"]["line_margin"])
    check("total parsed", rows["1"]["line_total"] == 151.5)
    check("rank 4 kept, 99 dropped", rows["1"]["home_rank"] == 4 and rows["1"]["away_rank"] is None)
    check("neutral site", rows["2"]["neutral"] is True)
    check("final score only when done", rows["5"]["home_pts"] == 70.0 and rows["1"]["home_pts"] is None)


def test_summary_box(monkey_get):
    def team(side, fg, tp, ft, orb, to):
        return {"homeAway": side, "statistics": [
            {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": fg},
            {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": tp},
            {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": ft},
            {"name": "offensiveRebounds", "displayValue": str(orb)},
            {"name": "totalTurnovers", "displayValue": str(to)}]}
    monkey_get(lambda url, params=None, **k: {"boxscore": {"teams": [team("home", "25-60", "8-22", "14-20", 10, 12),
                                                                       team("away", "24-58", "6-20", "10-14", 8, 14)]}})
    b = D.summary_box("x")
    check("summary possessions", b and abs(b["home_poss"] - 71.5) < 1e-9 and b["away_3pa"] == 20, b)


def test_sane():
    g = pd.DataFrame({"done": [True, True, True], "home_pts": [70.0, 24.0, 149.0], "away_pts": [65.0, 47.0, 144.0],
                      "home_poss": [68.0, 53.0, 116.0], "away_poss": [67.0, 53.0, 117.0]})
    check("sanity filter keeps real, drops halftime and duplicated rows", D.sane(g).tolist() == [True, False, False])


# ---------------------------------------------------------------- ratings
def test_ratings_recover_planted():
    g, off, de, tempo = synthetic_league()
    res, info = R.rate(g, CFG)
    t = info["table"].set_index("team").loc[[str(i) for i in range(len(off))]]
    co = np.corrcoef(t["off"], off)[0, 1]
    cd = np.corrcoef(t["def"], de)[0, 1]
    ct = np.corrcoef(t["tempo"], tempo)[0, 1]
    check("offence recovered", co > 0.85, co)
    check("defence recovered", cd > 0.85, cd)
    check("tempo recovered", ct > 0.7, ct)
    x = g.join(res.drop(columns="game_id"))
    late = x[(x["season"] == 2025) & x["r_home"].notna()]
    hca = float(((late["r_home"] - late["r_away"]).mean()))
    check("home edge near the planted 3 pts/100 x 0.68", 0.5 < hca < 4.0, hca)


def test_ratings_leak_free():
    g, *_ = synthetic_league(days=60, seasons=(2025,))
    cut = sorted(g["date"].unique())[45]
    full, _ = R.rate(g, CFG)
    part, _ = R.rate(g.assign(done=g["date"] < cut).assign(
        home_pts=lambda x: x["home_pts"].where(x["done"]), away_pts=lambda x: x["away_pts"].where(x["done"])),
        CFG, fit_mask=(g["date"] < cut).to_numpy())
    a = full[g.sort_values(["date", "game_id"])["date"].to_numpy() == cut]
    b = part[g.sort_values(["date", "game_id"])["date"].to_numpy() == cut]
    check("deleting the future changes nothing on the cut day",
          np.allclose(a[["r_home", "r_away", "r_poss"]].to_numpy(), b[["r_home", "r_away", "r_poss"]].to_numpy()))


def test_prior_carries_over():
    g, off, de, _ = synthetic_league(days=80, seasons=(2024, 2025))
    pr = R.Prior(CFG)
    res, info = R.rate(g, CFG, pr)
    x = g.sort_values(["date", "game_id"]).reset_index(drop=True).join(res.drop(columns="game_id"))
    first = x[x["season"] == 2025].head(20)
    truth = (off[first["home"].astype(int)] + de[first["away"].astype(int)]) - (off[first["away"].astype(int)] + de[first["home"].astype(int)])
    corr = np.corrcoef(first["r_home"] - first["r_away"], truth)[0, 1]
    check("opening-day forecasts carry last season's ratings", corr > 0.7, corr)


def test_roster_prior_moves_rating():
    g, *_ = synthetic_league(days=80, seasons=(2024, 2025))
    base_res, _ = R.rate(g, CFG, R.Prior(CFG))
    roster = {(2025, "0"): (0.0, 0.0)}           # team 0 returns nobody
    coef = dict(C.ROSTER_PRIOR)
    res, _ = R.rate(g, CFG, R.Prior(CFG, coef, roster, {}))
    x = g.sort_values(["date", "game_id"]).reset_index(drop=True)
    k = ((x["home"] == "0") | (x["away"] == "0")) & (x["season"] == 2025)
    i = np.where(k)[0][0]
    sign = 1 if x.loc[i, "home"] == "0" else -1
    d_base = sign * (base_res.loc[i, "r_home"] - base_res.loc[i, "r_away"])
    d_new = sign * (res.loc[i, "r_home"] - res.loc[i, "r_away"])
    check("a team returning no minutes opens weaker", d_new < d_base, (d_base, d_new))


def test_luck_adjustment():
    g = pd.DataFrame({"season": [1, 1], "home_pts": [80.0, 70.0], "away_pts": [70.0, 70.0],
                      "home_3pm": [14, 6], "home_3pa": [25, 25], "away_3pm": [8, 8], "away_3pa": [25, 25]})
    hp, ap = R.luck_adjusted(g, 0.3)
    # league rate = 36/100; game 1 home made 14 vs 9 expected -> -0.3*3*5 = -4.5
    check("hot shooting discounted", abs(hp[0] - 75.5) < 1e-9, hp)
    check("cold shooting credited", abs(hp[1] - (70 + 0.3 * 3 * 3)) < 1e-9, hp)


# ------------------------------------------------------------------ lines
def test_closing_from_moves():
    games = pd.DataFrame({"game_id": ["g1"], "start_utc": ["2026-12-12T20:00Z"], "home_id": ["150"], "away_id": ["153"],
                          "home_name": ["Duke Blue Devils"], "away_name": ["North Carolina Tar Heels"]})
    mv = pd.DataFrame([
        ("2026-12-11T15:00Z", "e", "dk", "spreads", "Duke Blue Devils", -6.5),
        ("2026-12-11T15:00Z", "e", "dk", "spreads", "North Carolina Tar Heels", 6.5),
        ("2026-12-12T18:00Z", "e", "dk", "spreads", "Duke Blue Devils", -7.5),
        ("2026-12-12T18:00Z", "e", "fd", "spreads", "Duke Blue Devils", -8.5),
        ("2026-12-12T21:00Z", "e", "dk", "spreads", "Duke Blue Devils", -20.0),   # in-game: ignored
        ("2026-12-11T15:00Z", "e", "dk", "totals", "Over", 150.0),
        ("2026-12-12T18:00Z", "e", "dk", "totals", "Over", 152.0),
    ], columns=["ts", "event_id", "book", "market", "side", "point"])
    c = L.closing_from_moves(mv, games).iloc[0]
    check("closing = median of last pre-tip quotes, home perspective", c["line_margin"] == 8.0, c["line_margin"])
    check("opening = median of first quotes", c["open_margin"] == 7.5, c["open_margin"])   # dk 6.5, fd 8.5
    check("closing total", c["line_total"] == 152.0)


def test_match_feed():
    slate = pd.DataFrame({"game_id": ["1", "2"], "start_utc": ["2026-12-12T20:00Z", "2026-12-12T20:00Z"],
                          "home_name": ["Duke Blue Devils", "Saint Mary's Gaels"],
                          "away_name": ["North Carolina Tar Heels", "Gonzaga Bulldogs"]})
    feed = [{"home": "Duke Blue Devils", "away": "North Carolina Tar Heels", "start": "2026-12-12T20:00:00Z",
             "lines": {"spreads": {"Duke Blue Devils": {"now": -7.5, "first": -6.5, "books": 8}},
                       "totals": {"Over": {"now": 151.5, "first": 150.0, "books": 8}}}, "flags": []},
            # feed lists the neutral-site game the other way round, and spells the name differently
            {"home": "Gonzaga Bulldogs", "away": "St. Mary's Gaels", "start": "2026-12-12T20:30:00Z",
             "lines": {"spreads": {"Gonzaga Bulldogs": {"now": -4.0, "first": -4.0, "books": 6}}}, "flags": []}]
    m = L.match_feed(slate, feed)
    check("feed spread to home margin", m.loc[0, "cons_margin"] == 7.5 and m.loc[0, "first_margin"] == 6.5)
    check("feed total", m.loc[0, "cons_total"] == 151.5)
    check("flipped home/away and spelling handled", m.loc[1, "cons_margin"] == -4.0, m.loc[1, "cons_margin"])


# --------------------------------------------------------------- vs line
def test_flags_need_real_edge():
    rng = np.random.default_rng(3)
    nights, flagged = 400, 0
    for _ in range(nights):
        n = 2500
        gap = rng.normal(0, 4, n)
        res = rng.normal(0, 11, n)
        g = pd.DataFrame({"pred_margin": gap, "line_margin": 0.0, "y_margin": np.round(res),
                          "pred_total": rng.normal(0, 5, n), "line_total": 0.0, "y_total": np.round(rng.normal(0, 14, n))})
        tbl = V.flag_table(V.report(g))
        flagged += any(r["flag"] for v in tbl.values() for r in v)
    check("a coin-flip model flags on <5% of nights", flagged / nights < 0.05, flagged / nights)
    # and a real edge does get flagged
    n = 3000
    gap = rng.normal(0, 4, n)
    res = 0.6 * gap + rng.normal(0, 11, n)
    g = pd.DataFrame({"pred_margin": gap, "line_margin": 0.0, "y_margin": np.round(res)})
    tbl = V.flag_table(V.report(g))
    check("a real edge is flagged", any(r["flag"] == "model" for r in tbl.get("spread", [])))


def test_side_calibration():
    rng = np.random.default_rng(5)
    gap = rng.uniform(0, 8, 3000)
    cal0 = M.side_calibration(gap, rng.random(3000) < 0.5)
    check("coin flips calibrate to ~50%", abs(M.side_prob(cal0, 6) - 0.5) < 0.03, cal0)
    won = rng.random(3000) < 1 / (1 + np.exp(-0.4 * gap / 5))
    cal1 = M.side_calibration(gap, won)
    check("a real gap effect is learned", M.side_prob(cal1, 6) > 0.53, cal1)


def test_market_layer():
    rng = np.random.default_rng(11)
    teams = [str(i) for i in range(30)]
    corr = {t: rng.normal(0, 3) for t in teams}
    rows = []
    for _ in range(900):
        h, a = rng.choice(teams, 2, replace=False)
        pm = rng.normal(0, 8)
        rows.append({"home_key": h, "away_key": a, "neutral": False, "pred_margin": pm,
                     "line_margin": pm + corr[h] - corr[a] + 1.0 + rng.normal(0, 1)})
    hist = pd.DataFrame(rows)
    tgt = pd.DataFrame({"home_key": ["0"], "away_key": ["1"], "neutral": [False], "pred_margin": [0.0]})
    out = M.market_layer(hist, tgt)
    want = corr["0"] - corr["1"] + 1.0
    check("market correction recovered", abs(out["fair_margin"].iloc[0] - want) < 1.0, (out["fair_margin"].iloc[0], want))
    unk = M.market_layer(hist, pd.DataFrame({"home_key": ["zz"], "away_key": ["yy"], "neutral": [True], "pred_margin": [3.0]}))
    check("no correction without line history", unk["fair_margin"].iloc[0] == 3.0)


# ------------------------------------------------------------------- page
def test_page_sorted_pacific():
    now = dt.datetime(2026, 12, 12, 8, 0, tzinfo=C.PT)
    base = {"home_short": "A", "away_short": "B", "home_name": "A A", "away_name": "B B", "neutral": False,
            "pred_total": 140.0, "home_win_prob": 0.6, "rt_poss": 68.0, "done": False, "mkt_source": ""}
    pred = pd.DataFrame([
        {**base, "game_id": "late", "start_utc": "2026-12-13T03:00Z", "pred_margin": 3.0},     # 7:00 PM PT Sat
        {**base, "game_id": "early", "start_utc": "2026-12-12T17:00Z", "pred_margin": -2.0,   # 9:00 AM PT Sat
         "mkt_margin": -1.0, "mkt_total": 141.5, "mkt_source": "consensus"},
        {**base, "game_id": "mid", "start_utc": "2026-12-12T21:30Z", "pred_margin": 1.0},      # 1:30 PM PT
    ])
    pl = P.payload(pred, {}, now)
    check("payload sorted by tip-off", [g["game_id"] for g in pl["games"]] == ["early", "mid", "late"])
    check("Pacific clock", pl["games"][0]["when"] == "9:00 AM PT" and pl["games"][2]["when"] == "7:00 PM PT",
          [g["when"] for g in pl["games"]])
    check("UTC-next-day game stays on its Pacific date", pl["games"][2]["date_pt"] == "2026-12-12")
    html = P.page(pl)
    check("page renders all games in order", html.index("9:00 AM PT") < html.index("1:30 PM PT") < html.index("7:00 PM PT"))
    e = pl["games"][0]["edge"]["spread"]
    check("lean is model's side: home by -2 vs line -1 -> away", e["take"].startswith("B"), e)


# ------------------------------------------------------------- the line model
def _boxed(g, seed=3):
    rng = np.random.default_rng(seed)
    g = g.copy()
    for side in ("home", "away"):
        n = len(g)
        g[f"{side}_fga"] = rng.integers(50, 66, n).astype(float)
        g[f"{side}_fgm"] = np.round(g[f"{side}_fga"] * rng.uniform(.38, .5, n))
        g[f"{side}_3pa"] = rng.integers(16, 30, n).astype(float)
        g[f"{side}_3pm"] = np.round(g[f"{side}_3pa"] * rng.uniform(.25, .42, n))
        g[f"{side}_fta"] = rng.integers(10, 26, n).astype(float)
        g[f"{side}_ftm"] = np.round(g[f"{side}_fta"] * .7)
        g[f"{side}_orb"] = rng.integers(6, 15, n).astype(float)
        g[f"{side}_drb"] = rng.integers(20, 30, n).astype(float)
        g[f"{side}_tov"] = rng.integers(8, 16, n).astype(float)
    return g


def test_style_leak_free():
    g, *_ = synthetic_league(n_teams=12, days=30, seasons=(2025,))
    g = _boxed(g)
    ok = np.ones(len(g), bool)
    f = S.team_style(g, ok)
    gid = g["game_id"].iloc[100]
    g2 = g.copy()
    g2.loc[g2["game_id"] == gid, ["home_orb", "home_3pm", "home_pts"]] = [40.0, 0.0, 200.0]
    f2 = S.team_style(g2, ok)
    same = f.set_index(["game_id", "side"]).loc[gid].equals(f2.set_index(["game_id", "side"]).loc[gid])
    later = f.set_index(["game_id", "side"]).drop(index=gid, level=0)
    later2 = f2.set_index(["game_id", "side"]).drop(index=gid, level=0)
    check("style of a game ignores that game", same)
    check("style of later games sees it", not np.allclose(later["orb"].fillna(0), later2["orb"].fillna(0)))
    # first game: nothing known; second game: exactly the first game's numbers
    t = g["home_key"].iloc[0]
    mine = g[(g["home_key"] == t) | (g["away_key"] == t)].sort_values("date")
    first, second = mine.iloc[0], mine.iloc[1]
    side = "home" if first["home_key"] == t else "away"
    want = (first[f"{side}_fgm"] + .5 * first[f"{side}_3pm"]) / first[f"{side}_fga"]
    s2 = "home" if second["home_key"] == t else "away"
    got = f[(f["game_id"] == second["game_id"]) & (f["side"] == s2)]
    f1 = f[(f["game_id"] == first["game_id"]) & (f["side"] == side)]
    check("style: no history before game one", f1["n"].iloc[0] == 0 and np.isnan(f1["efg"].iloc[0]))
    check("style: game two sees game one's eFG%", abs(got["efg"].iloc[0] - want) < 1e-12, (got["efg"].iloc[0], want))


def test_line_model_finds_planted_edge():
    rng = np.random.default_rng(11)
    n = 24000
    z = pd.DataFrame({"season": np.repeat([2021, 2022, 2023, 2024], n // 4), "style_n": 10.0, "neu": 0.0,
                      "gap": rng.normal(0, 3, n), "gap_t": rng.normal(0, 4, n)})
    for c in S.STYLE:
        z["D_" + c] = rng.normal(0, 1, n)
        z["S_" + c] = rng.normal(0, 1, n)
    z["ats"] = 1.2 * z["D_orb"] - 1.0 * z["D_tp"] + rng.normal(0, 11, n)
    z["ou"] = rng.normal(0, 16, n)                                   # totals: nothing to find
    tr, te = z[z["season"] < 2024], z[z["season"] == 2024]
    p = S.LineModel(S.SPREAD_COLS, "ats").fit(tr).predict(te)
    hit = (np.sign(p) == np.sign(te["ats"]))[np.abs(p) >= 1.0].mean()
    check("line model finds a planted style edge", hit > 0.55, hit)
    q = S.LineModel(S.TOTAL_COLS, "ou").fit(tr).predict(te)
    check("line model finds nothing in noise", np.abs(q).mean() < 0.5, np.abs(q).mean())
    w = S.walk_forward(z, 2023)
    check("line model walk-forward fits on earlier seasons only", set(w["season"]) == {2023, 2024} and w["lm_cover"].notna().all())


def test_line_model_win_on_card():
    g = {"home": "UNH", "away": "Dartmouth", "edge": {"line_spread": {"gap": -1.8, "margin": -3.0, "home_win_prob": 0.383}}}
    h = P._lm_win(g)
    check("card shows line model winner and chance", "Dartmouth by 3.0" in h and "62%" in h, h)
    check("no line model, no line", P._lm_win({"edge": {}}) == "")
    p = M.cover_prob(-3.0, 0.0, C.MARGIN_SD)
    check("line model win chance from its fair line", 0.35 < p < 0.42, p)


def test_lean_record():
    g = pd.DataFrame({"m": [3.0, -3.0, 1.0, 0.2], "line_margin": [0.0] * 4, "y_margin": [5.0, 4.0, 2.0, 9.0],
                      "t": [150.0] * 4, "line_total": [140.0] * 4, "y_total": [150.0, 130.0, 145.0, 140.0]})
    r = V.lean_record(g, "m", "t")
    check("lean record counts leans of 0.5+", r["spread"]["won"] == 2 and r["spread"]["lost"] == 1, r)
    check("lean record units at -110", r["spread"]["units"] == 0.9 and r["spread"]["fade_units"] == -1.2, r)
    check("lean record skips pushes", r["total"]["won"] + r["total"]["lost"] == 3, r)


def main():
    import requests
    real = requests.get

    def monkey_get(fn):
        D._get = lambda url, params=None, tries=4, as_json=True, timeout=60: fn(url, params)
    orig = D._get
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            if "monkey_get" in f.__code__.co_varnames[:f.__code__.co_argcount]:
                f(monkey_get)
                D._get = orig
            else:
                f()
    requests.get = real
    print(f"{len(PASSED)} offline checks passed")


if __name__ == "__main__":
    main()
