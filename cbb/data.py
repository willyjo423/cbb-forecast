"""Every game, and every team's box score, since 2015-16.

Two sources, both public, no keys:

* sportsdataverse (hoopR-mbb-data): ESPN's men's college basketball team and
  player box scores and schedules, republished daily as parquet on GitHub
  releases. Possessions need offensive rebounds and turnovers, which ESPN's
  scoreboard does not carry, so history comes from here.
* ESPN's own site API: the scoreboard for today's and tomorrow's slate (start
  times, rankings, neutral sites, the line ESPN shows), and the per-game
  summary to fill finished games sportsdataverse has not published yet (it
  runs about a day behind).

Seasons are named by their spring year (2026-27 is 2027). Finished seasons
are cached compactly in data/cache and never refetched.
"""
from __future__ import annotations

import datetime as dt
import io
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger("cbb.data")
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
UA = {"User-Agent": "Mozilla/5.0 (cbb-forecast research)"}

SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
SDV_BOX = SDV + "espn_mens_college_basketball_team_boxscores/team_box_{s}.parquet"
SDV_SCHED = SDV + "espn_mens_college_basketball_schedules/mbb_schedule_{s}.parquet"
SDV_PLAYER = SDV + "espn_mens_college_basketball_player_boxscores/player_box_{s}.parquet"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/"
ESPN_SB = ESPN + "scoreboard"
ESPN_SUM = ESPN + "summary"

NOND1 = "NOND1"     # every non-Division I opponent shares one rating


def season_of(day: dt.date) -> int:
    return day.year + 1 if day.month >= 7 else day.year


def season_done(season: int, today: dt.date) -> bool:
    return today > dt.date(season, 4, 20)


def _get(url, params=None, tries=4, as_json=True, timeout=60):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r.json() if as_json else r.content
            last = f"HTTP {r.status_code}"
            if r.status_code == 404:
                break
        except Exception as exc:                               # noqa: BLE001
            last = str(exc)[:100]
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"{url} {params or ''}: {last}")


def _parquet(url) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(_get(url, as_json=False, timeout=300)))


# ------------------------------------------------------------ game table
GAME_COLS = ["game_id", "season", "date", "start_utc", "home_id", "away_id", "home", "away",
             "home_name", "away_name", "home_conf", "away_conf", "neutral", "conf_game", "postseason",
             "done", "periods", "home_pts", "away_pts", "home_poss", "away_poss",
             "home_3pm", "home_3pa", "away_3pm", "away_3pa"] + \
            [f"{side}_{k}" for side in ("home", "away") for k in ("fgm", "fga", "ftm", "fta", "orb", "drb", "tov")]
BOX = ["fgm", "fga", "ftm", "fta", "orb", "drb", "tov"]


def possessions(fga, orb, tov, fta):
    """The standard box-score estimate (Oliver / KenPom): FGA - ORB + TO + 0.475 FTA."""
    return fga - orb + tov + 0.475 * fta


def from_sdv(box: pd.DataFrame, sched: pd.DataFrame, season: int) -> pd.DataFrame:
    """sportsdataverse team box + schedule -> one row per game."""
    b = box.copy()
    tov = b["total_turnovers"].fillna(b["turnovers"]) if "total_turnovers" in b else b["turnovers"]
    b["poss"] = possessions(b["field_goals_attempted"], b["offensive_rebounds"], tov, b["free_throws_attempted"])
    keep = {"game_id": "game_id", "team_id": "id", "team_score": "pts", "poss": "poss",
            "three_point_field_goals_made": "3pm", "three_point_field_goals_attempted": "3pa",
            "team_display_name": "name", "field_goals_made": "fgm", "field_goals_attempted": "fga",
            "free_throws_made": "ftm", "free_throws_attempted": "fta", "offensive_rebounds": "orb",
            "defensive_rebounds": "drb", "tov": "tov"}
    b["tov"] = tov
    h = b[b["team_home_away"] == "home"][list(keep)].rename(columns={k: "home_" + v for k, v in keep.items() if k != "game_id"})
    a = b[b["team_home_away"] == "away"][list(keep)].rename(columns={k: "away_" + v for k, v in keep.items() if k != "game_id"})
    g = h.merge(a, on="game_id")
    sc = sched[["game_id", "date", "neutral_site", "conference_competition", "season_type",
                "status_type_completed", "status_period", "home_conference_id", "away_conference_id"]]
    g = g.merge(sc, on="game_id", how="left")
    out = pd.DataFrame({
        "game_id": g["game_id"].astype(str), "season": season,
        "start_utc": pd.to_datetime(g["date"], utc=True, errors="coerce"),
        "home_id": g["home_id"].astype(str), "away_id": g["away_id"].astype(str),
        "home_name": g["home_name"], "away_name": g["away_name"],
        "home_conf": g["home_conference_id"], "away_conf": g["away_conference_id"],
        "neutral": g["neutral_site"].fillna(False).astype(bool),
        "conf_game": g["conference_competition"].fillna(False).astype(bool),
        "postseason": g["season_type"] == 3,
        "done": g["status_type_completed"].fillna(True).astype(bool),
        "periods": g["status_period"].fillna(2),
        "home_pts": g["home_pts"].astype(float), "away_pts": g["away_pts"].astype(float),
        "home_poss": g["home_poss"].astype(float), "away_poss": g["away_poss"].astype(float),
        "home_3pm": g["home_3pm"], "home_3pa": g["home_3pa"], "away_3pm": g["away_3pm"], "away_3pa": g["away_3pa"],
        **{f"{side}_{k}": g[f"{side}_{k}"].astype(float) for side in ("home", "away") for k in BOX},
    })
    return _finish(out)


def _finish(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["start_utc"] = pd.to_datetime(g["start_utc"], utc=True, errors="coerce")
    # ESPN and sportsdataverse date games in Eastern time; so do we.
    g["date"] = g["start_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    g["home"] = g["home_id"].astype(str)
    g["away"] = g["away_id"].astype(str)
    for c in GAME_COLS:
        if c not in g:
            g[c] = np.nan
    return g[GAME_COLS]


def sane(g: pd.DataFrame) -> pd.Series:
    """Finished rows fit to rate. The archive carries a few halftime-only
    scores (24-47 in 53 possessions) and duplicated box scores (149-144);
    each would be the single largest residual of its season."""
    poss = (g["home_poss"] + g["away_poss"]) / 2
    return (g["done"].astype(bool) & g["home_pts"].notna() & poss.between(50, 100)
            & (g["home_pts"] / poss).between(0.55, 1.65) & (g["away_pts"] / poss).between(0.55, 1.65)
            & ((g["home_poss"] - g["away_poss"]).abs() < 8))


def season_games(season: int, today: dt.date, offline: bool = False) -> pd.DataFrame:
    path = CACHE / f"games_{season}.csv.gz"
    if path.exists() and (offline or season_done(season, today)):
        g = pd.read_csv(path, dtype={"game_id": str, "home_id": str, "away_id": str, "home": str, "away": str})
        if offline or "home_orb" in g:
            return _finish(g)
    try:
        g = from_sdv(_parquet(SDV_BOX.format(s=season)), _parquet(SDV_SCHED.format(s=season)), season)
    except Exception as exc:                                   # noqa: BLE001
        if path.exists():
            log.warning("sportsdataverse %s unavailable (%s); using cache", season, exc)
            return pd.read_csv(path, dtype={"game_id": str, "home_id": str, "away_id": str, "home": str, "away": str})
        raise
    CACHE.mkdir(parents=True, exist_ok=True)
    g.sort_values(["date", "game_id"]).to_csv(path, index=False)
    log.info("season %s: %d games", season, len(g))
    return g


# ------------------------------------------------------------ rosters
def season_roster_minutes(season: int, today: dt.date) -> pd.DataFrame:
    """Minutes per player per team-season, plus who played in each team's
    first ROSTER_GAMES game dates (the roster as the preseason knows it)."""
    path = CACHE / f"minutes_{season}.csv.gz"
    if path.exists() and season_done(season, today):
        return pd.read_csv(path)
    try:
        p = _parquet(SDV_PLAYER.format(s=season))
    except Exception as exc:                                   # noqa: BLE001
        if path.exists():
            log.warning("player box %s unavailable (%s); using cache", season, exc)
            return pd.read_csv(path)
        log.warning("player box %s unavailable (%s)", season, exc)
        return pd.DataFrame(columns=["team_id", "athlete_id", "minutes", "first_date"])
    p = p[p["athlete_id"].notna() & (p["minutes"].fillna(0) > 0)]
    p["game_date"] = p["game_date"].astype(str)
    out = (p.groupby(["team_id", "athlete_id"])
           .agg(minutes=("minutes", "sum"), first_date=("game_date", "min")).reset_index())
    dates = p.groupby("team_id")["game_date"].apply(lambda x: sorted(set(x)))
    out["team_rank_of_first"] = [dates[t].index(d) + 1 for t, d in zip(out["team_id"], out["first_date"])]
    out["team_id"] = out["team_id"].astype(int).astype(str)
    out["athlete_id"] = out["athlete_id"].astype(int).astype(str)
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


# ------------------------------------------------------------ ESPN live
def _team(c: dict) -> dict:
    t = c.get("team") or {}
    rank = (c.get("curatedRank") or {}).get("current")
    return {"id": str(t.get("id")), "name": t.get("displayName") or t.get("name"),
            "short": t.get("shortDisplayName") or t.get("abbreviation"), "abbr": t.get("abbreviation"),
            "conf": t.get("conferenceId") or c.get("conferenceId"),
            "rank": int(rank) if rank and 0 < int(rank) <= 25 else None,
            "record": ((c.get("records") or [{}])[0] or {}).get("summary"),
            "score": c.get("score")}


def espn_odds(comp: dict, home: dict, away: dict) -> dict:
    """ESPN's line, home perspective (positive line_margin = home favoured).

    ESPN writes it as details 'DUKE -7.5' (the favourite's abbreviation and
    its spread) and also as `spread`, whose sign has not always been
    documented. The details string decides; `spread` is the fallback, signed
    by the favourite flags. probe.py reports how often the two agree."""
    o = (comp.get("odds") or [None])[0] or {}
    out = {"line_margin": None, "line_total": None, "ml_home": None, "ml_away": None,
           "line_source": (o.get("provider") or {}).get("name")}
    if not o:
        return out
    tot = o.get("overUnder")
    out["line_total"] = float(tot) if tot not in (None, "") else None
    det = str(o.get("details") or "").strip()
    m = re.match(r"^(\S+)\s+([-+]?\d+(?:\.\d+)?)$", det)
    if m:
        ab, pts = m.group(1).upper(), abs(float(m.group(2)))
        if ab == str(home.get("abbr") or "").upper():
            out["line_margin"] = pts
        elif ab == str(away.get("abbr") or "").upper():
            out["line_margin"] = -pts
    elif det.upper() in ("EVEN", "PK", "PICK"):
        out["line_margin"] = 0.0
    if out["line_margin"] is None and o.get("spread") not in (None, ""):
        s = abs(float(o["spread"]))
        hf = (o.get("homeTeamOdds") or {}).get("favorite")
        af = (o.get("awayTeamOdds") or {}).get("favorite")
        if hf and not af:
            out["line_margin"] = s
        elif af and not hf:
            out["line_margin"] = -s
    for side in ("home", "away"):
        ml = (o.get(f"{side}TeamOdds") or {}).get("moneyLine")
        try:
            out[f"ml_{side}"] = float(ml) if ml not in (None, "") else None
        except (TypeError, ValueError):
            pass
    return out


def scoreboard_day(day: dt.date) -> list[dict]:
    """One ESPN scoreboard date (Eastern), every Division I game (groups=50)."""
    js = _get(ESPN_SB, {"dates": day.strftime("%Y%m%d"), "groups": 50, "limit": 500})
    rows = []
    for ev in js.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        cs = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        if "home" not in cs or "away" not in cs:
            continue
        h, a = _team(cs["home"]), _team(cs["away"])
        st = (ev.get("status") or {}).get("type") or {}
        done = bool(st.get("completed"))
        row = {"game_id": str(ev.get("id")), "start_utc": ev.get("date"),
               "home_id": h["id"], "away_id": a["id"], "home_name": h["name"], "away_name": a["name"],
               "home_short": h["short"], "away_short": a["short"], "home_abbr": h["abbr"], "away_abbr": a["abbr"],
               "home_rank": h["rank"], "away_rank": a["rank"], "home_record": h["record"], "away_record": a["record"],
               "home_conf": h["conf"], "away_conf": a["conf"],
               "neutral": bool(comp.get("neutralSite")), "conf_game": bool(comp.get("conferenceCompetition")),
               "postseason": ((ev.get("season") or {}).get("type") == 3),
               "state": st.get("state"), "status": st.get("shortDetail") or st.get("detail"), "done": done,
               "periods": (ev.get("status") or {}).get("period"),
               "home_pts": float(h["score"]) if done and h["score"] not in (None, "") else None,
               "away_pts": float(a["score"]) if done and a["score"] not in (None, "") else None,
               "live_home": h["score"], "live_away": a["score"],
               "venue": ((comp.get("venue") or {}).get("fullName")),
               "tv": ", ".join(n for b in comp.get("broadcasts") or [] for n in b.get("names") or [])}
        row.update(espn_odds(comp, h, a))
        rows.append(row)
    return rows


def _stat(stats: list, *names) -> tuple[float | None, float | None]:
    """ESPN box stats: {'name': 'fieldGoalsMade-fieldGoalsAttempted', 'displayValue': '25-60'}."""
    for s in stats or []:
        nm = str(s.get("name") or "")
        if nm in names or s.get("label") in names or s.get("abbreviation") in names:
            v = str(s.get("displayValue") or "")
            if "-" in v:
                x, y = v.split("-", 1)
                return float(x), float(y)
            try:
                return float(v), None
            except ValueError:
                return None, None
    return None, None


def summary_box(game_id: str) -> dict | None:
    """Possessions and threes for one finished game from ESPN's summary."""
    js = _get(ESPN_SUM, {"event": game_id})
    out = {}
    for t in (js.get("boxscore") or {}).get("teams") or []:
        side = t.get("homeAway")
        st = t.get("statistics") or []
        fgm, fga = _stat(st, "fieldGoalsMade-fieldGoalsAttempted", "FG")
        tpm, tpa = _stat(st, "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "3PT")
        ftm, fta = _stat(st, "freeThrowsMade-freeThrowsAttempted", "FT")
        orb, _ = _stat(st, "offensiveRebounds", "OR")
        drb, _ = _stat(st, "defensiveRebounds", "DR")
        tov, _ = _stat(st, "totalTurnovers", "turnovers", "TO")
        if None in (fga, fta, orb, tov) or side not in ("home", "away"):
            return None
        out[f"{side}_poss"] = possessions(fga, orb, tov, fta)
        out[f"{side}_3pm"], out[f"{side}_3pa"] = tpm, tpa
        out.update({f"{side}_fgm": fgm, f"{side}_fga": fga, f"{side}_ftm": ftm, f"{side}_fta": fta,
                    f"{side}_orb": orb, f"{side}_drb": drb, f"{side}_tov": tov})
    return out if "home_poss" in out and "away_poss" in out else None


def live_games(days: list[dt.date], have_ids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(slate, fill): every game on those Eastern dates, and the finished ones
    missing from sportsdataverse with their box score from ESPN's summary."""
    rows = []
    for d in days:
        try:
            rows += scoreboard_day(d)
        except Exception as exc:                               # noqa: BLE001
            log.warning("scoreboard %s failed: %s", d, exc)
        time.sleep(0.2)
    slate = pd.DataFrame(rows)
    fill = []
    for r in rows:
        if r["done"] and r["game_id"] not in have_ids:
            try:
                b = summary_box(r["game_id"])
            except Exception as exc:                           # noqa: BLE001
                log.warning("summary %s failed: %s", r["game_id"], exc)
                b = None
            if b:
                fill.append({**r, **b})
            time.sleep(0.15)
    f = pd.DataFrame(fill)
    if len(f):
        f["season"] = [season_of(pd.Timestamp(x).tz_convert("America/New_York").date()) for x in f["start_utc"]]
        f = _finish(f)
    return slate, f


def all_games(today: dt.date, first: int, offline: bool = False) -> pd.DataFrame:
    frames = [season_games(s, today, offline) for s in range(first, season_of(today) + 1)]
    g = pd.concat([f for f in frames if len(f)], ignore_index=True)
    g["done"] = g["done"].astype(str).str.lower().isin(["true", "1", "1.0"])
    for c in ("neutral", "conf_game", "postseason"):
        g[c] = g[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    return g.drop_duplicates("game_id", keep="last")


def d1_teams(g: pd.DataFrame) -> set:
    """(season, team) pairs that are Division I: they carry a conference id."""
    s = set()
    for side in ("home", "away"):
        k = g[f"{side}_conf"].notna() & (g[f"{side}_conf"].astype(str) != "")
        s |= set(zip(g.loc[k, "season"].astype(int), g.loc[k, side].astype(str)))
    return s


def label_teams(g: pd.DataFrame, d1: set | None = None) -> pd.DataFrame:
    """Rating keys: the ESPN team id for Division I, NOND1 for everyone else."""
    d1 = d1 if d1 is not None else d1_teams(g)
    g = g.copy()
    for side in ("home", "away"):
        g[f"{side}_key"] = [t if (int(s), t) in d1 else NOND1 for s, t in zip(g["season"], g[side].astype(str))]
    return g[~((g["home_key"] == NOND1) & (g["away_key"] == NOND1))]
