"""Betting lines: today's, and an archive so every forecast is graded
against the line it disagreed with.

Sources, both free and keyless at run time:

* ESPN's scoreboard carries one book's line on most Division I games.
* The sportslines collector (willyjo423/sportslines) polls The Odds API eight
  times a day and publishes, per NCAAB game, the median spread and total
  across 7-9 books, the first number it saw, and every change since. Its
  moves archive (data/moves/basketball_ncaab/*.csv.gz) is also how this
  season's closing lines were rebuilt for the backtest.

Every run appends a snapshot to data/lines/<ET date>.csv. The closing line
for a game is its last snapshot before tip-off.

Convention everywhere: line_margin is the HOME margin the market expects
(home -7.5 favourite -> +7.5).
"""
from __future__ import annotations

import datetime as dt
import difflib
import gzip
import io
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config as C

log = logging.getLogger("cbb.lines")
ROOT = Path(__file__).resolve().parent.parent
LINES = ROOT / "data" / "lines"
UA = {"User-Agent": "Mozilla/5.0 (cbb-forecast research)"}


def norm(s) -> str:
    s = str(s or "").lower().replace("&", "and").replace("'", "")
    s = re.sub(r"\bstate\b", "st", s)
    s = re.sub(r"\bsaint\b", "st", s)
    return re.sub(r"[^a-z0-9]", "", s)


class Names:
    """Odds-API team names -> ESPN ids. Exact normalized name first, then the
    closest name among the teams playing that day (difflib, cutoff 0.84)."""

    def __init__(self, pairs):
        self.full: dict[str, str] = {}
        for tid, name in pairs:
            if name and tid:
                self.full.setdefault(norm(name), str(tid))

    def find(self, name: str, among: dict[str, str] | None = None) -> str | None:
        k = norm(name)
        if among:
            if k in among:
                return among[k]
            m = difflib.get_close_matches(k, list(among), n=1, cutoff=0.84)
            return among[m[0]] if m else None
        return self.full.get(k)


# ------------------------------------------------------------ live feed
def sportslines_feed() -> list[dict]:
    try:
        r = requests.get(C.SPORTSLINES_FEED, headers=UA, timeout=30)
        r.raise_for_status()
        return r.json().get("games") or []
    except Exception as exc:                                   # noqa: BLE001
        log.warning("sportslines feed unavailable: %s", str(exc)[:100])
        return []


def match_feed(slate: pd.DataFrame, feed: list[dict]) -> pd.DataFrame:
    """Consensus line, first-seen line and books per slate game."""
    cols = ["cons_margin", "cons_total", "first_margin", "first_total", "books", "steam"]
    out = pd.DataFrame(index=slate.index, columns=cols, dtype=object)
    if not len(slate) or not feed:
        return out
    st = pd.to_datetime(slate["start_utc"], utc=True, format="ISO8601")
    for ev in feed:
        try:
            t0 = pd.Timestamp(ev["start"]).tz_convert("UTC")
        except Exception:                                      # noqa: BLE001
            continue
        near = slate[(st - t0).abs() <= pd.Timedelta(hours=3)]
        if near.empty:
            continue
        among = {norm(n): i for i, n in zip(near.index, near["home_name"])}
        among_a = {norm(n): i for i, n in zip(near.index, near["away_name"])}
        hi = Names([]).find(ev.get("home"), among)
        ai = Names([]).find(ev.get("away"), among_a)
        flipped = False
        if hi is None or hi != ai:
            # the feed and ESPN occasionally disagree on who is home at neutral sites
            hi2 = Names([]).find(ev.get("away"), among)
            ai2 = Names([]).find(ev.get("home"), among_a)
            if hi2 is not None and hi2 == ai2:
                hi, ai, flipped = hi2, ai2, True
            elif hi is None or hi != ai:
                continue
        L = ev.get("lines") or {}
        sp = L.get("spreads") or {}
        home_name = ev.get("away") if flipped else ev.get("home")
        away_name = ev.get("home") if flipped else ev.get("away")
        hs, sign = sp.get(home_name) or {}, -1.0
        if hs.get("now") is None:                 # only the other side quoted: its spread is the home margin
            hs, sign = sp.get(away_name) or {}, 1.0
        tt = (L.get("totals") or {}).get("Over") or {}
        if hs.get("now") is not None:
            out.at[hi, "cons_margin"] = sign * float(hs["now"])
            out.at[hi, "first_margin"] = sign * float(hs["first"]) if hs.get("first") is not None else None
        if tt.get("now") is not None:
            out.at[hi, "cons_total"] = float(tt["now"])
            out.at[hi, "first_total"] = float(tt["first"]) if tt.get("first") is not None else None
        out.at[hi, "books"] = max(int(hs.get("books") or 0), int(tt.get("books") or 0)) or None
        steam = [f.get("text") for f in ev.get("flags") or [] if f.get("kind") == "steam"]
        out.at[hi, "steam"] = "; ".join(steam[:2]) if steam else None
    return out


def best_lines(slate: pd.DataFrame, feed_cols: pd.DataFrame) -> pd.DataFrame:
    """The page's line: the multi-book consensus where it exists, else ESPN's."""
    s = slate.copy()
    for c in feed_cols.columns:
        s[c] = feed_cols[c]
    cm = pd.to_numeric(s["cons_margin"], errors="coerce")
    ct = pd.to_numeric(s["cons_total"], errors="coerce")
    s["mkt_margin"] = cm.where(cm.notna(), pd.to_numeric(s.get("line_margin"), errors="coerce"))
    s["mkt_total"] = ct.where(ct.notna(), pd.to_numeric(s.get("line_total"), errors="coerce"))
    s["mkt_source"] = np.where(cm.notna(), "consensus", np.where(s["mkt_margin"].notna(), s.get("line_source", "ESPN"), ""))
    return s


# ------------------------------------------------------------ archive
SNAP_COLS = ["ts", "game_id", "start_utc", "mkt_margin", "mkt_total", "mkt_source", "books",
             "first_margin", "first_total"]


def snapshot(slate: pd.DataFrame, now: dt.datetime) -> None:
    if not len(slate):
        return
    s = slate[pd.to_datetime(slate["start_utc"], utc=True, format="ISO8601") > pd.Timestamp(now).tz_convert("UTC")]
    s = s[s["mkt_margin"].notna() | s["mkt_total"].notna()]
    if s.empty:
        return
    s = s.assign(ts=pd.Timestamp(now).tz_convert("UTC").isoformat())
    LINES.mkdir(parents=True, exist_ok=True)
    for d, grp in s.groupby(pd.to_datetime(s["start_utc"], utc=True, format="ISO8601").dt.tz_convert("America/New_York").dt.date):
        p = LINES / f"{d}.csv"
        grp[SNAP_COLS].to_csv(p, mode="a", header=not p.exists(), index=False)


def closing_lines() -> pd.DataFrame:
    """game_id -> line_margin, line_total (last pre-tip snapshot), open_* (first)."""
    fs = sorted(LINES.glob("*.csv"))
    if not fs:
        return pd.DataFrame(columns=["game_id", "line_margin", "line_total", "open_margin", "open_total"])
    a = pd.concat([pd.read_csv(f, dtype={"game_id": str}) for f in fs], ignore_index=True)
    a = a[pd.to_datetime(a["ts"], utc=True, format="ISO8601") < pd.to_datetime(a["start_utc"], utc=True, format="ISO8601")].sort_values("ts")
    g = a.groupby("game_id")
    last = g.last()
    out = pd.DataFrame({"line_margin": last["mkt_margin"], "line_total": last["mkt_total"]})
    fm = a.dropna(subset=["first_margin"]).groupby("game_id")["first_margin"].first()
    ft = a.dropna(subset=["first_total"]).groupby("game_id")["first_total"].first()
    out["open_margin"] = fm.reindex(out.index).fillna(g["mkt_margin"].first())
    out["open_total"] = ft.reindex(out.index).fillna(g["mkt_total"].first())
    return out.reset_index()


# ----------------------------------------------- backfill from sportslines
def sportslines_moves(start: dt.date, end: dt.date) -> pd.DataFrame:
    rows = []
    d = start
    while d <= end:
        url = C.SPORTSLINES_RAW + f"data/moves/basketball_ncaab/{d}.csv.gz"
        try:
            r = requests.get(url, headers=UA, timeout=60)
            if r.status_code == 200:
                rows.append(pd.read_csv(io.BytesIO(gzip.decompress(r.content))))
        except Exception as exc:                               # noqa: BLE001
            log.warning("moves %s: %s", d, str(exc)[:80])
        d += dt.timedelta(days=1)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def closing_from_moves(moves: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Rebuild per-game lines from the moves log: the median across books of
    each book's last quote before tip-off (and its first, as the opener).
    games: game_id, start_utc, home_id, away_id, home_name, away_name."""
    if moves.empty:
        return pd.DataFrame()
    M = moves.copy()
    M["ts"] = pd.to_datetime(M["ts"], utc=True, format="ISO8601")
    names = Names(list(zip(games["home_id"], games["home_name"])) + list(zip(games["away_id"], games["away_name"])))
    gs = games.assign(start=pd.to_datetime(games["start_utc"], utc=True, format="ISO8601"))
    by_pair = {}
    for r in gs.itertuples():
        by_pair.setdefault(frozenset((str(r.home_id), str(r.away_id))), []).append(r)
    rows = []
    for e, m in M.groupby("event_id"):
        sides = m.loc[m["market"] == "spreads", "side"].unique()
        if len(sides) != 2:
            continue
        ids = [names.find(s) for s in sides]
        if None in ids:
            continue
        cands = [r for r in by_pair.get(frozenset(ids), []) if r.start > m["ts"].min()]
        if not cands:
            continue
        gm = min(cands, key=lambda r: r.start)
        pre = m[m["ts"] < gm.start].sort_values("ts")
        if pre.empty:
            continue
        home_side = sides[ids.index(str(gm.home_id))]
        last = pre.groupby(["book", "market", "side"]).tail(1)
        first = pre.groupby(["book", "market", "side"]).head(1)

        def med(df, market, side):
            v = df[(df["market"] == market) & (df["side"] == side)]["point"]
            return float(v.median()) if len(v) else np.nan
        rows.append({"game_id": str(gm.game_id),
                     "line_margin": -med(last, "spreads", home_side), "line_total": med(last, "totals", "Over"),
                     "open_margin": -med(first, "spreads", home_side), "open_total": med(first, "totals", "Over"),
                     "books": int(last["book"].nunique())})
    return pd.DataFrame(rows)


def espn_history() -> pd.DataFrame:
    """game_id, line_margin, line_total: the median closing line across books
    from the ESPN backfill (data/lines/espn_{season}.csv.gz, home spread
    negative when the home team is favoured)."""
    import glob
    files = sorted(glob.glob(str(LINES / "espn_*.csv.gz")))
    if not files:
        return pd.DataFrame(columns=["game_id", "line_margin", "line_total"])
    raw = pd.concat([pd.read_csv(f, dtype={"game_id": str}, usecols=lambda c: c in ("game_id", "spread", "total"))
                     for f in files], ignore_index=True)
    c = raw.groupby("game_id").agg(sp=("spread", "median"), tt=("total", "median")).reset_index()
    c["line_margin"], c["line_total"] = -c["sp"], c["tt"]
    c.loc[c["line_margin"].abs() >= 45, "line_margin"] = np.nan
    c.loc[~c["line_total"].between(90, 220), "line_total"] = np.nan
    return c[["game_id", "line_margin", "line_total"]]
