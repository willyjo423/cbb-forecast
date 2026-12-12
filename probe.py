"""One live run that prints what the sources actually return. Run it first
(Actions -> Probe); this sandbox could not reach ESPN, so the ESPN parsing was
built against its documented shape and is confirmed here.

    python probe.py
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

import config as C
from cbb import data as D
from cbb import lines as L


def main() -> int:
    today = dt.datetime.now(C.ET).date()
    print("== ESPN scoreboard")
    rows = []
    for d in (today - dt.timedelta(days=1), today, today + dt.timedelta(days=1)):
        try:
            r = D.scoreboard_day(d)
            rows += r
            print(f"{d}: {len(r)} games, {sum(x['line_margin'] is not None for x in r)} with a spread, "
                  f"{sum(x['line_total'] is not None for x in r)} with a total, "
                  f"{sum(bool(x['done']) for x in r)} final")
        except Exception as exc:                               # noqa: BLE001
            print(f"{d}: FAILED {exc}")
    raw = D._get(D.ESPN_SB, {"dates": today.strftime("%Y%m%d"), "groups": 50, "limit": 500})
    agree = disagree = 0
    for ev in raw.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        o = (comp.get("odds") or [None])[0]
        if not o:
            continue
        cs = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        parsed = D.espn_odds(comp, D._team(cs["home"]), D._team(cs["away"]))
        if parsed["line_margin"] is not None and o.get("spread") not in (None, ""):
            # if ESPN's `spread` is home-perspective, spread == -line_margin
            if abs(float(o["spread"]) + parsed["line_margin"]) < 1e-9:
                agree += 1
            else:
                disagree += 1
    print(f"`spread` field is home-perspective (spread == -home margin) in {agree} games, not in {disagree}")
    ex = next((ev for ev in raw.get("events") or [] if (ev.get("competitions") or [{}])[0].get("odds")), None)
    if ex:
        print("sample odds object:", json.dumps(ex["competitions"][0]["odds"][0])[:900])
    if rows:
        print("sample parsed row:", {k: rows[0].get(k) for k in ("game_id", "start_utc", "home_name", "away_name",
                                                                   "home_rank", "neutral", "line_margin", "line_total", "tv")})
    fin = [r for r in rows if r["done"]]
    if fin:
        print("\n== ESPN summary box score for", fin[0]["game_id"], D.summary_box(fin[0]["game_id"]))
    print("\n== sportsdataverse")
    s = D.season_of(today)
    try:
        g = D.from_sdv(D._parquet(D.SDV_BOX.format(s=s)), D._parquet(D.SDV_SCHED.format(s=s)), s)
        print(f"season {s}: {len(g)} games, {g['done'].sum()} finished, last finished {g.loc[g['done'], 'date'].max()}")
    except Exception as exc:                                   # noqa: BLE001
        print("FAILED", exc)
    print("\n== sportslines feed")
    feed = L.sportslines_feed()
    slate = pd.DataFrame(rows)
    if len(slate) and feed:
        m = L.match_feed(slate, feed)
        print(f"{len(feed)} feed games, matched to ESPN: {m['cons_margin'].notna().sum()}")
        both = slate.assign(c=pd.to_numeric(m["cons_margin"], errors="coerce")).dropna(subset=["c", "line_margin"])
        if len(both):
            print(f"consensus vs ESPN spread, mean |diff| {float((both['c'] - both['line_margin']).abs().mean()):.2f} "
                  f"over {len(both)} games (same sign convention if small)")
    else:
        print(f"{len(feed)} feed games")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
