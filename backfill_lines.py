"""Historical closing (and opening) lines from ESPN, one call per game.

ESPN keeps each game's odds after it is played, in two places:
  core API: sports.core.api.espn.com/v2/.../events/{id}/competitions/{id}/odds
  summary:  site.api.espn.com/.../summary?event={id}  ->  pickcenter
Both are tried; whichever returns a line is kept. Run from GitHub Actions
(Actions -> Backfill lines), one season per job.

    python backfill_lines.py --season 2025              # whole season
    python backfill_lines.py --season 2025 --probe 5    # print raw shapes only
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball/events/{g}/competitions/{g}/odds"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary"
UA = {"User-Agent": "Mozilla/5.0 (cbb-forecast research)"}
S = requests.Session()
S.headers.update(UA)


def get(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except Exception:                                      # noqa: BLE001
            pass
        time.sleep(1 + 2 * i)
    return None


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _line_from(obj):
    """A spread/total from the many shapes ESPN uses for open/close blocks."""
    if not isinstance(obj, dict):
        return None, None
    def pick(v):
        # 'value' in these blocks is often the decimal price (1.909), not the line
        if isinstance(v, dict):
            return v.get("alternateDisplayValue", v.get("american", v.get("line")))
        return v
    sp = pick(obj.get("pointSpread", obj.get("spread")))
    tot = pick(obj.get("overUnder", obj.get("total")))
    return _num(sp), _num(tot)


def parse_core(js):
    """-> list of dicts per provider: spread (home perspective, ESPN's sign), total, open/close if present."""
    out = []
    for it in (js or {}).get("items") or []:
        prov = (it.get("provider") or {})
        row = {"provider": prov.get("name"), "provider_id": prov.get("id"),
               "spread": _num(it.get("spread")), "total": _num(it.get("overUnder")), "details": it.get("details")}
        for k in ("open", "close", "current"):
            s, t = _line_from(it.get(k))
            row[f"{k}_spread"], row[f"{k}_total"] = s, t
        h = it.get("homeTeamOdds") or {}
        for k in ("open", "close", "current"):
            blk = h.get(k) or {}
            ps = blk.get("pointSpread") if isinstance(blk, dict) else None
            if isinstance(ps, dict):
                row[f"home_{k}_spread"] = _num(ps.get("alternateDisplayValue", ps.get("american")))
            else:
                row[f"home_{k}_spread"] = None
        row["home_ml"] = _num(h.get("moneyLine"))
        out.append(row)
    return out


def parse_pickcenter(js):
    out = []
    for it in (js or {}).get("pickcenter") or []:
        prov = it.get("provider") or {}
        out.append({"provider": prov.get("name"), "provider_id": prov.get("id"), "spread": _num(it.get("spread")),
                    "total": _num(it.get("overUnder")), "details": it.get("details"), "src": "pickcenter"})
    return out


# Not books: in-game feeds and prediction sites ESPN lists alongside them.
SKIP = ("live", "accuscore", "teamrankings", "numberfire", "consensus")


def one(gid):
    core = get(CORE.format(g=gid))
    rows = parse_core(core)
    if not any(r.get("spread") is not None for r in rows):
        rows = parse_pickcenter(get(SUMMARY, {"event": gid}))
    rows = [r for r in rows if not any(k in str(r.get("provider") or "").lower() for k in SKIP)]
    return [{"game_id": gid, **r} for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    g = pd.read_csv(ROOT / "data" / "cache" / f"games_{a.season}.csv.gz", dtype={"game_id": str})
    g = g[g["done"].astype(str).str.lower().isin(["true", "1"])]
    if a.probe:
        sample = g.sample(a.probe, random_state=1)["game_id"].tolist()
        for gid in sample:
            core = get(CORE.format(g=gid))
            print("== core", gid, json.dumps(core)[:2500] if core else core)
            items = (core or {}).get("items") or []
            if items and "$ref" in items[0] and len(items[0]) <= 2:
                print("   (items are refs; first:)", json.dumps(get(items[0]["$ref"]))[:2500])
            print("   parsed:", parse_core(core))
            pc = get(SUMMARY, {"event": gid})
            print("== pickcenter", json.dumps((pc or {}).get("pickcenter"))[:1200])
        return
    ids = g["game_id"].tolist()
    out_path = ROOT / "data" / "lines" / f"espn_{a.season}.csv.gz"
    done = set()
    prev = None
    if out_path.exists():
        prev = pd.read_csv(out_path, dtype={"game_id": str})
        done = set(prev["game_id"])
    todo = [i for i in ids if i not in done]
    print(f"season {a.season}: {len(ids)} games, {len(todo)} to fetch")
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(one, todo)):
            rows += r or [{"game_id": todo[k], "provider": None}]
            if k % 500 == 0:
                print(f"  {k}/{len(todo)} {time.time() - t0:.0f}s, rows {len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    if prev is not None:
        df = pd.concat([prev, df], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    have = df.dropna(subset=["spread"])["game_id"].nunique() if "spread" in df else 0
    print(f"wrote {out_path}: {len(df)} rows, {have} games with a spread of {len(ids)}")


if __name__ == "__main__":
    main()
