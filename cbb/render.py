"""The page: every game today and tomorrow, sorted by tip-off in Pacific time,
in the NFL page's style (same palette, cards, tabs).

Each card: projected score, win probability, and a model-vs-line table for
the spread and the total with the probability the model's side covers. The
'fair' spread is the model plus the market layer (what the line history says
our ratings miss); the 'model' spread is the ratings alone.
"""
from __future__ import annotations

import datetime as dt
import html
import json

import numpy as np
import pandas as pd

import config as C
from cbb import model as M
from cbb import vs_line as V

CSS = """
:root{--bg:#0f1115;--card:#171a21;--line:#252a34;--ink:#e8eaed;--dim:#9aa2ad;--faint:#6b7280;
  --accent:#4ea1ff;--good:#3fb950;--warn:#d29922;--bad:#f85149}
@media (prefers-color-scheme: light){:root{--bg:#f6f7f9;--card:#fff;--line:#e3e6ea;--ink:#14171c;--dim:#5b6472;--faint:#8b95a3}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:860px;margin:0 auto;padding:28px 18px 64px}
h1{font-size:22px;margin:0 0 4px;letter-spacing:-.01em}
h2.day{font-size:15px;color:var(--dim);margin:22px 0 10px}
.sub{color:var(--dim);font-size:13px;margin:0 0 18px}
.strip{display:flex;flex-wrap:wrap;gap:14px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin-bottom:16px}
.strip div{font-size:12px;color:var(--dim)}
.strip b{display:block;font-size:17px;color:var(--ink);font-variant-numeric:tabular-nums}
.note{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--warn);border-radius:8px;padding:12px 16px;margin-bottom:16px;font-size:13px;color:var(--dim)}
.note b{color:var(--ink)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:12px}
.head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;border-bottom:1px solid var(--line);padding-bottom:8px;margin-bottom:10px}
.match{font-weight:600;font-size:16px}
.match .rk{color:var(--faint);font-size:12px;font-weight:600;margin-right:3px}
.match .rec{color:var(--faint);font-size:12px;font-weight:400}
.when{color:var(--faint);font-size:12px;white-space:nowrap;text-align:right}
.verdict{font-size:18px;font-weight:600}
.verdict .num{font-variant-numeric:tabular-nums;color:var(--accent)}
.because{color:var(--dim);font-size:13px;margin-bottom:8px}
.prob-bar{display:flex;height:6px;border-radius:4px;overflow:hidden;background:var(--line)}
.prob-bar i{display:block}.prob-bar i.lead{background:var(--good)}.prob-bar i.trail{background:var(--faint);opacity:.45}
.prob-ends{display:flex;justify-content:space-between;font-size:11px;color:var(--faint);margin-top:3px}
.mvl{width:100%;border-collapse:collapse;margin:10px 0 2px;font-size:14px;font-variant-numeric:tabular-nums}
.mvl th{font-size:11px;color:var(--faint);text-transform:uppercase;letter-spacing:.05em;font-weight:600;text-align:left;padding:0 6px 4px 0}
.mvl td{padding:6px 6px 6px 0;border-top:1px solid var(--line);vertical-align:top}
.mvl td.k{color:var(--faint);font-size:12px;text-transform:uppercase;letter-spacing:.04em;width:58px}
.mvl td.m{font-weight:700}.mvl td.l{color:var(--dim)}
.mvl td.lean b{color:var(--good)}.mvl td.lean span,.mvl td .s{color:var(--faint);font-size:12px;font-weight:400}
.meta{color:var(--faint);font-size:12px;margin-top:8px}
.flag{display:inline-block;background:var(--good);color:#04140a;font-size:10px;font-weight:700;border-radius:3px;padding:1px 5px;letter-spacing:.03em;vertical-align:1px;margin-right:4px}
.final{display:inline-block;font-size:11px;font-weight:700;border-radius:3px;padding:1px 6px;margin-left:6px}
.final.w{background:var(--good);color:#04140a}.final.l{background:var(--bad);color:#1a0505}.final.p{background:var(--faint);color:#000}
.tabs{display:flex;gap:8px;margin:0 0 18px}
.tabs a{flex:1;text-align:center;padding:9px 0;border-radius:9px;border:1px solid var(--line);background:var(--card);color:var(--dim);text-decoration:none;font-weight:600;font-size:14px}
.tabs a.on{background:var(--accent);border-color:var(--accent);color:#06121f}
.ctl{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 6px;align-items:center}
.ctl button{background:var(--card);border:1px solid var(--line);color:var(--dim);border-radius:8px;padding:6px 10px;font-size:13px;cursor:pointer}
.ctl button.on{border-color:var(--accent);color:var(--ink)}
.ctl input{flex:1;min-width:140px;background:var(--card);border:1px solid var(--line);color:var(--ink);border-radius:8px;padding:6px 10px;font-size:13px}
details.card summary{cursor:pointer;font-weight:600}
table.rt{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
table.rt th,table.rt td{padding:5px 6px;border-top:1px solid var(--line);text-align:right}
table.rt th:nth-child(2),table.rt td:nth-child(2){text-align:left}
footer{color:var(--faint);font-size:12px;margin-top:32px;text-align:center}
"""

JS = """
<script>
(function(){
 const cards=[...document.querySelectorAll('.card[data-t]')];
 let mode='time', only='all', q='';
 function apply(){
  const days=[...document.querySelectorAll('.daygrp')];
  const today=new Intl.DateTimeFormat('en-CA',{timeZone:'America/Los_Angeles'}).format(new Date());
  days.forEach(d=>{
   if(d.dataset.d && d.dataset.d<today){d.style.display='none';return;}
   const cs=[...d.querySelectorAll('.card[data-t]')];
   cs.sort((a,b)=> mode==='edge' ? (+b.dataset.e)-(+a.dataset.e) : (+a.dataset.t)-(+b.dataset.t));
   cs.forEach(c=>{
    const show=(only==='all'||(only==='line'&&c.dataset.l==='1')||(only==='flag'&&c.dataset.f==='1')||(only==='top25'&&c.dataset.r==='1'))
      && (!q || c.dataset.n.indexOf(q)>=0);
    c.style.display=show?'':'none'; d.querySelector('.list').appendChild(c);});
   d.style.display=cs.some(c=>c.style.display!=='none')?'':'none';
  });
 }
 document.querySelectorAll('.ctl button[data-m]').forEach(b=>b.onclick=()=>{mode=b.dataset.m;
   document.querySelectorAll('.ctl button[data-m]').forEach(x=>x.classList.toggle('on',x===b));apply();});
 document.querySelectorAll('.ctl button[data-o]').forEach(b=>b.onclick=()=>{only=b.dataset.o;
   document.querySelectorAll('.ctl button[data-o]').forEach(x=>x.classList.toggle('on',x===b));apply();});
 const s=document.getElementById('q'); if(s) s.oninput=()=>{q=s.value.toLowerCase().trim();apply();};
 apply();
})();
</script>
"""


def _e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def half(x: float) -> float:
    return round(x * 2) / 2


def spread_text(home, away, margin) -> str:
    s = half(margin)
    if s == 0:
        return "Pick'em"
    return f"{home} -{abs(s):g}" if s > 0 else f"{away} -{abs(s):g}"


def at_line(team, team_line) -> str:
    return f"{team} PK" if team_line == 0 else f"{team} {-team_line:+g}"


def american(p: float) -> str:
    p = min(max(p, 0.01), 0.99)
    return f"-{round(100 * p / (1 - p))}" if p >= 0.5 else f"+{round(100 * (1 - p) / p)}"


def tabs() -> str:
    items = [("CBB", "index.html", True)] + [(k, u, False) for k, u in C.OTHER_PAGES]
    return '<nav class="tabs">' + "".join(f'<a href="{u}" class="{"on" if on else ""}">{k}</a>' for k, u, on in items) + "</nav>"


def payload(pred: pd.DataFrame, metrics: dict, now: dt.datetime) -> dict:
    games = []
    flags_tbl = metrics.get("flags") or {}
    cal_s = (metrics.get("vs_line_fair") or {}).get("spread_cal") or (metrics.get("vs_line") or {}).get("spread_cal") or {}
    cal_t = (metrics.get("vs_line") or {}).get("total_cal") or {}
    rows = pred.sort_values("start_utc").to_dict("records") if len(pred) else []
    for r in rows:
        pm, pt = _num(r.get("pred_margin")), _num(r.get("pred_total"))
        if pm is None or pt is None:
            continue
        st = pd.Timestamp(r["start_utc"]).tz_convert(C.PT)
        fair = _num(r.get("fair_margin"))
        fair = pm if fair is None else fair
        lm, lt = _num(r.get("mkt_margin")), _num(r.get("mkt_total"))
        home, away = r.get("home_short") or r.get("home_name"), r.get("away_short") or r.get("away_name")
        g = {"game_id": r["game_id"], "date_pt": st.date().isoformat(), "ts": int(st.timestamp()),
             "when": st.strftime("%-I:%M %p PT"), "tv": r.get("tv") or "", "venue": r.get("venue") or "",
             "neutral": bool(r.get("neutral")), "state": r.get("state"), "status": r.get("status"),
             "home": home, "away": away, "home_full": r.get("home_name"), "away_full": r.get("away_name"),
             "home_rank": r.get("home_rank"), "away_rank": r.get("away_rank"),
             "home_record": r.get("home_record"), "away_record": r.get("away_record"),
             "model": {"margin": round(pm, 1), "fair_margin": round(fair, 1), "total": round(pt, 1),
                       "home_points": round((pt + pm) / 2, 1), "away_points": round((pt - pm) / 2, 1),
                       "home_win_prob": round(float(r.get("home_win_prob") or 0.5), 4),
                       "possessions": round(float(r.get("rt_poss") or 0), 1) or None},
             "line": {"margin": lm, "total": lt, "source": r.get("mkt_source") or "",
                      "first_margin": _num(r.get("first_margin")), "first_total": _num(r.get("first_total")),
                      "books": r.get("books"), "steam": r.get("steam")},
             "rest": {"home": _num(r.get("home_rest")), "away": _num(r.get("away_rest"))},
             "result": {"home": _num(r.get("home_pts")), "away": _num(r.get("away_pts"))} if r.get("done") else None}
        g["edge"] = {}
        if lm is not None:
            gap = fair - lm
            take_home = gap > 0
            raw = M.cover_prob(fair, lm, C.MARGIN_SD)
            g["edge"]["spread"] = {"gap": round(gap, 1), "take": at_line(home, lm) if take_home else at_line(away, -lm),
                                   "cover": round(M.side_prob(cal_s, gap), 3),
                                   "model_cover": round(raw if take_home else 1 - raw, 3)}
        if lt is not None:
            gap = pt - lt
            raw = M.total_over_prob(pt, lt, C.TOTAL_SD)
            g["edge"]["total"] = {"gap": round(gap, 1), "take": f"{'Over' if gap > 0 else 'Under'} {lt:g}",
                                  "cover": round(M.side_prob(cal_t, gap), 3),
                                  "model_cover": round(raw if gap > 0 else 1 - raw, 3)}
        lmh = (metrics.get("line_model") or {}).get("history") or {}
        lc, lo = _num(r.get("lm_cover")), _num(r.get("lm_over"))
        if lm is not None and lc is not None:
            g["edge"]["line_spread"] = {"gap": round(lc, 1), "margin": round(lm + lc, 1),
                                        "home_win_prob": round(M.cover_prob(lm + lc, 0.0, C.MARGIN_SD), 4),
                                        "take": at_line(home, lm) if lc > 0 else at_line(away, -lm),
                                        "hist": _bucket(lmh.get("spread"), lc)}
        if lt is not None and lo is not None:
            g["edge"]["line_total"] = {"gap": round(lo, 1), "total": round(lt + lo, 1),
                                       "take": f"{'Over' if lo > 0 else 'Under'} {lt:g}",
                                       "hist": _bucket(lmh.get("total"), lo)}
        g["flags"] = []
        e = g["edge"].get("line_spread")
        row = V.flag_for((metrics.get("line_model") or {}).get("flags") or {}, "spread", e["gap"]) if e else None
        if row and row["flag"] == "model":
            g["flags"].append({"market": "Spread, line model", "take": e["take"], "why": "model", "hit": row["hit"],
                               "n": row["n"], "gap": row["gap"]})
        for key, mkt in (("spread", "Spread"), ("total", "Total")):
            e = g["edge"].get(key)
            row = V.flag_for(flags_tbl, key, e["gap"]) if e else None
            if row:
                take = e["take"]
                if row["flag"] == "market":
                    take = (at_line(away, -lm) if e["gap"] > 0 else at_line(home, lm)) if key == "spread" \
                        else (f"{'Under' if e['gap'] > 0 else 'Over'} {lt:g}")
                g["flags"].append({"market": mkt, "take": take, "why": row["flag"], "hit": row["hit"], "n": row["n"], "gap": row["gap"]})
        games.append(g)
    return clean({"generated_at": now.isoformat(), "games": games, "metrics": metrics})


def _bucket(rows, gap):
    """The walk-forward record of the line model's side at this size of edge."""
    for r in rows or []:
        if r["lo"] <= abs(gap) < r["hi"] and r["n"]:
            return {"pct": r["pct"], "n": r["n"], "gap": r["gap"]}
    return None


def clean(x):
    """NaN -> None all the way down, so docs/cbb.json is valid JSON."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _grade(g, key):
    res, e = g.get("result"), g["edge"].get(key)
    if not res or not e or res["home"] is None:
        return ""
    if key in ("spread", "line_spread"):
        diff = (res["home"] - res["away"]) - g["line"]["margin"]
        side = 1 if e["gap"] > 0 else -1
    else:
        diff = (res["home"] + res["away"]) - g["line"]["total"]
        side = 1 if e["gap"] > 0 else -1
    if diff == 0:
        return '<span class="final p">PUSH</span>'
    return '<span class="final w">WON</span>' if np.sign(diff) == side else '<span class="final l">LOST</span>'


def _lm_win(g) -> str:
    """The line model's fair line as a win chance: the market's number moved by
    the line model. As accurate as the line itself on 2020-2026 games (Brier
    .1832 for both; the ratings alone .1865); where it flips the market's
    favourite, its side has won 49.6% (454 games), so it is not a moneyline edge."""
    e = g["edge"].get("line_spread")
    if not e or e.get("home_win_prob") is None:
        return ""
    p = e["home_win_prob"]
    team, q = (g["home"], p) if p >= 0.5 else (g["away"], 1 - p)
    by = abs(e["margin"])
    lead = f"{_e(team)} by {by:.1f}" if by >= 0.5 else "a toss-up"
    return (f'<div class="because" style="margin-top:2px">Line model: {lead} &mdash; <b>{min(99, round(100 * q))}%</b> '
            f'<span style="color:var(--faint)">({american(q)})</span></div>')


def _line_lean(e, shown_only=False):
    if abs(e["gap"]) < 1.0:
        return f'<span>no real edge ({abs(e["gap"]):.1f}): under 1 pt has been a coin flip</span>'
    h = e.get("hist")
    hist = f' &middot; {h["pct"] * 100:.0f}% over {h["n"]:,} past games at this edge' if h else ""
    note = " &middot; shown only" if shown_only else ""
    return f'<b>{_e(e["take"])}</b> <span>edge {abs(e["gap"]):.1f}{hist}{note}</span>'


def _team(name, rank, rec):
    rk = f'<span class="rk">{int(rank)}</span>' if rank and not (isinstance(rank, float) and np.isnan(rank)) else ""
    rc = f' <span class="rec">({_e(rec)})</span>' if rec else ""
    return f"{rk}{_e(name)}{rc}"


def card(g: dict) -> str:
    m, ln = g["model"], g["line"]
    home, away = g["home"], g["away"]
    p = m["home_win_prob"]
    hp, ap = m["home_points"], m["away_points"]
    lead = (f'{_e(home)} <span class="num">{hp:.0f}&ndash;{ap:.0f}</span>' if hp >= ap
            else f'{_e(away)} <span class="num">{ap:.0f}&ndash;{hp:.0f}</span>')
    fav = home if p >= 0.5 else away
    hpct = round(100 * p)
    bar = (f'<div class="prob-bar"><i class="{"trail" if p >= .5 else "lead"}" style="width:{100 - hpct}%"></i>'
           f'<i class="{"lead" if p >= .5 else "trail"}" style="width:{hpct}%"></i></div>'
           f'<div class="prob-ends"><span>{_e(away)} {100 - hpct}% ({american(1 - p)})</span>'
           f'<span>{_e(home)} {hpct}% ({american(p)})</span></div>')
    rows = []
    # spread
    model_s = _e(spread_text(home, away, m["fair_margin"]))
    if abs(m["fair_margin"] - m["margin"]) >= 0.5:
        model_s += f'<br><span class="s">ratings alone: {_e(spread_text(home, away, m["margin"]))}</span>'
    if ln["margin"] is not None:
        line_s = _e(spread_text(home, away, ln["margin"]))
        if ln["first_margin"] is not None and abs(ln["first_margin"] - ln["margin"]) >= 0.5:
            line_s += f'<br><span class="s">opened {_e(spread_text(home, away, ln["first_margin"]))}</span>'
        e = g["edge"]["spread"]
        lean = ("<span>agrees with the line</span>" if abs(e["gap"]) < 0.5 else
                f'<b>{_e(e["take"])}</b> <span>{abs(e["gap"]):.1f} pts &middot; has won {e["cover"] * 100:.0f}% at this gap</span>')
        lean += _grade(g, "spread")
    else:
        line_s, lean = "&mdash;", "<span>no line yet</span>"
    rows.append(("Spread", model_s, line_s, lean))
    e = g["edge"].get("line_spread")
    if e:
        rows.append(("Line model", _e(spread_text(home, away, e["margin"])), "",
                     _line_lean(e) + _grade(g, "line_spread")))
    # total
    if ln["total"] is not None:
        line_t = f'{ln["total"]:g}'
        if ln["first_total"] is not None and abs(ln["first_total"] - ln["total"]) >= 0.5:
            line_t += f'<br><span class="s">opened {ln["first_total"]:g}</span>'
        e = g["edge"]["total"]
        lean = ("<span>agrees with the line</span>" if abs(e["gap"]) < 0.5 else
                f'<b>{_e(e["take"])}</b> <span>{abs(e["gap"]):.1f} pts &middot; has won {e["cover"] * 100:.0f}% at this gap</span>')
        lean += _grade(g, "total")
    else:
        line_t, lean = "&mdash;", "<span>no line yet</span>"
    rows.append(("Total", f'{m["total"]:.1f}', line_t, lean))
    e = g["edge"].get("line_total")
    if e:
        rows.append(("Line model", f'{e["total"]:.1f}', "", _line_lean(e, shown_only=True) + _grade(g, "line_total")))
    tbl = ('<table class="mvl"><tr><th></th><th>Model</th><th>Line</th><th>Model&#39;s lean</th></tr>'
           + "".join(f'<tr><td class="k">{k}</td><td class="m">{a}</td><td class="l">{b}</td><td class="lean">{c}</td></tr>'
                     for k, a, b, c in rows) + "</table>")
    fl = "".join(f'<div class="meta" style="color:var(--ink)"><span class="flag">FLAG</span><b>{_e(x["take"])}</b> '
                 f'<span style="color:var(--dim)">({_e(x["market"])}; {"model&#39;s side" if x["why"] == "model" else "market side, fading the model"}: '
                 f'{x["hit"] * 100:.1f}% over {x["n"]} graded games with a {_e(x["gap"])} gap)</span></div>' for x in g["flags"])
    bits = []
    if m.get("possessions"):
        bits.append(f'{m["possessions"]:.0f} possessions')
    if g["neutral"]:
        bits.append("neutral site")
    if ln["source"]:
        src = "consensus of %s books" % ln["books"] if ln["source"] == "consensus" and ln.get("books") else ln["source"]
        bits.append(f"line: {src}")
    if ln.get("steam"):
        bits.append(f"steam: {ln['steam']}")
    if g.get("venue"):
        bits.append(g["venue"])
    status = ""
    res = g.get("result")
    if res and res["home"] is not None:
        status = f'Final: {_e(away)} {res["away"]:.0f}, {_e(home)} {res["home"]:.0f}'
    elif g.get("state") == "in":
        status = f'Live: {_e(g.get("status"))}'
    when = _e(g["when"]) + (f"<br>{_e(g['tv'])}" if g.get("tv") else "")
    e_sort = max([abs(x["gap"]) for x in g["edge"].values()] or [0])
    ranked = bool(g.get("home_rank") or g.get("away_rank"))
    search = f'{g.get("home_full") or ""} {g.get("away_full") or ""} {home} {away}'.lower()
    return (f'<div class="card" data-t="{g["ts"]}" data-e="{e_sort:.1f}" data-l="{1 if ln["margin"] is not None else 0}" '
            f'data-f="{1 if g["flags"] else 0}" data-r="{1 if ranked else 0}" data-n="{_e(search)}">'
            f'<div class="head"><span class="match">{_team(away, g.get("away_rank"), g.get("away_record"))} '
            f'{"vs" if g["neutral"] else "at"} {_team(home, g.get("home_rank"), g.get("home_record"))}</span>'
            f'<span class="when">{when}</span></div>'
            f'<div class="verdict">{lead}</div><div class="because">{_e(fav)} to win &mdash; <b>{min(99, round(100 * max(p, 1 - p)))}%</b>'
            f'{" &middot; " + status if status else ""}</div>{_lm_win(g)}{bar}{tbl}{fl}'
            f'<div class="meta">{" &middot; ".join(_e(b) for b in bits)}</div></div>')


def _record(rep: dict, title: str) -> str:
    if not rep or not rep.get("games_with_line"):
        return ""
    parts = []
    for key, name, mae in (("spread", "Spread: the model's side of the closing line", "spread_mae"),
                           ("total", "Total: the model's over/under vs the closing total", "total_mae")):
        rows = rep.get(key) or []
        if not rows:
            continue
        body = "".join(f'<tr><td class="k">{_e(r["gap"])}</td><td class="m">{r["won"]}&ndash;{r["lost"]}</td>'
                       f'<td class="l">{(r["pct"] or 0) * 100:.1f}%</td></tr>' for r in rows)
        mm = rep.get(mae) or {}
        parts.append(f'<div class="meta" style="margin-top:10px">{name} &middot; MAE model {mm.get("model")} vs line {mm.get("line")}</div>'
                     f'<table class="mvl"><tr><th>Gap</th><th>W&ndash;L</th><th>Hit</th></tr>{body}</table>')
    return (f'<details class="card"><summary>{_e(title)} &mdash; {rep["games_with_line"]} graded games</summary>'
            + "".join(parts) + '<div class="meta">Every game forecast before it was played (walk-forward). '
            'Break-even at -110 is 52.4%.</div></details>')


def _units(u):
    return f'{u:+.1f}u'


def lean_note(m: dict) -> str:
    """Taking every lean vs fading every lean, this season, at -110."""
    rows = []
    for name, rec in (("Model (fair line), leans of 0.5+ pts", m.get("leans") or {}),
                      ("Line model, edges of 1.5+ pts", (m.get("line_model") or {}).get("leans") or {})):
        for key in ("spread", "total"):
            r = rec.get(key)
            if not r or not (r["won"] + r["lost"]):
                continue
            pct = r["won"] / (r["won"] + r["lost"]) * 100
            rows.append(f'<tr><td class="k">{_e(name)} &middot; {key}s</td><td class="m">{r["won"]}&ndash;{r["lost"]} '
                        f'<span class="s">{pct:.1f}%</span></td><td class="l">{_units(r["units"])}</td>'
                        f'<td class="l">{_units(r["fade_units"])}</td></tr>')
    if not rows:
        return ""
    return ('<details class="card"><summary>Take or fade: this season&#39;s leans at -110</summary>'
            '<table class="mvl"><tr><th></th><th>W&ndash;L</th><th>Take all</th><th>Fade all</th></tr>' + "".join(rows)
            + '</table><div class="meta">Fading costs the vig too: at 50% both sides lose about 4.5% of what is staked. '
            'Neither column is a strategy until one side beats 52.4% by more than chance.</div></details>')


def line_model_note(lm: dict) -> str:
    if not lm or not (lm.get("history") or {}).get("spread"):
        return ""
    def tbl(rows):
        return ('<table class="mvl"><tr><th>Edge</th><th>W&ndash;L</th><th>Hit</th></tr>' + "".join(
            f'<tr><td class="k">{_e(r["gap"])}</td><td class="m">{r["won"]:,}&ndash;{r["lost"]:,}</td>'
            f'<td class="l">{(r["pct"] or 0) * 100:.1f}%</td></tr>' for r in rows) + "</table>")
    h, s = lm["history"], lm.get("season") or {}
    yrs = " ".join(f'{k}: {v["won"]}&ndash;{v["lost"]}' for k, v in (lm.get("by_season") or {}).items())
    parts = [f'<div class="meta" style="margin-top:10px">Spreads, {_e(lm["seasons"])} (each season fitted on the ones before it)</div>'
             + tbl(h["spread"]),
             f'<div class="meta">Edges of 2+ by season &middot; {yrs}</div>']
    if s.get("spread"):
        parts.append('<div class="meta" style="margin-top:10px">Spreads, this season</div>' + tbl(s["spread"]))
    if h.get("total"):
        parts.append(f'<div class="meta" style="margin-top:10px">Totals, {_e(lm["seasons"])} (shown only, never flagged: it has not held up in 2026-27)</div>' + tbl(h["total"]))
    if s.get("total"):
        parts.append('<div class="meta" style="margin-top:10px">Totals, this season</div>' + tbl(s["total"]))
    return ('<details class="card"><summary>Line model: the model&#39;s gap plus team style, graded against the closing line</summary>'
            '<div class="meta">It predicts how far the closing line will miss, from the model&#39;s gap to it and the two '
            'teams&#39; season-to-date style: four factors, three-point and two-point shooting, free-throw rate, pace, last-four form and '
            'three-point luck. The market tends to overrate three-point shooting (mostly luck) and underrate offensive rebounding; pace '
            'adds nothing. Its spread picks are flagged only when their range clears the same test as the model&#39;s. '
            'The win chance on each card is its fair line as a probability: on 2020-2026 games as accurate as the market&#39;s '
            'line (Brier 0.183 for both), but where it disagreed with the market on the winner its side won 49.6% of 454 games.</div>'
            + "".join(parts) + "</details>")


def flag_note(games, table) -> str:
    flagged = [(g, x) for g in games for x in g["flags"]]
    if flagged:
        return ('<div class="note" style="border-left-color:var(--good)"><b>Flagged plays</b> &mdash; gap ranges '
                'where one side of the closing line has beaten 52.4% by more than chance explains (every range tested '
                f'counted against it, {C.FLAG_MIN_GAMES}+ graded games):'
                + "".join(f'<div style="margin-top:5px">{_e(g["away"])} at {_e(g["home"])} &middot; <b>{_e(x["take"])}</b> '
                          f'({x["hit"] * 100:.1f}% / {x["n"]})</div>' for g, x in flagged) + "</div>")
    rows = [r for v in (table or {}).values() for r in v if r.get("n", 0) >= 30]
    if not rows:
        return ('<div class="note"><b>No flagged plays yet.</b> Flags need a graded record against the closing '
                'line in the game\'s gap range that beats break-even beyond chance. The record builds every day.</div>')
    best = max(rows, key=lambda r: r.get("lower", 0))
    return ('<div class="note"><b>No flagged plays.</b> No gap range has beaten break-even by more than chance: '
            f'the closest is {_e(best["gap"])} at {max(best["pct"] or 0, 1 - (best["pct"] or 0)) * 100:.1f}% over '
            f'{best["n"]} games, whose lower bound ({best["lower"] * 100:.1f}%) is under 52.4%. '
            'The forecasts and probabilities are the product; disagreeing with the line is not, yet.</div>')


def page(payload: dict) -> str:
    m = payload.get("metrics") or {}
    games = payload["games"]
    wf = m.get("walk_forward") or {}
    vl = m.get("vs_line") or {}
    cells = [("Games", str(len(games))), ("With a line", str(sum(1 for g in games if g["line"]["margin"] is not None)))]
    fair = (m.get("vs_line_fair") or {}).get("spread_mae") or vl.get("spread_mae") or {}
    if fair.get("line"):
        cells.append(("Spread MAE: fair / close", f'{fair["model"]:.2f} / {fair["line"]:.2f}'))
    if (vl.get("total_mae") or {}).get("line"):
        cells.append(("Total MAE: model / close", f'{vl["total_mae"]["model"]:.2f} / {vl["total_mae"]["line"]:.2f}'))
    if wf.get("margin_mae"):
        cells.append((f'Winners picked {wf["seasons"]}', f'{wf["winners"] * 100:.1f}%'))
    strip = '<div class="strip">' + "".join(f"<div>{_e(k)}<b>{_e(v)}</b></div>" for k, v in cells) + "</div>"
    when = pd.Timestamp(payload["generated_at"]).tz_convert(C.PT).strftime("%a %b %-d, %-I:%M %p PT")
    by_day: dict = {}
    for g in sorted(games, key=lambda g: g["ts"]):
        by_day.setdefault(g["date_pt"], []).append(g)
    body = "".join(f'<section class="daygrp" data-d="{d}"><h2 class="day">{dt.date.fromisoformat(d).strftime("%A, %B %-d")} '
                   f'&middot; {len(gs)} games</h2><div class="list">' + "".join(card(g) for g in gs) + "</div></section>"
                   for d, gs in sorted(by_day.items())) or '<div class="card">No Division I games today or tomorrow.</div>'
    ctl = ('<div class="ctl"><button data-m="time" class="on">By tip-off</button><button data-m="edge">Biggest gap</button>'
           '<input id="q" placeholder="Find a team"></div><div class="ctl">'
           '<button data-o="all" class="on">All</button><button data-o="line">Has a line</button>'
           '<button data-o="top25">Top 25</button><button data-o="flag">Flagged</button></div>')
    sub = (f'Updated {_e(when)} &middot; every Division I game, sorted by tip-off (Pacific). Tempo-free ratings '
           '(adjusted offence, defence and pace, three-point luck removed, roster-aware preseason prior) with the '
           'market\'s learned correction. <a href="ratings.html" style="color:var(--accent)">Team ratings</a>')
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>College basketball forecasts</title><style>{CSS}</style></head><body><div class=\"wrap\">"
            f"{tabs()}<h1>College basketball forecasts</h1><p class=\"sub\">{sub}</p>{strip}"
            f"{flag_note(games, m.get('flags'))}{_record(vl, 'This season vs the closing line')}"
            f"{_record(m.get('vs_line_fair') or {}, 'Fair line (model + market layer) vs the closing line')}"
            f"{line_model_note(m.get('line_model') or {})}{lean_note(m)}"
            f"{ctl}{body}<footer>Forecasts, not betting advice. Data: ESPN via sportsdataverse; lines: ESPN and the "
            f"sportslines consensus.</footer></div>{JS}</body></html>")


def ratings_page(t: pd.DataFrame, now: dt.datetime) -> str:
    t = t[t["team"] != "NOND1"].sort_values("net", ascending=False).reset_index(drop=True)
    t["o_rk"] = t["off"].rank(ascending=False).astype(int)
    t["d_rk"] = t["def"].rank().astype(int)
    rows = "".join(f'<tr><td>{i + 1}</td><td>{_e(r.name_)}</td><td>{r.net:+.1f}</td><td>{r.off:.1f} <span style="color:var(--faint)">{r.o_rk}</span></td>'
                   f'<td>{r.def_:.1f} <span style="color:var(--faint)">{r.d_rk}</span></td><td>{r.tempo:.1f}</td></tr>'
                   for i, r in enumerate(t.rename(columns={"name": "name_", "def": "def_"}).itertuples()))
    when = pd.Timestamp(now).tz_convert(C.PT).strftime("%a %b %-d, %-I:%M %p PT")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>College basketball ratings</title><style>{CSS}</style></head><body><div class=\"wrap\">{tabs()}"
            f'<h1>Team ratings</h1><p class="sub">Updated {_e(when)} &middot; points per 100 possessions vs an average '
            'Division I team on a neutral floor; pace in possessions per 40 minutes. <a href="index.html" style="color:var(--accent)">Games</a></p>'
            '<div class="card"><table class="rt"><tr><th>#</th><th>Team</th><th>Net</th><th>Off</th><th>Def</th><th>Pace</th></tr>'
            f"{rows}</table></div></div></body></html>")
