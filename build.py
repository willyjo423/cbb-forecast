"""What each piece of the model is worth, measured, before anyone trusts it.

    python build.py            # ~10 minutes: several full walk-forward solves

Every row is the full pipeline with one piece changed, scored on the same
Division I games 2019-present, paired game by game against the production
settings. |t| under 2 is indistinguishable from zero.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from cbb import data as D
from cbb import model as M
from cbb import ratings as R

ROOT = Path(__file__).resolve().parent


def pipeline(g, roster, transfers, margin_cfg, total_cfg, use_roster=True):
    out = g.sort_values(["date", "game_id"]).reset_index(drop=True)
    for name, cfg in (("rm", margin_cfg), ("rt", total_cfg)):
        pr = R.Prior(cfg, C.ROSTER_PRIOR if use_roster else None, roster, transfers, C.UNKNOWN_TRANSFER_NET)
        res, _ = R.rate(out, cfg, pr, fit_mask=D.sane(out).to_numpy(), min_games=C.MIN_GAMES_TO_SOLVE)
        out[f"{name}_home"], out[f"{name}_away"], out[f"{name}_poss"] = res["r_home"].to_numpy(), res["r_away"].to_numpy(), res["r_poss"].to_numpy()
    x = M.features(out)
    o = M.walk_forward(x, C.EVAL_FROM)
    return o[(o["nond1"] == 0) & o["y_margin"].notna()].set_index("game_id")


def paired(a, b, col_pred, col_y):
    j = a[[col_pred, col_y]].join(b[[col_pred]], rsuffix="_b", how="inner").dropna()
    d = (j[col_y] - j[col_pred + "_b"]).abs() - (j[col_y] - j[col_pred]).abs()
    sd = float(d.std())
    return float(d.mean()), (float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 0 else 0.0), len(d)


def main() -> int:
    today = dt.datetime.now(C.ET).date()
    g = D.all_games(today, C.FIRST_SEASON)
    g = D.label_teams(g[D.sane(g)])
    mins = {s: D.season_roster_minutes(s, today) for s in sorted(g["season"].unique())}
    roster, transfers = R.roster_inputs(mins, C.ROSTER_GAMES)
    base = pipeline(g, roster, transfers, C.MARGIN_RATING, C.TOTAL_RATING)
    variants = {
        "no three-point luck adjustment": (dict(C.MARGIN_RATING, luck3=0), dict(C.TOTAL_RATING, luck3=0), True),
        "no roster prior": (C.MARGIN_RATING, C.TOTAL_RATING, False),
        "total from the margin solve": (C.MARGIN_RATING, C.MARGIN_RATING, True),
        "ridge 30 (the first guess)": (dict(C.MARGIN_RATING, ridge=30), C.TOTAL_RATING, True),
        "no prior carry-over": (dict(C.MARGIN_RATING, prior_shrink=0, prior2=0), dict(C.TOTAL_RATING, prior_shrink=0, prior2=0), False),
    }
    report = {"games": len(base),
              "production": {"margin_mae": round(float((base["y_margin"] - base["pred_margin"]).abs().mean()), 3),
                             "total_mae": round(float((base["y_total"] - base["pred_total"]).abs().mean()), 3)}}
    print(f"production: margin MAE {report['production']['margin_mae']}, total MAE {report['production']['total_mae']}, "
          f"{len(base):,} Division I games {C.EVAL_FROM}-")
    print(f"{'variant':34s} {'margin d':>9s} {'t':>6s} {'total d':>9s} {'t':>6s}   (d > 0: the variant is worse)")
    for name, (mc, tc, ur) in variants.items():
        v = pipeline(g, roster, transfers, mc, tc, ur)
        dm, tm, _ = paired(base, v, "pred_margin", "y_margin")
        dt_, tt, _ = paired(base, v, "pred_total", "y_total")
        report[name] = {"margin": [round(dm, 3), round(tm, 1)], "total": [round(dt_, 3), round(tt, 1)]}
        print(f"{name:34s} {dm:+9.3f} {tm:+6.1f} {dt_:+9.3f} {tt:+6.1f}", flush=True)
    (ROOT / "data" / "build_report.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
