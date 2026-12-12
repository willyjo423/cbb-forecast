"""How the forecasts did against the line, and which gap ranges earn a flag.

Every graded game was forecast walk-forward (ratings from earlier games only,
stage two fitted on earlier seasons). For each game the model leans to one
side of the closing line; this counts how often that side won, by how far
the model was from the line.

A flag is a claim that one side wins more than break-even (52.4% at -110).
Checking many gap ranges from both sides every night, a model with no edge
clears a naive "52.4% over 50 games" bar somewhere almost every night. So a
range is flagged only when the lower end of a one-sided Wilson interval on its
hit rate clears break-even, with 5% split across every range and side tested
(Bonferroni). tests/test_offline.py checks that a coin-flip model flags on
fewer than 5% of simulated nights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

import config as C
from cbb.model import side_calibration


def wilson_lower(won: int, n: int, z: float) -> float:
    if n <= 0:
        return 0.0
    p = won / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - half) / den)


def _rows(gap, won, push, bins):
    out = []
    for lo, hi in bins:
        k = (np.abs(gap) >= lo) & (np.abs(gap) < hi) & ~push
        w, n = int(won[k].sum()), int(k.sum())
        label = f"{lo:g}+" if hi >= 99 else f"{lo:g}-{hi:g}"
        out.append({"lo": lo, "hi": hi, "gap": label + " pts", "won": w, "lost": n - w, "n": n,
                    "pct": round(w / n, 3) if n else None})
    return out


def report(g: pd.DataFrame, margin_col: str = "pred_margin", total_col: str = "pred_total",
           spread_bins=None, total_bins=None) -> dict:
    """g: graded games with y_margin, y_total, line_margin, line_total."""
    res = {"games": int(len(g))}
    need = [margin_col, "line_margin", "y_margin"]
    j = g.dropna(subset=need) if all(c in g for c in need) else g.iloc[0:0]
    res["games_with_line"] = int(len(j))
    if len(j):
        gap = (j[margin_col] - j["line_margin"]).to_numpy(float)
        rm = (j["y_margin"] - j["line_margin"]).to_numpy(float)
        won, push = np.sign(rm) == np.sign(gap), np.isclose(rm, 0) | np.isclose(gap, 0)
        res["spread"] = _rows(gap, won, push, spread_bins or C.SPREAD_GAPS)
        res["spread_cal"] = side_calibration(gap[~push], won[~push])
        res["spread_mae"] = {"model": round(float(np.abs(j["y_margin"] - j[margin_col]).mean()), 3),
                             "line": round(float(np.abs(rm).mean()), 3)}
    need = [total_col, "line_total", "y_total"]
    t = g.dropna(subset=need) if all(c in g for c in need) else g.iloc[0:0]
    res["games_with_total"] = int(len(t))
    if len(t):
        gap = (t[total_col] - t["line_total"]).to_numpy(float)
        rt = (t["y_total"] - t["line_total"]).to_numpy(float)
        won, push = np.sign(rt) == np.sign(gap), np.isclose(rt, 0) | np.isclose(gap, 0)
        res["total"] = _rows(gap, won, push, total_bins or C.TOTAL_GAPS)
        res["total_cal"] = side_calibration(gap[~push], won[~push])
        res["total_mae"] = {"model": round(float(np.abs(t["y_total"] - t[total_col]).mean()), 3),
                            "line": round(float(np.abs(rt).mean()), 3)}
    return res


def flag_table(rep: dict, alpha: float = C.FLAG_ALPHA, min_games: int = C.FLAG_MIN_GAMES) -> dict:
    out = {}
    tested = sum(len(rep.get(k) or []) for k in ("spread", "total"))
    if not tested:
        return out
    z = float(norm.ppf(1 - alpha / (2 * tested)))
    for key in ("spread", "total"):
        rows = []
        for r in rep.get(key) or []:
            n = r["n"]
            lm, lk = wilson_lower(r["won"], n, z), wilson_lower(r["lost"], n, z)
            side = None
            if n >= min_games:
                side = "model" if lm > C.BREAK_EVEN else "market" if lk > C.BREAK_EVEN else None
            rows.append({**r, "lower": round(max(lm, lk), 3), "flag": side,
                         "hit": (r["pct"] if side == "model" else 1 - r["pct"]) if side else None})
        out[key] = rows
    return out


def flag_for(table: dict, key: str, gap: float) -> dict | None:
    for r in table.get(key) or []:
        if r["lo"] <= abs(gap) < r["hi"]:
            return r if r.get("flag") else None
    return None


def lean_record(g: pd.DataFrame, margin_col: str, total_col: str, min_gap: float = 0.5) -> dict:
    """The model's leans (a gap of min_gap+ to the line) won-lost, and the
    units at -110 for taking them and for fading them."""
    out = {}
    for key, col, line, y in (("spread", margin_col, "line_margin", "y_margin"), ("total", total_col, "line_total", "y_total")):
        if not all(c in g for c in (col, line, y)):
            continue
        j = g.dropna(subset=[col, line, y])
        gap, res = (j[col] - j[line]).to_numpy(float), (j[y] - j[line]).to_numpy(float)
        k = (np.abs(gap) >= min_gap) & ~np.isclose(res, 0)
        won = int((np.sign(gap[k]) == np.sign(res[k])).sum())
        lost = int(k.sum()) - won
        out[key] = {"won": won, "lost": lost, "units": round(won - 1.1 * lost, 1),
                    "fade_units": round(lost - 1.1 * won, 1)}
    return out
