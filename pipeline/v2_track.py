#!/usr/bin/env python3
"""
Live record of model v2's leans, graded at the price they were first seen (the opening pull) and at the last
pre-game pull. The backtest said the edge is at opening prices and grows with the size of the disagreement; this
is the out-of-sample check. Reads the history snapshots (rows with mv == 2 and open_* fields from clv.py).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

TIERS = [("Slight lean (3–6 pts)", 0.03, 0.06), ("Model lean (6–10 pts)", 0.06, 0.10), ("Big lean (10+ pts)", 0.10, 9.0)]
BINARY = {"player_anytime_td", "player_double_double", "player_triple_double"}


def _prob(a):
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def _dec(a):
    return 1 + (a / 100 if a > 0 else 100 / -a)


def _bet(p, line, over, under, actual):
    """-> (tier index, win, book prob for the side, profit) or None."""
    if p is None or line is None or over is None or under is None or actual == line:
        return None
    fair = _prob(over) / (_prob(over) + _prob(under))
    gap = p - fair
    tier = next((i for i, (_, lo, hi) in enumerate(TIERS) if lo <= abs(gap) < hi), None)
    if tier is None:
        return None
    side_over = gap > 0
    win = (actual > line) == side_over
    return tier, win, fair if side_over else 1 - fair, (_dec(over if side_over else under) - 1) if win else -1.0


def _rec(v):
    if not v:
        return {"n": 0}
    w = sum(x[1] for x in v)
    hit, book = w / len(v), statistics.fmean(x[2] for x in v)
    u = sum(x[3] for x in v)
    return {"n": len(v), "w": w, "l": len(v) - w, "hit_pct": round(100 * hit, 1), "book_hit": round(100 * book, 1),
            "vs_book": round(100 * (hit - book), 1), "units": round(u, 2), "roi": round(100 * u / len(v), 1)}


def track(paths, actual) -> dict:
    """actual(row, slate_key) -> stat value | None (didn't play) | 'pending'."""
    open_, close, first = [], [], None
    for path in sorted(paths):
        key = Path(path).stem
        for r in json.loads(Path(path).read_text()).get("props", []):
            if r.get("mv") != 2 or r["market"] in BINARY or r.get("role_change"):
                continue
            a = actual(r, key)
            if a is None or a == "pending":
                continue
            first = first or key
            c = _bet(r.get("p_over"), r.get("line"), r.get("over"), r.get("under"), a)
            if c:
                close.append(c)
            if r.get("open_mv") == 2:
                o = _bet(r.get("open_p"), r.get("open_line"), r.get("open_over"), r.get("open_under"), a)
                if o:
                    open_.append(o)
    out = {"since": first, "tiers": [t[0] for t in TIERS]}
    for name, v in (("open", open_), ("close", close)):
        out[name] = [_rec([x for x in v if x[0] == i]) for i in range(len(TIERS))] + [_rec([x for x in v if x[0] >= 1])]
    return out
