"""Research: do prop lines project FanDuel NBA points better than our model? Walk-forward (model retrained weekly on
earlier games only) vs season average vs market-implied score from that night's closing lines, and blends fitted on
other nights. Run: python pipeline/research/fd_market_nba.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fanduel_nba as FN, nba, v2_nba, lightgbm as lgb

HIST = nba.ROOT / "site" / "data" / "nba" / "history"


def market(date, which="line"):
    d = json.load(open(HIST / f"{date}.json")); out = {}
    for p in d["props"]:
        v = p.get(which)
        if v is not None and p["market"] in ("player_points", "player_rebounds", "player_assists", "player_points_rebounds_assists"):
            out.setdefault(str(p["pid"]), {})[p["market"]] = v
    return out


def mscore(r):
    if all(k in r for k in ("player_points", "player_rebounds", "player_assists")):
        return r["player_points"] + 1.2 * r["player_rebounds"] + 1.5 * r["player_assists"], 3
    if "player_points_rebounds_assists" in r:
        return 1.12 * r["player_points_rebounds_assists"], 1
    return None, 0


def main():
    raw = FN.raw_box()
    p, cols = FN.table(raw, None, True)
    p = p[p.career_g >= v2_nba.MIN_CAREER_G]
    p["dstr"] = p.date.astype(str).str[:10]
    dates = sorted(f.stem for f in HIST.glob("*.json"))
    rows, model, trained = [], None, None
    for d in dates:
        te = p[(p.dstr == d) & p.fd.notna()]
        if not len(te):
            continue
        if model is None or (pd.Timestamp(d) - pd.Timestamp(trained)).days >= 7:
            tr = p[p.dstr < d]
            model = lgb.train({**FN.PARAMS, "objective": "regression"}, lgb.Dataset(tr[cols], tr.fd), FN.ROUNDS); trained = d
            print("trained through", d, flush=True)
        mk, mo = market(d), market(d, "open_line")
        for a, m, fd, szn, mn in zip(te.athlete_id, model.predict(te[cols]), te.fd, te.szn_fd, te.minutes):
            r = mk.get(str(int(a)))
            if not r:
                continue
            M, n = mscore(r)
            if M is None:
                continue
            Mo, _ = mscore(mo.get(str(int(a)), {}))
            rows.append(dict(date=d, fd=fd, model=m, szn=szn if szn == szn else m, M=M, n=n, Mo=Mo, minutes=mn))
    E = pd.DataFrame(rows)
    E = E[E.minutes > 0].copy()
    pass
    E["blend"] = 0.5 * E.M + 0.5 * E.model
    print(len(E), "player-games on", E.date.nunique(), "nights")
    def seg(lab, g):
        if len(g) < 25: print(f"{lab:44} n={len(g)} (too few)"); return
        print(f"{lab:44} n={len(g):4} actual {g.fd.mean():5.1f} | lines {g.M.mean():5.1f} model {g.model.mean():5.1f} szn {g.szn.mean():5.1f} | miss: lines {(g.fd - g.M).abs().mean():.2f} model {(g.fd - g.model).abs().mean():.2f} blend {(g.fd - g.blend).abs().mean():.2f} | closer to lines {((g.fd - g.M).abs() < (g.fd - g.model).abs()).mean():.0%}")
    seg("all", E)
    for t in (3, 5, 8): seg(f"lines >= model + {t}", E[E.M - E.model >= t])
    for t in (3, 5, 8): seg(f"lines <= model - {t}", E[E.M - E.model <= -t])
    for t in (5, 8): seg(f"lines >= season avg + {t}", E[E.M - E.szn >= t])
    seg("lines >= season avg + 5, season avg < 25", E[(E.M - E.szn >= 5) & (E.szn < 25)])
    seg("lines >= model + 3, season avg < 25", E[(E.M - E.model >= 3) & (E.szn < 25)])
    for w in (0.5, 0.65, 0.8, 1.0):
        b = w * E.M + (1 - w) * E.model; g = E[E.M - E.model >= 3]; h = E[(E.M - E.model).abs() < 3]; l = E[E.M - E.model <= -3]
        print(f"weight on lines {w}: miss all {(E.fd - b).abs().mean():.3f} | lines>=model+3 {(g.fd - b[g.index]).abs().mean():.3f} | within 3 {(h.fd - b[h.index]).abs().mean():.3f} | lines<=model-3 {(l.fd - b[l.index]).abs().mean():.3f}")


if __name__ == "__main__":
    main()
