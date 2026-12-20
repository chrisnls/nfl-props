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
    E = E[E.minutes > 0]
    for name, feats in (("market", ["M"]), ("market+szn", ["M", "szn"]), ("market+model", ["M", "model"]), ("market+model+szn", ["M", "model", "szn"]), ("model+szn", ["model", "szn"])):
        E[name] = np.nan
        for d in E.date.unique():
            a, b = E[E.date != d], E[E.date == d]
            X = np.c_[np.ones(len(a)), a[feats].values]; beta = np.linalg.lstsq(X, a.fd.values, rcond=None)[0]
            E.loc[b.index, name] = np.c_[np.ones(len(b)), b[feats].values] @ beta
    cs = ("szn", "model", "market", "market+szn", "market+model", "market+model+szn", "model+szn")
    print(f"\n{len(E)} player-games with lines on {E.date.nunique()} nights")
    print("MAE: ", {c: round(float((E.fd - E[c]).abs().mean()), 2) for c in cs})
    print("corr:", {c: round(float(np.corrcoef(E.fd, E[c])[0, 1]), 3) for c in cs})
    for feats in (["M"], ["M", "szn"], ["M", "model"]):
        print("fit", feats, np.round(np.linalg.lstsq(np.c_[np.ones(len(E)), E[feats].values], E.fd.values, rcond=None)[0], 3))
    d = E[(E.market - E.model).abs() >= 4]
    print(f"market and model 4+ apart: n={len(d)}; MAE market {(d.fd - d.market).abs().mean():.2f}, model {(d.fd - d.model).abs().mean():.2f}; closer to market {((d.fd - d.market).abs() < (d.fd - d.model).abs()).mean():.0%}")
    o = E.dropna(subset=["Mo"])
    print(f"opening vs closing lines (n={len(o)}): MAE using opening M {(o.fd - (o.market - o.M + o.Mo)).abs().mean():.2f}, closing {(o.fd - o.market).abs().mean():.2f}, model {(o.fd - o.model).abs().mean():.2f}")


if __name__ == "__main__":
    main()
