"""Research: do sportsbook prop lines project FanDuel points better than our model?
Walk-forward over graded weeks: model (trained on earlier games only) vs season average vs a market-implied score
built from the week's prop lines, and blends (fitted on the other weeks). Run: python pipeline/research/fd_market_nfl.py"""
import json, sys, math
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fanduel as F, lightgbm as lgb

W = {"player_pass_yds": 0.04, "player_pass_tds": 4, "player_rush_yds": 0.1, "player_reception_yds": 0.1, "player_receptions": 0.5}


def implied(o):
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def market_rows(week):
    d = json.load(open(F.ROOT / "site" / "data" / "history" / f"week_{week:02d}.json"))
    out = {}
    for p in d["props"]:
        r = out.setdefault(p["pid"], {"n": 0})
        if p["market"] in W and p.get("line") is not None:
            r[p["market"]] = p["line"]; r["n"] += 1
        elif p["market"] == "player_anytime_td" and p.get("over"):
            r["td"] = -math.log(1 - min(0.9, implied(p["over"]) * 0.88)); r["n"] += 1      # one-sided price: strip ~12% vig
    return out


def main():
    stats, snaps, games = F.load()
    players = F.read_players(sorted((F.ROOT / "pipeline" / "fanduel_slates").glob("FanDuel-NFL-*-138000-*.csv"))[0])
    tg = F.slate_games(players, games)
    _, (s, cols) = F.project_offense(stats, snaps, games, players, tg)
    s = s[~s.future]
    rows = []
    for wk in range(9, 16):
        te = s[(s.season == F.SEASON) & (s.week == wk) & s.fd.notna()]
        if not len(te):
            continue
        tr = s[((s.season < F.SEASON) | (s.week < wk)) & (s.career_g >= F.v2_nfl.MIN_CAREER_G) & s.fd.notna()]
        mk = market_rows(wk)
        for pos in ("QB", "RB", "WR", "TE"):
            a, b = tr[tr.position == pos], te[te.position == pos]
            if pos == "QB":
                a = a[(a.e6_attempts.fillna(0) >= 8) & (a.attempts >= 15)]
            pred = lgb.train({**F.PARAMS, "objective": "regression"}, lgb.Dataset(a[cols], a.fd), F.ROUNDS).predict(b[cols])
            for pid, m, fd, szn in zip(b.player_id, pred, b.fd, b.szn_fd):
                r = mk.get(pid)
                if not r:
                    continue
                M = sum(W[k] * r[k] for k in W if k in r) + 6 * r.get("td", 0)
                rows.append(dict(week=wk, pos=pos, pid=pid, fd=fd, model=max(0, m), szn=szn, M=M, n=r["n"], has_td="td" in r,
                                 core=("player_pass_yds" in r) if pos == "QB" else ("player_rush_yds" in r) if pos == "RB" else ("player_reception_yds" in r)))
        print("week", wk, "rows so far", len(rows), flush=True)
    E = pd.DataFrame(rows); E.to_pickle("/tmp/fd_market_nfl.pkl") if False else None
    E["szn"] = E.szn.fillna(E.model)
    E = E[E.core]
    # leave-one-week-out linear fits per position
    for name, feats in (("market", ["M"]), ("market+model", ["M", "model"]), ("market+model+szn", ["M", "model", "szn"]), ("model+szn", ["model", "szn"])):
        E[name] = np.nan
        for wk in E.week.unique():
            for pos in E.pos.unique():
                a, b = E[(E.week != wk) & (E.pos == pos)], E[(E.week == wk) & (E.pos == pos)]
                if len(a) < 30 or not len(b):
                    continue
                X = np.c_[np.ones(len(a)), a[feats].values]; beta = np.linalg.lstsq(X, a.fd.values, rcond=None)[0]
                E.loc[b.index, name] = np.c_[np.ones(len(b)), b[feats].values] @ beta
    E = E.dropna(subset=["market"])
    print(f"\n{len(E)} player-games with a core prop line, weeks {sorted(E.week.unique())}")
    print(f"{'pos':4}{'n':>5}" + "".join(f"{c:>18}" for c in ("season avg", "model", "market", "market+model", "market+model+szn", "model+szn")))
    for pos in ["QB", "RB", "WR", "TE", "ALL"]:
        e = E if pos == "ALL" else E[E.pos == pos]
        print(f"{pos:4}{len(e):>5}" + "".join(f"{(e.fd - e[c]).abs().mean():>18.2f}" for c in ("szn", "model", "market", "market+model", "market+model+szn", "model+szn")))
    print("\ncorrelation with actual:", {c: round(np.corrcoef(E.fd, E[c])[0, 1], 3) for c in ("szn", "model", "M", "market", "market+model")})
    print("\nfull-sample fits (actual ~ a + b*M [+ c*model]):")
    for pos in ("QB", "RB", "WR", "TE"):
        a = E[E.pos == pos]
        b1 = np.linalg.lstsq(np.c_[np.ones(len(a)), a.M], a.fd, rcond=None)[0]
        b2 = np.linalg.lstsq(np.c_[np.ones(len(a)), a.M, a.model], a.fd, rcond=None)[0]
        print(" ", pos, "M only:", np.round(b1, 2), " M + model:", np.round(b2, 2), " mean M", round(a.M.mean(), 1), "mean fd", round(a.fd.mean(), 1))
    # biggest disagreements: who was right when market and model differ by 4+ points?
    d = E[(E.market - E.model).abs() >= 4]
    print(f"\nmarket and model 4+ points apart: n={len(d)}; MAE market {(d.fd - d.market).abs().mean():.2f}, model {(d.fd - d.model).abs().mean():.2f}; "
          f"actual closer to market in {((d.fd - d.market).abs() < (d.fd - d.model).abs()).mean():.0%}")


if __name__ == "__main__":
    main()
