"""Research: do team defenses belong in single-game (MVP + 5) lineups? Per finished game since 2022: defense vs
kicker scoring, how often each is among the game's six highest scorers, and how a defense's score moves with the
opposing QB / its own RB / its own kicker. Run: python pipeline/research/fd_single_def.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fanduel as F

stats, snaps, games = F.load()
st = stats[stats.season >= 2022].copy()
st["fd"] = F.fd_points(st); st["kfd"] = F.kicker_points(st)
da = F.defense_actuals(st, games)
g = games.set_index("game_id")
rows, top6 = [], {"DEF": 0, "K": 0, "n": 0}
for gid, grp in st.groupby("game_id"):
    if gid not in g.index or pd.isna(g.loc[gid].home_score):
        continue
    home, away = g.loc[gid].home_team, g.loc[gid].away_team
    if (gid, home) not in da or (gid, away) not in da:
        continue
    pts = [(r.fd, r.position) for r in grp[grp.position.isin(["QB", "RB", "WR", "TE"])].itertuples()]
    pts += [(r.kfd, "K") for r in grp[grp.position == "K"].itertuples()] + [(da[(gid, home)], "DEF"), (da[(gid, away)], "DEF")]
    best = sorted(pts, reverse=True)[:6]
    top6["n"] += 1; top6["DEF"] += sum(p == "DEF" for _, p in best); top6["K"] += sum(p == "K" for _, p in best)
    top6["anyDEF"] = top6.get("anyDEF", 0) + any(p == "DEF" for _, p in best); top6["anyK"] = top6.get("anyK", 0) + any(p == "K" for _, p in best)
    for t, o in ((home, away), (away, home)):
        oq = grp[(grp.team == o) & (grp.position == "QB")].sort_values("attempts").tail(1)
        rb = grp[(grp.team == t) & (grp.position == "RB")].sort_values("carries").tail(1)
        k = grp[(grp.team == t) & (grp.position == "K")].sort_values("kfd").tail(1)
        ok_ = grp[(grp.team == o) & (grp.position == "K")].sort_values("kfd").tail(1)
        ow = grp[(grp.team == o) & (grp.position == "WR")].sort_values("fd").tail(1)
        if len(oq) and len(rb) and len(k) and len(ok_):
            rows.append(dict(d=da[(gid, t)], opp_qb=oq.fd.iloc[0], own_rb=rb.fd.iloc[0], own_k=k.kfd.iloc[0], opp_k=ok_.kfd.iloc[0], opp_wr1=ow.fd.iloc[0] if len(ow) else np.nan))
E = pd.DataFrame(rows)
n = top6["n"]
print(f"{n} games, {len(E)} team-games")
print("mean / 85th / 95th percentile:  DEF", [round(float(x), 1) for x in (E.d.mean(), E.d.quantile(.85), E.d.quantile(.95))], " K", [round(float(x), 1) for x in (E.own_k.mean(), E.own_k.quantile(.85), E.own_k.quantile(.95))])
print(f"among the game's six highest scorers: a DEF in {top6['anyDEF'] / n:.0%} of games ({top6['DEF'] / n:.2f} per game), a kicker in {top6['anyK'] / n:.0%} ({top6['K'] / n:.2f} per game)")
print("defense's score vs:", {c: round(float(E.d.corr(E[c])), 2) for c in ("opp_qb", "opp_wr1", "own_rb", "own_k", "opp_k")})
both = E.d + E.opp_qb
print(f"DEF + opposing QB together: sd {both.std():.1f} (if unrelated it would be {np.sqrt(E.d.var() + E.opp_qb.var()):.1f}); 85th pct {both.quantile(.85):.1f} vs kicker + QB {(E.opp_k + E.opp_qb).quantile(.85):.1f} and own kicker + opp QB {(E.own_k + E.opp_qb).quantile(.85):.1f}")
hi = E[E.d >= E.d.quantile(.85)]
print(f"when a defense has a top-15% game (>= {E.d.quantile(.85):.0f}): opposing QB averages {hi.opp_qb.mean():.1f} (normally {E.opp_qb.mean():.1f}), own RB {hi.own_rb.mean():.1f} (normally {E.own_rb.mean():.1f}), own kicker {hi.own_k.mean():.1f} (normally {E.own_k.mean():.1f})")
