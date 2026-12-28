"""Research: how FanDuel scores of players in the same NFL game move together, and how wide each player's outcomes are.
Feeds the "win first place" simulation on the Fantasy page (site/data/fanduel/sim_nfl.json).

For every team-game since 2021 each role (QB, RB1, RB2, WR1-3, TE1, K, DEF; ranked by the player's average over his
previous 4 games) gets a residual = actual - that average. Correlations of residuals between roles, same team and
opposing team, are the co-movement table. Spread: residual sd as a function of the expectation, per position.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fanduel as F

ROLES = ["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE1", "K", "DEF"]


def main():
    stats, snaps, games = F.load()
    s = stats[stats.season_type == "REG"].copy()
    s["fd"] = np.where(s.position == "K", F.kicker_points(s), F.fd_points(s))
    s = s[s.position.isin(["QB", "RB", "WR", "TE", "K"])].sort_values(["player_id", "season", "week"])
    s["exp"] = s.groupby(["player_id", "season"]).fd.transform(lambda x: x.shift().rolling(4, min_periods=2).mean())
    s = s.dropna(subset=["exp"])
    s["rk"] = s.groupby(["game_id", "team", "position"]).exp.rank(ascending=False, method="first")
    s["role"] = np.where(s.position.isin(["QB", "K"]), np.where(s.rk == 1, s.position, None), s.position + s.rk.astype(int).astype(str))
    s = s[s.role.isin(ROLES)]
    # a QB/K "starter" must have actually played the game as one
    s = s[~((s.position == "QB") & (s.attempts.fillna(0) < 10))]
    da = F.defense_actuals(stats, games)
    d = pd.DataFrame([dict(game_id=g, team=t, fd=v) for (g, t), v in da.items()])
    d = d.merge(games[["game_id", "season", "week", "game_type"]], on="game_id"); d = d[d.game_type == "REG"].sort_values(["team", "season", "week"])
    d["exp"] = d.groupby(["team", "season"]).fd.transform(lambda x: x.shift().rolling(6, min_periods=3).mean()); d = d.dropna(subset=["exp"]); d["role"] = "DEF"; d["position"] = "DEF"
    a = pd.concat([s[["game_id", "team", "role", "position", "fd", "exp"]], d[["game_id", "team", "role", "position", "fd", "exp"]]])
    a["res"] = a.fd - a.exp
    # spread by position: sd of the outcome around the expectation, in expectation bins
    spread = {}
    for pos, g in a.groupby("position"):
        g = g[g.exp > 1] if pos != "DEF" else g
        b = pd.qcut(g.exp, 6, duplicates="drop")
        t = g.groupby(b, observed=True).agg(exp=("exp", "mean"), mean=("fd", "mean"), sd=("fd", "std"), q85=("fd", lambda x: x.quantile(.85)), q50=("fd", "median"), n=("fd", "size"))
        spread[pos] = t
        print(pos); print(t.round(2).to_string())
    w = a.pivot_table(index=["game_id", "team"], columns="role", values="res", aggfunc="first")[ROLES].reset_index()
    g2 = games[["game_id", "home_team", "away_team"]]
    w = w.merge(g2, on="game_id"); w["opp"] = np.where(w.team == w.home_team, w.away_team, w.home_team)
    both = w.merge(w[["game_id", "team"] + ROLES], left_on=["game_id", "opp"], right_on=["game_id", "team"], suffixes=("", "_o"))
    cols = ROLES + [r + "_o" for r in ROLES]
    C = both[cols].corr(min_periods=200)
    pd.set_option("display.width", 250)
    print(f"\nteam-games: {len(both)}\nSAME TEAM"); print(C.loc[ROLES, ROLES].round(2).to_string())
    print("\nVS OPPONENT (rows: own role, cols: opponent role)"); print(C.loc[ROLES, [r + "_o" for r in ROLES]].round(2).to_string())
    same = C.loc[ROLES, ROLES].values; opp = C.loc[ROLES, [r + "_o" for r in ROLES]].values; opp = (opp + opp.T) / 2
    out = {"roles": ROLES, "same": np.round(same, 3).tolist(), "opp": np.round(opp, 3).tolist(), "n": int(len(both)),
           "spread": {pos: {"exp": t.exp.round(2).tolist(), "sd": t.sd.round(2).tolist(), "mean": t["mean"].round(2).tolist()} for pos, t in spread.items()}}
    p = F.OUT / "sim_nfl.json"; p.write_text(json.dumps(out)); print("wrote", p)


if __name__ == "__main__":
    main()
