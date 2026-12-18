"""Build a leak-free feature table for every NBA player-game (2024-2027 seasons). All features use prior games only,
except the *_oracle ones (who actually sat tonight), which are kept separate to measure the lineup-news ceiling."""
import pandas as pd, numpy as np
import os
SP = os.environ.get("RESEARCH_DIR", "/tmp/nba_research")   # needs hist/box_{2024..2027}.csv (sportsdataverse player_box)
fr = [pd.read_csv(f"{SP}/hist/box_{y}.csv", low_memory=False) for y in (2024, 2025, 2026, 2027)]
b = pd.concat(fr, ignore_index=True)
b = b[b.season_type == 2].copy()
b["date"] = pd.to_datetime(b.game_date)
b["played"] = (~b.did_not_play.astype(bool)) & (b.minutes.fillna(0) > 0)
ren = {"three_point_field_goals_made": "threes", "three_point_field_goals_attempted": "fg3a", "field_goals_attempted": "fga",
       "free_throws_attempted": "fta", "turnovers": "tov", "steals": "stl", "blocks": "blk", "offensive_rebounds": "oreb"}
b = b.rename(columns=ren)
STATS = ["minutes", "points", "rebounds", "assists", "threes", "fga", "fg3a", "fta", "tov", "stl", "blk", "oreb"]
for c in STATS: b[c] = b[c].fillna(0).astype(float)
b["pra"] = b.points + b.rebounds + b.assists
b["grp"] = b.athlete_position_abbreviation.fillna("F").str[0].map(lambda x: x if x in "GFC" else "F")
b["home"] = (b.home_away == "home").astype(int)
b["starter"] = b.starter.astype(bool).astype(int)
b["team"] = b.team_abbreviation; b["opp"] = b.opponent_team_abbreviation
p = b[b.played].sort_values(["athlete_id", "date"]).copy()

# ---- team-game table: pace, totals, allowed by position group
tg = p.groupby(["game_id", "team", "opp", "season", "date"], as_index=False).agg(
    t_pts=("points", "sum"), t_reb=("rebounds", "sum"), t_ast=("assists", "sum"), t_3=("threes", "sum"),
    t_fga=("fga", "sum"), t_fta=("fta", "sum"), t_tov=("tov", "sum"), t_oreb=("oreb", "sum"))
tg["poss"] = tg.t_fga + 0.44 * tg.t_fta + tg.t_tov - tg.t_oreb
tg = tg.sort_values(["team", "date"])
g = tg.groupby(["team", "season"])
for c in ["poss", "t_pts", "t_reb", "t_ast", "t_3"]:
    tg[f"own_{c}"] = g[c].transform(lambda s: s.shift().ewm(halflife=8, min_periods=1).mean())
# what each team ALLOWS (opponent's totals), as defense features
d = tg.rename(columns={"team": "off", "opp": "def"}).sort_values(["def", "date"])
gd = d.groupby(["def", "season"])
for c in ["poss", "t_pts", "t_reb", "t_ast", "t_3"]:
    d[f"allow_{c}"] = gd[c].transform(lambda s: s.shift().ewm(halflife=8, min_periods=1).mean())
allow = d[["game_id", "def"] + [f"allow_{c}" for c in ["poss", "t_pts", "t_reb", "t_ast", "t_3"]]].rename(columns={"def": "opp"})
# allowed to position group
pg = p.groupby(["game_id", "opp", "season", "date", "grp"], as_index=False)[["points", "rebounds", "assists", "threes"]].sum().sort_values(["opp", "grp", "date"])
gg = pg.groupby(["opp", "season", "grp"])
for c in ["points", "rebounds", "assists", "threes"]:
    pg[f"allowgrp_{c}"] = gg[c].transform(lambda s: s.shift().ewm(halflife=8, min_periods=1).mean())
allowg = pg[["game_id", "opp", "grp"] + [f"allowgrp_{c}" for c in ["points", "rebounds", "assists", "threes"]]]

# ---- player rolling features
gp = p.groupby("athlete_id")
p["rest"] = gp.date.diff().dt.days.clip(upper=15).fillna(15)
p["gnum"] = p.groupby(["athlete_id", "season"]).cumcount()
for c in STATS + ["starter", "pra"]:
    s = gp[c]
    p[f"e3_{c}"] = s.transform(lambda x: x.shift().ewm(halflife=3, min_periods=1).mean())
    p[f"e10_{c}"] = s.transform(lambda x: x.shift().ewm(halflife=10, min_periods=1).mean())
    p[f"last_{c}"] = s.shift()
for c in ["minutes", "points", "rebounds", "assists", "threes", "pra"]:
    p[f"szn_{c}"] = p.groupby(["athlete_id", "season"])[c].transform(lambda x: x.shift().expanding().mean())
    p[f"sd10_{c}"] = gp[c].transform(lambda x: x.shift().rolling(10, min_periods=4).std())
for c in ["points", "rebounds", "assists", "threes", "fga", "fg3a", "fta", "pra"]:
    p[f"pm3_{c}"] = p[f"e3_{c}"] / p["e3_minutes"].clip(lower=1)
    p[f"pm10_{c}"] = p[f"e10_{c}"] / p["e10_minutes"].clip(lower=1)
p["min_trend"] = p.e3_minutes - p.e10_minutes
p["career_g"] = gp.cumcount()

# ---- oracle: rotation teammates who sit tonight (known ~30-60 min before tip in real life)
p = p.sort_values(["team", "date", "game_id"])
miss_min, miss_pts, back_min = {}, {}, {}
state = {}   # team -> {player: [last_team_game_idx, e_min, e_pts]}
for (team, season), tgames in p.groupby(["team", "season"], sort=False):
    st, idx = {}, 0
    for gid, rows in tgames.groupby("game_id", sort=False):
        playing = set(rows.athlete_id)
        recent = {k: v for k, v in st.items() if idx - v[0] <= 3 and v[1] >= 10}
        out_ = [v for k, v in recent.items() if k not in playing]
        mm, mp = sum(v[1] for v in out_), sum(v[2] for v in out_)
        # players returning after missing the team's previous game
        bm = sum(v[1] for k, v in st.items() if k in playing and idx - v[0] >= 2 and v[1] >= 10)
        for r in rows.itertuples():
            own = st.get(r.athlete_id)
            miss_min[(gid, r.athlete_id)] = mm
            miss_pts[(gid, r.athlete_id)] = mp
            back_min[(gid, r.athlete_id)] = bm - (own[1] if own and idx - own[0] >= 2 and own[1] >= 10 else 0)
        for r in rows.itertuples():
            st[r.athlete_id] = [idx, r.e3_minutes if not np.isnan(r.e3_minutes) else r.minutes, r.e3_points if not np.isnan(r.e3_points) else r.points]
        idx += 1
key = list(zip(p.game_id, p.athlete_id))
p["miss_min_oracle"] = [miss_min[k] for k in key]
p["miss_pts_oracle"] = [miss_pts[k] for k in key]
p["back_min_oracle"] = [back_min[k] for k in key]

p = p.merge(tg[["game_id", "team"] + [c for c in tg.columns if c.startswith("own_")]], on=["game_id", "team"], how="left")
p = p.merge(allow, on=["game_id", "opp"], how="left").merge(allowg, on=["game_id", "opp", "grp"], how="left")
p["grp_code"] = p.grp.map({"G": 0, "F": 1, "C": 2})
p["dstr"] = p.date.dt.strftime("%Y-%m-%d")
p.to_pickle(f"{SP}/feats.pkl")
print("rows", len(p), "seasons", p.season.value_counts().sort_index().to_dict(), "cols", p.shape[1], "last", p.dstr.max())
