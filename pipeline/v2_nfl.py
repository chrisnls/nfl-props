#!/usr/bin/env python3
"""
NFL model v2: gradient-boosted projections (LightGBM) trained on 5+ seasons of nflverse weekly player stats.
Same idea as v2_nba.py: every feature uses only earlier games; this week's players get a placeholder row so the
same code builds their inputs; P(over) comes from a negative binomial around the predicted mean.

Extra inputs the old model never had: the game's spread and total (team implied points), snap share, target and
carry shares, air yards, and what the opponent allows to each position.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from v2_nba import nb_sf, set_v2

TARGET = {"player_pass_yds": "passing_yards", "player_pass_tds": "passing_tds", "player_pass_attempts": "attempts",
          "player_rush_yds": "rushing_yards", "player_rush_attempts": "carries",
          "player_reception_yds": "receiving_yards", "player_receptions": "receptions"}
POS = {"player_pass_yds": {"QB"}, "player_pass_tds": {"QB"}, "player_pass_attempts": {"QB"},
       "player_rush_yds": {"RB", "QB", "WR"}, "player_rush_attempts": {"RB", "QB"},
       "player_reception_yds": {"WR", "TE", "RB"}, "player_receptions": {"WR", "TE", "RB"}}
# negative-binomial size per market (Var = mu + mu^2 / r), fit on a time-held-out slice; see docs/HANDOFF.md
NB_SIZE = {"player_pass_yds": 12.1, "player_pass_tds": 200.0, "player_pass_attempts": 29.5, "player_rush_yds": 2.3,
           "player_rush_attempts": 6.9, "player_reception_yds": 1.6, "player_receptions": 7.5}
STATS = ["attempts", "completions", "passing_yards", "passing_tds", "carries", "rushing_yards", "rushing_tds",
         "targets", "receptions", "receiving_yards", "receiving_tds", "receiving_air_yards", "target_share",
         "air_yards_share", "snap_pct"]
PARAMS = dict(objective="poisson", learning_rate=0.04, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=7)
ROUNDS = 350
MIN_CAREER_G = 2
LOW_RUSH_LINE = 6.0
MAX_GAP = 0.25


def _norm(n):
    import re
    import unicodedata
    if not isinstance(n, str):
        return ""
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[.'’]", "", n)
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n)
    return " ".join(re.sub(r"[^a-z ]", " ", n).split())


def features(stats: pd.DataFrame, games: pd.DataFrame, snaps: pd.DataFrame | None, future: list[dict] | None = None) -> pd.DataFrame:
    """stats: nflverse player-week rows (several seasons). future: [{player_id, team, opp, season, week, position}]."""
    s = stats[stats.position.isin(["QB", "RB", "WR", "TE"])].copy()
    keep = ["player_id", "player_display_name", "position", "season", "week", "team", "opponent_team", "game_id"] + [c for c in STATS if c != "snap_pct"]
    s = s[keep].rename(columns={"opponent_team": "opp"})
    if snaps is not None and len(snaps):
        sn = snaps[["game_id", "team", "player", "offense_pct"]].copy()
        sn["nm"] = sn.player.map(_norm)
        s["nm"] = s.player_display_name.map(_norm)
        s = s.merge(sn.drop_duplicates(["game_id", "team", "nm"])[["game_id", "team", "nm", "offense_pct"]], on=["game_id", "team", "nm"], how="left")
        s["snap_pct"] = s.offense_pct
        s = s.drop(columns=["nm", "offense_pct"])
    else:
        s["snap_pct"] = np.nan
    s["future"] = False
    if future:
        rows = [{"player_id": f["player_id"], "player_display_name": f.get("name", ""), "position": f["position"], "season": f["season"],
                 "week": f["week"], "team": f["team"], "opp": f["opp"], "game_id": f["game_id"], "future": True} for f in future]
        s = pd.concat([s, pd.DataFrame(rows).drop_duplicates(["player_id", "game_id"])], ignore_index=True)
    s["key"] = s.season * 100 + s.week
    # game context: spread/total -> team implied points, home, rest
    g = games[["game_id", "home_team", "away_team", "spread_line", "total_line", "home_rest", "away_rest"]]
    s = s.merge(g, on="game_id", how="left")
    s["home"] = (s.team == s.home_team).astype(int)
    sp = np.where(s.home == 1, s.spread_line, -s.spread_line)          # > 0: this team is favored
    s["spread"] = sp
    s["total"] = s.total_line
    s["implied"] = (s.total_line + sp) / 2
    s["rest"] = np.where(s.home == 1, s.home_rest, s.away_rest)
    for c in STATS:
        if c != "snap_pct":
            s[c] = s[c].astype(float)
    s.loc[~s.future, [c for c in STATS if c not in ("snap_pct", "target_share", "air_yards_share")]] = \
        s.loc[~s.future, [c for c in STATS if c not in ("snap_pct", "target_share", "air_yards_share")]].fillna(0)
    s = s.sort_values(["player_id", "key"]).reset_index(drop=True)

    # team-game totals, own tendencies and what the defense allows (overall and to each position)
    real = s[~s.future]
    tg_all = s.groupby(["game_id", "team", "opp", "season", "key"], as_index=False).agg(
        t_att=("attempts", "sum"), t_car=("carries", "sum"), t_pyd=("passing_yards", "sum"), t_ryd=("rushing_yards", "sum"),
        t_tgt=("targets", "sum"))
    ew = lambda x: x.shift().ewm(halflife=4, min_periods=1).mean()
    tg = tg_all.sort_values(["team", "key"])
    cols = ["t_att", "t_car", "t_pyd", "t_ryd"]
    gt = tg.groupby("team")
    for c in cols:
        tg[f"own_{c}"] = gt[c].transform(ew)
    d = tg.rename(columns={"team": "off", "opp": "def"}).sort_values(["def", "key"])
    gd = d.groupby("def")
    for c in cols:
        d[f"allow_{c}"] = gd[c].transform(ew)
    allow = d[["game_id", "def"] + [f"allow_{c}" for c in cols]].rename(columns={"def": "opp"})
    pg = s.groupby(["game_id", "opp", "key", "position"], as_index=False)[["receiving_yards", "receptions", "rushing_yards", "targets"]].sum()
    pg = pg.sort_values(["opp", "position", "key"])
    gg = pg.groupby(["opp", "position"])
    for c in ["receiving_yards", "receptions", "rushing_yards", "targets"]:
        pg[f"allowpos_{c}"] = gg[c].transform(ew)
    allowp = pg[["game_id", "opp", "position"] + [f"allowpos_{c}" for c in ["receiving_yards", "receptions", "rushing_yards", "targets"]]]
    s = s.merge(tg_all[["game_id", "team", "t_car", "t_att"]], on=["game_id", "team"], how="left")
    s["carry_share"] = s.carries / s.t_car.clip(lower=1)
    s.loc[s.future, "carry_share"] = np.nan

    gp = s.groupby("player_id")
    s["gnum"] = s.groupby(["player_id", "season"]).cumcount()
    s["career_g"] = gp.cumcount()
    s["gap_wk"] = gp.key.diff().clip(upper=30).fillna(30)      # weeks since his last game (injury layoffs, new season)
    for c in STATS + ["carry_share"]:
        x = gp[c]
        s[f"e2_{c}"] = x.transform(lambda v: v.shift().ewm(halflife=2, min_periods=1).mean())
        s[f"e6_{c}"] = x.transform(lambda v: v.shift().ewm(halflife=6, min_periods=1).mean())
        s[f"last_{c}"] = x.shift()
    for c in TARGET.values():
        s[f"szn_{c}"] = s.groupby(["player_id", "season"])[c].transform(lambda v: v.shift().expanding().mean())
        s[f"sd8_{c}"] = gp[c].transform(lambda v: v.shift().rolling(8, min_periods=3).std())
    s["ypc_e6"] = s.e6_rushing_yards / s.e6_carries.clip(lower=1)
    s["ypt_e6"] = s.e6_receiving_yards / s.e6_targets.clip(lower=1)
    s["ypa_e6"] = s.e6_passing_yards / s.e6_attempts.clip(lower=1)
    s["catch_e6"] = s.e6_receptions / s.e6_targets.clip(lower=1)
    s = s.merge(tg[["game_id", "team"] + [f"own_{c}" for c in cols]], on=["game_id", "team"], how="left")
    s = s.merge(allow, on=["game_id", "opp"], how="left").merge(allowp, on=["game_id", "opp", "position"], how="left")
    s["pos_code"] = s.position.map({"QB": 0, "RB": 1, "WR": 2, "TE": 3})
    return s


def feature_cols(s: pd.DataFrame) -> list[str]:
    return [c for c in s.columns if c.startswith(("e2_", "e6_", "last_", "szn_", "sd8_", "own_", "allow_", "allowpos_"))
            or c in ("gnum", "career_g", "gap_wk", "home", "spread", "total", "implied", "rest", "ypc_e6", "ypt_e6", "ypa_e6", "catch_e6", "pos_code")]


def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, cols: list[str]) -> dict:
    import lightgbm as lgb
    out = {}
    for mk, tgt in TARGET.items():
        a = tr[tr.position.isin(POS[mk])]
        if mk.startswith("player_pass"):
            # lines are posted for the starter: learn from games where the QB really ran the offense, not mop-up duty
            a = a[(a.e6_attempts.fillna(0) >= 8) & (a.attempts >= 15)]
        b = te[te.position.isin(POS[mk])]
        if not len(b) or len(a) < 500:
            continue
        m = lgb.train(PARAMS, lgb.Dataset(a[cols], a[tgt].clip(lower=0)), ROUNDS)
        for pid, mu in zip(b.player_id, m.predict(b[cols])):
            out[(pid, mk)] = float(mu)
    return out


def predict(stats: pd.DataFrame, games: pd.DataFrame, snaps, future: list[dict]) -> dict:
    s = features(stats, games, snaps, future)
    cols = feature_cols(s)
    tr = s[(~s.future) & (s.career_g >= MIN_CAREER_G)]
    te = s[s.future & (s.career_g >= MIN_CAREER_G)]
    return fit_predict(tr, te, cols) if len(te) else {}


def apply(props: list[dict], mus: dict) -> int:
    n = 0
    for p in props:
        mu = mus.get((p["pid"], p["market"]))
        if mu is None or p["market"] not in NB_SIZE:
            continue
        r = NB_SIZE[p["market"]]
        set_v2(p, mu, nb_sf(math.floor(p["line"]), mu, r), math.sqrt(mu + mu * mu / r))
        n += 1
        if p["role_change"] is None:
            if p["market"] == "player_rush_yds" and p["line"] < LOW_RUSH_LINE:
                # scramble / kneel-down lines: the curve can't model zero or negative yards (backtest: 39% vs 49% implied)
                p["role_change"] = {"why": "lowline", "dir": "down", "z": None, "lo": None, "hi": None}
            elif abs(p["edge"]) >= MAX_GAP:
                # disagreements this large showed no edge in the backtest (49.0% vs 49.5%, n=210): likely news
                p["role_change"] = {"why": "market", "dir": "up" if p["edge"] < 0 else "down", "model": p["p_over"],
                                    "book": p.get("fair_over"), "z": None, "lo": None, "hi": None}
    return n
