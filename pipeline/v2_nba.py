#!/usr/bin/env python3
"""
NBA model v2: gradient-boosted projections (LightGBM) trained on 3+ seasons of box scores.

Why: in a walk-forward test against 13,618 saved real lines (docs/HANDOFF.md, 12/18) this model beat the books at
OPENING prices (gap >= 6 pts: 53.7% vs 49.9% implied, +2.0% ROI; >= 10 pts: +3.8%) and the line later moved toward
its side 65% of the time. The old weighted-average model (v1) did neither. At closing prices it still loses ~1-2%.

Every feature uses games BEFORE the one being predicted. Tonight's players get a placeholder row (no stats) so the
same feature code produces their inputs. P(over) comes from a negative binomial around the predicted mean, which
handles the lopsided shape of these stats.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TARGET = {"player_points": "points", "player_rebounds": "rebounds", "player_assists": "assists",
          "player_threes": "threes", "player_points_rebounds_assists": "pra"}
# negative-binomial size per market, fit on a time-held-out slice (research run 12/18): Var = mu + mu^2 / r
NB_SIZE = {"player_points": 5.9, "player_rebounds": 10.1, "player_assists": 10.4, "player_threes": 8.5,
           "player_points_rebounds_assists": 8.7}
STATS = ["minutes", "points", "rebounds", "assists", "threes", "fga", "fg3a", "fta", "tov", "stl", "blk", "oreb"]
REN = {"three_point_field_goals_made": "threes", "three_point_field_goals_attempted": "fg3a", "field_goals_attempted": "fga",
       "free_throws_attempted": "fta", "turnovers": "tov", "steals": "stl", "blocks": "blk", "offensive_rebounds": "oreb"}
PARAMS = dict(objective="poisson", learning_rate=0.04, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
ROUNDS = 450
MIN_CAREER_G = 3


def nb_sf(k: int, mu: float, r: float) -> float:
    """P(X > k) for a negative binomial with mean mu and size r."""
    if mu <= 0:
        return 0.0
    p = r / (r + mu)
    lp, lq = math.log(p), math.log1p(-p)
    cdf = sum(math.exp(math.lgamma(i + r) - math.lgamma(r) - math.lgamma(i + 1) + r * lp + i * lq) for i in range(0, k + 1))
    return min(1.0, max(0.0, 1 - cdf))


def features(raw: pd.DataFrame, future: list[dict] | None = None) -> pd.DataFrame:
    """raw: ESPN player box rows (several seasons). future: [{athlete_id, team, opp, home, date}] to predict."""
    b = raw[raw.season_type == 2].copy()
    b["date"] = pd.to_datetime(b.game_date)
    b["played"] = (~b.did_not_play.astype(bool)) & (b.minutes.fillna(0) > 0)
    b = b.rename(columns=REN)
    b["grp"] = b.athlete_position_abbreviation.fillna("F").str[0].map(lambda x: x if x in "GFC" else "F")
    b["home"] = (b.home_away == "home").astype(int)
    b["starter"] = b.starter.astype(bool).astype(int)
    b["team"], b["opp"] = b.team_abbreviation, b.opponent_team_abbreviation
    keep = ["game_id", "season", "date", "athlete_id", "team", "opp", "home", "grp", "starter"] + STATS
    p = b.loc[b.played, keep].copy()
    p["future"] = False
    if future:
        last_grp = p.sort_values("date").groupby("athlete_id").grp.last()
        season = int(p.season.max())
        rows = []
        for f in future:
            a, h = sorted([f["team"], f["opp"]])
            rows.append({"game_id": f"F_{f['date']}_{a}_{h}", "season": season, "date": pd.Timestamp(f["date"]),
                         "athlete_id": int(f["athlete_id"]), "team": f["team"], "opp": f["opp"], "home": int(bool(f["home"])),
                         "grp": last_grp.get(int(f["athlete_id"]), "F"), "starter": 0, "future": True})
        p = pd.concat([p, pd.DataFrame(rows).drop_duplicates(["athlete_id", "game_id"])], ignore_index=True)
    for c in STATS:
        p[c] = p[c].fillna(0).astype(float)
    p["pra"] = p.points + p.rebounds + p.assists
    p["game_id"] = p.game_id.astype(str)
    p = p.sort_values(["athlete_id", "date"]).reset_index(drop=True)

    # team-game table: pace and totals; what each defense allows, overall and by position group
    tg = p.groupby(["game_id", "team", "opp", "season", "date"], as_index=False).agg(
        t_pts=("points", "sum"), t_reb=("rebounds", "sum"), t_ast=("assists", "sum"), t_3=("threes", "sum"),
        t_fga=("fga", "sum"), t_fta=("fta", "sum"), t_tov=("tov", "sum"), t_oreb=("oreb", "sum"))
    tg["poss"] = tg.t_fga + 0.44 * tg.t_fta + tg.t_tov - tg.t_oreb
    ew = lambda s: s.shift().ewm(halflife=8, min_periods=1).mean()
    tg = tg.sort_values(["team", "date"])
    g = tg.groupby(["team", "season"])
    cols = ["poss", "t_pts", "t_reb", "t_ast", "t_3"]
    for c in cols:
        tg[f"own_{c}"] = g[c].transform(ew)
    d = tg.rename(columns={"team": "off", "opp": "def"}).sort_values(["def", "date"])
    gd = d.groupby(["def", "season"])
    for c in cols:
        d[f"allow_{c}"] = gd[c].transform(ew)
    allow = d[["game_id", "def"] + [f"allow_{c}" for c in cols]].rename(columns={"def": "opp"})
    pg = p.groupby(["game_id", "opp", "season", "date", "grp"], as_index=False)[["points", "rebounds", "assists", "threes"]].sum()
    pg = pg.sort_values(["opp", "grp", "date"])
    gg = pg.groupby(["opp", "season", "grp"])
    for c in ["points", "rebounds", "assists", "threes"]:
        pg[f"allowgrp_{c}"] = gg[c].transform(ew)
    allowg = pg[["game_id", "opp", "grp"] + [f"allowgrp_{c}" for c in ["points", "rebounds", "assists", "threes"]]]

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
    p = p.merge(tg[["game_id", "team"] + [f"own_{c}" for c in cols]], on=["game_id", "team"], how="left")
    p = p.merge(allow, on=["game_id", "opp"], how="left").merge(allowg, on=["game_id", "opp", "grp"], how="left")
    p["grp_code"] = p.grp.map({"G": 0, "F": 1, "C": 2})
    return p


def feature_cols(p: pd.DataFrame) -> list[str]:
    return [c for c in p.columns if c.startswith(("e3_", "e10_", "last_", "szn_", "sd10_", "pm3_", "pm10_", "own_", "allow_", "allowgrp_"))
            or c in ("rest", "gnum", "home", "min_trend", "career_g", "grp_code")]


def predict(raw: pd.DataFrame, future: list[dict]) -> dict:
    """-> {(athlete_id str, market): mean}. Trains on every completed game in `raw`, predicts the future rows."""
    import lightgbm as lgb
    p = features(raw, future)
    cols = feature_cols(p)
    tr = p[(~p.future) & (p.career_g >= MIN_CAREER_G)]
    te = p[p.future & (p.career_g >= MIN_CAREER_G)]
    out = {}
    if not len(te):
        return out
    for mk, tgt in TARGET.items():
        m = lgb.train(PARAMS, lgb.Dataset(tr[cols], tr[tgt]), ROUNDS)
        for aid, mu in zip(te.athlete_id, m.predict(te[cols])):
            out[(str(int(aid)), mk)] = float(mu)
    return out


def apply(props: list[dict], mus: dict, id_of=lambda p: str(p["pid"])) -> int:
    """Swap v2 numbers into the board's props (5 stat markets). Keeps v1 values as *_v1 for comparison."""
    n = 0
    for p in props:
        mu = mus.get((id_of(p), p["market"]))
        if mu is None or p["market"] not in NB_SIZE:
            continue
        r = NB_SIZE[p["market"]]
        set_v2(p, mu, nb_sf(math.floor(p["line"]), mu, r), math.sqrt(mu + mu * mu / r))
        n += 1
    return n


def set_v2(p: dict, mu: float, p_over: float, sd: float) -> None:
    dec = lambda a: (a / 100 if a > 0 else 100 / -a)
    p["proj_v1"], p["p_over_v1"] = p.get("proj"), p.get("p_over")
    fair = p.get("fair_over")
    p["proj"], p["sd"], p["p_over"] = round(mu, 1), round(sd, 1), round(p_over, 3)
    # the lean is the probability gap vs the books' no-vig odds: 3 / 6 / 10 points = slight / model / big lean
    gap = (p_over - fair) if fair is not None else 0.0
    p["edge"], p["edge_sd"], p["mv"] = round(gap, 3), round(gap / 0.10, 2), 2
    p["ev_over"] = round(p_over * dec(p["over"]) - (1 - p_over), 3) if p.get("over") is not None else None
    p["ev_under"] = round((1 - p_over) * dec(p["under"]) - p_over, 3) if p.get("under") is not None else None
    if (p.get("role_change") or {}).get("why") == "market":
        p["role_change"] = None      # v2's big disagreements were its best bets in testing; don't demote them
