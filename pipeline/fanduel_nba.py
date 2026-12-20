#!/usr/bin/env python3
"""
FanDuel NBA projections for the in-browser lineup builder (site/fantasy.html).

    python pipeline/fanduel_nba.py --publish     # -> site/data/fanduel/proj_nba.json
    python pipeline/fanduel_nba.py --check       # held-out accuracy vs season averages

FanDuel NBA scoring: 1/point, 1.2/rebound, 1.5/assist, 3/steal, 3/block, -1/turnover.
Same gradient-boosted approach as model v2 (v2_nba.features: recent and season production, minutes, opponent),
predicting fantasy points directly: an expected score and an 85th-percentile ceiling.
Not included yet: tonight's injury news. A teammate ruled out today raises a player's minutes, and the model
can't see that; the builder pulls projections 30% toward FanDuel's salary, which does reflect it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

import nba
import v2_nba
import v2_nfl
from build import log

OUT = nba.ROOT / "site" / "data" / "fanduel"
PARAMS = dict(learning_rate=0.04, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
ROUNDS = 400
CEIL_Q = 0.85


def raw_box() -> pd.DataFrame:
    return pd.concat([pd.read_csv(nba.download("box", nba.SOURCES["box"]), low_memory=False)] +
                     [pd.read_csv(nba.download(f"box_{y}", f"{nba.SDV}/espn_nba_player_boxscores/player_box_{y}.csv", 24 * 30), low_memory=False)
                      for y in range(nba.SEASON - 3, nba.SEASON)], ignore_index=True)


def table(raw, future=None):
    p = v2_nba.features(raw, future)
    p["fd"] = p.points + 1.2 * p.rebounds + 1.5 * p.assists + 3 * p.stl + 3 * p.blk - p.tov
    p = p.sort_values(["athlete_id", "date"]).reset_index(drop=True)
    g = p.groupby("athlete_id")
    p["e3_fd"] = g.fd.transform(lambda v: v.shift().ewm(halflife=3, min_periods=1).mean())
    p["e10_fd"] = g.fd.transform(lambda v: v.shift().ewm(halflife=10, min_periods=1).mean())
    p["szn_fd"] = p.groupby(["athlete_id", "season"]).fd.transform(lambda v: v.shift().expanding().mean())
    p["max10_fd"] = g.fd.transform(lambda v: v.shift().rolling(10, min_periods=3).max())
    cols = list(dict.fromkeys(v2_nba.feature_cols(p) + ["e3_fd", "e10_fd", "szn_fd", "max10_fd"]))
    return p, cols


def fit(tr, cols):
    import lightgbm as lgb
    return (lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(tr[cols], tr.fd), ROUNDS),
            lgb.train({**PARAMS, "objective": "quantile", "alpha": CEIL_Q}, lgb.Dataset(tr[cols], tr.fd), ROUNDS))


def check():
    p, cols = table(raw_box())
    p = p[p.career_g >= v2_nba.MIN_CAREER_G]
    cut = "2026-11-12"
    tr, te = p[p.date < cut], p[(p.date >= cut) & (p.szn_fd >= 12) & (p.gnum >= 5)]
    m, c = fit(tr, cols)
    mu, ce = m.predict(te[cols]), c.predict(te[cols])
    blend = 0.5 * mu + 0.5 * te.szn_fd
    mae = lambda x: float(np.abs(te.fd - x).mean())
    print(f"held out since {cut}, players averaging 12+ FD points: n={len(te)}")
    print(f"  model MAE {mae(mu):.2f} corr {np.corrcoef(te.fd, mu)[0, 1]:.3f} | season average MAE {mae(te.szn_fd):.2f} corr {np.corrcoef(te.fd, te.szn_fd)[0, 1]:.3f}"
          f" | 50/50 blend MAE {mae(blend):.2f} | beat the ceiling {np.mean(te.fd > ce):.0%} (target 15%) | mean actual {te.fd.mean():.1f} vs model {mu.mean():.1f}")


def publish():
    frames = nba.load_frames()
    box, sched = frames["box"], frames["sched"]
    now = pd.Timestamp.now(tz="UTC")
    up = sched[(~sched.status_type_completed.astype(bool)) & (sched.start > now - pd.Timedelta(minutes=30)) & (sched.start < now + pd.Timedelta(hours=40))].sort_values("start")
    teams = {}
    for r in up.itertuples():
        for t, o, home in ((r.home_abbreviation, r.away_abbreviation, True), (r.away_abbreviation, r.home_abbreviation, False)):
            teams.setdefault(t, {"opp": o, "home": home, "date": r.date, "tip": r.start.isoformat(), "game_id": str(r.id)})
    raw = raw_box()
    cur = box[box.played].sort_values("date")
    last = cur.groupby("athlete_id").agg(name=("athlete_display_name", "last"), team=("team_abbreviation", "last"), d=("date", "last"))
    team_dates = cur.groupby("team_abbreviation").date.apply(lambda s: sorted(s.unique())[-6:][0])       # the team's 6th most recent game
    future = [{"athlete_id": int(a), "team": r.team, "opp": teams[r.team]["opp"], "home": teams[r.team]["home"], "date": teams[r.team]["date"]}
              for a, r in last.iterrows() if r.team in teams and r.d >= team_dates.get(r.team, "")]
    first_date = min((v["date"] for v in teams.values()), default=None)
    p, cols = table(raw[raw.game_date.astype(str) < (first_date or "9999")], future)
    tr = p[(~p.future) & (p.career_g >= v2_nba.MIN_CAREER_G)]
    te = p[p.future & (p.career_g >= v2_nba.MIN_CAREER_G)]
    players = []
    if len(te):
        m, c = fit(tr, cols)
        for aid, mu, ce, mins in zip(te.athlete_id, m.predict(te[cols]), c.predict(te[cols]), te.e3_minutes):
            r = last.loc[aid]
            if mu > 1:
                players.append({"n": v2_nfl._norm(r["name"]), "name": r["name"], "team": r.team, "pid": str(int(aid)),
                                "m": round(float(mu), 2), "c": round(float(max(mu, ce)), 2), "min": None if mins != mins else round(float(mins), 1)})
    out = {"generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), "season": nba.SEASON, "sport": "nba", "teams": teams, "players": players}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "proj_nba.json").write_text(json.dumps(out, separators=(",", ":")))
    log(f"fanduel nba publish: {len(players)} players, {len(teams) // 2} games ({sorted({v['date'] for v in teams.values()})}) -> proj_nba.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    elif a.publish:
        publish()
    else:
        sys.exit("use --publish or --check")
