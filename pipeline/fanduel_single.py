#!/usr/bin/env python3
"""
FanDuel NFL single-game contests: one MVP (1.5x points, 1.5x salary) + five AnyFLEX from one game, $60,000 cap.
Kickers and team defenses are in the pool. Called from fanduel.py when the players list has an "MVP 1.5x Salary"
column. Same projections as the classic builder, plus a simple kicker projection.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd

import fanduel as F
import v2_nfl
from build import SEASON, log

CAP = 60000
SLOTS = ["MVP - 1.5X Points"] + ["AnyFLEX"] * 5
MVP_POS = ("QB", "RB", "WR", "TE")
MVP_OWN_PENALTY = 0.5
MVP_FIELD_NOISE = 0.4      # the public spreads its MVP picks: fit to contest 138131 (Gibbs est. 44% -> 27%, actual 27%)
MAX_OVERLAP = 4
# "Defensive game" builds. A lineup built on average projections never takes a defense: a kicker costs about the
# same and averages 2 points more (8.4 vs 6.2). But in 1,361 games since 2022 (pipeline/research/fd_single_def.py)
# a defense was among the game's six highest scorers 36% of the time, and when a defense has a top-15% game the
# quarterback it faces drops from 16.8 to 11.1 points while its own kicker rises from 8.4 to 10.0 (correlations
# -0.46 and +0.25). So in tournaments every 4th lineup is built for that game script: one team's defense is locked
# in, the opponent's QB and pass catchers are marked down and its own kicker marked up. A defense may share a
# lineup with the QB it faces (one game: both are in most lineups anyway; the 12/20 winner had that pairing).
DEF_BUILD_EVERY = 4
DEF_BUILD_OPP_PASS = 0.8
DEF_BUILD_OWN_K = 1.15
DEF_MAX_EXP = 0.25            # one defense in at most a quarter of the lineups (12/21 NE@KC: the tool chose KC's in 49 of 68;
                              # the top 1% of that contest had any defense in 31%, of the 12/20 one in 38%)


def optimize(pool, flex_score, mvp_score, prev, banned, mvp_banned=(), must=(), strict=True):
    """-> (mvp index, [5 flex indices]) or None."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    n = len(pool)
    sal = np.array([p["salary"] for p in pool], float)
    pos = np.array([p["pos"] for p in pool]); team = np.array([p["team"] for p in pool]); opp = np.array([p["opp"] for p in pool])
    A, lo, hi = [], [], []

    def con(xv, mv, a, b):
        A.append(np.concatenate([xv, mv])); lo.append(a); hi.append(b)
    z = np.zeros(n)
    con(np.ones(n), z, 5, 5)                                   # five flex
    con(z, np.ones(n), 1, 1)                                   # one MVP
    con(sal, 1.5 * sal, 0, CAP)
    for i in range(n):                                         # a player fills one slot at most
        v = np.zeros(n); v[i] = 1
        con(v, v, 0, 1)
    for t in set(team):                                        # both teams represented
        tv = (team == t).astype(float)
        con(tv, tv, 1, 5)
    for lu in prev:
        v = np.zeros(n); v[list(lu)] = 1
        con(v, v, 0, MAX_OVERLAP)
    for i in must:
        v = np.zeros(n); v[i] = 1
        con(v, v, 1, 1)
    # Structures that lost in every single-game export so far (5 contests, 92,000 entries): no quarterback at all, and a
    # WR/TE at MVP without his own quarterback (cashed 12-18% vs 25-28% for the rest; ~0 in the top 1%).
    if strict and (pos == "QB").any():
        qv = (pos == "QB").astype(float)
        con(qv, qv, 1, 6)
        for i in range(n):
            own_qb = (pos == "QB") & (team == team[i])
            if pos[i] in ("WR", "TE") and own_qb.any():
                mv = np.zeros(n); mv[i] = 1
                con(-own_qb.astype(float), mv, -6, 0)
    ub_x = np.ones(n); ub_m = np.array([1.0 if p["pos"] in MVP_POS else 0.0 for p in pool])
    for i in banned:
        ub_x[i] = 0; ub_m[i] = 0
    for i in mvp_banned:
        ub_m[i] = 0
    c = -np.concatenate([np.asarray(flex_score, float), 1.5 * np.asarray(mvp_score, float)])
    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), integrality=np.ones(2 * n), bounds=Bounds(0, np.concatenate([ub_x, ub_m])),
               options={"time_limit": 20})
    if res.x is None:
        return None
    x, m = res.x[:n], res.x[n:]
    return int(np.argmax(m)), [i for i in range(n) if x[i] > 0.5]


def build(args, players):
    stats, snaps, games = F.load()
    F.apply_roster_status(players)
    tg = F.slate_games(players, games)
    if not tg:
        raise SystemExit("fanduel single: couldn't find this game on the schedule (already played?)")
    gm = next(iter(tg.values()))
    log(f"fanduel single-game: {gm.away_team} @ {gm.home_team}, week {int(gm.week)}, {len(players)} players")
    proj, _ = F.project_offense(stats, snaps, games, players, tg)
    mk = F.apply_market(proj, tg)
    dproj = F.project_defense(stats, games, players, tg)
    kick_ids = stats[(stats.season == SEASON) & (stats.position == "K")].sort_values("week").groupby("player_id").player_display_name.last()
    kick_by_name = {v2_nfl._norm(nm): pid for pid, nm in kick_ids.items()}
    cur_k = F.current_kickers(stats)
    kt = f"{gm.gameday} {gm.gametime}"
    pool = []
    for p in players:
        if p["team"] not in tg or p["inj"] in F.OUT_TAGS or (p["inj"] == "Q" and not args.allow_questionable):
            continue
        home = gm.home_team == p["team"]
        imp = float((gm.total_line + (gm.spread_line if home else -gm.spread_line)) / 2)
        if p["pos"] == "DEF":
            m, c = dproj.get(p["team"], (0, 0))
        elif p["pos"] == "K":
            p["pid"] = kick_by_name.get(v2_nfl._norm(p["name"]))
            if p["pid"] not in cur_k:                          # not the kicker in his team's last game
                continue
            m = 0.5 * p["fppg"] + 0.5 * (8.5 * imp / 22) if p["played"] >= 3 else 0.0     # kickers track their team's scoring
            c = m + 4.5
        else:
            m, c, _ = proj.get(p.get("pid"), (0, 0, None))
            if p["pos"] in ("RB", "WR", "TE") and p["played"] >= 4 and m > 0 and p.get("pid") not in mk:
                r = c / m
                m = 0.5 * m + 0.5 * p["fppg"]; c = m * r
        if m < 0.5:
            continue
        pool.append({**p, "proj": round(float(m), 2), "ceil": round(float(c), 2), "implied": round(imp, 1), "kick": kt,
                     "game_id": gm.game_id, "week": int(gm.week), "pid": p.get("pid"), "snap": None})
    best = {}
    for p in pool:                                             # one QB per team: the highest-priced healthy one
        if p["pos"] == "QB":
            k = (p["salary"], p["fppg"] * p["played"])
            if p["team"] not in best or k > best[p["team"]][0]:
                best[p["team"]] = (k, p["id"])
    pool = [p for p in pool if p["pos"] != "QB" or best[p["team"]][1] == p["id"]]
    sk = [p for p in pool if p["pos"] in MVP_POS]
    if len(sk) >= 6:                                           # pull 30% toward the salary trend (see fanduel.py)
        b1, b0 = np.polyfit([p["salary"] for p in sk], [p["proj"] for p in sk], 1)
        for p in sk:
            r = p["ceil"] / p["proj"]
            p["proj"] = round((1 - F.SALARY_WEIGHT) * p["proj"] + F.SALARY_WEIGHT * max(0.0, b0 + b1 * p["salary"]), 2)
            p["ceil"] = round(p["proj"] * r, 2)
    for p in pool:
        p["value"] = round(p["proj"] / p["salary"] * 1000, 2)
    log(f"fanduel single-game: pool {len(pool)}: " + ", ".join(f"{p['name']} {p['proj']}" for p in sorted(pool, key=lambda p: -p["proj"])[:14]))
    n = len(pool)
    rng = np.random.default_rng(args.seed)
    mean = np.array([p["proj"] for p in pool]); ceil = np.array([p["ceil"] for p in pool])
    # ownership: simulate the field (season averages + our projection, lots of noise)
    pub = np.array([(0.5 * p["fppg"] + 0.5 * p["proj"]) if p["played"] >= 4 else p["proj"] for p in pool])
    own, own_mvp, sims = np.zeros(n), np.zeros(n), 0
    for _ in range(F.FIELD_SIMS):
        sc = pub * rng.normal(1.0, F.FIELD_NOISE, n)
        r = optimize(pool, sc, sc * rng.normal(1.0, MVP_FIELD_NOISE, n), [], set(), strict=False)
        if r:
            own[r[1]] += 1; own[r[0]] += 1; own_mvp[r[0]] += 1; sims += 1
    own, own_mvp = own / max(sims, 1), own_mvp / max(sims, 1)
    for p, o, om in zip(pool, own, own_mvp):
        p["own"], p["own_mvp"] = round(100 * float(o), 1), round(100 * float(om), 1)
    log("fanduel single-game: est. MVP ownership: " + ", ".join(f"{p['name']} {p['own_mvp']}%" for p in sorted(pool, key=lambda p: -p["own_mvp"])[:6]))
    lineups, prev, counts, mvp_counts = [], [], np.zeros(n, int), np.zeros(n, int)
    max_exp, max_mvp = max(2, math.ceil(args.n * 0.7)), max(1, math.ceil(args.n * 0.3))
    max_def = max(1, math.ceil(args.n * DEF_MAX_EXP))
    for k in range(args.n):
        if args.mode == "cash":
            fs, ms = mean.copy(), mean.copy()
        else:
            base = 0.5 * mean + 0.5 * ceil
            noise = rng.normal(1.0, 0.07, n) if k else np.ones(n)
            fs = base * (1 - F.OWN_PENALTY * own) * noise
            ms = base * (1 - MVP_OWN_PENALTY * own_mvp) * noise
        banned = {i for i in range(n) if counts[i] >= (max_def if pool[i]["pos"] == "DEF" else max_exp)} if args.n > 1 else set()
        mvp_ban = [i for i in range(n) if mvp_counts[i] >= max_mvp] if args.n > 1 else ()
        r, dteams = None, [p["team"] for p in pool if p["pos"] == "DEF"]
        if args.mode != "cash" and dteams and k % DEF_BUILD_EVERY == DEF_BUILD_EVERY - 1:      # defensive-game build
            tm = dteams[(k // DEF_BUILD_EVERY) % len(dteams)]
            di = next(i for i, p in enumerate(pool) if p["pos"] == "DEF" and p["team"] == tm)
            adj = np.array([DEF_BUILD_OPP_PASS if (p["opp"] == tm and p["pos"] in ("QB", "WR", "TE")) else DEF_BUILD_OWN_K if (p["team"] == tm and p["pos"] == "K") else 1.0 for p in pool])
            r = optimize(pool, fs * adj, ms * adj, prev, banned - {di}, mvp_ban, must=[di]) if counts[di] < max_def else None
        if r is None:
            r = optimize(pool, fs, ms, prev, banned, mvp_ban)
        if r is None:
            log(f"fanduel single-game: lineup {k + 1} infeasible with these limits; stopping"); break
        mi, fl = r
        prev.append([mi] + fl); counts[[mi] + fl] += 1; mvp_counts[mi] += 1
        order = [mi] + sorted(fl, key=lambda i: -pool[i]["salary"])
        keys = ("id", "name", "pos", "fd_team", "team", "opp", "salary", "proj", "ceil", "inj", "kick", "pid", "game_id", "week")
        lineups.append({"players": [{**{f: pool[i][f] for f in keys}, "own": pool[i]["own_mvp"] if j == 0 else pool[i]["own"], "slot": SLOTS[j],
                                     **({"salary": int(1.5 * pool[i]["salary"]), "proj": round(1.5 * pool[i]["proj"], 2)} if j == 0 else {})}
                                    for j, i in enumerate(order)],
                        "salary": int(1.5 * pool[mi]["salary"] + sum(pool[i]["salary"] for i in fl)),
                        "proj": round(float(1.5 * mean[mi] + mean[fl].sum()), 1), "ceil": round(float(1.5 * ceil[mi] + ceil[fl].sum()), 1),
                        "own": round(100 * float(own[fl].sum() + own[mi])),
                        "stack": f"MVP {pool[mi]['name']} (est. {pool[mi]['own_mvp']:.0f}% of the field has him at MVP)"})
    exposure = sorted(({"name": pool[i]["name"], "pos": pool[i]["pos"], "team": pool[i]["fd_team"], "n": int(counts[i])} for i in range(n) if counts[i]), key=lambda x: -x["n"])
    payload = {"sport": "nfl", "site": "fanduel", "slate": F.slate_id(args.players), "format": "single",
               "label": f"{gm.away_team} @ {gm.home_team} single game · {gm.gameday}", "mode": args.mode, "cap": CAP,
               "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), "games": [f"{gm.home_team} vs {gm.away_team}"],
               "lineups": lineups, "exposure": exposure, "field_own": round(100 * float((own ** 2).sum())),
               "pool": sorted(({f: p.get(f) for f in ("id", "name", "pos", "fd_team", "team", "opp", "salary", "proj", "ceil", "value", "implied", "inj", "snap", "fppg",
                                                       "pid", "game_id", "week", "own", "own_mvp")} for p in pool), key=lambda p: -p["proj"])}
    F.save_slate(payload, SLOTS)
    for i, lu in enumerate(lineups, 1):
        log(f"#{i} ${lu['salary']} proj {lu['proj']} own {lu['own']}% | " + ", ".join(f"{'MVP ' if j == 0 else ''}{p['name']}" for j, p in enumerate(lu["players"])))
    log(f"fanduel single-game: wrote {len(lineups)} lineups for slate {payload['slate']}")
