#!/usr/bin/env python3
"""
FanDuel NFL lineup builder (full-roster classic: QB, RB, RB, WR, WR, WR, TE, FLEX, DEF; $60,000 cap).

    python pipeline/fanduel.py --players <FanDuel players-list.csv> [--n 10] [--mode gpp|cash]

1. Projects FanDuel points for every player on the slate with gradient-boosted models trained on 5+ seasons of
   nflverse stats (same leak-free features as model v2: recent usage, snap/target/carry share, opponent, and the
   game's spread and total). Two numbers per player: the expected score and a ceiling (85th percentile).
2. Builds lineups with an exact optimizer (mixed-integer program). Tournament (gpp) lineups maximise a mix of
   expected score and ceiling, stack the QB with at least one of his pass catchers, and are kept different from
   each other (overlap and exposure limits). Cash lineups just maximise the expected score.
3. Writes site/data/fanduel/<slate>.json (shown on site/fantasy.html) and an upload CSV for FanDuel.

FanDuel scoring: 0.04/pass yd, 4/pass TD, -1/INT, 0.1/rush or rec yd, 6/TD, 0.5/reception, -2/fumble lost,
2/two-point conversion. Defense: 1/sack, 2/INT, 2/fumble recovery, 6/TD, 2/safety, 2/blocked kick, plus points allowed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import build
import v2_nfl
from build import NFLVERSE, SEASON, download, log

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data" / "fanduel"
CAP = 60000
TEAM_FIX = {"JAC": "JAX", "LAR": "LA"}            # FanDuel -> nflverse
SLOTS = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DEF"]
OUT_TAGS = {"O", "IR", "D", "NA"}
MAX_PER_TEAM = 4
PARAMS = dict(learning_rate=0.04, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=7)
ROUNDS = 350
CEIL_Q = 0.85
SALARY_WEIGHT = 0.3
FIELD_SIMS = 400          # simulated public lineups for the ownership estimate
FIELD_NOISE = 0.30
# How hard tournament lineups lean away from popular players. In the 12/20 $900K contest (71,428 entries) the top 1%
# of lineups were MORE popular than the field (total ownership 207% vs 175%; 0.6 players under 5% owned vs 1.5), and
# re-running that slate through this tool scored: penalty 0.35 + cap -> 21st percentile on average, 0.35 -> 25th,
# 0.15 -> 36th, none -> 43rd. One slate where the popular players hit, so a light lean is kept, not a fade.
OWN_PENALTY = 0.10        # tournament score is cut by this x ownership (a 30%-owned player loses 3%)
OWN_CAP_FRAC = None       # optional cap on a lineup's total ownership as a share of the field's average (0.75 = strongly contrarian)


def fd_points(s: pd.DataFrame) -> pd.Series:
    z = lambda c: s[c].fillna(0) if c in s else 0
    return (0.04 * z("passing_yards") + 4 * z("passing_tds") - z("passing_interceptions")
            + 0.1 * z("rushing_yards") + 6 * z("rushing_tds") + 0.1 * z("receiving_yards") + 6 * z("receiving_tds")
            + 0.5 * z("receptions") - 2 * (z("sack_fumbles_lost") + z("rushing_fumbles_lost") + z("receiving_fumbles_lost"))
            + 2 * (z("passing_2pt_conversions") + z("rushing_2pt_conversions") + z("receiving_2pt_conversions"))
            + 6 * z("special_teams_tds"))


def pa_points(pa: float) -> float:
    return 10 if pa == 0 else 7 if pa <= 6 else 4 if pa <= 13 else 1 if pa <= 20 else 0 if pa <= 27 else -1 if pa <= 34 else -4


def load():
    yrs = range(SEASON - 5, SEASON + 1)
    stats = pd.concat([pd.read_csv(download(f"stats_{y}" if y != SEASON else "stats", f"{NFLVERSE}/stats_player/stats_player_week_{y}.csv",
                                            24 * 30 if y != SEASON else 6), low_memory=False) for y in yrs], ignore_index=True)
    snaps = pd.concat([pd.read_csv(download(f"snaps_{y}" if y != SEASON else "snaps", f"{NFLVERSE}/snap_counts/snap_counts_{y}.csv",
                                            24 * 30 if y != SEASON else 6), low_memory=False) for y in yrs], ignore_index=True)
    games = pd.read_csv(download("games", build.SOURCES["games"]), low_memory=False)
    return stats, snaps, games


def read_players(path: Path) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        team = TEAM_FIX.get(r["Team"], r["Team"])
        opp = TEAM_FIX.get(r["Opponent"], r["Opponent"])
        rows.append({"id": r["Id"], "pos": "DEF" if r["Position"] == "D" else r["Position"], "name": r["Nickname"], "team": team, "opp": opp,
                     "fd_team": r["Team"], "salary": int(r["Salary"]), "fppg": float(r["FPPG"] or 0), "played": int(r["Played"] or 0),
                     "inj": r.get("Injury Indicator") or "", "inj_note": r.get("Injury Details") or "", "single": "MVP 1.5x Salary" in r})
    return rows


def apply_roster_status(players: list[dict]) -> list[str]:
    """FanDuel's file only tags injuries it knows about. A player on the practice squad, on a reserve list, cut, or
    made inactive can still appear untagged at the minimum salary. Check every player against the NFL's weekly
    roster and treat anyone who isn't on the active roster as unavailable (tag NA). Returns who was caught."""
    try:
        ros = pd.read_csv(download("rosters", build.SOURCES["rosters"], 1), low_memory=False)
    except Exception as e:
        log(f"fanduel: roster check unavailable ({e})")
        return []
    ros = ros[ros.full_name.notna()].sort_values("week")
    latest = ros.groupby("team").week.max()
    last = ros.groupby(["full_name", "team"]).last().reset_index()
    status = {}
    for r in last.itertuples():
        st = r.status if r.week >= latest.get(r.team, 0) else "OFF"       # not on his team's latest roster at all
        status[(v2_nfl._norm(r.full_name), r.team, r.position)] = st
    caught = []
    for p in players:
        if p["pos"] in ("DEF",) or p["inj"] in OUT_TAGS:
            continue
        st = status.get((v2_nfl._norm(p["name"]), p["team"], p["pos"]))
        if st is not None and st != "ACT":
            p["inj"], p["inj_note"] = "NA", {"DEV": "practice squad", "RES": "reserve list", "INA": "inactive", "CUT": "released", "OFF": "not on the roster"}.get(st, st)
            caught.append(f"{p['name']} ({p['pos']} {p['team']} ${p['salary']}: {p['inj_note']})")
    if caught:
        log(f"fanduel: not on the active roster, excluded although FanDuel doesn't tag them: {caught[:40]}")
    return caught


def slate_games(players, games):
    """Map each slate team to its nflverse game row (the next unplayed game between the two teams)."""
    g = games[(games.season == SEASON) & games.home_score.isna()]
    out = {}
    for p in players:
        if p["team"] in out:
            continue
        m = g[((g.home_team == p["team"]) & (g.away_team == p["opp"])) | ((g.home_team == p["opp"]) & (g.away_team == p["team"]))]
        if len(m):
            out[p["team"]] = m.sort_values("week").iloc[0]
    return out


def absences(s: pd.DataFrame) -> pd.DataFrame:
    """Usage left behind by teammates who aren't playing, per team-game. A teammate counts if he handled 5%+ of the
    team's carries or targets lately and played in one of the team's last 2 games. miss_car / miss_tgt = their share
    of carries / targets; miss_pos = the same for players at this row's own position (the backup who inherits the
    job). In training these come from who actually sat; for this week, players tagged out are simply not in the
    rows to predict. This is how a $4,700 backup gets projected as the starter when the starter is ruled out."""
    s = s.sort_values(["team", "season", "key", "game_id"]).reset_index(drop=True)
    mc, mt, mp = np.zeros(len(s)), np.zeros(len(s)), np.zeros(len(s))
    for (team, season), tgm in s.groupby(["team", "season"], sort=False):
        st, idx = {}, 0
        for gid, rows in tgm.groupby("game_id", sort=False):
            playing = set(rows.player_id)
            out = [v for k, v in st.items() if idx - v[0] <= 2 and (v[1] + v[2]) >= 0.05 and k not in playing]
            c_, t_ = sum(v[1] for v in out), sum(v[2] for v in out)
            by_pos = {}
            for v in out:
                by_pos[v[3]] = by_pos.get(v[3], 0.0) + v[1] + v[2]
            for i, pos in zip(rows.index, rows.position):
                mc[i], mt[i], mp[i] = c_, t_, by_pos.get(pos, 0.0)
            for a, ec, et, pos, fut in zip(rows.player_id, rows.e2_carry_share, rows.e2_target_share, rows.position, rows.future):
                if not fut:
                    st[a] = [idx, 0.0 if ec != ec else ec, 0.0 if et != et else et, pos]
            idx += 1
    s["miss_car"], s["miss_tgt"], s["miss_pos"] = mc, mt, mp
    return s


def project_offense(stats, snaps, games, players, tg, with_absences=True):
    import lightgbm as lgb
    st = stats.copy()
    st["fd"] = fd_points(st)
    off = st[st.position.isin(["QB", "RB", "WR", "TE"])]
    # match FanDuel names to nflverse ids: name + position, preferring this season's team
    cur = off[off.season == SEASON].sort_values("week").groupby("player_id").agg(name=("player_display_name", "last"), pos=("position", "last"), team=("team", "last"))
    allp = off.sort_values(["season", "week"]).groupby("player_id").agg(name=("player_display_name", "last"), pos=("position", "last"), team=("team", "last"))
    idx = {}
    for src in (allp, cur):                       # current season overrides older rows
        for pid, r in src.iterrows():
            idx.setdefault((v2_nfl._norm(r["name"]), r["pos"]), {})[pid] = r["team"]
    future, unmatched = [], []
    for p in players:
        if p["pos"] == "DEF" or p["team"] not in tg:
            continue
        c = idx.get((v2_nfl._norm(p["name"]), p["pos"])) or {}
        pid = next((k for k, t in c.items() if t == p["team"]), None) or (next(iter(c)) if len(c) == 1 else None)
        if pid is None:
            if p["salary"] >= 5000 and p["inj"] not in OUT_TAGS:
                unmatched.append(f"{p['name']} ({p['pos']} {p['team']} ${p['salary']})")
            continue
        p["pid"] = pid
        if p["inj"] in OUT_TAGS:
            continue                      # ruled out: not projected, and his usage counts as missing for teammates
        gm = tg[p["team"]]
        future.append({"player_id": pid, "name": p["name"], "position": p["pos"], "team": p["team"], "opp": p["opp"],
                       "season": SEASON, "week": int(gm.week), "game_id": gm.game_id})
    if unmatched:
        log(f"fanduel: no stats match (rookies with no games / name mismatch), left out: {[u for u in unmatched if " QB " not in u][:25]} + {sum(" QB " in u for u in unmatched)} backup QBs")
    s = v2_nfl.features(st, games, snaps, future)
    s = s.merge(st[["player_id", "game_id", "fd"]].drop_duplicates(["player_id", "game_id"]), on=["player_id", "game_id"], how="left")
    s = s.sort_values(["player_id", "key"]).reset_index(drop=True)
    gp = s.groupby("player_id")
    s["e2_fd"] = gp.fd.transform(lambda v: v.shift().ewm(halflife=2, min_periods=1).mean())
    s["e6_fd"] = gp.fd.transform(lambda v: v.shift().ewm(halflife=6, min_periods=1).mean())
    s["szn_fd"] = s.groupby(["player_id", "season"]).fd.transform(lambda v: v.shift().expanding().mean())
    s["max8_fd"] = gp.fd.transform(lambda v: v.shift().rolling(8, min_periods=2).max())
    cols = list(dict.fromkeys(v2_nfl.feature_cols(s) + ["e2_fd", "e6_fd", "szn_fd", "max8_fd"]))
    if with_absences:
        s = absences(s)
        cols += ["miss_car", "miss_tgt", "miss_pos"]
    tr = s[(~s.future) & (s.career_g >= v2_nfl.MIN_CAREER_G) & s.fd.notna()]
    te = s[s.future]
    proj = {}
    for pos in ("QB", "RB", "WR", "TE"):
        a, b = tr[tr.position == pos], te[te.position == pos]
        if pos == "QB":
            a = a[(a.e6_attempts.fillna(0) >= 8) & (a.attempts >= 15)]        # starters' games (see v2_nfl)
        if not len(b):
            continue
        mean = lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(a[cols], a.fd), ROUNDS).predict(b[cols])
        ceil = lgb.train({**PARAMS, "objective": "quantile", "alpha": CEIL_Q}, lgb.Dataset(a[cols], a.fd), ROUNDS).predict(b[cols])
        for pid, m, c, g_, snap, e6 in zip(b.player_id, mean, ceil, b.career_g, b.e2_snap_pct, b.e6_attempts):
            ok = g_ >= v2_nfl.MIN_CAREER_G and not (pos == "QB" and (e6 if e6 == e6 else 0) < 8)   # backup QBs: no projection
            proj[pid] = (max(0.0, float(m)), max(float(m), float(c)), None if snap != snap else float(snap)) if ok else (0.0, 0.0, None)
    return proj, (s, cols)


# Sportsbook prop lines -> FanDuel points. On weeks 9-15 (1,323 player-games, pipeline/research/fd_market_nfl.py) a
# score built from the week's lines missed by 4.58 points on average vs 4.75 for our model and 4.91 for season
# averages (RB 4.70 vs 5.12), and adding the model on top of the lines gained nothing except at QB. The books
# have already read the injury report and the depth chart, which is exactly what the model can't see.
MARKET_W = {"player_pass_yds": 0.04, "player_pass_tds": 4, "player_rush_yds": 0.1, "player_reception_yds": 0.1, "player_receptions": 0.5}
MARKET_CORE = {"QB": "player_pass_yds", "RB": "player_rush_yds", "WR": "player_reception_yds", "TE": "player_reception_yds"}
MARKET_FIT = {"QB": (3.49, 0.81), "RB": (0.25, 1.16), "WR": (1.66, 0.98), "TE": (1.73, 0.75)}     # actual = a + b * line score
MARKET_QB_MODEL = 0.5         # QBs: lines carry no rushing, and the model was as good as the lines -> average the two


BOARD_FILE = ROOT / "site" / "data" / "props.json"      # research can point this at a history snapshot


def gpp_shape(k: int) -> tuple[int, bool]:
    """Tournament lineup k -> (pass catchers stacked with the QB, bring-back from the opponent?)."""
    return (2 if k % 2 else 1), (k % 3 == 2)


def market_scores(game_ids) -> dict:
    """{player_id: FanDuel points implied by the current board's prop lines} for players in these games who have
    their position's core line (QB pass yards, RB rush yards, WR/TE receiving yards)."""
    try:
        board = json.loads(BOARD_FILE.read_text())
    except Exception:
        return {}
    if board.get("mode", "live") not in ("live", "cached"):
        return {}
    rows = {}
    for q in board.get("props", []):
        if q.get("game") not in game_ids:
            continue
        r = rows.setdefault(q["pid"], {"pos": q.get("pos")})
        if q["market"] in MARKET_W and q.get("line") is not None:
            r[q["market"]] = q["line"]
        elif q["market"] == "player_anytime_td" and q.get("over"):
            o = q["over"]
            r["td"] = -math.log(1 - min(0.9, (100 / (o + 100) if o > 0 else -o / (-o + 100)) * 0.88))     # one-sided price: strip ~12% vig
    out = {}
    for pid, r in rows.items():
        if r["pos"] in MARKET_FIT and MARKET_CORE[r["pos"]] in r:
            a, b = MARKET_FIT[r["pos"]]
            out[pid] = (max(0.0, a + b * (sum(w * r[k] for k, w in MARKET_W.items() if k in r) + 6 * r.get("td", 0.0))), r["pos"])
    return out


def players_with_lines(game_ids) -> dict:
    """Names of players the board has any prop line for in these games, and when those lines were pulled. The
    lineup builder leaves out a player with no lines while cheaper teammates at his position have them: on four
    slates (pipeline/research/fd_no_lines.py) 8 such players averaged 1.9 points against a 10.7 season average."""
    try:
        board = json.loads(BOARD_FILE.read_text())
    except Exception:
        return {}
    if board.get("mode", "live") not in ("live", "cached"):
        return {}
    names = sorted({q["player"] for q in board.get("props", []) if q.get("game") in game_ids and (q.get("line") is not None or q.get("over"))})
    return {"ln": names, "ln_at": board.get("lines_fetched") or board.get("generated")} if names else {}


def apply_market(proj: dict, tg: dict) -> set:
    """Replace the model's projection with the prop-line projection wherever lines exist (QBs: average the two).
    The ceiling keeps the model's ceiling-to-mean ratio. Returns the player ids that now run on lines."""
    mk = market_scores({g.game_id for g in tg.values()})
    used = set()
    for pid, (ms, pos) in mk.items():
        m, c, snap = proj.get(pid, (0.0, 0.0, None))
        ratio = min(1.8, c / m) if m > 1 else 1.6
        new = MARKET_QB_MODEL * m + (1 - MARKET_QB_MODEL) * ms if (pos == "QB" and m > 0) else ms
        proj[pid] = (new, new * ratio, snap)
        used.add(pid)
    log(f"fanduel: {len(used)} players projected from sportsbook prop lines" if used else "fanduel: no live prop lines for these games; model projections only")
    return used


def project_defense(stats, games, players, tg):
    """Team defense: FanDuel points from sacks/turnovers/TDs + points allowed, explained by the opponent's implied
    points and both teams' recent defensive scoring. Small linear model."""
    d = stats.groupby(["season", "week", "game_id", "team"], as_index=False).agg(
        sacks=("def_sacks", "sum"), ints=("def_interceptions", "sum"), fr=("fumble_recovery_opp", "sum"), tds=("def_tds", "sum"),
        saf=("def_safeties", "sum"), st=("special_teams_tds", "sum"),
        blk=("def_punt_blocks", "sum"), blk2=("def_fg_blocks", "sum"), blk3=("def_pat_blocks", "sum"))
    g = games[["game_id", "home_team", "away_team", "home_score", "away_score", "spread_line", "total_line"]]
    d = d.merge(g, on="game_id", how="inner")
    home = d.team == d.home_team
    d["opp"] = np.where(home, d.away_team, d.home_team)
    d["pa"] = np.where(home, d.away_score, d.home_score)
    sp = np.where(home, d.spread_line, -d.spread_line)
    d["opp_implied"] = (d.total_line - sp) / 2
    d["fd"] = d.sacks + 2 * d.ints + 2 * d.fr + 6 * (d.tds + d.st) + 2 * d.saf + 2 * (d.blk + d.blk2 + d.blk3) + d.pa.map(pa_points)
    d["key"] = d.season * 100 + d.week
    d = d.dropna(subset=["pa", "opp_implied"]).sort_values("key")
    ew = lambda v: v.shift().ewm(halflife=5, min_periods=1).mean()
    d["own"] = d.groupby("team").fd.transform(ew)
    d["opp_gives"] = d.groupby("opp").fd.transform(ew)          # how many points defenses score against this offense
    t = d.dropna(subset=["own", "opp_gives"])
    X = np.c_[np.ones(len(t)), t.opp_implied, t.own, t.opp_gives]
    beta, *_ = np.linalg.lstsq(X, t.fd.values, rcond=None)
    sd = float(np.std(t.fd.values - X @ beta))
    last_own = d.groupby("team").fd.apply(lambda v: v.ewm(halflife=5, min_periods=1).mean().iloc[-1])
    last_gives = d.groupby("opp").fd.apply(lambda v: v.ewm(halflife=5, min_periods=1).mean().iloc[-1])
    out = {}
    for p in players:
        if p["pos"] != "DEF" or p["team"] not in tg:
            continue
        gm = tg[p["team"]]
        is_home = gm.home_team == p["team"]
        if pd.isna(gm.total_line) or pd.isna(gm.spread_line):
            continue
        opp_imp = (gm.total_line - (gm.spread_line if is_home else -gm.spread_line)) / 2
        m = float(beta @ np.array([1, opp_imp, last_own.get(p["team"], t.fd.mean()), last_gives.get(p["opp"], t.fd.mean())]))
        out[p["team"]] = (max(0.0, m), max(0.0, m) + 1.04 * sd)      # 85th percentile of a normal
    log(f"fanduel: defense model beta={np.round(beta, 3).tolist()} resid sd={sd:.1f}")
    return out


def estimate_ownership(pool, rng, n=FIELD_SIMS):
    """No site publishes ownership before lock, so simulate the field: build `n` lineups the way the public does
    (season averages and our projection, a bump for high-scoring games, lots of noise, usually a QB stack) and
    count how often each player shows up. An estimate, not data."""
    # players projected from prop lines: the public sees the same role the books do (a backup starting at $4,700 is
    # the most popular player on the slate, not a 3-point afterthought), so no season-average blend for them
    pub = np.array([(0.5 * p["fppg"] + 0.5 * p["proj"]) if (p["played"] >= 4 and not p.get("mk")) else p["proj"] for p in pool])
    pub = pub * np.array([1 + 0.15 * (p["implied"] - 22) / 10 if p["pos"] != "DEF" else 1.0 for p in pool])
    counts = np.zeros(len(pool))
    done = 0
    for k in range(n):
        idx = optimize(pool, pub * rng.normal(1.0, FIELD_NOISE, len(pool)), [], set(), stack=1 if k % 5 < 3 else 0, te_flex=True)
        if idx:
            counts[idx] += 1; done += 1
    return counts / max(done, 1)


def optimize(pool, score, prev, banned, stack=1, bring_back=False, max_overlap=6, te_flex=False, own=None, own_cap=None):
    """One lineup maximising `score` (array aligned with pool). Returns indices or None."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    n = len(pool)
    pos = np.array([p["pos"] for p in pool])
    team = np.array([p["team"] for p in pool])
    opp = np.array([p["opp"] for p in pool])
    A, lo, hi = [], [], []

    def con(vec, a, b):
        A.append(vec); lo.append(a); hi.append(b)
    con(np.array([p["salary"] for p in pool], float), 0, CAP)
    for ps, a, b in (("QB", 1, 1), ("RB", 2, 3), ("WR", 3, 4), ("TE", 1, 2 if te_flex else 1), ("DEF", 1, 1)):
        con((pos == ps).astype(float), a, b)
    con(np.ones(n), 9, 9)
    if own is not None and own_cap is not None:
        con(np.asarray(own, float), 0, own_cap)                                    # total estimated ownership of the lineup
    for t in set(team):
        con((team == t).astype(float), 0, MAX_PER_TEAM)
        qb = ((team == t) & (pos == "QB")).astype(float)
        if qb.sum():
            catchers = ((team == t) & np.isin(pos, ["WR", "TE"])).astype(float)
            con(catchers - stack * qb, 0, np.inf)                                   # QB needs `stack` of his pass catchers
            if bring_back:
                con(((opp == t) & np.isin(pos, ["WR", "TE", "RB"])).astype(float) - qb, 0, np.inf)   # and one opponent
        dst = ((team == t) & (pos == "DEF")).astype(float)
        if dst.sum():                                                               # no QB or RB facing your own defense
            con(dst + ((opp == t) & np.isin(pos, ["QB", "RB"])).astype(float) / 3, 0, 1.0)
    for lu in prev:
        v = np.zeros(n); v[list(lu)] = 1
        con(v, 0, max_overlap)
    ub = np.ones(n); ub[list(banned)] = 0
    res = milp(-np.asarray(score, float), constraints=LinearConstraint(np.array(A), lo, hi), integrality=np.ones(n), bounds=Bounds(0, ub),
               options={"time_limit": 30})
    if res.x is None:
        return None
    return [i for i in range(n) if res.x[i] > 0.5]


def arrange(pool, idx, kick):
    """Fill FanDuel's slots. FLEX gets the latest-starting RB/WR/TE (keeps late-swap options open)."""
    by = {ps: sorted([i for i in idx if pool[i]["pos"] == ps], key=lambda i: -pool[i]["salary"]) for ps in ("QB", "RB", "WR", "TE", "DEF")}
    need = {"RB": 2, "WR": 3, "TE": 1}
    extra = next(ps for ps in need if len(by[ps]) > need[ps])
    cand = by[extra]
    flex = max(cand, key=lambda i: (kick.get(pool[i]["team"], ""), -pool[i]["salary"]))
    by[extra] = [i for i in cand if i != flex]
    return by["QB"] + by["RB"] + by["WR"] + by["TE"] + [flex] + by["DEF"]


def slate_id(path) -> str:
    m = re.search(r"-(\d{4,})-players-list", Path(path).name)
    return m.group(1) if m else re.sub(r"[^A-Za-z0-9_-]", "_", Path(path).stem)[-40:]


def save_slate(payload: dict, header: list[str]) -> None:
    """Each contest's lineups live in site/data/fanduel/slates/<id>.json (+ .csv for upload); index.json lists them."""
    d = OUT / "slates"
    d.mkdir(parents=True, exist_ok=True)
    sid = payload["slate"]
    (d / f"{sid}.json").write_text(json.dumps(payload, separators=(",", ":")))
    with open(d / f"{sid}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for lu in payload["lineups"]:
            w.writerow([p["id"] for p in lu["players"]])
    (d / f"{sid}.graded.json").unlink(missing_ok=True)          # new lineups: old grades no longer apply
    ix = OUT / "index.json"
    idx = [x for x in (json.loads(ix.read_text()) if ix.exists() else []) if x["id"] != sid]
    idx.insert(0, {"id": sid, "label": payload["label"], "format": payload["format"], "generated": payload["generated"], "n": len(payload["lineups"])})
    ix.write_text(json.dumps(idx[:40], separators=(",", ":")))


def current_kickers(stats):
    """Player ids of the kicker(s) who kicked in each team's most recent game. FanDuel lists (and prices) a team's
    injured regular kicker with no tag: on 12/21 Harrison Butker (inactive two weeks, Justin Tucker kicking) went
    into half the single-game lineups and scored 0 while 0.7% of the field played him."""
    k = stats[(stats.season == SEASON) & (stats.position == "K")]
    last = k.groupby("team").week.transform("max")
    return set(k[k.week == last].player_id)


def kicker_points(s: pd.DataFrame) -> pd.Series:
    z = lambda c: s[c].fillna(0) if c in s else 0
    return (3 * (z("fg_made_0_19") + z("fg_made_20_29") + z("fg_made_30_39")) + 4 * z("fg_made_40_49")
            + 5 * (z("fg_made_50_59") + z("fg_made_60_")) + z("pat_made"))


def defense_actuals(stats, games):
    """{(game_id, team): FanDuel defense points} for finished games."""
    d = stats.groupby(["game_id", "team"], as_index=False).agg(
        sacks=("def_sacks", "sum"), ints=("def_interceptions", "sum"), fr=("fumble_recovery_opp", "sum"), tds=("def_tds", "sum"),
        saf=("def_safeties", "sum"), st=("special_teams_tds", "sum"), b1=("def_punt_blocks", "sum"), b2=("def_fg_blocks", "sum"), b3=("def_pat_blocks", "sum"))
    d = d.merge(games[["game_id", "home_team", "home_score", "away_score"]], on="game_id").dropna(subset=["home_score"])
    pa = np.where(d.team == d.home_team, d.away_score, d.home_score)
    d["fd"] = d.sacks + 2 * d.ints + 2 * d.fr + 6 * (d.tds + d.st) + 2 * d.saf + 2 * (d.b1 + d.b2 + d.b3) + pd.Series(pa, index=d.index).map(pa_points)
    return {(r.game_id, r.team): float(r.fd) for r in d.itertuples()}


def grade():
    """Score every saved slate against what the players actually did -> slates/<id>.graded.json."""
    ix = OUT / "index.json"
    slates = json.loads(ix.read_text()) if ix.exists() else []
    stats = pd.read_csv(download("stats", f"{NFLVERSE}/stats_player/stats_player_week_{SEASON}.csv", 0.5), low_memory=False)
    games = pd.read_csv(download("games", build.SOURCES["games"], 0.5), low_memory=False)
    stats["fd"] = fd_points(stats)
    stats["kfd"] = kicker_points(stats)
    done = set(games[games.home_score.notna()].game_id) & set(stats.game_id)
    st_done = stats[stats.game_id.isin(done)]
    off = {(r.player_id, r.game_id): float(r.fd) for r in st_done.itertuples()}
    kick = {(r.player_id, r.game_id): float(r.kfd) for r in st_done[st_done.position == "K"].itertuples()}
    dfd = defense_actuals(stats, games)

    def actual(p):
        if p["game_id"] not in done:
            return None                       # game not final / stats not in yet
        if p["pos"] == "DEF":
            return dfd.get((p["game_id"], p["team"]))
        if p["pos"] == "K":
            return round(kick.get((p["pid"], p["game_id"]), 0.0), 2)
        return round(off.get((p["pid"], p["game_id"]), 0.0), 2)          # no stat line = didn't play = 0
    for sl in slates:
        path = OUT / "slates" / f"{sl['id']}.json"
        gpath = OUT / "slates" / f"{sl['id']}.graded.json"
        if not path.exists():
            continue
        if gpath.exists() and not json.loads(gpath.read_text()).get("pending_games"):
            continue                          # already final
        D = json.loads(path.read_text())
        single = D.get("format") == "single"
        pool = D["pool"]
        for p in pool:
            p["actual"] = actual(p)
        got = [p for p in pool if p["actual"] is not None]
        pending = sorted({p["game_id"] for p in pool if p["actual"] is None})
        mult = lambda p: 1.5 if p["slot"].startswith("MVP") else 1.0
        lus = []
        for l in D["lineups"]:
            acts = [None if actual(p) is None else round(actual(p) * mult(p), 2) for p in l["players"]]
            lus.append({"proj": l["proj"], "ceil": l["ceil"], "actual": None if any(a is None for a in acts) else round(sum(acts), 2),
                        "partial": round(sum(a for a in acts if a is not None), 2), "left": sum(a is None for a in acts),
                        "players": [{"slot": p["slot"], "name": p["name"], "pos": p["pos"], "salary": p["salary"], "proj": p["proj"], "actual": a}
                                    for p, a in zip(l["players"], acts)]})
        out = {"slate": D["slate"], "graded": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), "pending_games": pending, "lineups": lus}
        if len(got) >= 5:
            a = np.array([p["actual"] for p in got]); m = np.array([p["proj"] for p in got]); f = np.array([p["fppg"] for p in got])
            out["accuracy"] = {"n": len(got), "mae_proj": round(float(np.abs(a - m).mean()), 2), "mae_fppg": round(float(np.abs(a - f).mean()), 2),
                               "corr_proj": round(float(np.corrcoef(a, m)[0, 1]), 3), "corr_fppg": round(float(np.corrcoef(a, f)[0, 1]), 3),
                               "above_ceiling_pct": round(100 * float(np.mean(a > np.array([p["ceil"] for p in got]))), 1)}
            out["top_scorers"] = [{k: p[k] for k in ("name", "pos", "fd_team", "salary", "proj", "actual")} for p in sorted(got, key=lambda p: -p["actual"])[:15]]
            in_lineups = {p["name"] for l in D["lineups"] for p in l["players"]}
            for t in out["top_scorers"]:
                t["in_lineups"] = t["name"] in in_lineups
            if not pending:      # the best lineup anyone could have built, for scale
                if single:
                    import fanduel_single
                    best = fanduel_single.optimize(got, a, a, [], {})
                    if best:
                        out["perfect"] = {"score": round(1.5 * a[best[0]] + float(a[best[1]].sum()), 1),
                                          "players": [f"MVP {got[best[0]]['name']} ({1.5 * a[best[0]]:.1f})"] + [f"{got[i]['name']} ({a[i]:.1f})" for i in best[1]]}
                else:
                    idx = optimize(got, a, [], set(), stack=0, te_flex=True)
                    if idx:
                        out["perfect"] = {"score": round(float(a[idx].sum()), 1), "players": [f"{got[i]['pos']} {got[i]['name']} ({got[i]['actual']:.1f})" for i in idx]}
        gpath.write_text(json.dumps(out, separators=(",", ":")))
        log(f"fanduel grade {sl['id']} ({sl['label']}): " + " | ".join(
            (f"{l['actual']}" if l["actual"] is not None else f"{l['partial']} so far ({l['left']} left)") for l in lus)
            + f" | accuracy {out.get('accuracy')} | pending {len(pending)} games | perfect {out.get('perfect', {}).get('score')}")


def publish():
    """Projections for EVERY player with an upcoming game -> site/data/fanduel/proj_nfl.json, so the Fantasy page
    can build lineups in the browser from any FanDuel players list the user uploads (no server needed)."""
    stats, snaps, games = load()
    now = dt.datetime.now(dt.timezone.utc)
    g = games[(games.season == SEASON) & games.home_score.isna()].copy()
    g["ko"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    g = g[(g.ko > now - pd.Timedelta(hours=1)) & (g.ko < now + pd.Timedelta(days=8))].sort_values("ko").drop_duplicates("home_team")
    teams = {}
    for r in g.itertuples():
        if pd.isna(r.total_line) or pd.isna(r.spread_line):
            continue
        for t, o, home in ((r.home_team, r.away_team, True), (r.away_team, r.home_team, False)):
            if t not in teams:
                teams[t] = {"opp": o, "home": home, "implied": round(float((r.total_line + (r.spread_line if home else -r.spread_line)) / 2), 1),
                            "kick": f"{r.gameday} {r.gametime}", "game_id": r.game_id, "week": int(r.week)}
    cur = stats[(stats.season == SEASON) & stats.position.isin(["QB", "RB", "WR", "TE"])].sort_values("week")
    last = cur.groupby("player_id").agg(name=("player_display_name", "last"), pos=("position", "last"), team=("team", "last"), wk=("week", "last"))
    team_wk = cur.groupby("team").week.max()
    players = [{"id": pid, "pos": r.pos, "name": r["name"], "team": r.team, "opp": teams[r.team]["opp"], "fd_team": r.team, "salary": 9999,
                "fppg": 0.0, "played": 0, "inj": "", "inj_note": ""}
               for pid, r in last.iterrows() if r.team in teams and r.wk >= team_wk.get(r.team, 0) - 4]
    players += [{"id": t, "pos": "DEF", "name": t, "team": t, "opp": v["opp"], "fd_team": t, "salary": 9999, "fppg": 0.0, "played": 0, "inj": "", "inj_note": ""}
                for t, v in teams.items()]
    out_ids = {}
    try:      # injury report (Out / Doubtful this week) and roster status (IR, released): not projected, teammates inherit
        inj = pd.read_csv(download("injuries", build.SOURCES["injuries"]), low_memory=False)
        wk = min(v["week"] for v in teams.values())
        for r in inj[(inj.week == wk) & inj.report_status.isin(["Out", "Doubtful"])].itertuples():
            out_ids[r.gsis_id] = r.report_status
        ros = pd.read_csv(download("rosters", build.SOURCES["rosters"]), low_memory=False)
        ros = ros[ros.gsis_id.notna()].sort_values("week").groupby("gsis_id").last()
        latest = ros.groupby("team").week.max()
        for gid, r in ros.iterrows():
            if r.status != "ACT" or r.week < latest.get(r.team, 0):
                out_ids.setdefault(gid, "IR / not on roster")
    except Exception as e:
        log(f"fanduel publish: no injury / roster info ({e})")
    for p in players:
        if p["id"] in out_ids:
            p["inj"] = "O"
    tg = slate_games(players, games)
    proj, _ = project_offense(stats, snaps, games, players, tg)
    mk = apply_market(proj, tg)
    dproj = project_defense(stats, games, players, tg)
    kickers = stats[(stats.season == SEASON) & (stats.position == "K")].sort_values("week").groupby("player_id").agg(name=("player_display_name", "last"), team=("team", "last"))
    cur_k = current_kickers(stats)
    out = {"generated": now.isoformat(timespec="minutes"), "season": SEASON, "teams": teams,
           "players": [{"n": v2_nfl._norm(p["name"]), "name": p["name"], "pos": p["pos"], "team": p["team"], "pid": p.get("pid"),
                        "m": round(proj[p["pid"]][0], 2), "c": round(proj[p["pid"]][1], 2), **({"mk": 1} if p["pid"] in mk else {})}
                       for p in players if p["pos"] != "DEF" and p["inj"] not in OUT_TAGS and p.get("pid") in proj and proj[p["pid"]][0] > 0],
           "kickers": [{"n": v2_nfl._norm(r["name"]), "team": r.team, "pid": pid, **({"cur": 1} if pid in cur_k else {})} for pid, r in kickers.iterrows()],
           "def": {t: [round(v[0], 2), round(v[1], 2)] for t, v in dproj.items()},
           "out": [{"n": v2_nfl._norm(p["name"]), "name": p["name"], "pos": p["pos"], "team": p["team"], "why": out_ids[p["id"]]} for p in players if p["id"] in out_ids]}
    OUT.mkdir(parents=True, exist_ok=True)
    out["market_n"] = len(mk)
    out.update(players_with_lines({g.game_id for g in tg.values()}))
    (OUT / "proj_nfl.json").write_text(json.dumps(out, separators=(",", ":")))
    log(f"fanduel publish: {len(out['players'])} players, {len(out['def'])} defenses, {len(teams) // 2} games, {len(out.get('ln', []))} players with lines -> proj_nfl.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players")
    ap.add_argument("--grade", action="store_true", help="score the saved lineups against actual results")
    ap.add_argument("--publish", action="store_true", help="write projections for every upcoming game (for the in-browser builder)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mode", choices=["gpp", "cash"], default="gpp")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--allow-questionable", action="store_true", help="keep players tagged Q in the pool (a late scratch scores zero)")
    args = ap.parse_args()
    if args.grade:
        return grade()
    if args.publish:
        return publish()
    players = read_players(Path(args.players))
    if players and players[0].get("single"):
        import fanduel_single
        return fanduel_single.build(args, players)
    stats, snaps, games = load()
    apply_roster_status(players)
    tg = slate_games(players, games)
    log(f"fanduel: {len(players)} players, {len(tg) // 2} games, week {int(next(iter(tg.values())).week)}")
    proj, _ = project_offense(stats, snaps, games, players, tg)
    mk = apply_market(proj, tg)
    dproj = project_defense(stats, games, players, tg)
    kick = {t: f"{g_.gameday} {g_.gametime}" for t, g_ in tg.items()}
    pool = []
    for p in players:
        m, c, snap = dproj.get(p["team"], (0, 0)) + (None,) if p["pos"] == "DEF" else proj.get(p.get("pid"), (0, 0, None))
        if p["inj"] in OUT_TAGS or m <= 0 or (p["inj"] == "Q" and not args.allow_questionable):
            continue
        gm = tg[p["team"]]
        home = gm.home_team == p["team"]
        imp = (gm.total_line + (gm.spread_line if home else -gm.spread_line)) / 2
        pool.append({**p, "proj": round(m, 2), "ceil": round(c, 2), "snap": None if snap is None else round(snap * 100),
                     "value": round(m / p["salary"] * 1000, 2), "implied": round(float(imp), 1), "kick": kick[p["team"]],
                     "game_id": gm.game_id, "week": int(gm.week), "pid": p.get("pid"), "mk": p.get("pid") in mk})
    # RB/WR/TE: average the model with the player's season average. On held-out weeks 9-14 the model alone was no
    # better than the season average at these positions (and worse at TE), and two comparable estimates average well.
    for p in pool:
        if p["pos"] in ("RB", "WR", "TE") and p["played"] >= 4 and p["proj"] > 0 and p.get("pid") not in mk:      # prop-line projections stand alone
            ratio = p["ceil"] / p["proj"]
            p["proj"] = round(0.5 * p["proj"] + 0.5 * p["fppg"], 2)
            p["ceil"] = round(p["proj"] * ratio, 2)
    # one QB per team: the starter is the highest-priced healthy QB (FanDuel prices backups at the minimum);
    # ties go to the one with more production this season
    best = {}
    for p in pool:
        if p["pos"] == "QB":
            k = (p["salary"], p["fppg"] * p["played"])
            if p["team"] not in best or k > best[p["team"]][0]:
                best[p["team"]] = (k, p["id"])
    pool = [p for p in pool if p["pos"] != "QB" or best[p["team"]][1] == p["id"]]
    # pull each projection 30% toward what its salary implies at that position on this slate: FanDuel's price
    # knows this week's role (a backup starting, a player returning), and it damps the model's outliers
    for ps in ("QB", "RB", "WR", "TE", "DEF"):
        grp = [p for p in pool if p["pos"] == ps]
        if len(grp) >= 5:
            b1, b0 = np.polyfit([p["salary"] for p in grp], [p["proj"] for p in grp], 1)
            for p in grp:
                fit = max(0.0, b0 + b1 * p["salary"])
                ratio = (p["ceil"] / p["proj"]) if p["proj"] > 0 else 1.0
                p["model"] = p["proj"]
                p["proj"] = round((1 - SALARY_WEIGHT) * p["proj"] + SALARY_WEIGHT * fit, 2)
                p["ceil"] = round(p["proj"] * ratio, 2)
                p["value"] = round(p["proj"] / p["salary"] * 1000, 2)
    # trim: nobody under 1 point per $1,000 except defenses (keeps the solver fast and the pool sane)
    pool = [p for p in pool if p["pos"] == "DEF" or (p["proj"] >= 3 and p["value"] >= 0.9)]
    log(f"fanduel: pool {len(pool)} ({ {ps: sum(p['pos'] == ps for p in pool) for ps in ('QB', 'RB', 'WR', 'TE', 'DEF')} })")
    rng = np.random.default_rng(args.seed)
    mean = np.array([p["proj"] for p in pool]); ceil = np.array([p["ceil"] for p in pool])
    own = own_cap = None
    if args.mode == "gpp":
        own = estimate_ownership(pool, rng)
        field_avg = float((own ** 2).sum())               # expected total ownership of a random field lineup
        own_cap = OWN_CAP_FRAC * field_avg if OWN_CAP_FRAC else None
        for p, o in zip(pool, own):
            p["own"] = round(100 * float(o), 1)
        top = sorted(pool, key=lambda p: -p["own"])[:8]
        log(f"fanduel: estimated ownership, top: {[(p['name'], p['own']) for p in top]}; field lineup total {100 * field_avg:.0f}%, our cap {'none' if own_cap is None else round(100 * own_cap)}%")
    lineups, prev, counts = [], [], np.zeros(len(pool), int)
    max_exp = {"QB": max(2, math.ceil(args.n * 0.3)), "DEF": max(2, math.ceil(args.n * 0.4))}
    for k in range(args.n):
        if args.mode == "cash":
            score, stack, bb = mean.copy(), 0, False
        else:
            # tournament score: half expected, half ceiling, plus a little noise from lineup 2 on so they differ
            score = (0.5 * mean + 0.5 * ceil) * (1 - OWN_PENALTY * own)
            if k:
                score = score * rng.normal(1.0, 0.07, len(pool))
            stack, bb = gpp_shape(k)
        banned = {i for i in range(len(pool)) if counts[i] >= max_exp.get(pool[i]["pos"], max(2, math.ceil(args.n * 0.5)))} if args.n > 1 else set()
        idx = optimize(pool, score, prev, banned, stack, bb, te_flex=args.mode == "cash", own=own, own_cap=own_cap)
        if idx is None:
            log(f"fanduel: lineup {k + 1} infeasible with these limits; stopping"); break
        prev.append(idx); counts[idx] += 1
        order = arrange(pool, idx, {p["team"]: p["kick"] for p in pool})
        qb = next(pool[i] for i in idx if pool[i]["pos"] == "QB")
        st_ = [pool[i]["name"] for i in idx if pool[i]["team"] == qb["team"] and pool[i]["pos"] in ("WR", "TE")]
        back = [pool[i]["name"] for i in idx if pool[i]["team"] == qb["opp"] and pool[i]["pos"] != "DEF"]
        lineups.append({"players": [{**{f: pool[i][f] for f in ("id", "name", "pos", "fd_team", "team", "opp", "salary", "proj", "ceil", "inj", "kick", "pid", "game_id", "week")}, "own": pool[i].get("own"), "slot": sl}
                                    for sl, i in zip(SLOTS, order)],
                        "salary": int(sum(pool[i]["salary"] for i in idx)), "proj": round(float(mean[idx].sum()), 1),
                        "ceil": round(float(ceil[idx].sum()), 1), "own": None if own is None else round(100 * float(own[idx].sum())),
                        "stack": f"{qb['name']} + {', '.join(st_)}" + (f" · bring-back {', '.join(back)}" if back else "")})
    slate = slate_id(args.players)
    exposure = sorted(({"name": pool[i]["name"], "pos": pool[i]["pos"], "team": pool[i]["fd_team"], "n": int(counts[i])} for i in range(len(pool)) if counts[i]),
                      key=lambda x: -x["n"])
    day = min(p["kick"] for p in pool)[:10]
    payload = {"sport": "nfl", "site": "fanduel", "slate": slate, "format": "classic", "label": f"Main slate · {len(tg) // 2} games · {day}", "mode": args.mode, "cap": CAP, "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
               "games": sorted({f"{p['fd_team']} vs {p['opp']}" for p in pool if tg[p["team"]].home_team == p["team"]}),
               "lineups": lineups, "exposure": exposure, "field_own": None if own is None else round(100 * field_avg),
               "pool": sorted(({f: p[f] for f in ("id", "name", "pos", "fd_team", "team", "opp", "salary", "proj", "ceil", "value", "implied", "inj", "snap", "fppg", "pid", "game_id", "week")} | {"own": p.get("own")} for p in pool),
                              key=lambda p: -p["proj"])}
    save_slate(payload, SLOTS)
    for i, lu in enumerate(lineups, 1):
        log(f"#{i} ${lu['salary']} proj {lu['proj']} ceil {lu['ceil']} | " + ", ".join(f"{p['slot']} {p['name']}" for p in lu["players"]))
    log(f"fanduel: wrote {len(lineups)} lineups for slate {slate}")


if __name__ == "__main__":
    main()
