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

from pathlib import Path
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


def absences(p: pd.DataFrame) -> pd.DataFrame:
    """Who is missing tonight, per team-game: minutes and points of rotation players (10+ minutes lately, played in
    the team's last 3 games) who aren't playing, and minutes of players returning from at least one missed game.
    In training these come from who actually sat; for tonight they come from the injury report (out players are
    simply left out of the rows to predict). This is how the model learns the bump teammates get."""
    p = p.sort_values(["team", "season", "date", "game_id"]).reset_index(drop=True)
    mm, mp, bm, who = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p)), {}
    for (team, season), tg in p.groupby(["team", "season"], sort=False):
        st, idx = {}, 0
        for gid, rows in tg.groupby("game_id", sort=False):
            playing = set(rows.athlete_id)
            out = {k: v for k, v in st.items() if idx - v[0] <= 3 and v[1] >= 10 and k not in playing}
            m_, p_ = sum(v[1] for v in out.values()), sum(v[2] for v in out.values())
            back = {k: v[1] for k, v in st.items() if k in playing and idx - v[0] >= 2 and v[1] >= 10}
            tot = sum(back.values())
            for i, a in zip(rows.index, rows.athlete_id):
                mm[i], mp[i], bm[i] = m_, p_, tot - back.get(a, 0.0)
            if rows.future.any():
                who[team] = sorted(out, key=lambda k: -out[k][1])
            for a, em, ep, mn, pt, fut in zip(rows.athlete_id, rows.e3_minutes, rows.e3_points, rows.minutes, rows.points, rows.future):
                if not fut:
                    st[a] = [idx, mn if em != em else em, pt if ep != ep else ep]
            idx += 1
    p["miss_min"], p["miss_pts"], p["back_min"] = mm, mp, bm
    p.attrs["missing"] = who
    return p


def depth(p: pd.DataFrame) -> pd.DataFrame:
    """Who is available tonight and where each player sits among them: minutes of the top 8 available players, the
    player's rank (overall and at his position), his share of a 240-minute game, what the missing players took with
    them (same-position minutes, shots, assists, rebounds, starts), how he did in earlier games those same teammates
    missed, and how lopsided the game looks. Walk-forward on 16,992 rotation player-games (four periods, Jan 2026 to
    Dec 2026) this cut the miss from 7.84 to 7.77 and was better in every period; nearly all of it from the
    availability ranks. With prop lines blended in the gain disappears (7.87 either way), so this helps players the
    books have no lines for. For scale: knowing tonight's minutes exactly would give 6.03."""
    attrs = dict(p.attrs)
    p = p.sort_values(["team", "season", "date", "game_id"]).reset_index(drop=True)
    n = len(p); Z = lambda: np.zeros(n)
    top8, rank, rankg, normmin, mgrp, mfga, mast, mreb, mstart, nout = Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z()
    wo_min, wo_fd, wo_n, w_min, w_fd = np.full(n, np.nan), np.full(n, np.nan), Z(), np.full(n, np.nan), np.full(n, np.nan)
    em = p.e10_minutes.fillna(p.e3_minutes).fillna(0).values
    for (team, season), tg in p.groupby(["team", "season"], sort=False):
        gids = list(dict.fromkeys(tg.game_id)); G = len(gids); gi = {g: i for i, g in enumerate(gids)}
        ids = list(dict.fromkeys(tg.athlete_id)); ai = {a: i for i, a in enumerate(ids)}
        played = np.zeros((len(ids), G), bool); mins = np.zeros((len(ids), G)); fds = np.zeros((len(ids), G))
        st = {}
        for gid, rows in tg.groupby("game_id", sort=False):
            k = gi[gid]; playing = set(rows.athlete_id)
            out = {a: v for a, v in st.items() if k - v[0] <= 3 and v[1] >= 10 and a not in playing}
            e = em[rows.index]; order = np.argsort(-e); t8 = e[order][:8].sum()
            grp = rows.grp.values
            for j, (i, a) in enumerate(zip(rows.index, rows.athlete_id)):
                top8[i] = t8; rank[i] = int((e > e[j]).sum()); rankg[i] = int(((e > e[j]) & (grp == grp[j])).sum())
                normmin[i] = e[j] * 240 / max(e[order][:9].sum(), 120)
                mgrp[i] = sum(v[1] for v in out.values() if v[5] == grp[j]); nout[i] = len(out)
                mfga[i] = sum(v[2] for v in out.values()); mast[i] = sum(v[3] for v in out.values()); mreb[i] = sum(v[4] for v in out.values()); mstart[i] = sum(v[6] for v in out.values())
                if out and k >= 3:
                    r = ai[a]; pa = played[r, :k]
                    if pa.sum() >= 3:
                        dm = dfd = wsum = 0.0; cnt = 0
                        for o, v in out.items():
                            po = played[ai[o], :k]; wo = pa & ~po; wi = pa & po
                            if wo.sum() >= 1 and wi.sum() >= 2:
                                w = v[1] * min(wo.sum(), 5) / 5
                                dm += w * (mins[r, :k][wo].mean() - mins[r, :k][wi].mean()); dfd += w * (fds[r, :k][wo].mean() - fds[r, :k][wi].mean()); wsum += w; cnt += int(wo.sum())
                        if wsum > 0:
                            wo_min[i], wo_fd[i], wo_n[i] = dm / wsum, dfd / wsum, cnt
            for a, m_, f_, e3m, e3fga, e3ast, e3reb, g_, e3st, fut in zip(rows.athlete_id, rows.minutes, rows.fd, rows.e3_minutes, rows.e3_fga, rows.e3_assists, rows.e3_rebounds, rows.grp, rows.e3_starter, rows.future):
                if not fut:
                    r = ai[a]; played[r, k] = True; mins[r, k] = m_; fds[r, k] = f_
                    st[a] = [k, m_ if e3m != e3m else e3m, 0 if e3fga != e3fga else e3fga, 0 if e3ast != e3ast else e3ast, 0 if e3reb != e3reb else e3reb, g_, 0 if e3st != e3st else e3st]
    for nm, v in dict(top8_min=top8, min_rank=rank, min_rank_grp=rankg, norm_min=normmin, miss_min_grp=mgrp, miss_fga=mfga, miss_ast=mast, miss_reb=mreb, miss_start=mstart, n_out=nout, wo_min=wo_min, wo_fd=wo_fd, wo_n=wo_n).items():
        p[nm] = v
    # team strength / blowout risk
    tg = p[~p.future].groupby(["game_id", "team", "opp", "season", "date"], as_index=False).points.sum().rename(columns={"points": "pf"})
    tg = tg.merge(tg[["game_id", "team", "pf"]].rename(columns={"team": "opp", "pf": "pa"}), on=["game_id", "opp"], how="left")
    tg["margin"] = tg.pf - tg.pa; tg = tg.sort_values(["team", "date"])
    tg["team_margin"] = tg.groupby(["team", "season"]).margin.transform(lambda s: s.shift().ewm(halflife=10, min_periods=1).mean())
    last = tg.groupby(["team", "season"]).apply(lambda d: d.margin.ewm(halflife=10, min_periods=1).mean().iloc[-1]).rename("cur").reset_index()
    p = p.merge(tg[["game_id", "team", "team_margin"]], on=["game_id", "team"], how="left")
    p = p.merge(tg[["game_id", "team", "team_margin"]].rename(columns={"team": "opp", "team_margin": "opp_margin"}), on=["game_id", "opp"], how="left")
    if p.future.any():
        cur = last[last.season == p.season.max()].set_index("team").cur
        f = p.future; p.loc[f, "team_margin"] = p.loc[f, "team"].map(cur); p.loc[f, "opp_margin"] = p.loc[f, "opp"].map(cur)
    p["exp_margin"] = p.team_margin - p.opp_margin + np.where(p.home == 1, 2.5, -2.5); p["abs_margin"] = p.exp_margin.abs()
    p["b2b"] = (p.rest <= 1).astype(int)
    p.attrs.update(attrs)
    return p


DEPTH_COLS = ["top8_min", "min_rank", "min_rank_grp", "norm_min", "miss_min_grp", "miss_fga", "miss_ast", "miss_reb", "miss_start", "n_out",
              "wo_min", "wo_fd", "wo_n", "team_margin", "opp_margin", "exp_margin", "abs_margin", "b2b"]


def table(raw, future=None, with_absences=True):
    p = v2_nba.features(raw, future)
    if with_absences:
        p = absences(p)
    p["fd"] = p.points + 1.2 * p.rebounds + 1.5 * p.assists + 3 * p.stl + 3 * p.blk - p.tov
    p = p.sort_values(["athlete_id", "date"]).reset_index(drop=True)
    g = p.groupby("athlete_id")
    p["e3_fd"] = g.fd.transform(lambda v: v.shift().ewm(halflife=3, min_periods=1).mean())
    p["e10_fd"] = g.fd.transform(lambda v: v.shift().ewm(halflife=10, min_periods=1).mean())
    p["szn_fd"] = p.groupby(["athlete_id", "season"]).fd.transform(lambda v: v.shift().expanding().mean())
    p["max10_fd"] = g.fd.transform(lambda v: v.shift().rolling(10, min_periods=3).max())
    cols = list(dict.fromkeys(v2_nba.feature_cols(p) + ["e3_fd", "e10_fd", "szn_fd", "max10_fd"] + (["miss_min", "miss_pts", "back_min"] if with_absences else [])))
    if with_absences:
        p = depth(p).sort_values(["athlete_id", "date"]).reset_index(drop=True)
        cols += DEPTH_COLS
    return p, cols


def fit(tr, cols):
    import lightgbm as lgb
    return (lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(tr[cols], tr.fd), ROUNDS),
            lgb.train({**PARAMS, "objective": "quantile", "alpha": CEIL_Q}, lgb.Dataset(tr[cols], tr.fd), ROUNDS))


def check():
    raw = raw_box()
    cut = "2026-11-12"
    for tag, wa in (("without absences", False), ("WITH teammate absences", True)):
        p, cols = table(raw, None, wa)
        p = p[p.career_g >= v2_nba.MIN_CAREER_G]
        tr, te = p[p.date < cut], p[(p.date >= cut) & (p.szn_fd >= 12) & (p.gnum >= 5)]
        m, c = fit(tr, cols)
        mu, ce = m.predict(te[cols]), c.predict(te[cols])
        mae = lambda x, d=te: float(np.abs(d.fd - x).mean())
        line = f"  {tag:24s} n={len(te)} MAE {mae(mu):.2f} corr {np.corrcoef(te.fd, mu)[0, 1]:.3f} | season avg MAE {mae(te.szn_fd):.2f} | beat ceiling {np.mean(te.fd > ce):.0%}"
        if wa:
            big = te.miss_min >= 25
            line += f" | games with 25+ rotation minutes missing (n={int(big.sum())}): MAE {float(np.abs(te.fd[big] - mu[big.values]).mean()):.2f}, mean actual {te.fd[big].mean():.1f} vs model {mu[big.values].mean():.1f} vs season avg {te.szn_fd[big].mean():.1f}"
        print(line)


def publish(assume_out=(), as_of=None, board_file=None, out_file=None):
    """as_of / board_file / out_file: research only - rebuild the projections as they stood before a past slate
    (as_of = UTC time just before lock, board_file = that moment's props.json from git) to backtest lineups."""
    frames = nba.load_frames()
    box, sched = frames["box"], frames["sched"]
    now = pd.Timestamp(as_of, tz="UTC") if as_of else pd.Timestamp.now(tz="UTC")
    done = sched.status_type_completed.astype(bool) & (not as_of)
    up = sched[(~done) & (sched.start > now - pd.Timedelta(minutes=30)) & (sched.start < now + pd.Timedelta(hours=40))].sort_values("start")
    teams = {}
    for r in up.itertuples():
        for t, o, home in ((r.home_abbreviation, r.away_abbreviation, True), (r.away_abbreviation, r.home_abbreviation, False)):
            teams.setdefault(t, {"opp": o, "home": home, "date": r.date, "tip": r.start.isoformat(), "game_id": str(r.id)})
    raw = raw_box()
    if as_of:                                                   # nothing from the slate's own day or later
        box = box[box.date < min(up.date)]
    cur = box[box.played].sort_values("date")
    last = cur.groupby("athlete_id").agg(name=("athlete_display_name", "last"), team=("team_abbreviation", "last"), d=("date", "last"))
    team_dates = cur.groupby("team_abbreviation").date.apply(lambda s: sorted(s.unique())[-6:][0])       # the team's 6th most recent game
    # injury report: players listed out or doubtful are not projected, and their teammates get the learned bump
    inj = nba.fetch_injuries(nba.team_name_map(sched))
    forced = {v2_nfl._norm(x) for x in assume_out}
    out_ids, out_list = set(), []
    for a, r in last.iterrows():
        info = inj["by_id"].get(str(int(a))) or inj["by_name"].get((nba.norm_name(r["name"]), r.team))
        status = (info or {}).get("status") or ("Out" if v2_nfl._norm(r["name"]) in forced else None)
        if r.team in teams and status and str(status).lower() in nba.OUT_STATUSES:
            out_ids.add(a)
            out_list.append({"n": v2_nfl._norm(r["name"]), "name": r["name"], "team": r.team, "status": status, "injury": (info or {}).get("injury")})
    future = [{"athlete_id": int(a), "team": r.team, "opp": teams[r.team]["opp"], "home": teams[r.team]["home"], "date": teams[r.team]["date"]}
              for a, r in last.iterrows() if r.team in teams and r.d >= team_dates.get(r.team, "") and a not in out_ids]
    first_date = min((v["date"] for v in teams.values()), default=None)
    p, cols = table(raw[raw.game_date.astype(str) < (first_date or "9999")], future)
    missing = p.attrs.get("missing", {})
    tr = p[(~p.future) & (p.career_g >= v2_nba.MIN_CAREER_G)]
    te = p[p.future & (p.career_g >= v2_nba.MIN_CAREER_G)]
    players = []
    if len(te):
        m, c = fit(tr, cols)
        base = te.copy()
        base[["miss_min", "miss_pts", "back_min"]] = 0.0            # same players as if everyone were available
        base[["miss_min_grp", "miss_fga", "miss_ast", "miss_reb", "miss_start", "n_out", "wo_n"]] = 0.0
        base[["wo_min", "wo_fd"]] = np.nan
        mu, ce, mu0 = m.predict(te[cols]), c.predict(te[cols]), m.predict(base[cols])
        for aid, a, b, a0, mins, mmiss in zip(te.athlete_id, mu, ce, mu0, te.e3_minutes, te.miss_min):
            r = last.loc[aid]
            if a > 1:
                players.append({"n": v2_nfl._norm(r["name"]), "name": r["name"], "team": r.team, "pid": str(int(aid)),
                                "m": round(float(a), 2), "c": round(float(max(a, b)), 2), "min": None if mins != mins else round(float(mins), 1),
                                "boost": round(float(a - a0), 1), "miss_min": round(float(mmiss))})
    # Blend with tonight's prop lines where a player has them. On 2,847 player-games over 36 nights
    # (pipeline/research/fd_market_nba.py) the model and a line-based score each missed by 7.93 points; blended they
    # missed by 7.86. Small, but the lines also carry late news the injury report hasn't caught up with.
    n_mk = 0; ln_names = []; ln_at = None
    try:
        board = json.loads(Path(board_file).read_text() if board_file else (nba.ROOT / "site" / "data" / "nba" / "props.json").read_text())
        gids = {v["game_id"] for v in teams.values()}
        lines = {}
        ln_names = sorted({q["player"] for q in board.get("props", []) if board.get("mode") in ("live", "cached") and str(q.get("game")) in gids and (q.get("line") is not None or q.get("over"))})
        ln_at = board.get("lines_fetched") or board.get("generated")
        for q in board.get("props", []) if board.get("mode") in ("live", "cached") else []:
            if str(q.get("game")) in gids and q.get("line") is not None and q["market"] in ("player_points", "player_rebounds", "player_assists", "player_points_rebounds_assists"):
                lines.setdefault(str(q["pid"]), {})[q["market"]] = q["line"]
        for x in players:
            r = lines.get(x["pid"])
            if not r:
                continue
            if all(k in r for k in ("player_points", "player_rebounds", "player_assists")):
                M = r["player_points"] + 1.2 * r["player_rebounds"] + 1.5 * r["player_assists"]
            elif "player_points_rebounds_assists" in r:
                M = 1.12 * r["player_points_rebounds_assists"]
            else:
                continue
            new = 1.81 + 0.47 * M + 0.535 * x["m"]
            # When the raw line score sits 3+ above the model, the books know something it doesn't (a bigger role
            # tonight): 64 such player-games on 31 nights averaged 33.9 against 30.0 from the blend. Lines + 3.3 missed
            # by 7.68 there against the blend's 8.33, better in both halves (pipeline/research/fd_market_nba_gap.py).
            if M - x["m"] >= 3:
                new = M + 3.3; x["up"] = 1
            x["c"] = round(x["c"] + new - x["m"], 2); x["m"] = round(new, 2); x["mk"] = 1; n_mk += 1
    except Exception as e:
        log(f"fanduel nba publish: prop lines unavailable ({e})")
    names = last["name"].to_dict()
    out = {"market_n": n_mk, "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), "season": nba.SEASON, "sport": "nba", "teams": teams, "players": players,
           "injuries_ok": bool(inj.get("ok")), "out": out_list, **({"ln": ln_names, "ln_at": ln_at} if ln_names else {}),
           "missing": {t: [names.get(a, str(a)) for a in ids] for t, ids in missing.items() if ids}}
    OUT.mkdir(parents=True, exist_ok=True)
    (Path(out_file) if out_file else OUT / "proj_nba.json").write_text(json.dumps(out, separators=(",", ":")))
    top = sorted(players, key=lambda x: -x["boost"])[:6]
    log(f"fanduel nba publish: {len(players)} players ({n_mk} blended with prop lines, {len(ln_names)} with any line), {len(teams) // 2} games; injury report {'ok' if inj.get('ok') else 'UNAVAILABLE'}, {len(out_list)} out; "
        f"biggest boosts: {[(x['name'], x['boost']) for x in top]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--assume-out", default="", help="comma-separated names to treat as out (testing / manual override)")
    ap.add_argument("--as-of"); ap.add_argument("--board-file"); ap.add_argument("--out-file")
    a = ap.parse_args()
    if a.check:
        check()
    elif a.publish:
        publish([x for x in a.assume_out.split(",") if x.strip()], as_of=a.as_of, board_file=a.board_file, out_file=a.out_file)
    else:
        sys.exit("use --publish or --check")
