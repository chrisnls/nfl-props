import pandas as pd, numpy as np, json, glob, statistics as S, sys, math
from scipy.stats import nbinom
import os
SP = os.environ.get("RESEARCH_DIR", "/tmp/nba_research")
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{R}/pipeline")
from build import american_to_prob
E = pd.read_pickle(f"{SP}/eval_base.pkl")
p = pd.read_pickle(f"{SP}/feats.pkl")[["athlete_id", "dstr", "rest", "team", "game_id"]]
E = E.merge(p, on=["athlete_id", "dstr"], how="left")
# first-pull timestamps
of = {}
for f in glob.glob(f"{R}/site/data/nba/history/*.json"):
    s = json.load(open(f))
    for r in s["props"]:
        of[(s["date"], int(r["pid"]), r["market"])] = (r.get("open_fetched"), r.get("fetched"))
E["open_fetched"] = [of.get((d, a, m), (None, None))[0] for d, a, m in zip(E.dstr, E.athlete_id, E.market)]
O = E[E.open_line.notna() & E.open_over.notna() & E.open_under.notna() & E.open_fetched.notna()].copy()
disp = {"player_points": 5.9, "player_rebounds": 10.1, "player_assists": 10.4, "player_threes": 8.5, "player_points_rebounds_assists": 8.7}
O["pn"] = [float(nbinom.sf(math.floor(l), disp[k], disp[k] / (disp[k] + m))) for m, l, k in zip(O.mu, O.open_line, O.market)]
oo, ou = O.open_over.map(american_to_prob), O.open_under.map(american_to_prob); O["bk"] = oo / (oo + ou)
t = pd.to_datetime(O.open_fetched, utc=True)
# hour of first pull relative to game day midnight ET (05:00 UTC)
day0 = pd.to_datetime(O.dstr).dt.tz_localize("UTC") + pd.Timedelta(hours=5)
O["open_h"] = (t - day0).dt.total_seconds() / 3600     # <0 = pulled the night before; ~10+ = game-day morning ET
print("first pull hour (ET clock, game day): quantiles", O.open_h.quantile([.05, .25, .5, .75, .95]).round(1).to_dict())
dec = lambda a: 1 + (a / 100 if a > 0 else 100 / -a)
def show(tag, d, tt=.06):
    v = []
    for r in d.itertuples():
        g = r.pn - r.bk
        if abs(g) < tt: continue
        so = g > 0; win = (r.actual > r.open_line) == so
        if r.actual == r.open_line: continue
        v.append((win, r.bk if so else 1 - r.bk, dec(r.open_over if so else r.open_under) * win - 1, r.dstr, r.game_id, so))
    if len(v) < 40: print(f"  {tag:52s} n={len(v)}"); return
    w = S.fmean(x[0] for x in v); b = S.fmean(x[1] for x in v)
    # cluster-robust SE by game
    df = pd.DataFrame(v, columns=["w", "b", "u", "d", "g", "so"]); cl = df.groupby("g").apply(lambda x: (x.w - x.b).sum(), include_groups=False)
    se = math.sqrt((cl ** 2).sum()) / len(df)
    print(f"  {tag:52s} n={len(v):5d} hit {w:.1%} vs books {b:.1%} ({(w - b) * 100:+.1f} ±{se * 100:.1f} by game) ROI {df.u.mean():+.1%}  overs {df.so.mean():.0%}")
print("\ngap >= 6 pts at the opening line:")
show("all", O)
show("team did NOT play the day before (rest >= 2)", O[O.rest >= 2])
show("team played the day before (rest = 1)", O[O.rest == 1])
show("first pull on game day, 8am ET or later", O[O.open_h >= 8])
show("first pull the night before / overnight", O[O.open_h < 8])
show("rest >= 2 AND pulled game-day morning+", O[(O.rest >= 2) & (O.open_h >= 8)])
for mk in disp: show(mk, O[O.market == mk])
show("model says OVER", O[O.pn > O.bk]); show("model says UNDER", O[O.pn < O.bk])
print("\nby week (gap >= 6):")
O["wk"] = pd.to_datetime(O.dstr).dt.strftime("%m-%d").map(lambda x: x)
for a, b_ in (("2026-11-25", "2026-12-01"), ("2026-12-02", "2026-12-08"), ("2026-12-09", "2026-12-16")):
    show(f"{a} to {b_}", O[(O.dstr >= a) & (O.dstr <= b_)])
print("\nthreshold sweep, clean subset (rest>=2):")
for tt in (.03, .06, .10, .15): show(f"gap >= {int(tt*100)}", O[O.rest >= 2], tt)
