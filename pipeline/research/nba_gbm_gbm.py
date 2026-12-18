"""Walk-forward test of a gradient-boosted projection model against the real saved lines (NBA).
Train on everything before each evaluation week (2024 season onward), predict that week, compare with the books."""
import json, glob, sys, math, statistics as S
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import nbinom, poisson
import os
SP = os.environ.get("RESEARCH_DIR", "/tmp/nba_research")
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{R}/pipeline")
from build import american_to_prob
ORACLE = len(sys.argv) > 1 and sys.argv[1] == "oracle"
p = pd.read_pickle(f"{SP}/feats.pkl")
TARGET = {"player_points": "points", "player_rebounds": "rebounds", "player_assists": "assists",
          "player_threes": "threes", "player_points_rebounds_assists": "pra"}
drop = {"minutes", "points", "rebounds", "assists", "threes", "fga", "fg3a", "fta", "tov", "stl", "blk", "oreb", "pra", "starter"}
FEATS = [c for c in p.columns if (c.startswith(("e3_", "e10_", "last_", "szn_", "sd10_", "pm3_", "pm10_", "own_", "allow_", "allowgrp_"))
         or c in ("rest", "gnum", "home", "min_trend", "career_g", "grp_code"))]
if ORACLE: FEATS += ["miss_min_oracle", "miss_pts_oracle", "back_min_oracle"]
p = p[p.career_g >= 3]
print("features", len(FEATS), "oracle lineup info:", ORACLE)

# ---- real lines
rows = []
for f in sorted(glob.glob(f"{R}/site/data/nba/history/*.json")):
    s = json.load(open(f))
    for r in s["props"]:
        if r["market"] in TARGET and r.get("over") is not None and r.get("under") is not None:
            rows.append({"dstr": s["date"], "athlete_id": int(r["pid"]), "market": r["market"], "line": r["line"], "over": r["over"], "under": r["under"],
                         "old_p": r["p_over"], "role": r.get("role_change"), "open_line": r.get("open_line"), "open_over": r.get("open_over"),
                         "open_under": r.get("open_under"), "two_pulls": bool(r.get("open_fetched")) and r.get("fetched") != r.get("open_fetched")})
L = pd.DataFrame(rows)
dates = sorted(L.dstr.unique())
blocks = [dates[i:i + 7] for i in range(0, len(dates), 7)]
params = dict(objective="poisson", learning_rate=0.04, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)
preds, disp = [], {}
for bi, blk in enumerate(blocks):
    tr = p[p.dstr < blk[0]]; te = p[p.dstr.isin(blk)]
    if not len(te): continue
    out = te[["athlete_id", "dstr"]].copy()
    for mk, tgt in TARGET.items():
        if mk not in disp:      # dispersion from a time-held-out slice (once)
            cut = tr.dstr.quantile(0.85, interpolation="nearest") if False else sorted(tr.dstr.unique())[int(tr.dstr.nunique() * .85)]
            a, v = tr[tr.dstr < cut], tr[tr.dstr >= cut]
            m0 = lgb.train(params, lgb.Dataset(a[FEATS], a[tgt]), 450)
            mu = m0.predict(v[FEATS]); y = v[tgt].values
            # size r may vary with the mean: fit Var = mu + mu^2 / r in mean-bins, smooth by a log-linear fit
            excess = ((y - mu) ** 2 - mu).sum(); r_ = (mu ** 2).sum() / excess if excess > 0 else 1e6
            disp[mk] = r_
            print(f"  {tgt:9s} holdout MAE {np.abs(y - mu).mean():.3f} (naive e10 MAE {np.abs(y - v['e10_' + tgt]).mean():.3f})  NB size r={r_:.1f}")
        m = lgb.train(params, lgb.Dataset(tr[FEATS], tr[tgt]), 450)
        out["mu_" + mk] = m.predict(te[FEATS])
    out = out.merge(te[["athlete_id", "dstr"] + list(TARGET.values())], on=["athlete_id", "dstr"])
    preds.append(out); print("block", blk[0], "->", blk[-1], "train", len(tr), "test", len(te), flush=True)
P = pd.concat(preds)
E = L.merge(P, on=["athlete_id", "dstr"], how="inner")
def pov(mu, line, r):
    k = math.floor(line)
    return float(nbinom.sf(k, r, r / (r + mu))) if r < 1e5 else float(poisson.sf(k, mu))
E["actual"] = [r[TARGET[r["market"]]] for _, r in E.iterrows()]
E["mu"] = [r["mu_" + r["market"]] for _, r in E.iterrows()]
E = E[E.actual != E.line].copy()
E["y"] = (E.actual > E.line).astype(int)
E["new_p"] = [pov(m, l, disp[k]) for m, l, k in zip(E.mu, E.line, E.market)]
io, iu = E.over.map(american_to_prob), E.under.map(american_to_prob)
E["book"] = io / (io + iu)
E.to_pickle(f"{SP}/eval_{'oracle' if ORACLE else 'base'}.pkl")
print(f"\ngraded props with real lines: {len(E)} over {E.dstr.nunique()} slates")
br = lambda c, d=E: float(((d[c] - d.y) ** 2).mean())
print(f"Brier (lower is better):  books {br('book'):.4f} | NEW model {br('new_p'):.4f} | old model {br('old_p'):.4f}")
for mk in TARGET:
    d = E[E.market == mk]; print(f"   {mk:32s} n={len(d):5d} books {br('book', d):.4f} new {br('new_p', d):.4f} old {br('old_p', d):.4f} | new says over {d.new_p.mean():.1%}, actual {d.y.mean():.1%}")

def dec(a): return 1 + (a / 100 if a > 0 else 100 / -a)
def bets(d, pcol, t, line="line", o="over", u="under", book="book"):
    out = []
    for r in d.itertuples():
        gap = getattr(r, pcol) - getattr(r, book)
        if abs(gap) < t: continue
        side_over = gap > 0
        price = getattr(r, o) if side_over else getattr(r, u)
        win = (r.actual > getattr(r, line)) == side_over
        if r.actual == getattr(r, line): continue
        out.append((win, getattr(r, book) if side_over else 1 - getattr(r, book), dec(price) * win - 1))
    return out
def show(tag, v):
    if len(v) < 40: print(f"   {tag:44s} n={len(v)} (too few)"); return
    w = S.fmean(x[0] for x in v); b = S.fmean(x[1] for x in v); se = (w * (1 - w) / len(v)) ** .5
    print(f"   {tag:44s} n={len(v):5d} hit {w:.1%} vs books {b:.1%} ({(w - b) * 100:+.1f} ±{se * 100:.1f}) ROI {S.fmean(x[2] for x in v):+.1%}")
print("\nBetting the model's side at the CLOSING line/price when it disagrees with the books by at least:")
for t in (.03, .06, .10):
    show(f"NEW model, gap >= {int(t * 100)} pts", bets(E, "new_p", t)); show(f"old model, gap >= {int(t * 100)} pts", bets(E, "old_p", t))
# opening lines
O = E[E.open_line.notna() & E.open_over.notna() & E.open_under.notna()].copy()
O["new_p_open"] = [pov(m, l, disp[k]) for m, l, k in zip(O.mu, O.open_line, O.market)]
oo, ou = O.open_over.map(american_to_prob), O.open_under.map(american_to_prob)
O["book_open"] = oo / (oo + ou)
print(f"\nSame, at the OPENING line/price (first pull; {len(O)} props since Nov 25):")
for t in (.03, .06, .10):
    show(f"NEW model, gap >= {int(t * 100)} pts", bets(O, "new_p_open", t, "open_line", "open_over", "open_under", "book_open"))
# does the line move toward the new model?
mv = O[O.two_pulls]
tow = ag = 0
for r in mv.itertuples():
    gap = r.new_p_open - r.book_open
    if abs(gap) < .03: continue
    if r.line != r.open_line: up = r.line > r.open_line
    elif abs(r.book - r.book_open) > .005: up = r.book > r.book_open
    else: continue
    if up == (gap > 0): tow += 1
    else: ag += 1
print(f"   line moved toward the NEW model's side: {tow}/{tow + ag} = {tow / max(1, tow + ag):.1%}")

# walk-forward: how much weight does the best blend give each model?
from sklearn.linear_model import LogisticRegression
lg = lambda s: np.log(np.clip(s, 1e-3, 1 - 1e-3) / (1 - np.clip(s, 1e-3, 1 - 1e-3)))
ds = sorted(E.dstr.unique()); res = []
for i in range(10, len(ds)):
    tr, te = E[E.dstr < ds[i]], E[E.dstr == ds[i]]
    X = np.c_[lg(tr.book), lg(tr.new_p)]; m = LogisticRegression(C=1e3).fit(X, tr.y)
    pr = m.predict_proba(np.c_[lg(te.book), lg(te.new_p)])[:, 1]
    res.append((m.coef_[0][0], m.coef_[0][1], ((pr - te.y) ** 2).sum(), ((te.book - te.y) ** 2).sum(), len(te)))
n = sum(r[4] for r in res)
print(f"\nWalk-forward blend (fit on earlier slates, scored on the next): weight on books {np.mean([r[0] for r in res]):.2f}, on NEW model {np.mean([r[1] for r in res]):+.2f} "
      f"(range {min(r[1] for r in res):+.2f} to {max(r[1] for r in res):+.2f}) | Brier books {sum(r[3] for r in res) / n:.4f} vs blend {sum(r[2] for r in res) / n:.4f}")
