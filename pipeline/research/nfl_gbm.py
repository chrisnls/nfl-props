"""Walk-forward test of the NFL v2 model (pipeline/v2_nfl.py) against the saved real lines.
RESEARCH_DIR/hist needs nfl_{2021..2026}.csv (stats_player_week), snaps_{year}.csv, games.csv from nflverse."""
import glob, json, math, os, statistics as S, sys
import numpy as np, pandas as pd, lightgbm as lgb
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SP = os.environ.get("RESEARCH_DIR", "/tmp/nba_research")
sys.path.insert(0, f"{R}/pipeline")
import v2_nfl as V
from build import american_to_prob
YEARS = range(2021, 2027)
stats = pd.concat([pd.read_csv(f"{SP}/hist/nfl_{y}.csv", low_memory=False) for y in YEARS], ignore_index=True)
snaps = pd.concat([pd.read_csv(f"{SP}/hist/snaps_{y}.csv", low_memory=False) for y in YEARS], ignore_index=True)
games = pd.read_csv(f"{SP}/hist/games.csv", low_memory=False)
s = V.features(stats, games, snaps)
cols = V.feature_cols(s)
s = s[s.career_g >= V.MIN_CAREER_G]
print("rows", len(s), "features", len(cols))

# dispersion on a held-out slice: train < 2026, validate on 2026 weeks 1-8
a, v = s[s.key < 202601], s[(s.key >= 202601) & (s.key <= 202608)]
disp = {}
for mk, tgt in V.TARGET.items():
    aa, vv = a[a.position.isin(V.POS[mk])], v[v.position.isin(V.POS[mk])]
    if mk.startswith("player_pass"): aa, vv = aa[(aa.e6_attempts.fillna(0) >= 8) & (aa.attempts >= 15)], vv[(vv.e6_attempts.fillna(0) >= 8) & (vv.attempts >= 15)]
    m = lgb.train(V.PARAMS, lgb.Dataset(aa[cols], aa[tgt].clip(lower=0)), V.ROUNDS)
    mu = m.predict(vv[cols]); y = vv[tgt].clip(lower=0).values
    ex = ((y - mu) ** 2 - mu).sum(); disp[mk] = (mu ** 2).sum() / ex if ex > 0 else 200.0
    print(f"  {tgt:16s} holdout MAE {np.abs(y - mu).mean():7.2f} (naive e6 {np.abs(y - vv['e6_' + tgt]).mean():7.2f}) NB size r={disp[mk]:.1f}  n={len(vv)}")
if os.environ.get("USE_MODULE_R"): disp = V.NB_SIZE

rows = []
for f in sorted(glob.glob(f"{R}/site/data/history/week_*.json")):
    sn = json.load(open(f))
    for r in sn["props"]:
        if r["market"] in V.TARGET and r.get("over") is not None and r.get("under") is not None:
            rows.append({"week": int(sn["week"]), "player_id": r["pid"], "market": r["market"], "line": r["line"], "over": r["over"], "under": r["under"],
                         "old_p": r["p_over"], "role": r.get("role_change"), "open_line": r.get("open_line"), "open_over": r.get("open_over"),
                         "open_under": r.get("open_under"), "game": r.get("game")})
L = pd.DataFrame(rows)
pred = []
for w in sorted(L.week.unique()):
    key = 202600 + w
    te = s[s.key == key]
    if not len(te): continue
    mus = V.fit_predict(s[s.key < key], te, cols)
    for (pid, mk), mu in mus.items(): pred.append({"week": w, "player_id": pid, "market": mk, "mu": mu})
    print("week", w, "train", (s.key < key).sum(), "test", len(te), flush=True)
E = L.merge(pd.DataFrame(pred), on=["week", "player_id", "market"])
act = s[s.season == 2026].set_index(["player_id", "week"])
E["actual"] = [float(act.loc[(p, w), V.TARGET[m]]) for p, w, m in zip(E.player_id, E.week, E.market)]
E = E[E.actual != E.line].copy(); E["y"] = (E.actual > E.line).astype(int)
E["new_p"] = [V.nb_sf(math.floor(l), mu, disp[m]) for l, mu, m in zip(E.line, E.mu, E.market)]
io, iu = E.over.map(american_to_prob), E.under.map(american_to_prob); E["book"] = io / (io + iu)
E.to_pickle(f"{SP}/nfl_eval.pkl")
br = lambda c, d=E: float(((d[c] - d.y) ** 2).mean())
print(f"\ngraded props {len(E)} weeks {sorted(E.week.unique())}\nBrier: books {br('book'):.4f} | NEW {br('new_p'):.4f} | old {br('old_p'):.4f}")
for mk in V.TARGET:
    d = E[E.market == mk]
    if len(d): print(f"   {mk:24s} n={len(d):4d} books {br('book', d):.4f} new {br('new_p', d):.4f} old {br('old_p', d):.4f} | new says over {d.new_p.mean():.1%} actual {d.y.mean():.1%}")
dec = lambda x: 1 + (x / 100 if x > 0 else 100 / -x)
def bets(d, pc, t, line="line", o="over", u="under", bk="book"):
    out = []
    for r in d.itertuples():
        g = getattr(r, pc) - getattr(r, bk)
        if abs(g) < t or r.actual == getattr(r, line): continue
        so = g > 0; win = (r.actual > getattr(r, line)) == so
        out.append((win, getattr(r, bk) if so else 1 - getattr(r, bk), dec(getattr(r, o) if so else getattr(r, u)) * win - 1, r.game))
    return out
def show(tag, v):
    if len(v) < 30: print(f"   {tag:36s} n={len(v)} (too few)"); return
    df = pd.DataFrame(v, columns=["w", "b", "u", "g"]); cl = df.groupby("g").apply(lambda x: (x.w - x.b).sum(), include_groups=False)
    print(f"   {tag:36s} n={len(df):4d} hit {df.w.mean():.1%} vs books {df.b.mean():.1%} ({(df.w.mean() - df.b.mean()) * 100:+.1f} ±{math.sqrt((cl ** 2).sum()) / len(df) * 100:.1f} by game) ROI {df.u.mean():+.1%}")
print("\nCLOSING line/price, model side when it disagrees with the books by at least:")
for t in (.03, .06, .10):
    show(f"NEW gap >= {int(t * 100)}", bets(E, "new_p", t)); show(f"old gap >= {int(t * 100)}", bets(E, "old_p", t))
O = E[E.open_line.notna() & E.open_over.notna() & E.open_under.notna()].copy()
if len(O):
    O["pn"] = [V.nb_sf(math.floor(l), mu, disp[m]) for l, mu, m in zip(O.open_line, O.mu, O.market)]
    oo, ou = O.open_over.map(american_to_prob), O.open_under.map(american_to_prob); O["bo"] = oo / (oo + ou)
    print(f"\nOPENING line/price ({len(O)} props, weeks {sorted(O.week.unique())}):")
    for t in (.03, .06, .10): show(f"NEW gap >= {int(t * 100)}", bets(O, "pn", t, "open_line", "open_over", "open_under", "bo"))
from sklearn.linear_model import LogisticRegression
lg = lambda x: np.log(np.clip(x, 1e-3, 1 - 1e-3) / (1 - np.clip(x, 1e-3, 1 - 1e-3)))
ws = sorted(E.week.unique()); res = []
for w in ws[2:]:
    tr, te = E[E.week < w], E[E.week == w]
    m = LogisticRegression(C=1e3).fit(np.c_[lg(tr.book), lg(tr.new_p)], tr.y)
    pr = m.predict_proba(np.c_[lg(te.book), lg(te.new_p)])[:, 1]
    res.append((m.coef_[0][1], ((pr - te.y) ** 2).sum(), ((te.book - te.y) ** 2).sum(), len(te)))
n = sum(r[3] for r in res)
print(f"\nWalk-forward blend weight on NEW model: {[round(r[0], 2) for r in res]} | Brier books {sum(r[2] for r in res) / n:.4f} vs blend {sum(r[1] for r in res) / n:.4f}")
