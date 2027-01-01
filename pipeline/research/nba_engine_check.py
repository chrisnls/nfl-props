"""Research: walk-forward accuracy of the NBA fantasy engine with and without the availability/depth features
(fanduel_nba.depth). Four test periods, model retrained on everything earlier. Also prints how well a predicted
move away from a player's season average shows up in what he scores, which is what picks lineups.
Run: python pipeline/research/nba_engine_check.py"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fanduel_nba as FN, v2_nba
warnings.filterwarnings("ignore")

FOLDS = [("2026-01-15", "2026-03-01"), ("2026-03-01", "2026-04-20"), ("2026-10-15", "2026-11-20"), ("2026-11-20", "2026-12-31")]


def main():
    p, cols = FN.table(FN.raw_box(), None, True)
    p = p[p.career_g >= v2_nba.MIN_CAREER_G].copy(); p["d"] = p.date.astype(str).str[:10]
    for name, cs in (("without depth features", [c for c in cols if c not in FN.DEPTH_COLS]), ("with depth features", cols),
                     ("if tonight's minutes were known", cols + ["minutes"])):
        out = []
        for a, b in FOLDS:
            tr, te = p[p.d < a], p[(p.d >= a) & (p.d < b)]
            out.append(te.assign(pred=lgb.train({**FN.PARAMS, "objective": "regression"}, lgb.Dataset(tr[cs], tr.fd), FN.ROUNDS).predict(te[cs])))
        E = pd.concat(out); r = E[(E.szn_fd >= 12) & (E.gnum >= 5)]
        pl, al = r.pred - r.szn_fd, r.fd - r.szn_fd
        top = pl >= pl.groupby(r.d).transform(lambda s: s.quantile(.9))
        print(f"{name:32} n={len(r)} miss {np.abs(r.fd - r.pred).mean():.3f} (season average {np.abs(r.fd - r.szn_fd).mean():.3f}) | per period "
              + " ".join(f"{np.abs(r.fd - r.pred)[(r.d >= a) & (r.d < b)].mean():.2f}" for a, b in FOLDS)
              + f" | corr(predicted lift, real lift) {np.corrcoef(pl, al)[0, 1]:.3f} | top 10% liked: predicted {pl[top].mean():+.1f}, got {al[top].mean():+.2f}", flush=True)


if __name__ == "__main__":
    main()
