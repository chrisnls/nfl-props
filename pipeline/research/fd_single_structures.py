"""Across single-game contest exports: which lineup structures cash / reach the top 1% more often than the field?"""
import csv, sys, re, unicodedata, collections
import numpy as np, pandas as pd
st = pd.read_csv("/home/user/nfl-props/pipeline/raw/stats.csv", low_memory=False); st = st[st.season == st.season.max()]
norm = lambda s: re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())).strip()
last = st.sort_values("week").groupby("player_display_name").agg(pos=("position", "last"), team=("team", "last"))
POS = {norm(k): v.pos for k, v in last.iterrows()}; TEAM = {norm(k): v.team for k, v in last.iterrows()}
res = collections.defaultdict(list)
for f in sys.argv[1:]:
    rows = list(csv.reader(open(f, encoding="utf-8-sig")))[1:]
    info = {}
    for r in rows:
        if len(r) > 11 and r[7]:
            pid = re.search(r"\((.*)\)", r[7]).group(1); n = re.sub(r" \(.*", "", r[7]); mv = r[8].upper().startswith("MVP")
            if mv and pid in info: continue
            if mv: info[pid] = dict(name=n, fp=float(r[10]) / 1.5, sal=int(r[11]), own=float(r[9].strip("%")))
            else: info[pid] = dict(name=n, fp=float(r[10]), sal=int(r[11]), own=float(r[9].strip("%")))
    for pid, p in info.items():
        k = norm(p["name"]); p["pos"] = POS.get(k, "DEF" if p["sal"] and k not in POS and len(p["name"].split()) >= 2 and p["name"].split()[-1][-1] == "s" and k not in TEAM else "?"); p["team"] = TEAM.get(k)
    # defenses: name has no stats row; team = nickname
    for p in info.values():
        if p["pos"] in ("DEF", "?") and p["team"] is None: p["pos"] = "DEF"; p["team"] = "D:" + p["name"]
    pre = next(iter(info)).split("-")[0]
    E = []
    for r in rows:
        if r[1] and r[4]:
            m = re.search(r"MVP .*?\((" + pre + r"-\d+)\)", r[4]); fl = re.findall(r"FLEX .*?\((" + pre + r"-\d+)\)", r[4])
            if m and len(fl) == 5: E.append((float(r[3] if r[3] not in ("", "null") else 0), float(r[5].replace("$", "").replace(",", "") or 0), m.group(1), fl))
    pts = np.array([e[0] for e in E]); won = np.array([e[1] > 0 for e in E]); t1 = pts >= np.quantile(pts, .99)
    teams = sorted({p["team"] for p in info.values() if p["pos"] in ("QB", "RB", "WR", "TE", "K") and p["team"]})
    def feats(mvp, fl):
        P = [info[mvp]] + [info[i] for i in fl]; M = P[0]
        qbs = [p for p in P if p["pos"] == "QB"]; cnt = collections.Counter(p["team"] for p in P if not str(p["team"]).startswith("D:"))
        pc = lambda t: sum(p["pos"] in ("WR", "TE") and p["team"] == t for p in P)
        sal = 1.5 * M["sal"] + sum(p["sal"] for p in P[1:])
        return {
            "MVP is WR/TE": M["pos"] in ("WR", "TE"), "MVP is RB": M["pos"] == "RB", "MVP is QB": M["pos"] == "QB", "MVP is K/DEF": M["pos"] in ("K", "DEF"),
            "MVP WR/TE + his QB": M["pos"] in ("WR", "TE") and any(q["team"] == M["team"] for q in qbs),
            "MVP WR/TE, no own QB": M["pos"] in ("WR", "TE") and not any(q["team"] == M["team"] for q in qbs),
            "MVP QB + 2+ own catchers": M["pos"] == "QB" and pc(M["team"]) >= 2, "MVP QB + <=1 own catcher": M["pos"] == "QB" and pc(M["team"]) <= 1,
            "QB (any slot) + 2+ own catchers": any(pc(q["team"]) >= 2 for q in qbs), "a QB with 0 own catchers": any(pc(q["team"]) == 0 for q in qbs),
            "both QBs": len({q["team"] for q in qbs}) == 2, "no QB": not qbs, "has DEF": any(p["pos"] == "DEF" for p in P), "has K": any(p["pos"] == "K" for p in P),
            "4+ skill from one team": max(cnt.values(), default=0) >= 4, "5+ from one team": max(cnt.values(), default=0) >= 5,
            "salary >= 59.5k": sal >= 59500, "salary < 57k": sal < 57000, "has a player under $3k": any(p["sal"] < 3000 for p in P), "2+ players under $4k": sum(p["sal"] < 4000 for p in P) >= 2,
        }
    F = pd.DataFrame([feats(e[2], e[3]) for e in E])
    mine = np.array([r[2].lower().startswith("castlebrook") for r in rows if r[1] and r[4] and re.search(r"MVP .*?\((" + pre + r"-\d+)\)", r[4]) and len(re.findall(r"FLEX .*?\((" + pre + r"-\d+)\)", r[4])) == 5])
    bad = (F["MVP WR/TE, no own QB"] | F["no QB"] | F["MVP is K/DEF"]).values
    print(f"   field: bad-structure share {bad.mean():.0%}, cash rate bad {won[bad].mean():.0%} vs rest {won[~bad].mean():.0%}; top1% bad {t1[bad].mean():.2%} vs rest {t1[~bad].mean():.2%}")
    if mine.sum(): print(f"   YOURS: {mine.sum()} entries, bad-structure {int((bad & mine).sum())} (noOwnQB {int((F['MVP WR/TE, no own QB'].values & mine).sum())}, noQB {int((F['no QB'].values & mine).sum())}, K/DEF MVP {int((F['MVP is K/DEF'].values & mine).sum())}); cashed bad {int((won & bad & mine).sum())}/{int((bad & mine).sum())} vs rest {int((won & ~bad & mine).sum())}/{int((~bad & mine).sum())}")
    unk = [p["name"] for p in info.values() if p["pos"] == "?"]
    print(f.split("/")[-1][-22:], len(E), "entries; unknown pos:", unk[:5])
    for c in F.columns:
        x = F[c].values
        if x.sum() >= 30: res[c].append((x.mean(), won[x].mean() / won.mean(), t1[x].mean() / t1.mean()))
        else: res[c].append((x.mean(), np.nan, np.nan))
print(f"\n{'structure':34} " + "  ".join(f"game{i + 1}: field% cashLift top1Lift" for i in range(len(sys.argv) - 1)))
for c, v in res.items(): print(f"{c:34} " + "  ".join(f"{a:6.0%} {b:5.2f} {d:5.2f}        " for a, b, d in v))
