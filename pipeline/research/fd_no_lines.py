"""Research: a player the sportsbooks post no prop lines for, while cheaper teammates have them, is probably not
playing a real role. Usage: fd_no_lines.py <players-list.csv> <board props.json at lock> <ownership csv with fpts> ...
(repeat the three for each slate). Prints flagged players with their actual score and field ownership."""
import csv, json, re, sys, unicodedata
norm = lambda s: re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())).strip()
OUT = {"O", "IR", "NA", "D"}
tot = []
for i in range(1, len(sys.argv), 3):
    rows = list(csv.DictReader(open(sys.argv[i], encoding="utf-8-sig")))
    board = json.load(open(sys.argv[i + 1]))
    act = {norm(r["name"]): (float(r["fpts"]), float(r["pct_drafted"])) for r in csv.DictReader(open(sys.argv[i + 2]))}
    ln = {norm(q["player"]) for q in board["props"] if q.get("line") is not None or q.get("over")}
    nba = "NBA" in sys.argv[i]
    P = [dict(n=norm(r["Nickname"]), name=r["Nickname"], pos=r["Position"], team=r["Team"], sal=int(r["Salary"]), fppg=float(r["FPPG"] or 0), inj=r["Injury Indicator"]) for r in rows if r["Position"] not in ("D", "K")]
    for p in P: p["ln"] = p["n"] in ln
    print(f"\n{sys.argv[i].split('/')[-1][:40]}  board {board.get('lines_fetched') or board.get('generated')}  players with lines {sum(p['ln'] for p in P)}")
    for p in P:
        if p["ln"] or p["inj"] in OUT: continue
        mates = [q for q in P if q["team"] == p["team"] and q["ln"]]
        cheaper = [q for q in mates if q["sal"] < p["sal"] and (nba or q["pos"] == p["pos"])]
        if len(mates) >= 3 and len(cheaper) >= 2:
            a = act.get(p["n"])
            tot.append((p["fppg"], a[0] if a else 0.0, a is not None))
            print(f"  FLAG {p['name']:24} {p['pos']:6} {p['team']:4} ${p['sal']} fppg {p['fppg']:5.1f} tag {p['inj'] or '-':2} -> actual {a[0] if a else 'not drafted (0)'}  owned {a[1] if a else 0}%")
if tot:
    print(f"\n{len(tot)} flagged: season avg {sum(t[0] for t in tot) / len(tot):.1f}, actual {sum(t[1] for t in tot) / len(tot):.1f}; scored under 5: {sum(t[1] < 5 for t in tot)}; scored above season avg: {sum(t[1] > t[0] for t in tot)}")
