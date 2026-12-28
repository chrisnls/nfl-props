// DRAFT, not loaded by the site. "Win first place" for multi-game NFL slates, tried 12/28 and left off:
// on contest 138331 (3 games, 257,245 entries) 150 lineups from this finished 39th percentile on average, 0 in the top 1%,
// best rank 5,428, against 59th percentile, 3 in the top 1% and best rank 180 for the existing tournament mode; on 20,000
// fresh simulated slates it beat the simulated field in 14.9% vs 12.2%. It plugs into fpSimulate / fpThresholds / fpGreedy
// in site/fantasy.html (FP needs SC: 20000, C: 400, BETA: [0.5, 0.75, 1]); the caller passes {n, must, own, R, status, cap}.
// ---- multi-game slates: candidates are the best lineups under many simulated outcomes (one exact solve each), then the same pick-the-set step ----
function fpFieldClassic(pool, own, F, R){
  const n = pool.length, by = {QB: [], RB: [], WR: [], TE: [], DEF: []}; pool.forEach((p, i) => by[p.pos] && by[p.pos].push(i));
  const w0 = pool.map((p, i) => own[i] + (p.pos === 'DEF' ? 0.01 : 0.004)), out = [];
  const draw = (list, used, boostTeam) => { let t = 0; for (const i of list) if (!used.has(i)) t += w0[i] * (pool[i].team === boostTeam ? 2.5 : 1); let r = R.u() * t;
    for (const i of list) if (!used.has(i)) { r -= w0[i] * (pool[i].team === boostTeam ? 2.5 : 1); if (r <= 0) return i; } return list.find(i => !used.has(i)); };
  const flexList = [...by.RB, ...by.WR];
  for (let tries = 0; out.length < F && tries < F * 3000; tries++) {
    const used = new Set(), qb = draw(by.QB, used); used.add(qb); const stackTeam = R.u() < 0.75 ? pool[qb].team : null;
    for (let k = 0; k < 2; k++) used.add(draw(by.RB, used)); for (let k = 0; k < 3; k++) used.add(draw(by.WR, used, stackTeam)); used.add(draw(by.TE, used, stackTeam)); used.add(draw(flexList, used)); used.add(draw(by.DEF, used));
    if (used.size !== 9 || used.has(undefined)) continue;
    let sal = 0; const tc = {}; let ok = true; for (const i of used) { sal += pool[i].salary; tc[pool[i].team] = (tc[pool[i].team] || 0) + 1; if (tc[pool[i].team] > 4) ok = false; }
    if (!ok || sal > CAP) continue; const rem = (CAP - sal) / 1000; if (R.u() > Math.exp(FP.DUP[3] * rem + FP.DUP[4] * Math.max(rem - 1, 0))) continue;
    out.push([...used].map(i => [i, 1])); }
  return out; }
async function fpClassic(pool, o){
  const S = FP.SC, n = pool.length, say = async t => { o.status.textContent = t; await tick(); };
  await say(`Simulating the slate ${S.toLocaleString()} times…`);
  const X = fpSimulate(pool, S, o.R);
  await say('Simulating the field…');
  const field = fpFieldClassic(pool, o.own, FP.F, o.R); if (field.length < 200) return {lineups: [], total: 0};
  const T = fpThresholds(field, X, S), mean = pool.map(p => p.proj), seen = new Map(), none = new Set(), C = Math.max(FP.C, 3 * o.n);
  for (let c = 0; c < C; c++) { if (c % 5 === 0) await say(`Building lineups for different ways the games could go… ${Math.round(100 * c / C)}%`);
    const s = Math.floor(o.R.u() * S), b = FP.BETA[c % FP.BETA.length], r = optClassic(pool, pool.map((p, i) => mean[i] + b * (X[i][s] - mean[i])), [], none, {stack: c % 3 ? 1 : 0, must: o.must});
    if (r) { const l = r.slice().sort((a, b) => a - b); seen.set(l.join(','), {l, dup: 0}); } }
  const cands = [...seen.values()], v = new Float32Array(S);
  await say(`Scoring ${cands.length} lineups in every simulated slate…`);
  for (const q of cands) { v.fill(0); for (const i of q.l) { const x = X[i]; for (let s = 0; s < S; s++) v[s] += x[s]; } const h = [];
    for (let s = 0; s < S; s++) { const x = v[s]; if (x >= T[0][s]) h.push(s << 2 | (x >= T[2][s] ? 3 : x >= T[1][s] ? 2 : 1)); } q.hits = Int32Array.from(h); }
  await say('Choosing the set of lineups that covers the most ways to win…');
  const cnt = new Int32Array(n), capP = i => o.must.includes(i) ? Infinity : o.cap(pool[i].pos);
  const picked = fpGreedy(cands, o.n, S, q => o.n === 1 || q.l.every(i => cnt[i] < capP(i)), q => q.l.forEach(i => cnt[i]++));
  await say('Checking the chosen lineups on fresh simulated slates…');
  const S2 = FP.S2, X2 = fpSimulate(pool, S2, o.R), T2 = fpThresholds(field, X2, S2), cv = [new Uint8Array(S2), new Uint8Array(S2)], v2 = new Float32Array(S2);
  for (const q of picked) { v2.fill(0); for (const i of q.l) { const x = X2[i]; for (let s = 0; s < S2; s++) v2[s] += x[s]; } let c1 = 0, c3 = 0;
    for (let s = 0; s < S2; s++) { const x = v2[s]; if (x >= T2[0][s]) { c1++; cv[0][s] = 1; if (x >= T2[2][s]) { c3++; cv[1][s] = 1; } } } q.p = [100 * c1 / S2, 100 * c3 / S2]; }
  const pc = a => 100 * a.reduce((x, y) => x + y, 0) / S2;
  return {total: cands.length, S, S2, field: field.length, any: [pc(cv[0]), pc(cv[1])], lineups: picked.map(q => ({l: q.l, p: q.p, dup: q.dup}))}; }
