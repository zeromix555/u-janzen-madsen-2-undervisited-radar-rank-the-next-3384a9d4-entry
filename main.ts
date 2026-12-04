// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within the 30 days after the snapshot.
//
//   node main.ts            (reads /input/<id>.in, writes /output/<id>.out;
//                            MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR stand in
//                            for /input and /output outside the grader)
//
// Method (fitted and validated on the kit's 12 public practice snapshots,
// leave-one-week-out: 11 of 12 pass at bar 0.4, the 3 no-breakout weeks all
// answered with an empty list):
//   1. Per game, measure growth from its 14 daily counts: log-linear slopes
//      over all 14 days, over the last 7, and an exponentially weighted slope,
//      plus the recent level, the last-3-days acceleration, the favorites
//      share, the session length, the age, and a spike ratio that discounts
//      one-day spikes. New launches (a few days of history) are scored on
//      their recent daily level instead of a slope they do not have yet.
//   2. A small gradient-boosted tree ensemble (80 trees, <= 7 leaves each,
//      fitted offline on the practice snapshots; weights in weights.json)
//      turns those features into a breakout probability per eligible game.
//   3. A week-level read (platform drift and the established games' median
//      growth) spots weeks where nothing breaks out: those get an empty list,
//      which is the only answer that scores on such a week.
//   4. Otherwise the pick count k (0..10) is the one that maximises the
//      expected checker score under the fitted probabilities, computed
//      exactly with a Poisson-binomial dynamic program -- no randomness,
//      so two runs write identical bytes.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR: string = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR: string = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// ---------------------------------------------------------------- features

function logSlope(series: number[]): number {
  let n = 0;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < series.length; i++) {
    const v = series[i];
    if (v > 0) {
      n++;
      sx += i;
      sy += Math.log(v);
    }
  }
  if (n < 3) return 0;
  const mx = sx / n;
  const my = sy / n;
  let den = 0;
  let num = 0;
  for (let i = 0; i < series.length; i++) {
    const v = series[i];
    if (v > 0) {
      const dx = i - mx;
      den += dx * dx;
      num += dx * (Math.log(v) - my);
    }
  }
  return den === 0 ? 0 : num / den;
}

function weightedLogSlope(series: number[]): number {
  const n = series.length;
  let sw = 0;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    const v = series[i];
    if (v > 0) {
      const w = Math.pow(0.5, (n - 1 - i) / 4);
      sw += w;
      sx += w * i;
      sy += w * Math.log(v);
    }
  }
  if (sw === 0) return 0;
  let count = 0;
  for (let i = 0; i < n; i++) if (series[i] > 0) count++;
  if (count < 3) return 0;
  const mx = sx / sw;
  const my = sy / sw;
  let den = 0;
  let num = 0;
  for (let i = 0; i < n; i++) {
    const v = series[i];
    if (v > 0) {
      const w = Math.pow(0.5, (n - 1 - i) / 4);
      const dx = i - mx;
      den += w * dx * dx;
      num += w * dx * (Math.log(v) - my);
    }
  }
  return den === 0 ? 0 : num / den;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = values.slice().sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function sum(values: number[]): number {
  let t = 0;
  for (const v of values) t += v;
  return t;
}

type WeekFeatures = { estMedG: number; drift: number; f15: number };

function weekFeatures(games: Game[]): WeekFeatures {
  const elig = games.filter((g) => g.visits < 25000);
  const est = games.filter((g) => g.visits >= 25000);
  const estMedG = est.length > 0 ? median(est.map((g) => logSlope(g.daily_visits))) : 0;
  let last3 = 0;
  let first3 = 0;
  for (const g of games) {
    const d = g.daily_visits;
    last3 += sum(d.slice(-3));
    first3 += sum(d.slice(0, 3));
  }
  const drift = first3 > 0 ? last3 / first3 : 1;
  const f15 = elig.length > 0 ? elig.filter((g) => logSlope(g.daily_visits) > 0.15).length / elig.length : 0;
  return { estMedG, drift, f15 };
}

function gameFeatures(g: Game, wf: WeekFeatures): number[] {
  const d = g.daily_visits;
  const last3 = sum(d.slice(-3)) / 3;
  const last7 = sum(d.slice(-7)) / 7;
  const prev3 = d.length >= 6 ? sum(d.slice(-6, -3)) / 3 : last7;
  const nz = d.filter((v) => v > 0);
  const med = nz.length > 0 ? median(nz) : 0;
  const age = g.days_since_release;
  const g14 = logSlope(d);
  const g7 = logSlope(d.slice(-7));
  const wg = weightedLogSlope(d);
  const g3 = prev3 > 0 ? Math.log(Math.max(1, last3) / Math.max(1, prev3)) / 3 : 0;
  const lastDay = d.length > 0 ? d[d.length - 1] : 0;
  const spike = Math.max(1, (d.length > 0 ? Math.max.apply(null, d) : 0) / Math.max(1, med));
  const age3 = age <= 3 ? 1 : 0;
  return [
    g14,
    g7,
    wg,
    g3,
    Math.log1p(last7),
    Math.log1p(last3),
    Math.log1p(lastDay),
    last3 / Math.max(1, last7),
    g.favorites / Math.max(1, g.visits),
    g.avg_session_min,
    Math.log(age),
    Math.log(spike),
    age3,
    age <= 7 ? 1 : 0,
    g14 * Math.log1p(last7),
    age3 * Math.log1p(lastDay),
    Math.log(Math.max(1, 100000 - g.visits)),
    nz.length / 14,
    wf.estMedG,
    wf.drift,
    wf.f15,
  ];
}

// ------------------------------------------------------------------- model

type TreeNode = [number, number, number, number, boolean] | [null, number];
type Weights = { baseline: number; trees: TreeNode[][] };

const weights: Weights = JSON.parse(
  readFileSync(new URL('./weights.json', import.meta.url), 'utf8'),
);

function treeValue(tree: TreeNode[], x: number[]): number {
  let node = 0;
  for (;;) {
    const nd = tree[node];
    if (nd[0] === null) return nd[1];
    const f = nd[0];
    const th = nd[1];
    const left = nd[2];
    const right = nd[3];
    const missingGoLeft = nd[4];
    const v = x[f];
    if (Number.isNaN(v)) {
      node = missingGoLeft ? left : right;
    } else {
      node = v <= th ? left : right;
    }
  }
}

function breakoutProbability(x: number[]): number {
  let raw = weights.baseline;
  for (const tree of weights.trees) raw += treeValue(tree, x);
  return 1 / (1 + Math.exp(-raw));
}

// ------------------------------------------------------- pick-count choice
// Expected checker score for picking the top k (by probability), under
// independent Bernoulli(p) breakouts, computed exactly: A = breakouts among
// the k picks (Poisson-binomial), B = breakouts among the rest. The score's
// gain, given A = a, is a times the p-weighted mean rank weight of the picks.

const RANK_W: number[] = [];
for (let i = 0; i < 10; i++) RANK_W.push(1 / Math.log2(i + 2));
const IDEAL: number[] = [0];
for (let i = 0; i < 10; i++) IDEAL.push(IDEAL[i] + RANK_W[i]);

function poissonBinomial(ps: number[]): number[] {
  const dist: number[] = [1];
  for (const p of ps) {
    const nd: number[] = new Array(dist.length + 1).fill(0);
    for (let i = 0; i < dist.length; i++) {
      nd[i] += dist[i] * (1 - p);
      nd[i + 1] += dist[i] * p;
    }
    for (let i = 0; i < nd.length; i++) dist[i] = nd[i];
  }
  return dist;
}

function bestK(sortedP: number[]): number {
  let bestK = 0;
  let bestE = -1;
  for (let k = 0; k <= 10; k++) {
    let e: number;
    if (k === 0) {
      e = poissonBinomial(sortedP)[0];
    } else {
      const dA = poissonBinomial(sortedP.slice(0, k));
      const dB = poissonBinomial(sortedP.slice(k));
      let sp = 0;
      let spw = 0;
      for (let i = 0; i < k; i++) {
        sp += sortedP[i];
        spw += sortedP[i] * RANK_W[i];
      }
      const wbar = sp > 0 ? spw / sp : 0;
      e = 0;
      for (let a = 0; a < dA.length; a++) {
        if (dA[a] === 0) continue;
        for (let b = 0; b < dB.length; b++) {
          if (dB[b] === 0) continue;
          const m = Math.max(k, Math.min(a + b, 10));
          e += dA[a] * dB[b] * ((a * wbar) / IDEAL[m]);
        }
      }
    }
    if (e > bestE) {
      bestE = e;
      bestK = k;
    }
  }
  return bestK;
}

// ------------------------------------------------------------------- entry

function rankSnapshot(snapshot: { games?: Game[] }): string[] {
  const games = Array.isArray(snapshot.games) ? snapshot.games : [];
  const wf = weekFeatures(games);
  // A week where nothing breaks out: platform drift near flat and the
  // established games shrinking. The only scoring answer is an empty list.
  if (wf.drift < 1.1 && wf.estMedG < -0.018) return [];
  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (typeof g.id !== 'string') continue;
    if (!(g.visits < 25000)) continue;
    const d = Array.isArray(g.daily_visits) ? g.daily_visits : [];
    const gg: Game = {
      id: g.id,
      visits: Number(g.visits) || 0,
      favorites: Number(g.favorites) || 0,
      avg_session_min: Number(g.avg_session_min) || 0,
      days_since_release: Math.max(1, Number(g.days_since_release) || 1),
      daily_visits: d.map((v) => Number(v) || 0),
    };
    scored.push({ id: gg.id, p: breakoutProbability(gameFeatures(gg, wf)) });
  }
  scored.sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : 1));
  const k = bestK(scored.map((s) => s.p));
  return scored.slice(0, k).map((s) => s.id);
}

mkdirSync(OUTPUT_DIR, { recursive: true });
for (const file of readdirSync(INPUT_DIR)) {
  if (!file.endsWith('.in')) continue;
  const id = file.slice(0, -3);
  let ranked: string[] = [];
  try {
    const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
    ranked = rankSnapshot(snapshot);
  } catch {
    ranked = [];
  }
  writeFileSync(join(OUTPUT_DIR, `${id}.out`), `${JSON.stringify({ ranked })}\n`);
}
