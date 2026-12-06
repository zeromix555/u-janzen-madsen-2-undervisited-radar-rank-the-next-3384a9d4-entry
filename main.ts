// Undervisited Radar: rank under-25k-visit games by predicted 30-day visits.
// Gradient-boosted regression (trees in weights.json) + week-kind picking rule.
// Reads every *.in in MAKEFUN_INPUT_DIR (/input), writes /output/<id>.out.
// Node 22, no dependencies, deterministic.
import { readFileSync, writeFileSync, readdirSync, mkdirSync, existsSync } from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';

const LOG100K = Math.log(100000);
// Week-kind cut points on ctxMedSlope (median log growth slope over all games).
const KIND_CUTS = [-0.06, 0.033, 0.15];
const KIND_K = [0, 3, 5, 10]; // none, quiet, normal, viral
// In quiet weeks growth is scarce, so the ranking also credits the flat-growth
// projection (projGap = log flat 30-day total vs log 100k): a game already close
// to 100k on current daily visits needs little growth to break out.

const log1p = (x: number): number => Math.log(x + 1);
const mean = (a: number[]): number => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
const median = (a: number[]): number => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[Math.floor(s.length / 2)] : 0;
};

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function ols(d: number[]): { slope: number; r2: number } {
  const n = d.length;
  const xs: number[] = [...Array(n).keys()];
  const ys = d.map(log1p);
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  const slope = den ? num / den : 0;
  const icept = my - slope * mx;
  for (let i = 0; i < n; i++) ssTot += (ys[i] - my) * (ys[i] - my);
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    const r = ys[i] - (icept + slope * xs[i]);
    ssRes += r * r;
  }
  return { slope, r2: ssTot ? 1 - ssRes / ssTot : 0 };
}

function projLog(visits: number, lastDay: number, g: number): number {
  let s = visits;
  for (let k = 1; k <= 30; k++) s += lastDay * Math.pow(1 + g, k);
  return Math.log(s + 1);
}

function rawFeats(g: Game): Record<string, number> {
  const d = g.daily_visits;
  const L = d.length;
  const last3 = d.slice(-3);
  const prev3 = d.slice(-6, -3);
  const last7 = d.slice(-7);
  const first7 = d.slice(0, 7);
  const first3 = d.slice(0, 3);
  const mLast3 = mean(last3);
  const mPrev3 = mean(prev3.length ? prev3 : last3);
  const mLast7 = mean(last7);
  const mFirst7 = mean(first7);
  const mFirst3 = mean(first3);
  const slopeShort = log1p(mLast3) - log1p(mPrev3);
  const slopeMed = log1p(mLast7) - log1p(mFirst7);
  const slopeLong = log1p(mLast3) - log1p(mFirst3);
  const o = ols(d);
  const o7 = ols(last7);
  let up = 0;
  let ups = 0;
  for (let i = Math.max(1, L - 7); i < L; i++) {
    ups++;
    if (d[i] > d[i - 1]) up++;
  }
  const needDaily = Math.max(1, (100000 - g.visits) / 30);
  const p0 = projLog(g.visits, d[L - 1], 0);
  const p05 = projLog(g.visits, d[L - 1], 0.05);
  const favRate = g.favorites / Math.max(1, g.visits);
  return {
    logVisits: Math.log(Math.max(1, g.visits)),
    visitsFrac: g.visits / 25000,
    favRate,
    session: g.avg_session_min,
    logAge: Math.log(Math.max(1, g.days_since_release)),
    lastDayLog: log1p(d[L - 1]),
    meanLast3Log: log1p(mLast3),
    meanLast7Log: log1p(mLast7),
    slopeShort,
    slopeMed,
    slopeLong,
    accel: slopeShort - slopeMed,
    spikeRatio: Math.max(...d) / (mean(d) + 1),
    recentShare: last3.reduce((s, v) => s + v, 0) / (d.reduce((s, v) => s + v, 0) + 1),
    activeFrac: d.filter((v) => v > 0).length / L,
    lastVsMean7: d[L - 1] / (mLast7 + 1),
    upFrac: ups ? up / ups : 0,
    sumLog: log1p(d.reduce((s, v) => s + v, 0)),
    olsSlope: o.slope,
    olsSlope7: o7.slope,
    olsR2: o.r2,
    olsR2_7: o7.r2,
    needRatio: Math.log((d[L - 1] + 1) / needDaily),
    needRatio3: Math.log((mLast3 + 1) / needDaily),
    proj0: p0,
    proj05: p05,
    proj10: projLog(g.visits, d[L - 1], 0.1),
    projGap: p0 - LOG100K,
    proj05Gap: p05 - LOG100K,
    favXsess: favRate * g.avg_session_min,
    favXlevel: favRate * log1p(mLast3),
    isNew: g.days_since_release <= 7 ? 1 : 0,
  };
}

type Weights = {
  features: string[];
  init: number;
  lr: number;
  sigma: number;
  trees: { nodes: number[][]; leaves: number[] }[];
};

function loadWeights(): Weights {
  const here = dirname(fileURLToPath(import.meta.url));
  const paths = [join(here, 'weights.json'), join(process.cwd(), 'weights.json')];
  for (const p of paths) {
    try {
      return JSON.parse(readFileSync(p, 'utf8')) as Weights;
    } catch {
      // try next
    }
  }
  throw new Error('weights.json not found');
}

const W = loadWeights();
const FIDX = new Map(W.features.map((n, i) => [n, i]));

function featurize(games: Game[]): { id: string; x: number[] }[] {
  const elig = games.filter((g) => g.visits < 25000);
  const raws = elig.map(rawFeats);
  const medSlope = median(raws.map((r) => r.slopeMed));
  const medLast = median(raws.map((r) => r.lastDayLog));
  const allRaw = games.map(rawFeats);
  const ctx: Record<string, number> = {
    ctxMedSlope: median(allRaw.map((r) => r.slopeMed)),
    ctxMedOls: median(allRaw.map((r) => r.olsSlope)),
    ctxFracUp: mean(allRaw.map((r) => (r.upFrac > 0.5 ? 1 : 0))),
    ctxMedFav: median(allRaw.map((r) => r.favRate)),
    ctxMedSess: median(allRaw.map((r) => r.session)),
    ctxMedLast: median(allRaw.map((r) => r.lastDayLog)),
  };
  return elig.map((g, i) => {
    const r = raws[i];
    const x = W.features.map((n) => {
      if (n === 'relSlopeMed') return r.slopeMed - medSlope;
      if (n === 'relLastDay') return r.lastDayLog - medLast;
      if (n in ctx) return ctx[n];
      return r[n];
    });
    return { id: g.id, x };
  });
}

function applyTree(tree: { nodes: number[][]; leaves: number[] }, x: number[]): number {
  let ni = 0;
  for (;;) {
    const nd = tree.nodes[ni];
    if (nd[0] === -1) return tree.leaves[-nd[2] - 1];
    ni = x[nd[0]] <= nd[1] ? nd[2] : nd[3];
  }
}

function predict(x: number[]): number {
  let s = W.init;
  for (const t of W.trees) s += W.lr * applyTree(t, x);
  return s;
}

function rankSnapshot(games: Game[]): string[] {
  const feats = featurize(games);
  if (feats.length === 0) return [];
  const ctxMedSlope = feats[0].x[FIDX.get('ctxMedSlope') as number];
  let kind = 0;
  if (ctxMedSlope >= KIND_CUTS[2]) kind = 3;
  else if (ctxMedSlope >= KIND_CUTS[1]) kind = 2;
  else if (ctxMedSlope >= KIND_CUTS[0]) kind = 1;
  else kind = 0;
  const k = KIND_K[kind];
  if (k === 0) return [];
  const pgIdx = FIDX.get('projGap') as number;
  const scored = feats
    .map((f) => ({ id: f.id, v: predict(f.x) + (kind === 1 ? 0.25 * f.x[pgIdx] : 0) }))
    .sort((a, b) => b.v - a.v || (a.id < b.id ? -1 : 1));
  return scored.slice(0, k).map((s) => s.id);
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  mkdirSync(outDir, { recursive: true });
  const files = existsSync(inDir) ? readdirSync(inDir).filter((f) => f.endsWith('.in')).sort() : [];
  for (const f of files) {
    const id = basename(f, '.in');
    const snap = JSON.parse(readFileSync(join(inDir, f), 'utf8')) as { games: Game[] };
    const ranked = rankSnapshot(snap.games || []);
    writeFileSync(join(outDir, `${id}.out`), JSON.stringify({ ranked }) + '\n', 'utf8');
  }
}

main();
