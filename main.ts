// Undervisited Radar: rank the next Roblox breakout.
//
// Offline forecaster. A gradient-boosted tree model (80 trees, at most 7
// leaves each) scores every eligible game (under 25,000 visits) by how likely
// it is to pass 100,000 visits within the 30 days after the snapshot, and
// writes the top 10 as a ranked shortlist.
//
// Features per game: log growth slopes of daily visits (last 3 / 7 / 14 days),
// latest level, acceleration, favorites share, average session length, age,
// total visits, required daily run-rate to reach 100k, spike ratio, recent
// share of visits, zero days, platform drift (median 7-day slope across the
// snapshot's eligible games), recent level, and two projected 30-day totals
// (extrapolating the 3-day and 7-day slopes, clipped). The trees were fitted
// on the kit's 12 public practice snapshots; the pick threshold was swept on
// leave-one-snapshot-out predictions so quiet weeks and no-breakout weeks
// stay empty instead of guessing.
//
// Deterministic: no randomness, no clock, no network, no environment input.
// Same input bytes always produce the same output bytes.
//
// Usage (as the grader runs it): node main.ts
//   reads every /input/<id>.in and writes /output/<id>.out.
//   Or: node main.ts <input> <output> for a single snapshot.
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Tree = number | [number, number, Tree, Tree];
type Weights = { v: number; base: number; lr: number; threshold: number; features: number; trees: Tree[] };

const weights: Weights = JSON.parse(readFileSync(new URL('./weights.json', import.meta.url), 'utf8'));

function slopeOf(y: number[]): number {
  const k = y.length;
  if (k < 2) return 0;
  const mt = (k - 1) / 2;
  let my = 0;
  for (const v of y) my += v;
  my /= k;
  let num = 0;
  let den = 0;
  for (let i = 0; i < k; i++) {
    num += (i - mt) * (y[i] - my);
    den += (i - mt) * (i - mt);
  }
  return den === 0 ? 0 : num / den;
}

function mean(a: number[]): number {
  let s = 0;
  for (const v of a) s += v;
  return a.length ? s / a.length : 0;
}

function gameFeatures(g: Game, platSlope: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const logd = d.map((x) => Math.log(x + 1));
  const last = n ? d[n - 1] : 0;
  const meanLast = (k: number): number => mean(d.slice(Math.max(0, n - k)));
  const s3 = slopeOf(logd.slice(Math.max(0, n - 3)));
  const s7 = slopeOf(logd.slice(Math.max(0, n - 7)));
  const s14 = slopeOf(logd);
  const sFirst = slopeOf(logd.slice(0, Math.min(7, n)));
  const sumAll = d.reduce((a, b) => a + b, 0);
  const sumLast3 = d.slice(Math.max(0, n - 3)).reduce((a, b) => a + b, 0);
  const maxd = n ? Math.max(...d) : 0;
  const zeros = d.filter((x) => x === 0).length;
  const need = Math.max(0, 100000 - g.visits) / 30;
  const proj = (s: number): number => {
    const sc = Math.max(-0.02, Math.min(0.12, s));
    let fut = 0;
    let day = last;
    for (let t = 1; t <= 30; t++) {
      day = Math.min(day * Math.exp(sc), last * 4);
      fut += day;
    }
    return (g.visits + fut) / 100000;
  };
  let inc = 0;
  let incN = 0;
  for (let i = Math.max(1, n - 7); i < n; i++) {
    incN++;
    if (d[i] > d[i - 1]) inc++;
  }
  return [
    Math.log1p(last),
    s3,
    s7,
    s14,
    s7 - sFirst,
    g.favorites / Math.max(1, g.visits),
    g.avg_session_min,
    Math.log1p(g.days_since_release),
    Math.log(Math.max(1, g.visits)),
    need / Math.max(1, meanLast(7)),
    maxd / Math.max(1, mean(d)),
    sumLast3 / Math.max(1, sumAll),
    zeros,
    platSlope,
    Math.log1p(meanLast(7)),
    proj(s7),
    proj(s3),
    incN ? inc / incN : 0,
  ];
}

function predict(x: number[]): number {
  let s = weights.base;
  for (const tree of weights.trees) {
    let node: Tree = tree;
    while (Array.isArray(node)) node = x[node[0]] < node[1] ? node[2] : node[3];
    s += weights.lr * node;
  }
  return 1 / (1 + Math.exp(-s));
}

function rankSnapshot(snap: { games: Game[] }): string[] {
  const elig = snap.games.filter((g) => g.visits < 25000);
  const slopes = elig
    .map((g) => {
      const logd = g.daily_visits.map((x) => Math.log(x + 1));
      return slopeOf(logd.slice(Math.max(0, logd.length - 7)));
    })
    .sort((a, b) => a - b);
  const plat = slopes.length ? slopes[Math.floor(slopes.length / 2)] : 0;
  const scored = elig
    .map((g) => ({ id: g.id, p: predict(gameFeatures(g, plat)) }))
    .filter((s) => s.p >= weights.threshold)
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  return scored.slice(0, 10).map((s) => s.id);
}

function runOne(inPath: string, outPath: string): void {
  const snap = JSON.parse(readFileSync(inPath, 'utf8')) as { games: Game[] };
  const ranked = rankSnapshot(snap);
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify({ ranked })}\n`, 'utf8');
}

function main(): void {
  const args = process.argv.slice(2);
  if (args.length >= 2 && existsSync(args[0]) && statSync(args[0]).isDirectory()) {
    const outDir = args[1];
    const files = readdirSync(args[0]).filter((f) => f.endsWith('.in')).sort();
    for (const f of files) runOne(join(args[0], f), join(outDir, `${f.replace(/\.in$/, '')}.out`));
    return;
  }
  if (args.length >= 2) {
    runOne(args[0], args[1]);
    return;
  }
  if (args.length === 1) {
    const id = basename(args[0]).replace(/\.in$/, '');
    runOne(args[0], join('/output', `${id}.out`));
    return;
  }
  const files = readdirSync('/input').filter((f) => f.endsWith('.in')).sort();
  if (files.length === 0) {
    process.stderr.write('no input snapshot found in /input\n');
    process.exit(1);
  }
  for (const f of files) runOne(join('/input', f), join('/output', `${f.replace(/\.in$/, '')}.out`));
}

main();
