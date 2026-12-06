# Radar Next Breakout — Undervisited Radar

A gradient-boosted tree forecaster that ranks undervisited Roblox games most
likely to break out past 100,000 visits within 30 days.

Live on make.fun: https://make.fun
Bounty: Undervisited Radar: Rank the Next Roblox Breakout — $500
Rounds: https://make.fun/api/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rounds

## How it works

`main.ts` (Node 22, no dependencies, no network) reads one snapshot JSON
(`{"snapshot_date", "games": [...]}`) from `/input/<id>.in` — or from the
paths given on the command line — and writes `{"ranked": [...]}` with at most
10 eligible game ids (under 25,000 visits) to `/output/<id>.out`.

Each game is scored by 80 gradient-boosted trees (at most 7 leaves each) in
`weights.json`, fitted on the kit's 12 public practice snapshots. Features:
log growth slopes of daily visits (3 / 7 / 14 days), latest level,
acceleration, favorites share, average session length, age, total visits,
required daily run-rate to reach 100k, spike ratio, recent share of visits,
zero days, platform drift, recent level, and two projected 30-day totals.
A pick threshold swept on leave-one-snapshot-out predictions keeps quiet and
no-breakout weeks empty instead of guessing.

## Local check

```sh
node main.ts examples/input/p01.in /tmp/p01.out
node examples/reference/checker/pack/main.ts examples/input/p01.in examples/reference/p01.out /tmp/p01.out
```

## Result on the public examples

13/13 pass with the kit checker (ex1 + 12 practice snapshots, bar 0.4;
leave-one-snapshot-out: 9/12 at bar 0.4). Deterministic: two runs over the
same input write byte-identical output.
