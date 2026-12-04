# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/arwin0204/undervisited-radar-rank-the-next-roblox-breakout/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/arwin0204/undervisited-radar-rank-the-next-roblox-breakout/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and ranks the
under-25,000-visit games most likely to pass 100,000 visits within the
next 30 days, likeliest first.

## How it works

For every eligible game the program measures:

- **growth** — a log-linear trend fitted to its 14 daily visit counts, plus
  the recent trend over the last 5 days and the last-day step;
- **level** — a robust recent level (median of the last 5 non-zero days),
  so a single spike day cannot inflate a game;
- **staying power** — favorites share and average session length, which
  the practice data shows separate games whose growth lasts from games
  whose growth fades;
- **spike-robustness** — max/median daily visits and the floor of the
  recent days, to tell steady climbers apart from one-day wonders;
- **age and launch shape** — new launches carry little history, so their
  probability is discounted.

A ridge regression fitted on the kit's 12 public practice snapshots
predicts log(future 30-day visits / recent level) for each game; combined
with the regression's residual spread this gives the probability that the
game reaches 100,000 visits. Games with probability >= 0.20 are picked,
best first, at most 10.

A week-level check guards the "nothing broke out" weeks: the median
week-over-week growth of the established games (25,000+ visits) is
~0.84–0.87 in practice weeks where nothing broke out versus >= 0.92 in
weeks with breakouts. Below 0.89 the program answers with an empty list.

## Run it

```sh
python3 main.py
```

The program reads every `*.in` snapshot in `$MAKEFUN_INPUT_DIR`
(default `/input`) and writes `{"ranked": [...]}` to the matching
`*.out` file in `$MAKEFUN_OUTPUT_DIR` (default `/output`). Pure Python
standard library, deterministic (two runs write byte-identical output),
no network, no randomness, ~0.1 s per snapshot.

## Practice results

Scored with the kit's own checker on the 12 public practice snapshots
plus the brief example (bar 0.4, except the example at bar 1.0):

| case | score | case | score |
| ---- | ----- | ---- | ----- |
| ex1  | 1.000 | p07  | 0.577 |
| p01  | 0.387 | p08  | 0.855 |
| p02  | 1.000 | p09  | 0.678 |
| p03  | 0.442 | p10  | 1.000 |
| p04  | 0.339 | p11  | 1.000 |
| p05  | 0.586 | p12  | 1.000 |
| p06  | 0.491 |      |       |

11 of 13 pass their bar. Leave-one-snapshot-out validation (model refit
without the tested week) passes the 0.2 bar on 9/9 breakout weeks, the
0.4 bar on 7/9, the 0.6 bar on 3/9, and all 3 nothing-broke-out weeks
with an empty list.

<sub>Entered on [make.fun](https://make.fun/?ref=bosowa123&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
