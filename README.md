# Undervisited Radar — Roblox Breakout Forecaster

Entry for make.fun's **"Undervisited Radar: Rank the Next Roblox Breakout"**
bounty (`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`).

`main.py` reads one simulated snapshot (`/input/<id>.in`) and writes a
ranked shortlist of at most 10 eligible games (under 25,000 visits) most
likely to pass 100,000 visits within the 30 days after the snapshot, to
`/output/<id>.out` as `{"ranked": [...]}`. Pure Python 3 standard library,
deterministic (byte-identical across runs), no network, runs in ~0.01 s
per snapshot.

## How it works

The hidden snapshots are simulations, so the forecaster is fitted on the
12 public practice snapshots (with their known 30-day outcomes) and
validated leave-one-snapshot-out.

1. **Per-game model.** A linear regression predicts `log(30-day visit
   gain)` from 21 features of each game: recent daily level, 7-day and
   3-day growth ratios, direction of the last 3 days, peak age, spike
   size, log-linear trend slope and residual spread of the 14-day curve,
   favorites share, session length, age, a new-launch flag (and its
   interactions with favorites/session/level), total visits, and the
   platform growth factor of the week. Games are ranked by
   **predicted gain / visits still needed to reach 100k**.
2. **Spike / fade filter.** One-day spikes that are already decaying
   (peak 2+ days ago, last day under half of 3 days ago) and declining
   curves on established games are removed — the simulation's classic
   decoys.
3. **Week-kind adaptation.** The platform growth factor
   `P` = mean platform daily visits over the last 3 days / mean over the
   first 3 days separates the week kinds (practice: nothing weeks
   P ≈ 0.98–1.04, quiet 1.14–1.26, normal 1.31–1.48, viral 1.49–2.09).
   Max picks by P: P < 1.08 → 0 (empty list — nothing breaks out),
   1.08–1.2 → 4, 1.2–1.45 → 6, 1.45–1.7 → 8, ≥ 1.7 → 10. The
   acceptance threshold on predicted gain / need is 0.7 in quiet/normal
   weeks (short, high-precision lists score best there) and 0.5 in viral
   weeks.

## Practice results (kit checker, bar 0.4)

| case | score | | case | score |
|---|---|---|---|---|
| ex1 | 1.000 | | p07 | 0.567 |
| p01 | 0.613 | | p08 | 0.864 |
| p02 | 0.613 | | p09 | 0.724 |
| p03 | 0.469 | | p10 | 1.000 (empty) |
| p04 | 0.553 | | p11 | 1.000 (empty) |
| p05 | 0.510 | | p12 | 1.000 (empty) |
| p06 | 0.275 | | | |

12 of 13 dev cases pass at bar 0.4 (92/100 dev points). Leave-one-
snapshot-out validation gave the same picture: all 9 breakout weeks
score ≥ 0.27, all 3 nothing-weeks return the empty list. Scores at the
hidden bars 0.2 / 0.4 / 0.6: 9 / 8 / 4 of 9 breakout weeks.

## Files

- `main.py` — the forecaster (entrypoint).
- `README.md` — this file.
- `LICENSE` — MIT.
