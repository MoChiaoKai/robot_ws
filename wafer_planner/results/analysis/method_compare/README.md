# grid A* vs. paper db-A* / iDb-A* vs. my method (TIP db-A*): BARN, fab (SMAT2022), paper maps

All front ends feed **the same DDP** (C0: time search with 49 rate steps + continuation + noise 0, `dynoplan build_release`). Every number below is measured on the final trajectory after that DDP.

| Method | Front end |
|---|---|
| grid A* | Deterministic. Grid A* with inflated radius, speed profile at 90 % of the limits. |
| db-A\*, iDb-A\* | Paper settings, from `paper_repro.py`. For iDb-A\*, its best solution after its own free-time DDP is taken and re-optimized with C0. |
| TIP db-A\* (mine) | Main configuration, 3 library seeds. |

Robots: **LD-90** (main) and Jackal.

## Data sources

| Benchmark | Report | Script |
|---|---|---|
| BARN, 260 test maps | `../unified/tables.md` | `experiments/unified_compare.py` |
| Fab: SMAT2022, 40 load-port docking tasks | `../smat/paper_methods.md` (grid / TIP: `../smat/tables.md`) | `experiments/smat_paper.py`, `smat_compare.py` |
| Paper maps: bugtrap, kink, parallelpark | `../unified/paper_maps.md` | `experiments/paper_maps_unified.py` |

Figures: `<robot>_{barn,smat,paper}.png`, from `experiments/plot_method_compare.py`.
- Layout: one row per map, one column per method.
- Red path segment = reversing. Thin outline = car footprint every 1 s.
- For db-A\* and iDb-A\*, the run with the median duration is shown.

## LD-90

**BARN (260 maps).** Paired ratios are this method ÷ grid A\*, as geometric means.

| | grid A\* | db-A\* | iDb-A\* | TIP (mine) |
|---|---|---|---|---|
| Feasible | 96.2 % | 93.8 % | 96.9 % | 95.8–96.9 % |
| Duration (÷ grid) | 1 | ×1.14 | ×1.00 | ×0.995 |
| Dimensionless jerk (÷ grid) | 1 | ×2.43 | ×1.14 (n.s.) | ×1.24–1.31 * |
| Reversing (% of trajectories) | 1.6 | 11.5 | 2.4 | 0–0.4 |
| Total time, median | 0.37 s | 3.0 s | 0.92 s | 1.1–1.3 s ** |

\* All of this difference comes from duration. At exactly equal duration, TIP ties grid A\* (dimensionless ×0.93, n.s.; `../ddp_c0/matched_sym2.md`).
\*\* TIP search takes 2 ms; the DDP on its paths takes longer (1.2 s vs. 0.36 s for grid A\*).

**Fab: SMAT2022 (40 tasks)**
- db-A\* and iDb-A\*: 3 runs per task.
- TIP: 3 library seeds.

| | grid A\* | db-A\* | iDb-A\* | TIP (mine) |
|---|---|---|---|---|
| Success (all runs) | 100 % | **0 %** (30 s search limit) | 69 % (32/40 tasks solved ≥ once) | 85 % (seed 0 and seed 2: 100 %; seed 1: 22/40, fails at the docked start) |
| Duration (÷ grid, both feasible) | 1 | – | ×0.995 | ×1.02 |
| Dimensionless jerk (÷ grid, unmatched duration) | 1 | – | ×0.84 | ×0.98 |
| Total time, median | 3.0 s | – | 10.7 s | **0.65 s** |

- At exactly equal duration, TIP is jerkier than grid A\* when the time is at the feasibility limit: dimensionless ×1.9–2.4 (`../smat/matched.md`).
- With ≥ 20 % time slack and the jerk-model DDP, they tie (`../smat/jerk_ddp.md`).

**Paper maps.** Success = runs feasible after C0. db-A\* / iDb-A\*: 10 runs each; TIP: 3 seeds.

| | grid A\* | db-A\* | iDb-A\* | TIP (mine) |
|---|---|---|---|---|
| bugtrap | 9.5 s | 0/10 | 0/10 | 2/3, 9.6 s |
| kink | 16.6 s (squeezes through the 0.6 m corridor) | 10/10, 9.5 s | 0/10 | 3/3, 9.5 s (detour) |
| parallelpark | 2.3 s | 10/10, 2.3 s | 10/10, 2.3 s | 2/3, 2.3 s |

## Jackal

**BARN.**
- db-A\* is clearly worse: 72 % feasible, duration ×1.85.
- iDb-A\* is worse: duration ×1.18, dimensionless jerk ×2.46, 42 % of trajectories reverse.
- TIP:
  - ties grid A\* on feasibility and duration;
  - is **smoother**: dimensionless ×0.85–0.88, also at exactly equal duration;
  - reverses less (9–10 % of trajectories vs. 12 %).

**SMAT.**

| | db-A\* | iDb-A\* | TIP |
|---|---|---|---|
| Success | 0 % | 87.5 % (35/40 tasks) | 100 % |
| Duration (÷ grid) | – | ×1.08 | ×1.04 |
| Dimensionless jerk (÷ grid) | – | ×0.98 | ×0.62 |
| Trajectories with reversing | – | 85 % | 53 % (grid 12.5 %) |
| Total time | – | 10.1 s | 2.8 s |

**Paper maps.**
- bugtrap: iDb-A\* 8.9 s < TIP 9.7 s < grid A\* 13.3 s < db-A\* 18.3 s. TIP drives almost entirely in reverse there.
- kink: grid A\* goes through the corridor in 6.3 s; the db-A\* family detours (about 10 s).

## Summary

- **TIP vs. grid A\*.**
  - BARN: equal on feasibility and duration. Smoother on Jackal; a tie on LD-90 at equal duration.
  - Fab (SMAT): close, but slightly worse on LD-90 when time is tight. One library seed fails at docked starts.
- **TIP vs. paper db-A\*.** Better everywhere. db-A\* fails on all 40 fab tasks and on bugtrap.
- **TIP vs. paper iDb-A\*.**
  - On LD-90 BARN, iDb-A\* ties both TIP and grid A\*.
  - On fab, iDb-A\* fails 31 % of runs (LD-90) and needs 10 s.
  - On LD-90, iDb-A\* fails bugtrap and kink.
  - On Jackal, iDb-A\* is worse on BARN and reverses a lot.
  - TIP solves every map in one pass, in about 1 s in total.
