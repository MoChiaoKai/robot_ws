# Unified comparison, BARN 260: all front ends through the same stable DDP (C0)

C0 = time-search DDP, 49 rate steps + continuation + noise 0 (dynoplan build_release). iDb-A* row = its best solution (already optimized by its own free-time DDP) re-optimized with C0; its front-end time includes its own DDP. TIP db-A* = my method (TIP library + GPU db-A* with top-K fallback).

## jackal

|                                 |   grid A* |    db-A* |   iDb-A* |   TIP db-A* (s0) |   TIP db-A* (s1) |   TIP db-A* (s2) |
|:--------------------------------|----------:|---------:|---------:|-----------------:|-----------------:|-----------------:|
| Coarse / initial path found (%) |   100     |   71.923 |  100     |          100     |          100     |          100     |
| Feasible (%)                    |   100     |   71.923 |  100     |          100     |           99.615 |           99.231 |
| Duration, median (s)            |     3.9   |    6.9   |    4.2   |            3.9   |            4     |            3.9   |
| Duration, mean (s)              |     3.988 |    7.852 |    4.857 |            3.999 |            4.002 |            3.97  |
| Jerk RMS linear, median         |     1.383 |    1.36  |    1.424 |            1.346 |            1.341 |            1.348 |
| Jerk RMS angular, median        |     2.064 |    1.121 |    1.519 |            1.877 |            1.821 |            1.854 |
| Dimensionless jerk, median      |   236.477 | 7805.17  |  617.082 |          199.548 |          208.062 |          203.294 |
| Reversing (% traj)              |    12.308 |   74.866 |   41.538 |            9.615 |           10.039 |            9.302 |
| Front-end time, median (s)      |     0.006 |    0.254 |    0.624 |            0.002 |            0.003 |            0.002 |
| DDP time, median (s)            |     0.164 |    0.915 |    0.214 |            0.114 |            0.164 |            0.164 |
| Total time, median (s)          |     0.169 |    1.977 |    0.888 |            0.121 |            0.166 |            0.166 |
| Total time, p90 (s)             |     0.376 |    5.561 |    3.463 |            0.628 |            0.65  |            0.643 |

### jackal: paired by map (this / grid A*)

|                          |   db-A* / grid |   iDb-A* / grid |   TIP db-A* (s0) / grid |   TIP db-A* (s1) / grid |   TIP db-A* (s2) / grid |
|:-------------------------|---------------:|----------------:|------------------------:|------------------------:|------------------------:|
| both feasible            |       187      |        260      |                260      |                259      |                258      |
| only grid                |        73      |          0      |                  0      |                  1      |                  2      |
| only this                |         0      |          0      |                  0      |                  0      |                  0      |
| McNemar p                |         0      |          1      |                  1      |                  1      |                  0.5    |
| cost ratio, geo-mean     |         1.8453 |          1.1826 |                  0.9998 |                  1.0013 |                  0.9966 |
| cost p                   |         0      |          0      |                  0.1704 |                  0.1304 |                  0.0311 |
| jerk_lin ratio, geo-mean |         0.8271 |          1.0146 |                  0.9252 |                  0.9406 |                  0.939  |
| jerk_lin p               |         0.3273 |          0.535  |                  0.0003 |                  0.0015 |                  0.0006 |
| jerk_ang ratio, geo-mean |         0.5892 |          0.7375 |                  0.921  |                  0.9339 |                  0.9334 |
| jerk_ang p               |         0      |          0      |                  0.0135 |                  0.0177 |                  0.013  |
| dimless ratio, geo-mean  |        17.9013 |          2.4619 |                  0.846  |                  0.8805 |                  0.8499 |
| dimless p                |         0      |          0      |                  0      |                  0      |                  0      |

### jackal: reference, paper pipelines with their own free-time DDP (12-04/05)

|                            |   grid A* |    db-A* |   iDb-A* (first) |   iDb-A* (best) |   grid A* (90% speed) |
|:---------------------------|----------:|---------:|-----------------:|----------------:|----------------------:|
| Feasible (%)               |    95     |   65.769 |          100     |         100     |                95.769 |
| Duration, median (s)       |     5.1   |   11.4   |            9.25  |           5.6   |                 5.1   |
| Dimensionless jerk, median |   230.676 | 9294.28  |         7423.72  |         636.596 |               229.934 |
| Reversing (% traj)         |    10.121 |   76.608 |           68.846 |          41.154 |                10.442 |
| Total time, median (s)     |     0.027 |    0.994 |            0.215 |           0.624 |                 0.028 |

## ld90

|                                 |   grid A* |    db-A* |   iDb-A* |   TIP db-A* (s0) |   TIP db-A* (s1) |   TIP db-A* (s2) |
|:--------------------------------|----------:|---------:|---------:|-----------------:|-----------------:|-----------------:|
| Coarse / initial path found (%) |   100     |   93.846 |   96.923 |          100     |          100     |          100     |
| Feasible (%)                    |    96.154 |   93.846 |   96.923 |           95.769 |           96.538 |           96.923 |
| Duration, median (s)            |     4.9   |    5.35  |    4.9   |            4.9   |            4.9   |            4.9   |
| Duration, mean (s)              |     5.047 |    5.915 |    5.067 |            5.022 |            5.031 |            5.03  |
| Jerk RMS linear, median         |     1.855 |    1.891 |    1.861 |            1.871 |            1.875 |            1.869 |
| Jerk RMS angular, median        |     3.585 |    2.902 |    2.862 |            3.941 |            4.028 |            3.743 |
| Dimensionless jerk, median      |  2285.08  | 2606.36  | 2203.09  |         2331.52  |         2341.12  |         2305.94  |
| Reversing (% traj)              |     1.6   |   11.475 |    2.381 |            0     |            0.398 |            0     |
| Front-end time, median (s)      |     0.007 |    1.257 |    0.507 |            0.002 |            0.002 |            0.002 |
| DDP time, median (s)            |     0.364 |    1.016 |    0.364 |            1.166 |            1.341 |            1.216 |
| Total time, median (s)          |     0.369 |    2.984 |    0.922 |            1.119 |            1.268 |            1.167 |
| Total time, p90 (s)             |     1.022 |    8.212 |    3.208 |            3.621 |            3.872 |            3.612 |

### ld90: paired by map (this / grid A*)

|                          |   db-A* / grid |   iDb-A* / grid |   TIP db-A* (s0) / grid |   TIP db-A* (s1) / grid |   TIP db-A* (s2) / grid |
|:-------------------------|---------------:|----------------:|------------------------:|------------------------:|------------------------:|
| both feasible            |       242      |        250      |                247      |                249      |                250      |
| only grid                |         8      |          0      |                  3      |                  1      |                  0      |
| only this                |         2      |          2      |                  2      |                  2      |                  2      |
| McNemar p                |         0.1094 |          0.5    |                  1      |                  1      |                  0.5    |
| cost ratio, geo-mean     |         1.1363 |          1.0014 |                  0.9941 |                  0.9956 |                  0.9955 |
| cost p                   |         0      |          0.9604 |                  0      |                  0      |                  0      |
| jerk_lin ratio, geo-mean |         1.118  |          1.073  |                  1.1695 |                  1.149  |                  1.1338 |
| jerk_lin p               |         0.0034 |          0.3875 |                  0.0005 |                  0.0041 |                  0.0062 |
| jerk_ang ratio, geo-mean |         0.9129 |          0.9526 |                  1.2616 |                  1.2589 |                  1.1944 |
| jerk_ang p               |         0.016  |          0.2023 |                  0      |                  0      |                  0.002  |
| dimless ratio, geo-mean  |         2.4253 |          1.1399 |                  1.3131 |                  1.2761 |                  1.2416 |
| dimless p                |         0      |          0.4166 |                  0.0048 |                  0.0112 |                  0.019  |

### ld90: reference, paper pipelines with their own free-time DDP (12-04/05)

|                            |    db-A* |   iDb-A* (first) |   iDb-A* (best) |   grid A* (90% speed) |
|:---------------------------|---------:|-----------------:|----------------:|----------------------:|
| Feasible (%)               |   90     |           96.923 |          96.923 |                93.846 |
| Duration, median (s)       |    8.2   |            7.5   |           5.4   |                 5.7   |
| Dimensionless jerk, median | 1474.09  |          536.579 |         394.727 |               333.806 |
| Reversing (% traj)         |   21.795 |           22.619 |          10.714 |                13.115 |
| Total time, median (s)     |    1.515 |            0.239 |           0.507 |                 0.048 |
