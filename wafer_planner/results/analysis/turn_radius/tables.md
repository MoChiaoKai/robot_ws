## Jackal without turning in place (|w| <= |v| / 0.5), same time-search DDP

### barn (260 maps)

|                                       |   grid A* |   db-A* (s0) |   db-A* (s1) |   db-A* (s2) |   db-A* (in-place lib) |
|:--------------------------------------|----------:|-------------:|-------------:|-------------:|-----------------------:|
| Coarse path found (%)                 |   100     |       98.462 |       98.462 |       98.846 |                100     |
| Feasible (%)                          |    98.077 |       95.769 |       94.615 |       95.385 |                 97.692 |
| Trajectory duration, median (s)       |     4.2   |        4.2   |        4.2   |        4.2   |                  4.2   |
| Trajectory duration, mean (s)         |     4.482 |        4.535 |        4.557 |        4.559 |                  4.737 |
| Path length (m)                       |     4.768 |        4.771 |        4.772 |        4.769 |                  4.771 |
| Dimensionless jerk                    |   243.91  |      193.339 |      193.155 |      188.822 |                195.186 |
| Reversing (% of trajectories)         |    10.98  |        5.221 |        7.317 |        6.452 |                  7.48  |
| Max turn violation of output (rad/s)  |     0.008 |        0.009 |        0.01  |        0.01  |                  0.01  |
| Coarse paths violating turn limit (%) |    99.231 |        0     |        0     |        0     |                 40.385 |
| DDP time, median (s)                  |     0.303 |        0.243 |        0.224 |        0.22  |                  0.267 |

### barn, paired by map (this / grid A*)

|                       |   db-A* (s0) |   db-A* (s1) |   db-A* (s2) |   db-A* (in-place lib) |
|:----------------------|-------------:|-------------:|-------------:|-----------------------:|
| both feasible         |     244      |     241      |     243      |               249      |
| only grid             |      11      |      14      |      12      |                 6      |
| only this             |       5      |       5      |       5      |                 5      |
| McNemar p             |       0.2101 |       0.0636 |       0.1435 |                 1      |
| cost ratio, median    |       1      |       1      |       1.0227 |                 1.0208 |
| cost p                |       0.1656 |       0.5826 |       0.1942 |                 0.0226 |
| dimless ratio, median |       1.0001 |       1.0007 |       1.0001 |                 1.0008 |
| dimless p             |       0.7429 |       0.6897 |       0.9187 |                 0.2945 |
| length ratio, median  |       1      |       1      |       1      |                 1      |
| length p              |       0.0268 |       0.0431 |       0.0104 |                 0.1224 |

### paper (3 maps)

|                                       |    grid A* |   db-A* (s0) |   db-A* (s1) |   db-A* (s2) |   db-A* (in-place lib) |
|:--------------------------------------|-----------:|-------------:|-------------:|-------------:|-----------------------:|
| Coarse path found (%)                 |    100     |       66.667 |       66.667 |       66.667 |                      0 |
| Feasible (%)                          |     66.667 |       66.667 |       33.333 |       33.333 |                      0 |
| Trajectory duration, median (s)       |      4.25  |        9.5   |        1.9   |        1.7   |                    nan |
| Trajectory duration, mean (s)         |      4.25  |        9.5   |        1.9   |        1.7   |                    nan |
| Path length (m)                       |      3.759 |        6.504 |        1.492 |        1.41  |                    nan |
| Dimensionless jerk                    | 198458     |    93925.6   |     8557.09  |     6531.18  |                    nan |
| Reversing (% of trajectories)         |     50     |       50     |      100     |        0     |                    nan |
| Max turn violation of output (rad/s)  |      0.001 |        0     |        0     |        0     |                    nan |
| Coarse paths violating turn limit (%) |    100     |        0     |        0     |        0     |                      0 |
| DDP time, median (s)                  |      0.892 |        0.69  |        0.39  |        0.52  |                    nan |
