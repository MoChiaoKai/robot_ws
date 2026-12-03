## grid A* vs db-A* (main config), same dynoplan DDP, BARN 260

db-A*: 3 library seeds (780 runs); grid A*: 1 run per map (260).

|                                 |   grid A* |   db-A* |
|:--------------------------------|----------:|--------:|
| Coarse path found (%)           |   100     | 100     |
| DDP feasible (%)                |    98.846 |  99.103 |
| Trajectory duration, median (s) |     4.2   |   4.2   |
| Trajectory duration, mean (s)   |     4.358 |   4.661 |
| Path length (m)                 |     4.71  |   4.731 |
| Curvature (rad/m)               |     0.331 |   0.321 |
| Jerk RMS, linear                |     1.192 |   0.967 |
| Jerk RMS, angular               |     1.538 |   1.287 |
| Dimensionless jerk              |   233.267 | 198.823 |
| Reversing (% of trajectories)   |    12.84  |   8.797 |
| Coarse duration, median (s)     |     4.5   |   4.3   |
| Coarse search time, median (ms) |     5.5   |   2.173 |
| DDP time, median (s)            |     0.231 |   0.208 |
| Computation time, median (s)    |     0.236 |   0.21  |

## Paired by map (each db-A* seed vs grid A*)

|   seed |   both |   only_grid |   only_dbastar |   mcnemar_p |   cost ratio (db/grid, median) |   cost p |   jerk_lin ratio (db/grid, median) |   jerk_lin p |   jerk_ang ratio (db/grid, median) |   jerk_ang p |   dimless ratio (db/grid, median) |   dimless p |   length ratio (db/grid, median) |   length p |
|-------:|-------:|------------:|---------------:|------------:|-------------------------------:|---------:|-----------------------------------:|-------------:|-----------------------------------:|-------------:|----------------------------------:|------------:|---------------------------------:|-----------:|
|      0 |    256 |           1 |              2 |           1 |                         1      |   0.027  |                             0.9324 |       0.0002 |                             0.9173 |       0.0001 |                            1.0007 |      0.1503 |                                1 |     0.0013 |
|      1 |    255 |           2 |              3 |           1 |                         1.0233 |   0.0024 |                             0.9143 |       0      |                             0.9072 |       0      |                            1.0002 |      0.9008 |                                1 |     0.0032 |
|      2 |    254 |           3 |              3 |           1 |                         1.023  |   0.0026 |                             0.8763 |       0      |                             0.8597 |       0      |                            1.0011 |      0.1008 |                                1 |     0.0002 |
