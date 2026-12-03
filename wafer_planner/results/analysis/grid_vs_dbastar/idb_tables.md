## grid A* vs iDb-A* (BARN 260, same dynoplan DDP settings)

|                                 |   grid A* |   iDb-A* (first) |   iDb-A* (best) |   db-A* (main) |
|:--------------------------------|----------:|-----------------:|----------------:|---------------:|
| Feasible (%)                    |    98.846 |          100     |         100     |         99.103 |
| Trajectory duration, median (s) |     4.2   |            4.9   |           4.2   |          4.2   |
| Trajectory duration, mean (s)   |     4.358 |            5.823 |           4.618 |          4.661 |
| Path length (m)                 |     4.71  |            4.835 |           4.769 |          4.731 |
| Curvature (rad/m)               |     0.331 |            0.378 |           0.326 |          0.321 |
| Jerk RMS, linear                |     1.192 |            0.971 |           1.153 |          0.967 |
| Jerk RMS, angular               |     1.538 |            0.975 |           1.479 |          1.287 |
| Dimensionless jerk              |   233.267 |          270.59  |         206.228 |        198.823 |
| Reversing (% of trajectories)   |    12.84  |           28.846 |          17.308 |          8.797 |
| Computation time, median (s)    |     0.236 |            1.477 |           2.286 |          0.21  |
| Computation time, p90 (s)       |     0.736 |            6.451 |           9.973 |          1.124 |

## Paired by map (iDb-A* / grid A*)

|                          | 0      | 1       |
|:-------------------------|:-------|:--------|
| idb                      | first  | best    |
| both                     | 257    | 257     |
| only_grid                | 0      | 0       |
| only_idb                 | 3      | 3       |
| mcnemar_p                | 0.25   | 0.25    |
| cost ratio med           | 1.1136 | 1.0     |
| cost geo                 | 1.2359 | 1.0302  |
| cost p                   | 0.0    | 0.3286  |
| jerk_lin ratio med       | 0.9053 | 1.0036  |
| jerk_lin geo             | 0.7548 | 0.999   |
| jerk_lin p               | 0.0    | 0.3886  |
| jerk_ang ratio med       | 0.7145 | 1.0002  |
| jerk_ang geo             | 0.5983 | 0.8841  |
| jerk_ang p               | 0.0    | 0.0494  |
| dimless ratio med        | 1.009  | 1.0023  |
| dimless geo              | 1.8542 | 1.1456  |
| dimless p                | 0.0    | 0.0     |
| length ratio med         | 1.0001 | 1.0     |
| length geo               | 1.0465 | 1.0205  |
| length p                 | 0.0    | 0.0     |
| rev only grid / only idb | 9 / 49 | 14 / 24 |
