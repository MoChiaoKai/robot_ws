## BARN 260, robot ld90v09 (acc / 1), paper baselines with fixed dynoplan (-O3, v/w bound penalty, no yaw abort),
tuned db-A* (0.4, 2000) / iDb-A* (1.0, 200) (delta, N), same free-time DDP

|                                 |   db-A* |   iDb-A* (first) |   iDb-A* (best) |   grid A* (90% speed) |
|:--------------------------------|--------:|-----------------:|----------------:|----------------------:|
| Coarse path found (%)           |  97.308 |           99.231 |          99.231 |               100     |
| Feasible (%)                    |  95.769 |           95.769 |          95.769 |                93.846 |
| Trajectory duration, median (s) |   7.8   |            8     |           6.8   |                 7     |
| Trajectory duration, mean (s)   |   8.315 |            8.732 |           7.045 |                 7.192 |
| Dimensionless jerk, median      | 694.437 |         1043.68  |        1393.87  |               931.298 |
| Reversing (% of trajectories)   |  14.458 |           23.293 |           9.639 |                11.066 |
| Reversing distance, mean (m)    |   0.022 |            0.045 |           0.012 |                 0.015 |
| Computation time, median (s)    |   1.692 |            0.24  |           0.447 |                 0.07  |
| Computation time, p90 (s)       |   7.302 |            0.712 |           1.766 |                 0.149 |

## Paired by map (this / reference)

|                                | db-A* / grid A* (90% speed)   | iDb-A* (first) / grid A* (90% speed)   | iDb-A* (best) / grid A* (90% speed)   |
|:-------------------------------|:------------------------------|:---------------------------------------|:--------------------------------------|
| both feasible                  | 241                           | 241                                    | 241                                   |
| only ref                       | 3                             | 3                                      | 3                                     |
| only this                      | 8                             | 8                                      | 8                                     |
| McNemar p                      | 0.2265625                     | 0.2265625                              | 0.2265625                             |
| cost ratio, median             | 1.0967741935483872            | 1.0972222222222223                     | 0.983606557377049                     |
| cost ratio, geo-mean           | 1.139052816791456             | 1.1848400768719942                     | 0.9762045723630167                    |
| cost p                         | 4.046470466707776e-37         | 3.952269686513981e-33                  | 4.6772776488462915e-25                |
| dimless ratio, median          | 0.7367142874701857            | 0.965930754074638                      | 1.3288568319500382                    |
| dimless ratio, geo-mean        | 0.8116730276085206            | 1.3640795326175106                     | 1.2418930320737154                    |
| dimless p                      | 1.0383353193854082e-07        | 0.29247126549729663                    | 3.3869377215803453e-15                |
| reversing only ref / only this | 6 / 11                        | 7 / 37                                 | 8 / 4                                 |
