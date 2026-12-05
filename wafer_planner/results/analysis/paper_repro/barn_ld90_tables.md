## BARN 260, robot ld90 (acc / 1), paper baselines with fixed dynoplan (-O3, v/w bound penalty, no yaw abort),
tuned db-A* (0.4, 2000) / iDb-A* (1.0, 200) (delta, N), same free-time DDP

|                                 |   db-A* |   iDb-A* (first) |   iDb-A* (best) |   grid A* (90% speed) |
|:--------------------------------|--------:|-----------------:|----------------:|----------------------:|
| Coarse path found (%)           | 100     |          100     |         100     |               100     |
| Feasible (%)                    |  98.077 |          100     |         100     |                97.692 |
| Trajectory duration, median (s) |   7.5   |            7.1   |           5.4   |                 5.6   |
| Trajectory duration, mean (s)   |   7.893 |            7.637 |           5.615 |                 5.824 |
| Dimensionless jerk, median      | 403.388 |          323.4   |         294.091 |               238.124 |
| Reversing (% of trajectories)   |  19.608 |           13.462 |           7.692 |                11.417 |
| Reversing distance, mean (m)    |   0.033 |            0.025 |           0.009 |                 0.015 |
| Computation time, median (s)    |   1.502 |            0.196 |           0.425 |                 0.047 |
| Computation time, p90 (s)       |   5.618 |            0.638 |           1.449 |                 0.104 |

## Paired by map (this / reference)

|                                | db-A* / grid A* (90% speed)   | iDb-A* (first) / grid A* (90% speed)   | iDb-A* (best) / grid A* (90% speed)   |
|:-------------------------------|:------------------------------|:---------------------------------------|:--------------------------------------|
| both feasible                  | 249                           | 254                                    | 254                                   |
| only ref                       | 5                             | 0                                      | 0                                     |
| only this                      | 6                             | 6                                      | 6                                     |
| McNemar p                      | 1.0                           | 0.03125                                | 0.03125                               |
| cost ratio, median             | 1.2678571428571428            | 1.1984848484848485                     | 0.9591836734693877                    |
| cost ratio, geo-mean           | 1.3399212563336809            | 1.2813819370401835                     | 0.9599572706680414                    |
| cost p                         | 1.8129774337847186e-42        | 5.4914028954352195e-42                 | 1.8307765098731478e-21                |
| dimless ratio, median          | 1.1993506412259227            | 1.11097224195821                       | 1.2457930456458852                    |
| dimless ratio, geo-mean        | 1.8996918577028812            | 1.5681264450165668                     | 1.1009948274569776                    |
| dimless p                      | 7.033815367562602e-11         | 4.543551820313386e-07                  | 5.999424883030556e-11                 |
| reversing only ref / only this | 11 / 32                       | 12 / 16                                | 14 / 5                                |
