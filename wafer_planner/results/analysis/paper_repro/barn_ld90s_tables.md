## BARN 260, robot ld90s (acc / 1), paper baselines with fixed dynoplan (-O3, v/w bound penalty, no yaw abort),
tuned db-A* (0.4, 2000) / iDb-A* (1.0, 200) (delta, N), same free-time DDP

|                                 |    db-A* |   iDb-A* (first) |   iDb-A* (best) |   grid A* (90% speed) |
|:--------------------------------|---------:|-----------------:|----------------:|----------------------:|
| Coarse path found (%)           |   93.846 |          100     |         100     |               100     |
| Feasible (%)                    |   90     |           96.923 |          96.923 |                93.846 |
| Trajectory duration, median (s) |    8.2   |            7.5   |           5.4   |                 5.7   |
| Trajectory duration, mean (s)   |    8.652 |            8.416 |           5.778 |                 5.94  |
| Dimensionless jerk, median      | 1474.09  |          536.579 |         394.727 |               333.806 |
| Reversing (% of trajectories)   |   21.795 |           22.619 |          10.714 |                13.115 |
| Reversing distance, mean (m)    |    0.048 |            0.044 |           0.015 |                 0.018 |
| Computation time, median (s)    |    1.515 |            0.239 |           0.507 |                 0.048 |
| Computation time, p90 (s)       |    6.083 |            0.726 |           2.116 |                 0.119 |

## Paired by map (this / reference)

|                                | db-A* / grid A* (90% speed)   | iDb-A* (first) / grid A* (90% speed)   | iDb-A* (best) / grid A* (90% speed)   |
|:-------------------------------|:------------------------------|:---------------------------------------|:--------------------------------------|
| both feasible                  | 226                           | 244                                    | 244                                   |
| only ref                       | 18                            | 0                                      | 0                                     |
| only this                      | 8                             | 8                                      | 8                                     |
| McNemar p                      | 0.07551869750022888           | 0.0078125                              | 0.0078125                             |
| cost ratio, median             | 1.322004608294931             | 1.276143790849673                      | 0.9600000000000002                    |
| cost ratio, geo-mean           | 1.4201135373833174            | 1.3694302412151198                     | 0.9619050060159574                    |
| cost p                         | 9.931340249275633e-39         | 4.245131685651516e-41                  | 1.398596903178069e-17                 |
| dimless ratio, median          | 1.3460463429503144            | 1.2343782221711959                     | 1.214395027638286                     |
| dimless ratio, geo-mean        | 2.386119434097566             | 2.3326207611677527                     | 1.1005499927375566                    |
| dimless p                      | 6.012344948960285e-18         | 2.667857070457843e-16                  | 3.70485063580572e-09                  |
| reversing only ref / only this | 7 / 27                        | 8 / 32                                 | 11 / 3                                |
