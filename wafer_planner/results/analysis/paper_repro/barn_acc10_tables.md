## BARN 260, robot acc10 (acc / 10), paper baselines with fixed dynoplan (-O3, v/w bound penalty, no yaw abort),
tuned db-A* (0.6, 500) / iDb-A* (1.0, 200) (delta, N), same free-time DDP

|                                 |    db-A* |   iDb-A* (first) |   iDb-A* (best) |   grid A* (90% speed) |
|:--------------------------------|---------:|-----------------:|----------------:|----------------------:|
| Coarse path found (%)           |   85     |          100     |         100     |               100     |
| Feasible (%)                    |   78.846 |          100     |         100     |                80.385 |
| Trajectory duration, median (s) |   12.3   |           10.1   |           6.55  |                 6.5   |
| Trajectory duration, mean (s)   |   12.8   |           10.246 |           7.115 |                 6.736 |
| Dimensionless jerk, median      | 9543.34  |         5155.45  |         375.865 |               219.675 |
| Reversing (% of trajectories)   |   66.341 |           52.692 |          16.538 |                11.005 |
| Reversing distance, mean (m)    |    1.866 |            1.623 |           0.605 |                 0.017 |
| Computation time, median (s)    |    0.309 |            0.256 |           0.655 |                 0.085 |
| Computation time, p90 (s)       |    0.692 |            0.679 |           2.283 |                 0.18  |

## Paired by map (this / reference)

|                                | db-A* / grid A* (90% speed)   | iDb-A* (first) / grid A* (90% speed)   | iDb-A* (best) / grid A* (90% speed)   |
|:-------------------------------|:------------------------------|:---------------------------------------|:--------------------------------------|
| both feasible                  | 167                           | 209                                    | 209                                   |
| only ref                       | 42                            | 0                                      | 0                                     |
| only this                      | 38                            | 51                                     | 51                                    |
| McNemar p                      | 0.7375543089843226            | 8.881784197001252e-16                  | 8.881784197001252e-16                 |
| cost ratio, median             | 1.8142857142857143            | 1.486842105263158                      | 0.9843750000000001                    |
| cost ratio, geo-mean           | 1.8375596041517295            | 1.4349102822837598                     | 1.0278941223108005                    |
| cost p                         | 4.8145216267280385e-29        | 4.001189995752028e-32                  | 0.014061641212507017                  |
| dimless ratio, median          | 31.539869983486998            | 8.654596820330529                      | 1.3573403373367503                    |
| dimless ratio, geo-mean        | 17.91852001640165             | 7.334248491733475                      | 1.5594985980129419                    |
| dimless p                      | 9.858340001525412e-26         | 6.594088574908737e-19                  | 2.2459034329183026e-12                |
| reversing only ref / only this | 3 / 101                       | 6 / 92                                 | 9 / 22                                |
