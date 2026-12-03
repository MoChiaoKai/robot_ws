## Paper settings: grid A* / db-A* / iDb-A*, same free-time DDP, BARN 260

|                                 |   grid A* |   db-A* |   iDb-A* (first) |   iDb-A* (best) |
|:--------------------------------|----------:|--------:|-----------------:|----------------:|
| Coarse path found (%)           |   100     |       0 |           90.769 |          90.769 |
| Feasible (%)                    |    94.615 |       0 |           89.231 |          89.231 |
| Trajectory duration, median (s) |     5.1   |     nan |           12.35  |           8.6   |
| Trajectory duration, mean (s)   |     5.283 |     nan |           13.373 |           8.525 |
| Path length (m)                 |     4.708 |     nan |            5.655 |           5.303 |
| Curvature (rad/m)               |     0.325 |     nan |            1.233 |           0.978 |
| Jerk RMS, linear                |     0.607 |     nan |            0.329 |           0.546 |
| Jerk RMS, angular               |     0.983 |     nan |            0.276 |           0.519 |
| Dimensionless jerk              |   230.291 |     nan |        10244.5   |        4449.55  |
| Reversing (% of trajectories)   |    10.163 |     nan |           67.241 |          54.741 |
| Computation time, median (s)    |     0.119 |     nan |            4.546 |          13.936 |
| Computation time, p90 (s)       |     0.34  |     nan |           14.021 |          27.826 |

## Paired by map (this / grid A*)

|                                 | db-A*                  | iDb-A* (first)         | iDb-A* (best)          |
|:--------------------------------|:-----------------------|:-----------------------|:-----------------------|
| both feasible                   | 0                      | 220                    | 220                    |
| only grid                       | 246                    | 26                     | 26                     |
| only this                       | 0                      | 12                     | 12                     |
| McNemar p                       | 1.7686873200833423e-74 | 0.03355243967962451    | 0.03355243967962451    |
| cost ratio, median              | nan                    | 2.313450292397661      | 1.6321160042964553     |
| cost ratio, geo-mean            | nan                    | 2.4232057582900475     | 1.5255575409537048     |
| cost p                          | 1.0                    | 7.565371823584733e-38  | 1.228802133060712e-32  |
| jerk_lin ratio, median          | nan                    | 0.5433537375283382     | 0.8705298260421195     |
| jerk_lin ratio, geo-mean        | nan                    | 0.44448591963772494    | 0.8240379191154015     |
| jerk_lin p                      | 1.0                    | 7.967687939546965e-27  | 2.4034265780115865e-07 |
| jerk_ang ratio, median          | nan                    | 0.286667092386251      | 0.6517281451408834     |
| jerk_ang ratio, geo-mean        | nan                    | 0.27780094772588143    | 0.5632972667616509     |
| jerk_ang p                      | 1.0                    | 1.498238890264449e-36  | 3.363896410063249e-28  |
| dimless ratio, median           | nan                    | 31.75630597450058      | 8.753288674096972      |
| dimless ratio, geo-mean         | nan                    | 26.453714334066984     | 6.513893678257529      |
| dimless p                       | 1.0                    | 2.0679895655548365e-36 | 1.0455156294474027e-27 |
| length ratio, median            | nan                    | 1.182447684583586      | 1.1411238964916637     |
| length ratio, geo-mean          | nan                    | 1.2296614422232406     | 1.1463378782048492     |
| length p                        | 1.0                    | 2.8525766041690747e-36 | 1.5095147373418873e-26 |
| reversing only grid / only this | 0 / 0                  | 4 / 135                | 3 / 107                |
| reversing p                     | 1.0                    | 4.402176408278431e-35  | 3.4193114307046536e-28 |
