## Paper benchmark reproduction, robot = uni2, 10 trials, 120 s, single core, dynoplan -O3

| algorithm     | map            |   p |   t^st median (s) |   J^st median (s) |   J^f median (s) |   dimless jerk (final) |   reversing m (final) | paper p / t^st / J^st / J^f   |
|:--------------|:---------------|----:|------------------:|------------------:|-----------------:|-----------------------:|----------------------:|:------------------------------|
| iDb-A*        | bugtrap_0      |   1 |             2.68  |             25.4  |            25.1  |              62058.1   |                 9.749 | 1.0 / 1.2 / 25.2 / 25.0       |
| db-A*         | bugtrap_0      |   1 |            17.398 |             25.1  |            25.1  |              43783.6   |                 9.73  |                               |
| grid A* + DDP | bugtrap_0      |   1 |             0.643 |             32.65 |            32.65 |              20609.5   |                 0.587 |                               |
| iDb-A*        | kink_0         |   1 |             0.568 |             17.8  |            17.7  |              66281     |                 0.136 |                               |
| db-A*         | kink_0         |   1 |             3.546 |             17.8  |            17.8  |              54986.5   |                 0.139 |                               |
| grid A* + DDP | kink_0         |   1 |             0.193 |             18.2  |            18.2  |              27944.1   |                 0.122 |                               |
| iDb-A*        | parallelpark_0 |   1 |             0.031 |              5.8  |             5.8  |               3510.97  |                 0.046 | 1.0 / 0.1 / 5.8 / 5.8         |
| db-A*         | parallelpark_0 |   1 |             0.032 |              5.8  |             5.8  |               4340.76  |                 0.046 |                               |
| grid A* + DDP | parallelpark_0 |   1 |             0.032 |              6.2  |             6.2  |                913.846 |                 0     |                               |
