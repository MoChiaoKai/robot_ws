## Paper benchmark reproduction, robot = jackal, 10 trials, 120 s, single core, dynoplan -O3

| algorithm     | map            |   p |   t^st median (s) |   J^st median (s) |   J^f median (s) |   dimless jerk (final) |   reversing m (final) | paper p / t^st / J^st / J^f   |
|:--------------|:---------------|----:|------------------:|------------------:|-----------------:|-----------------------:|----------------------:|:------------------------------|
| iDb-A*        | bugtrap_0      | 1   |             0.218 |              14.1 |             11.5 |                7202.09 |                 5.708 | 1.0 / 1.2 / 25.2 / 25.0       |
| db-A*         | bugtrap_0      | 0.5 |            10.193 |              15.4 |             15.4 |               13705.6  |                10.028 |                               |
| grid A* + DDP | bugtrap_0      | 0   |           nan     |             nan   |            nan   |                 nan    |               nan     |                               |
| iDb-A*        | kink_0         | 1   |             0.344 |              13.2 |             10.7 |                2830.32 |                 8.273 |                               |
| db-A*         | kink_0         | 1   |             8.538 |              15.8 |             15.8 |                2782.22 |                 5.476 |                               |
| grid A* + DDP | kink_0         | 1   |             0.057 |              10   |             10   |               35580.6  |                 0.148 |                               |
| iDb-A*        | parallelpark_0 | 1   |             0.023 |               4.2 |              2.8 |                1699.52 |                 0.105 | 1.0 / 0.1 / 5.8 / 5.8         |
| db-A*         | parallelpark_0 | 1   |             0.024 |               5.1 |              5.1 |                2256.75 |                 0.107 |                               |
| grid A* + DDP | parallelpark_0 | 1   |             0.017 |               4.2 |              4.2 |                1954.78 |                 0.106 |                               |
