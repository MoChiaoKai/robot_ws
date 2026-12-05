## Paper benchmark reproduction, robot = acc10, 10 trials, 120 s, single core, dynoplan -O3

| algorithm     | map            |   p |   t^st median (s) |   J^st median (s) |   J^f median (s) |   dimless jerk (final) |   reversing m (final) | paper p / t^st / J^st / J^f   |
|:--------------|:---------------|----:|------------------:|------------------:|-----------------:|-----------------------:|----------------------:|:------------------------------|
| iDb-A*        | bugtrap_0      |   1 |             0.24  |              12.5 |            10.35 |                576.405 |                11.353 | 1.0 / 1.2 / 25.2 / 25.0       |
| db-A*         | bugtrap_0      |   1 |             0.761 |              16.2 |            16.2  |              11647.2   |                 3.724 |                               |
| grid A* + DDP | bugtrap_0      |   1 |             0.137 |              14.5 |            14.5  |               4245.88  |                 0.608 |                               |
| iDb-A*        | kink_0         |   1 |             0.189 |              14.3 |            13.2  |               3691.16  |                 7.23  |                               |
| db-A*         | kink_0         |   0 |           nan     |             nan   |           nan    |                nan     |               nan     |                               |
| grid A* + DDP | kink_0         |   0 |           nan     |             nan   |           nan    |                nan     |               nan     |                               |
| iDb-A*        | parallelpark_0 |   1 |             0.092 |               6.8 |             4.2  |               2771.99  |                 0.063 | 1.0 / 0.1 / 5.8 / 5.8         |
| db-A*         | parallelpark_0 |   1 |             0.081 |               6.8 |             6.8  |               1882.57  |                 0.104 |                               |
| grid A* + DDP | parallelpark_0 |   1 |             0.021 |               5.2 |             5.2  |               1791.9   |                 0.101 |                               |
