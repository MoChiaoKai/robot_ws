## Paper benchmark reproduction, robot = acc5, 10 trials, 120 s, single core, dynoplan -O3

| algorithm     | map            |   p |   t^st median (s) |   J^st median (s) |   J^f median (s) |   dimless jerk (final) |   reversing m (final) | paper p / t^st / J^st / J^f   |
|:--------------|:---------------|----:|------------------:|------------------:|-----------------:|-----------------------:|----------------------:|:------------------------------|
| iDb-A*        | bugtrap_0      | 1   |             0.372 |              18.2 |              9.7 |                607.489 |                11.149 | 1.0 / 1.2 / 25.2 / 25.0       |
| db-A*         | bugtrap_0      | 0.8 |            25.997 |              12.5 |             12.5 |               6971.63  |                 8.767 |                               |
| grid A* + DDP | bugtrap_0      | 0   |           nan     |             nan   |            nan   |                nan     |               nan     |                               |
| iDb-A*        | kink_0         | 1   |             0.224 |              14.9 |             10.4 |               2140.79  |                 5.189 |                               |
| db-A*         | kink_0         | 1   |            16.324 |              11   |             11   |               2697.47  |                 5.85  |                               |
| grid A* + DDP | kink_0         | 0   |           nan     |             nan   |            nan   |                nan     |               nan     |                               |
| iDb-A*        | parallelpark_0 | 1   |             0.031 |               5.4 |              3.2 |               1826.97  |                 0.082 | 1.0 / 0.1 / 5.8 / 5.8         |
| db-A*         | parallelpark_0 | 1   |             0.017 |               3.4 |              3.4 |               1710.58  |                 0.098 |                               |
| grid A* + DDP | parallelpark_0 | 1   |             0.021 |               4.4 |              4.4 |               1812.44  |                 0.11  |                               |
