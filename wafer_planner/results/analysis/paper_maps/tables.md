## Paper maps (unicycle2_v0 geometry, Jackal robot)

median over feasible runs

|                                                                 |   runs |   feasible |   duration |   length |   dimless_jerk |   reverse_m |
|:----------------------------------------------------------------|-------:|-----------:|-----------:|---------:|---------------:|------------:|
| ('ours (time-search DDP)', 'grid A*', 'bugtrap_0')              |      1 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('ours (time-search DDP)', 'grid A* + turns', 'bugtrap_0')      |      1 |          1 |       15.3 |    11.49 |        4810.77 |        0.99 |
| ('ours (time-search DDP)', 'db-A* (main)', 'bugtrap_0')         |      3 |          1 |       22.3 |    11.54 |        7048.49 |        0    |
| ('paper (free-time DDP)', 'grid A*', 'bugtrap_0')               |      1 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('paper (free-time DDP)', 'db-A*', 'bugtrap_0')                 |      5 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('paper (free-time DDP)', 'iDb-A* (first)', 'bugtrap_0')        |      5 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('paper (free-time DDP)', 'iDb-A* (best)', 'bugtrap_0')         |      5 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('ours (time-search DDP)', 'grid A*', 'kink_0')                 |      1 |          1 |        6.6 |     5.94 |       33474.4  |        0.15 |
| ('ours (time-search DDP)', 'grid A* + turns', 'kink_0')         |      1 |          1 |        6.4 |     5.94 |       33322.4  |        0.16 |
| ('ours (time-search DDP)', 'db-A* (main)', 'kink_0')            |      3 |          3 |       10.3 |    11.04 |        2818.34 |        7.62 |
| ('paper (free-time DDP)', 'grid A*', 'kink_0')                  |      1 |          1 |        8.2 |     5.94 |       34895.7  |        0.15 |
| ('paper (free-time DDP)', 'db-A*', 'kink_0')                    |      5 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('paper (free-time DDP)', 'iDb-A* (first)', 'kink_0')           |      5 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('paper (free-time DDP)', 'iDb-A* (best)', 'kink_0')            |      5 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('ours (time-search DDP)', 'grid A*', 'parallelpark_0')         |      1 |          1 |        1.5 |     1.47 |        1335.31 |        0.07 |
| ('ours (time-search DDP)', 'grid A* + turns', 'parallelpark_0') |      1 |          1 |        1.7 |     1.49 |        1403.67 |        0.08 |
| ('ours (time-search DDP)', 'db-A* (main)', 'parallelpark_0')    |      3 |          3 |        1.5 |     1.47 |        1335.81 |        0.07 |
| ('paper (free-time DDP)', 'grid A*', 'parallelpark_0')          |      1 |          1 |        3.4 |     1.55 |        1771.78 |        0.11 |
| ('paper (free-time DDP)', 'db-A*', 'parallelpark_0')            |      5 |          0 |      nan   |   nan    |         nan    |      nan    |
| ('paper (free-time DDP)', 'iDb-A* (first)', 'parallelpark_0')   |      5 |          5 |       14.6 |     3.54 |       74523.3  |        3.29 |
| ('paper (free-time DDP)', 'iDb-A* (best)', 'parallelpark_0')    |      5 |          5 |        3.6 |     1.54 |        1813.54 |        0.1  |