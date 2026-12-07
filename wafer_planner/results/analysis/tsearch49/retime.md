# TIP coarse path re-timed with the grid A* speed profile, same DDP (49 rate steps), BARN 260

## jackal (maps where all three are feasible: 248; reversing TIP coarse paths not re-timed)

|                                   | TIP s0             | TIP s0 re-timed    |   grid A* |
|:----------------------------------|:-------------------|:-------------------|----------:|
| feasible (%)                      | 99.61538461538461  | 95.38461538461539  |   100     |
| coarse duration median            | 4.2                | 4.6000000000000005 |     4.5   |
| duration median (all 3 feasible)  | 4.0                | 3.9000000000000004 |     3.9   |
| duration mean (all 3 feasible)    | 4.146774193548388  | 4.162096774193548  |     4.033 |
| duration / grid, geo-mean         | 1.023159038912678  | 1.0194369132000016 |   nan     |
| p vs grid                         | 0.1718229027757655 | 0.8360952671897204 |   nan     |
| >5% slower / >5% faster than grid | 48 / 33            | 39 / 29            |   nan     |
| jerk_lin / grid, geo-mean         | 0.8424384588593431 | 0.8522065137072161 |   nan     |
| dimless / grid, geo-mean          | 0.8075673328680298 | 0.807158076745972  |   nan     |

## ld90 (maps where all three are feasible: 242; reversing TIP coarse paths not re-timed)

|                                   | TIP s0               | TIP s0 re-timed     |   grid A* |
|:----------------------------------|:---------------------|:--------------------|----------:|
| feasible (%)                      | 94.23076923076923    | 96.92307692307692   |    95.769 |
| coarse duration median            | 4.1000000000000005   | 5.6000000000000005  |     5.4   |
| duration median (all 3 feasible)  | 5.0                  | 5.0                 |     4.9   |
| duration mean (all 3 feasible)    | 5.2962809917355385   | 5.281404958677687   |     5.132 |
| duration / grid, geo-mean         | 1.0272266758752384   | 1.0222259167185492  |   nan     |
| p vs grid                         | 0.052397954835579186 | 0.06722795859856388 |   nan     |
| >5% slower / >5% faster than grid | 45 / 13              | 26 / 11             |   nan     |
| jerk_lin / grid, geo-mean         | 0.981874100036419    | 0.9061293425878209  |   nan     |
| dimless / grid, geo-mean          | 1.1194896164411903   | 0.9231257169520791  |   nan     |
