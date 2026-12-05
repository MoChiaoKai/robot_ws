## Tuning acc5 on the 3 paper maps, 3 trials each (pick: highest p, then lowest median t^st)

| alg      |   delta |    N |     p |   t_first |   J_final |   maps_solved |
|:---------|--------:|-----:|------:|----------:|----------:|--------------:|
| dbastar  |     0.4 |  500 | 0     |   nan     |    nan    |             0 |
| dbastar  |     0.4 | 2000 | 0.667 |     7.599 |     14.65 |             2 |
| dbastar  |     0.4 | 5000 | 0.333 |     0.05  |      3.6  |             1 |
| dbastar  |     0.6 |  500 | 0.333 |     0.063 |     10.2  |             1 |
| dbastar  |     0.6 | 2000 | 0.667 |     4.936 |      7.2  |             2 |
| dbastar  |     0.6 | 5000 | 0.222 |     0.051 |      2.95 |             1 |
| dbastar  |     0.8 |  500 | 0.333 |     0.019 |      5.6  |             1 |
| dbastar  |     0.8 | 2000 | 0.556 |     0.026 |      3.3  |             2 |
| dbastar  |     0.8 | 5000 | 0     |   nan     |    nan    |             0 |
| dbastar  |     1   |  500 | 0     |   nan     |    nan    |             0 |
| dbastar  |     1   | 2000 | 0.667 |    10.691 |      9.65 |             2 |
| dbastar  |     1   | 5000 | 0.333 |    26.621 |      9.7  |             1 |
| idbastar |     0.3 |  200 | 0.333 |     0.034 |      4.5  |             1 |
| idbastar |     0.3 |  500 | 0.333 |     0.012 |      3.6  |             1 |
| idbastar |     0.3 | 1000 | 0.333 |     0.029 |      3.9  |             1 |
| idbastar |     0.5 |  200 | 0.667 |     0.33  |     13.9  |             2 |
| idbastar |     0.5 |  500 | 0.667 |     2.484 |     12.65 |             2 |
| idbastar |     0.5 | 1000 | 0.667 |     2.324 |      8.65 |             2 |
| idbastar |     0.7 |  200 | 0.667 |     3.166 |      8.1  |             2 |
| idbastar |     0.7 |  500 | 1     |     1.437 |      8.5  |             3 |
| idbastar |     0.7 | 1000 | 0.556 |     0.015 |      3.1  |             2 |
| idbastar |     1   |  200 | 1     |     0.221 |      9.7  |             3 |
| idbastar |     1   |  500 | 1     |     5.588 |     10.2  |             3 |
| idbastar |     1   | 1000 | 1     |     2.633 |      9    |             3 |

best idbastar: delta 1.0, N 200 (p 1.00, t^st 0.22 s)
best dbastar: delta 0.6, N 2000 (p 0.67, t^st 4.94 s)