## 2-3. iDb-A* with smaller delta0 / with reverse speed limit (BARN 260, free-time DDP)

| setting                        | method         |   feasible (%) |   duration median (s) |   dimless jerk median |   reversing (% traj) |   reversing mean (m) |   time to solution median (s) |
|:-------------------------------|:---------------|---------------:|----------------------:|----------------------:|---------------------:|---------------------:|------------------------------:|
| Jackal, delta0 1.0 (tuned)     | iDb-A* (first) |        100     |                  9.25 |              7423.72  |               68.846 |                2.058 |                         0.215 |
| Jackal, delta0 1.0 (tuned)     | iDb-A* (best)  |        100     |                  5.6  |               636.596 |               41.154 |                1.334 |                         0.624 |
| Jackal, delta0 1.0 (tuned)     | grid A* (90%)  |         95.769 |                  5.1  |               229.934 |               10.442 |                0.024 |                       nan     |
| Jackal, delta0 0.5 (paper)     | iDb-A* (first) |        100     |                 12.4  |             10585.1   |               70.385 |                2.12  |                         0.632 |
| Jackal, delta0 0.5 (paper)     | iDb-A* (best)  |        100     |                  8.05 |              2000.05  |               48.462 |                1.483 |                         2.069 |
| reverse <= 0.5 m/s, delta0 1.0 | iDb-A* (first) |         99.615 |                  8.5  |              2419.48  |               40.927 |                0.299 |                         0.244 |
| reverse <= 0.5 m/s, delta0 1.0 | iDb-A* (best)  |         99.615 |                  5    |               229.078 |               14.286 |                0.029 |                         0.505 |
| reverse <= 0.5 m/s, delta0 1.0 | grid A* (90%)  |         95.769 |                  5.1  |               229.934 |               10.442 |                0.02  |                       nan     |

### paired, iDb-A* / grid A* of the same robot (delta0 0.5 uses the Jackal grid)

| setting                        | iDb-A*   |   both feasible |   only iDb |   only grid |   cost ratio median |   cost ratio geo-mean |   cost p |   dimless ratio median |   dimless ratio geo-mean |   dimless p |
|:-------------------------------|:---------|----------------:|-----------:|------------:|--------------------:|----------------------:|---------:|-----------------------:|-------------------------:|------------:|
| Jackal, delta0 1.0 (tuned)     | first    |             249 |         11 |           0 |              1.7358 |                1.7454 |   0      |                19.5036 |                  13.9063 |      0      |
| Jackal, delta0 1.0 (tuned)     | best     |             249 |         11 |           0 |              1.0625 |                1.1211 |   0      |                 1.0133 |                   2.3087 |      0      |
| Jackal, delta0 0.5 (paper)     | first    |             249 |         11 |           0 |              2.2982 |                2.4096 |   0      |                29.4172 |                  25.5306 |      0      |
| Jackal, delta0 0.5 (paper)     | best     |             249 |         11 |           0 |              1.45   |                1.3914 |   0      |                 1.5706 |                   3.9033 |      0      |
| reverse <= 0.5 m/s, delta0 1.0 | first    |             249 |         10 |           0 |              1.5714 |                1.5652 |   0      |                 3.5845 |                   5.7786 |      0      |
| reverse <= 0.5 m/s, delta0 1.0 | best     |             249 |         10 |           0 |              0.94   |                0.965  |   0.0004 |                 0.9823 |                   0.9381 |      0.0012 |

delta0 0.5 / 1.0 (iDb best, 260 maps): duration median ratio 1.163, p 3.07e-19
