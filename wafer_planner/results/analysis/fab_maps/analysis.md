## 骨架消融

### DDP（63 條測試任務）

- 已跑：dbastar 63、grid 63、dbastar_fab 63（沒跑或沒有粗略路線算失敗）。
- 通過：dbastar **49/63**、grid **53/63**、dbastar_fab **49/63**。
- 各圖通過數（dbastar / grid / dbastar_fab）：wh2a 7/7/7（8）、wh2b 8/8/8（8）、wh3a 8/8/8（8）、wh3b 8/8/8（8）、room16 5/6/4（8）、navwh 8/8/8（8）、aws 3/6/2（8）、fab1 2/2/4（7）。

**dbastar vs grid**：只有 dbastar 過 4、只有 grid 過 8（McNemar 精確 p = 0.388）；兩者都通過 45 條（中位數，Wilcoxon 成對）：

| 指標 | dbastar | grid | dbastar 較低 | p |
|---|---|---|---|---|
| duration_s | 15.800 | 11.500 | 5/45 | 1.09e-07 |
| length_m | 18.579 | 18.022 | 4/45 | 2.02e-07 |
| jerk_lin_rms | 0.590 | 1.220 | 33/45 | 0.000377 |
| jerk_ang_rms | 0.800 | 1.870 | 34/45 | 0.000317 |
| log_dj_lin | 4.344 | 3.875 | 12/45 | 0.000785 |
| log_dj_ang | 5.124 | 5.329 | 29/45 | 0.0405 |
| jerk_lin_max | 1.650 | 4.490 | 29/45 | 0.000475 |
| jerk_ang_max | 4.200 | 6.960 | 33/45 | 0.00081 |
| reverse_dist_m | 0.000 | 0.000 | 0/45 | nan |
| min_clearance_m | 0.049 | 0.048 | 12/45 | 0.0698 |
| coarse_s | 21.300 | 10.700 | 0/45 | 5.18e-09 |
| wall_s | 149.210 | 125.720 | 19/45 | 0.126 |

**dbastar_fab vs grid**：只有 dbastar_fab 過 3、只有 grid 過 7（McNemar 精確 p = 0.344）；兩者都通過 46 條（中位數，Wilcoxon 成對）：

| 指標 | dbastar_fab | grid | dbastar_fab 較低 | p |
|---|---|---|---|---|
| duration_s | 13.050 | 11.700 | 9/46 | 4.81e-05 |
| length_m | 18.327 | 17.681 | 15/46 | 0.000988 |
| jerk_lin_rms | 0.570 | 1.220 | 32/46 | 0.0113 |
| jerk_ang_rms | 1.035 | 1.760 | 31/46 | 0.0205 |
| log_dj_lin | 4.003 | 3.870 | 18/46 | 0.454 |
| log_dj_ang | 5.263 | 5.370 | 29/46 | 0.0395 |
| jerk_lin_max | 1.835 | 4.555 | 27/46 | 0.00551 |
| jerk_ang_max | 4.290 | 6.735 | 29/46 | 0.024 |
| reverse_dist_m | 0.000 | 0.000 | 0/46 | nan |
| min_clearance_m | 0.049 | 0.048 | 13/46 | 0.0431 |
| coarse_s | 15.100 | 10.700 | 0/46 | 3.52e-09 |
| wall_s | 180.120 | 135.225 | 19/46 | 0.0814 |

**dbastar_fab vs dbastar**：只有 dbastar_fab 過 3、只有 dbastar 過 3（McNemar 精確 p = 1）；兩者都通過 46 條（中位數，Wilcoxon 成對）：

| 指標 | dbastar_fab | dbastar | dbastar_fab 較低 | p |
|---|---|---|---|---|
| duration_s | 13.150 | 15.900 | 39/46 | 4.7e-05 |
| length_m | 18.452 | 18.636 | 32/46 | 0.000845 |
| jerk_lin_rms | 0.630 | 0.580 | 20/46 | 0.195 |
| jerk_ang_rms | 1.060 | 0.785 | 19/46 | 0.217 |
| log_dj_lin | 4.006 | 4.324 | 31/46 | 0.00685 |
| log_dj_ang | 5.271 | 5.148 | 22/46 | 0.249 |
| jerk_lin_max | 1.875 | 1.620 | 16/46 | 0.194 |
| jerk_ang_max | 4.410 | 3.785 | 20/46 | 0.281 |
| reverse_dist_m | 0.000 | 0.000 | 0/46 | nan |
| min_clearance_m | 0.049 | 0.049 | 20/46 | 0.671 |
| coarse_s | 15.200 | 21.450 | 43/46 | 1.9e-08 |
| wall_s | 182.855 | 150.820 | 22/46 | 0.814 |
- dbastar 嘗試次數（rate 數）：中位數 5，平均 5.9；通過的選到 rate 中位數 0.80
- grid 嘗試次數（rate 數）：中位數 8，平均 7.9；通過的選到 rate 中位數 1.20
- dbastar_fab 嘗試次數（rate 數）：中位數 6，平均 6.6；通過的選到 rate 中位數 0.90

### MBD（44 條測試任務，未完成：只算三種骨架都跑完的 44/63 條）

- 已跑：dbastar 44、grid 44、dbastar_fab 44（沒跑或沒有粗略路線算失敗）。
- 通過：dbastar **14/44**、grid **19/44**、dbastar_fab **13/44**。
- 各圖通過數（dbastar / grid / dbastar_fab）：wh2a 4/5/3（8）、wh2b 2/5/3（8）、wh3a 5/5/3（7）、wh3b 0/1/0（8）、room16 0/0/1（8）、navwh 3/3/3（5）。

**dbastar vs grid**：只有 dbastar 過 2、只有 grid 過 7（McNemar 精確 p = 0.18）；兩者都通過 12 條（中位數，Wilcoxon 成對）：

| 指標 | dbastar | grid | dbastar 較低 | p |
|---|---|---|---|---|
| duration_s | 13.250 | 11.850 | 3/12 | 0.151 |
| length_m | 16.320 | 14.704 | 5/12 | 0.266 |
| jerk_lin_rms | 1.935 | 1.995 | 6/12 | 0.733 |
| jerk_ang_rms | 3.655 | 3.625 | 6/12 | 0.622 |
| log_dj_lin | 4.937 | 4.721 | 3/12 | 0.301 |
| log_dj_ang | 6.253 | 6.182 | 4/12 | 0.424 |
| jerk_lin_max | 4.100 | 4.245 | 8/12 | 0.0409 |
| jerk_ang_max | 8.230 | 7.820 | 3/12 | 0.424 |
| reverse_dist_m | 0.000 | 0.000 | 0/12 | nan |
| min_clearance_m | 0.111 | 0.109 | 5/12 | 0.97 |
| coarse_s | 16.850 | 9.000 | 0/12 | 0.000488 |
| wall_s | 44.555 | 104.995 | 10/12 | 0.0425 |

**dbastar_fab vs grid**：只有 dbastar_fab 過 2、只有 grid 過 8（McNemar 精確 p = 0.109）；兩者都通過 11 條（中位數，Wilcoxon 成對）：

| 指標 | dbastar_fab | grid | dbastar_fab 較低 | p |
|---|---|---|---|---|
| duration_s | 14.100 | 12.600 | 3/11 | 0.042 |
| length_m | 15.287 | 15.838 | 4/11 | 0.102 |
| jerk_lin_rms | 1.860 | 1.910 | 6/11 | 0.7 |
| jerk_ang_rms | 3.630 | 3.530 | 4/11 | 0.638 |
| log_dj_lin | 4.983 | 4.675 | 2/11 | 0.0674 |
| log_dj_ang | 6.446 | 6.390 | 3/11 | 0.102 |
| jerk_lin_max | 4.330 | 4.090 | 2/11 | 0.0674 |
| jerk_ang_max | 8.080 | 7.680 | 3/11 | 0.206 |
| reverse_dist_m | 0.000 | 0.000 | 0/11 | nan |
| min_clearance_m | 0.118 | 0.108 | 5/11 | 0.52 |
| coarse_s | 11.600 | 9.400 | 0/11 | 0.000977 |
| wall_s | 30.480 | 99.240 | 9/11 | 0.0244 |

**dbastar_fab vs dbastar**：只有 dbastar_fab 過 3、只有 dbastar 過 4（McNemar 精確 p = 1）；兩者都通過 10 條（中位數，Wilcoxon 成對）：

| 指標 | dbastar_fab | dbastar | dbastar_fab 較低 | p |
|---|---|---|---|---|
| duration_s | 10.350 | 11.400 | 5/10 | 1 |
| length_m | 13.628 | 14.351 | 6/10 | 0.557 |
| jerk_lin_rms | 1.810 | 1.800 | 6/10 | 0.375 |
| jerk_ang_rms | 3.380 | 3.425 | 6/10 | 0.77 |
| log_dj_lin | 4.350 | 4.479 | 4/10 | 0.77 |
| log_dj_ang | 5.934 | 5.879 | 5/10 | 0.275 |
| jerk_lin_max | 4.305 | 3.930 | 2/10 | 0.00977 |
| jerk_ang_max | 7.540 | 7.795 | 5/10 | 0.695 |
| reverse_dist_m | 0.000 | 0.000 | 0/10 | nan |
| min_clearance_m | 0.114 | 0.114 | 5/10 | 0.846 |
| coarse_s | 11.100 | 15.250 | 9/10 | 0.00586 |
| wall_s | 27.385 | 39.065 | 3/10 | 0.492 |
- dbastar 嘗試次數（rate 數）：中位數 9，平均 6.8；通過的選到 rate 中位數 0.50
- grid 嘗試次數（rate 數）：中位數 9，平均 7.3；通過的選到 rate 中位數 0.90
- dbastar_fab 嘗試次數（rate 數）：中位數 9，平均 7.5；通過的選到 rate 中位數 0.60

## 基元庫比較 (libcmp2)

| 庫 | 粗略解出 | 搜尋時間中位數 (ms) | DDP 可行 | 時長中位數 (s) | 線 jerk RMS | 角 jerk RMS | log 無因次 jerk 線 / 角 | 倒車距離中位數 (m) | 倒車 > 0.5 m |
|---|---|---|---|---|---|---|---|---|---|
| distmatch_quota_b0_n1000 | 63/63 | 576 | 63/63 | 17.70 | 0.17 | 0.27 | 3.43 / 4.81 | 0.02 | 16/63 |
| fabmatch_quota_b0_n1000 | 61/63 | 321 | 61/63 | 17.80 | 0.25 | 0.28 | 3.71 / 4.83 | 11.43 | 45/61 |
| fabmatch_quota_b0.5_n1000 | 63/63 | 234 | 63/63 | 17.10 | 0.17 | 0.25 | 3.25 / 4.74 | 0.00 | 6/63 |
| fabmatch_quota_b1_n1000 | 63/63 | 123 | 63/63 | 16.40 | 0.18 | 0.27 | 3.24 / 4.64 | 0.00 | 0/63 |
- distmatch_quota_b0_n1000 vs fabmatch_quota_b0_n1000：DDP 可行只有前者 2、只有後者 0（p = 0.5）；兩者都可行 61 條；time_search_ms 544.56 vs 288.88（前者較低 11/61，p = 5.74e-06）；duration_s 17.50 vs 17.80（前者較低 38/61，p = 0.0111）；jerk_lin_rms 0.17 vs 0.25（前者較低 39/61，p = 0.00213）；jerk_ang_rms 0.27 vs 0.28（前者較低 28/61，p = 0.821）；log_dj_lin 3.38 vs 3.71（前者較低 45/61，p = 0.000175）；log_dj_ang 4.78 vs 4.83（前者較低 29/61，p = 0.32）；reverse_dist_m 0.01 vs 11.43（前者較低 47/61，p = 1.64e-05）。
- distmatch_quota_b0_n1000 vs fabmatch_quota_b0.5_n1000：DDP 可行只有前者 0、只有後者 0（p = 1）；兩者都可行 63 條；time_search_ms 576.29 vs 234.07（前者較低 10/63，p = 8.26e-07）；duration_s 17.70 vs 17.10（前者較低 22/63，p = 0.00309）；jerk_lin_rms 0.17 vs 0.17（前者較低 31/63，p = 0.914）；jerk_ang_rms 0.27 vs 0.25（前者較低 22/63，p = 0.127）；log_dj_lin 3.43 vs 3.25（前者較低 26/63，p = 0.0243）；log_dj_ang 4.81 vs 4.74（前者較低 26/63，p = 0.234）；reverse_dist_m 0.02 vs 0.00（前者較低 19/63，p = 0.175）。
- distmatch_quota_b0_n1000 vs fabmatch_quota_b1_n1000：DDP 可行只有前者 0、只有後者 0（p = 1）；兩者都可行 63 條；time_search_ms 576.29 vs 122.89（前者較低 5/63，p = 4.87e-10）；duration_s 17.70 vs 16.40（前者較低 14/63，p = 1.18e-05）；jerk_lin_rms 0.17 vs 0.18（前者較低 38/63，p = 0.332）；jerk_ang_rms 0.27 vs 0.27（前者較低 33/63，p = 0.617）；log_dj_lin 3.43 vs 3.24（前者較低 24/63，p = 0.0109）；log_dj_ang 4.81 vs 4.64（前者較低 26/63，p = 0.0821）；reverse_dist_m 0.02 vs 0.00（前者較低 7/63，p = 6.79e-05）。
