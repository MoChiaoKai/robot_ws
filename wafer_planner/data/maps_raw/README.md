# 公開地圖原檔（2026-11-08 下載）

用 `tools/gridmap_to_env.py` 轉成 dynobench 環境檔，輸出在 `data/envs/fabmaps/`。

| 檔案 | 來源 | 授權 | 原始格式 |
|---|---|---|---|
| `movingai/warehouse-*.map`、`room-*.map`、`maze-32-32-4.map` | MovingAI MAPF benchmark，https://movingai.com/benchmarks/mapf/mapf-map.zip | Open Data Commons Attribution License（ODC-BY 1.0） | 格點地圖，`.` 可通行，`@` / `T` 障礙物，格子沒有實際尺寸 |
| `ros/depot.pgm` + `depot.yaml` | Nav2 `nav2_bringup/maps`，https://github.com/ros-navigation/navigation2 | Apache-2.0 | ROS 佔據地圖，0.05 m/px |
| `ros/warehouse.pgm` + `warehouse.yaml` | 同上 | Apache-2.0 | ROS 佔據地圖，0.03 m/px |
| `ros/aws_small_warehouse.png` + `aws_small_warehouse.yaml` | AWS RoboMaker Small Warehouse World，`maps/005/map_rotated.png`，https://github.com/aws-robotics/aws-robomaker-small-warehouse-world | MIT-0 | ROS 佔據地圖，0.05 m/px（yaml 裡的 `image:` 是原檔名 `map_rotated.png`） |

引用 MovingAI：Stern et al., "Multi-Agent Pathfinding: Definitions, Variants, and Benchmarks", SoCS 2019。

## SMAT2022（2026-12-07 加入）

| 檔案 | 來源 | 授權 | 原始格式 |
|---|---|---|---|
| `smat2022/SMAT_2022_Model_Data_-_HVLM.xlsx`、`README_upstream.md` | SMAT2022 dataset 1（HVLM），https://github.com/kwoo-lee/smat2022，commit 6b61c7f9 | 沒有授權檔：只供研究使用並引用論文，對外散布前先問作者 | xlsx：機台（中心、寬高，mm）、OHT 軌道節點與線段、port（軌道線段 + 距離） |

用 `tools/smat_to_env.py` 轉成 dynobench 環境檔，輸出在 `data/envs/smat/`。
引用：K. Lee, S. Song, D. Chang, S. Park, "A New AMHS Testbed for Semiconductor Manufacturing", WSC 2022；延伸自 SMT2020（Kopp et al., IEEE TSM 2020）。
注意：SMAT2022 是合成的通用 fab（不是真的廠），為 OHT 設計，沒有牆或隔間；車子能走的範圍 = 機台以外的空間。
