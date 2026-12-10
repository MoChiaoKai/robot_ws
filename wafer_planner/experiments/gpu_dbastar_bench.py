#!/usr/bin/env python3
"""
GPU db-A* (gpu_planner/cpp_planner/src/gpu_dbastar) 在 barn_test 260 張圖 (或 fab 地圖) 上逐張跑, 一次一張 (GPU 只有一張).
設定 (CONFIGS):
  cpu_k1      --preset cpu, batch 1: 和 CPU 基準 (results/benchmarks/drop_sources 的 distmatch_quota_b0, N=1000) 相同的
              設定 (平移模式、roadmap 啟發函數、車體方塊只查狀態點、weight_jerk 0.05), 用來確認 GPU 實作沒寫錯
  cpu_k1_zv   cpu_k1, 但 roadmap 查詢時把 v, ω 當 0 (dynoplan 的原意; CPU 版實際上沒有歸零)
  cpu_k32     同上, 每輪取 32 個節點
  cpu_k1_shuf0/1  cpu_k1, 但載入後把基元順序打亂 (CPU 每次展開都會打亂候選順序; 看順序對結果的影響)
  doc         --preset doc: 照 docs/Architecture_Current.md (SE(2) 庫 distmatch_quota_se2_b0、分桶、截斷 32/8、
              Lipschitz SDF 兩個圓、品質懲罰、h = 時間下界), 每輪 32 個
  doc_hybrid  doc, 但圓的檢查沒過時改用車體長方形再判一次
  doc_k1      doc, 每輪 1 個 (看批次展開的影響)
  abl_*       元件消融: cpu_k32 只加一個文件元件 (se2 / bins / topk / sdf / hybrid / pen 品質懲罰 / h0 時間下界)
  em_*_warp/thread/g16/g8  平行方式消融 (見 CONFIGS 下方)
  dl_*        δ 消融 (見 CONFIGS 下方)
  src_*       基元池來源怎麼選: decision maker vs 固定比例 (見 CONFIGS 下方)
輸出: results/benchmarks/gpu_dbastar/<設定>/<地圖>_{result,traj}.yaml 與 <設定>.csv
用法: python3 gpu_dbastar_bench.py --configs cpu_k1 doc [--maps barn0 barn4] [--envs data/envs/fab]
      --extra_args "--loop host" 把參數加在每個設定後面 (搭配 --tag 分開存), 例如比較搜尋迴圈 (--loop) 與決定插入 (--resolve)
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import json
import os
import shlex
import subprocess
import time

import pandas as pd
import yaml

WP = f'{_WS}/wafer_planner'
BIN = f'{WP}/gpu_planner/cpp_planner/build/gpu_dbastar'
PRIMS = f'{WP}/data/primitives'
HEU = f'{WP}/results/benchmarks/barn_all/heu_maps'
OUT = f'{WP}/results/benchmarks/gpu_dbastar'
N = 1000

TRANS = dict(lib='distmatch_quota_b0', models='models')
SE2 = dict(lib='distmatch_quota_se2_b0', models='models_se2')
CONFIGS = {
    'cpu_k1': dict(TRANS, args=['--preset', 'cpu', '--batch', '1'], heu=True),
    'cpu_k1_zv': dict(TRANS, args=['--preset', 'cpu', '--batch', '1', '--heu_zero_vel', '1'], heu=True),
    'cpu_k32': dict(TRANS, args=['--preset', 'cpu', '--batch', '32'], heu=True),
    'cpu_k1_shuf0': dict(TRANS, args=['--preset', 'cpu', '--batch', '1', '--shuffle_seed', '0'], heu=True),
    'cpu_k1_shuf1': dict(TRANS, args=['--preset', 'cpu', '--batch', '1', '--shuffle_seed', '1'], heu=True),
    'doc': dict(SE2, args=['--preset', 'doc']),
    'doc_hybrid': dict(SE2, args=['--preset', 'doc', '--collision', 'hybrid']),
    'doc_k1': dict(SE2, args=['--preset', 'doc', '--batch', '1']),
}
# 元件消融: 以 cpu_k32 為基準, 每次只加一個文件裡的元件
_BASE = ['--preset', 'cpu', '--batch', '32']
CONFIGS.update({
    'abl_se2': dict(SE2, args=_BASE, heu=True),
    'abl_bins': dict(TRANS, args=_BASE + ['--bins', '1'], heu=True),
    'abl_topk': dict(TRANS, args=_BASE + ['--sdf_k_narrow', '32', '--sdf_k_open', '8', '--sdf_clearance_cap', '0'], heu=True),
    'abl_sdf': dict(TRANS, args=_BASE + ['--collision', 'sdf'], heu=True),
    'abl_hybrid': dict(TRANS, args=_BASE + ['--collision', 'hybrid'], heu=True),
    'abl_pen': dict(TRANS, args=_BASE + ['--weight_jerk', '0.2', '--weight_reverse', '2', '--weight_gear', '2',
                                         '--weight_turn', '0.3'], heu=True),
    'abl_h0': dict(TRANS, args=_BASE + ['--heuristic', '0']),
    'doc_hybrid_nobins': dict(SE2, args=['--preset', 'doc', '--collision', 'hybrid', '--bins', '0']),
})
# 平行方式消融 (em_<設定>_warp / _thread): 搜尋結果相同, 只比碰撞檢查 kernel 的速度
#   warp   每條候選一個 warp, lane = 時間步 (現行)
#   thread 每條候選一個 thread, 一個 warp 同時檢查 32 條 (「每桶 32、一個 lane 一條基元」)
#   g16/g8 每條候選 16 / 8 個 lane (一個 warp 放 2 / 4 條)
for _name, _base in [('k32', 'cpu_k32'), ('h0', 'abl_h0'), ('bins', 'abl_bins'), ('doc', 'doc_hybrid')]:
    for _m in ['warp', 'thread', 'g16', 'g8']:
        _c = dict(CONFIGS[_base])
        _c['args'] = _c['args'] + ['--eval_map', _m]
        CONFIGS[f'em_{_name}_{_m}'] = _c
# δ 消融 (dl_<t|s><δ>_n<N>): 每個 δ 用自己的 quota 庫 (去重半徑 = 最短進展 = δ/2, 格內上限 = δ), 搜尋用 --delta δ;
# 其餘同 cpu_k32 (t = 平移) / abl_se2 (s = SE(2)). δ = 0.8 就是原本的庫
# dl_<t|s><δ>_nmax: N = 庫 json 的 n_picked (挑到上限的庫 = 去重後挑得到的全部); δ0.6 平移庫另外有 N 16000 以上
for _d, _t, _s in [(0.8, 'distmatch_quota_b0', 'distmatch_quota_se2_b0'),
                   (0.7, 'distmatch_quota_d0.7_b0', 'distmatch_quota_se2_d0.7_b0'),
                   (0.6, 'distmatch_quota_d0.6_b0', 'distmatch_quota_se2_d0.6_b0'),
                   (0.5, 'distmatch_quota_d0.5_b0', 'distmatch_quota_se2_d0.5_b0'),
                   (0.4, 'distmatch_quota_d0.4_b0', 'distmatch_quota_se2_d0.4_b0')]:
    for _n in [1000, 2000, 4000, 8000] + ([16000, 32000, 64000, 128000, 256000] if _d == 0.6 else []):
        CONFIGS[f'dl_t{_d}_n{_n}'] = dict(lib=_t, models='models', n=_n, args=_BASE + ['--delta', str(_d)], heu=True)
    for _n in [500, 1000, 2000, 4000]:
        CONFIGS[f'dl_s{_d}_n{_n}'] = dict(lib=_s, models='models_se2', n=_n, args=_BASE + ['--delta', str(_d)],
                                         heu=True)
    for _m, _lib in [('t', _t), ('s', _s)]:
        try:
            _nmax = json.load(open(f'{PRIMS}/{_lib}/{_lib}.json'))['n_picked']
        except (FileNotFoundError, KeyError):
            _nmax = 0
        CONFIGS[f'dl_{_m}{_d}_nmax'] = dict(lib=_lib, models='models' if _m == 't' else 'models_se2', n=_nmax,
                                           args=_BASE + ['--delta', str(_d)], heu=True)
# 桶的大小 (bs_*): 以平移 δ0.6 N8000 為基準加分桶. 接點半徑 αδ = 0.3, 換成 v、ω 各是 0.3 / 0.2 = 1.5
#   bin04x08 預設小桶 (只看同一格) / bin08x16 大一倍 / bin15 = 半徑大小 (只看同一格) /
#   bin15nb1 = 半徑大小 + 周圍 3x3 格 (候選集合和不分桶相同, 只是順序依桶排, 結果可能有些微差異)
for _name, _extra in [('bin04x08', []), ('bin08x16', ['--bin_dv', '0.8', '--bin_dw', '1.6']),
                      ('bin15', ['--bin_dv', '1.5', '--bin_dw', '1.5']),
                      ('bin15nb1', ['--bin_dv', '1.5', '--bin_dw', '1.5', '--bin_neighbors', '1'])]:
    _c = dict(CONFIGS['dl_t0.6_n8000'])
    _c['args'] = _c['args'] + ['--bins', '1'] + _extra
    CONFIGS[f'bs_{_name}'] = _c
# 大庫 + 分桶 (bs_<庫>_<桶>): 看分桶能不能讓大庫 (SE(2) δ0.5 / δ0.4 全部、平移 δ0.6 N32000) 用得起,
# 和「一樣快的小庫、不分桶」比. SE(2) 只比 (v, ω); δ0.5 接點半徑 0.25 → v、ω 各 1.25, δ0.4 → 1.0
for _lname, _base in [('s05max', 'dl_s0.5_nmax'), ('s04max', 'dl_s0.4_nmax'), ('t06n32000', 'dl_t0.6_n32000')]:
    for _name, _extra in [('bin08x16', ['--bin_dv', '0.8', '--bin_dw', '1.6']), ('bin15', ['--bin_dv', '1.5', '--bin_dw', '1.5'])]:
        _c = dict(CONFIGS[_base])
        _c['args'] = _c['args'] + ['--bins', '1'] + _extra
        CONFIGS[f'bs_{_lname}_{_name}'] = _c
# 平行方式消融也在大庫上做 (每輪候選多, 看「一個 warp 檢查 32 條」何時追上)
for _name, _base in [('t06n8000', 'dl_t0.6_n8000'), ('t06n32000', 'dl_t0.6_n32000'), ('t06nmax', 'dl_t0.6_nmax'),
                     ('s06max', 'dl_s0.6_nmax'), ('s04max', 'dl_s0.4_nmax')]:
    for _m in ['warp', 'thread', 'g16', 'g8']:
        _c = dict(CONFIGS[_base])
        _c['args'] = _c['args'] + ['--eval_map', _m]
        CONFIGS[f'em_{_name}_{_m}'] = _c
# 來源怎麼選 (src_<來源>_n<N>): 和 dl_t0.6_n<N> 相同 (平移 δ0.6 β=0 的 quota 庫), 只換基元池
#   dec   decision maker 依訓練解決定每一對的來源 (sample_pairs.py --policy decision, chunks_dmdec)
#   rnd2  舊版固定比例, 同一組起終點對重新生成一次 (chunks_dm_src_full; 看生成本身的雜訊)
# 原本固定比例的就是 dl_t0.6_n<N> (chunks_distmatch)
#   split 每一對都是訓練解上真實的狀態 -> 狀態, 兩端反號的錨點在換檔點切開 (--policy split, chunks_dmsplit, 11-26)
for _src, _lib in [('dec', 'dmdec_quota_d0.6_b0'), ('rnd2', 'dmrnd2_quota_d0.6_b0'), ('qual', 'dmqual_quota_d0.6_b0'),
                   ('split', 'dmsplit_quota_d0.6_b0')]:
    for _n in [1000, 2000, 4000, 8000]:
        CONFIGS[f'src_{_src}_n{_n}'] = dict(CONFIGS[f'dl_t0.6_n{_n}'], lib=_lib)
# 主庫 (main_n<N>, 11-26 起): training-map-based primitive generation (split 池, 平移 δ0.6 β=0 quota), 其餘同 dl_t0.6_n<N>.
#   注意 dl_t0.6_n<N> 仍是原本固定比例的池 (舊結果都用它), 不要改它的 lib
for _n in [1000, 2000, 4000, 8000, 16000]:
    CONFIGS[f'main_n{_n}'] = dict(CONFIGS[f'dl_t0.6_n{_n}'], lib='dmsplit_quota_d0.6_b0')
# 舊庫在主庫的設定下 (cmp_<庫>_n<N>, 12-01): 平移 δ0.6、batch 32, 和 main_n<N> 只差庫, 用來和 split 直接比
for _lib in ['long', 'short', 'mixed', 'distmatch']:
    for _n in [1000, 2000, 4000, 8000]:
        CONFIGS[f'cmp_{_lib}_n{_n}'] = dict(CONFIGS[f'dl_t0.6_n{_n}'], lib=_lib)
# 主方法 (split 池) 的消融, 12-01. 基準 = main_n<N> (平移 δ0.6 β=0, batch 32); 選庫種子 s0 / s1 / s2
#   spb<β>_s<種子>_n<N>     限額權重 β                spd<δ>_n<N>            接點公差 δ (每個 δ 用自己的庫)
#   spx<Direct|Cut|Rest>_s<種子>_n<N>  從池拿掉一種狀態對   spyaw_s<種子>_n<N>   隨機航向 (不分 16 區間)
#   spse2_n<N>              SE(2) 庫                  spc_<元件>_n<N>        加上一個搜尋元件 / batch 1
_M = dict(CONFIGS['main_n1000'])
_sfx = lambda s: '' if s == 0 else f'_s{s}'  # noqa: E731
for _s in (0, 1, 2):
    for _n in (1000, 2000, 8000):
        for _b in ('0.25', '0.5'):
            CONFIGS[f'spb{_b}_s{_s}_n{_n}'] = dict(_M, n=_n, lib=f'dmsplit_quota_d0.6_b{_b}{_sfx(_s)}')
        for _k in ('Direct', 'Cut', 'Rest'):
            CONFIGS[f'spx{_k}_s{_s}_n{_n}'] = dict(_M, n=_n, lib=f'dmsplit_no{_k}_quota_d0.6_b0{_sfx(_s)}')
        CONFIGS[f'spyaw_s{_s}_n{_n}'] = dict(_M, n=_n, lib=f'dmsplit_quota_ryaw_d0.6_b0{_sfx(_s)}')
for _d in ('0.8', '0.7', '0.5', '0.4'):
    for _n in (1000, 2000, 4000, 8000):
        CONFIGS[f'spd{_d}_n{_n}'] = dict(_M, n=_n, lib=f'dmsplit_quota_d{_d}_b0', args=_BASE + ['--delta', _d])
for _n in (500, 1000, 2000):
    CONFIGS[f'spse2_n{_n}'] = dict(_M, n=_n, lib='dmsplit_quota_se2_d0.6_b0', models='models_se2')
for _n in (2000, 8000):
    for _name, _extra in [('bins', ['--bins', '1']),
                          ('topk', ['--sdf_k_narrow', '32', '--sdf_k_open', '8', '--sdf_clearance_cap', '0']),
                          ('sdf', ['--collision', 'sdf']), ('hybrid', ['--collision', 'hybrid']), ('h0', None),
                          ('pen', ['--weight_jerk', '0.2', '--weight_reverse', '2', '--weight_gear', '2', '--weight_turn', '0.3']),
                          ('k1', 'batch1')]:
        CONFIGS[f'spc_{_name}_n{_n}'] = (dict(_M, n=_n, args=['--preset', 'cpu', '--batch', '1', '--delta', '0.6']) if _extra == 'batch1' else
                                        dict(_M, n=_n, args=_M['args'] + _extra) if _extra else
                                        dict(_M, n=_n, args=_M['args'] + ['--heuristic', '0'], heu=False))
# 同一個池換 quota 庫的亂數種子 (seed_<池><種子>_n<N>): 看小庫的品質有多少是挑到哪幾條的運氣
for _src, _lib in [('rnd', 'distmatch_quota_d0.6_b0'), ('qual', 'dmqual_quota_d0.6_b0'), ('split', 'dmsplit_quota_d0.6_b0')]:
    for _s in [1, 2]:
        for _n in [1000, 2000, 8000]:
            CONFIGS[f'seed_{_src}{_s}_n{_n}'] = dict(CONFIGS[f'dl_t0.6_n{_n}'], lib=f'{_lib}_s{_s}')

# 12-02 補種子: split N4000 的種子 1/2 (庫從同一個種子重建, N1000/2000/8000 和原庫逐位元相同), 時間下界啟發函數 (h0) 的 3 個種子
for _s in [1, 2]:
    CONFIGS[f'seed_split{_s}_n4000'] = dict(CONFIGS['dl_t0.6_n4000'], lib=f'dmsplit_quota_d0.6_b0_s{_s}')
for _s in (0, 1, 2):
    for _n in (2000, 4000, 8000):
        if _s == 0 and _n != 4000:
            continue  # spc_h0_n2000 / n8000 已有
        CONFIGS[f'spc_h0_s{_s}_n{_n}'] = dict(CONFIGS['spc_h0_n2000'], n=_n, lib=f'dmsplit_quota_d0.6_b0{_sfx(_s)}')
# 12-02 主設定加上分桶 / 截斷 (tipc_<組合>_s<種子>): 以 spc_h0_s<種子>_n4000 (TIP N4000、時間下界、不分桶不截斷) 為基準
#   b04     分桶 0.4 x 0.8、只看同一格 (架構圖原本的參數)
#   b15n1   分桶 1.5 x 1.5 (= 接上半徑)、看周圍 3x3 格: 候選集合和不分桶相同, 分桶只當索引
#   k32 / k64   截斷 K = 32/8 或 64/16 (只依往終點前進的距離排序)
_K = {'k32': ['--sdf_k_narrow', '32', '--sdf_k_open', '8', '--sdf_clearance_cap', '0'],
      'k64': ['--sdf_k_narrow', '64', '--sdf_k_open', '16', '--sdf_clearance_cap', '0']}
_B = {'b04': ['--bins', '1'], 'b15n1': ['--bins', '1', '--bin_dv', '1.5', '--bin_dw', '1.5', '--bin_neighbors', '1']}
for _s in (0, 1, 2):
    for _name, _extra in [('b04', _B['b04']), ('b15n1', _B['b15n1']), ('k32', _K['k32']), ('k64', _K['k64']),
                          ('b15n1k32', _B['b15n1'] + _K['k32']), ('b15n1k64', _B['b15n1'] + _K['k64'])]:
        _c = dict(CONFIGS[f'spc_h0_s{_s}_n4000'])
        _c['args'] = _c['args'] + _extra
        CONFIGS[f'tipc_{_name}_s{_s}'] = _c
# 12-02 定案的主設定 (tip_s<種子>): TIP 庫 (dmsplit_quota_d0.6_b0, β=0, δ0.6) N4000、h = 時間下界 (不用 roadmap)、batch 32、
#   分桶 1.5 x 1.5 看 3x3 格 (只當資料結構, 候選和不分桶相同)、截斷 K = 64/16、車體方塊碰撞、weight_jerk 0.05, 之後接 dynoplan DDP.
#   和 tipc_b15n1k64_s<種子> 完全相同 (結果已在那裡), 這裡只是給它正式的名字
for _s in (0, 1, 2):
    CONFIGS[f'tip_s{_s}'] = dict(CONFIGS[f'tipc_b15n1k64_s{_s}'])

# 12-03 iDb-A* 第一輪的設定 (idb_barn260: num_primitives_0 500、δ0 0.8、roadmap、dynoplan 逐一展開 = batch 1),
#   用 N4000 檔的前 500 條 (--max_motions 500), 驗證 iDb-A* 第一個解 = db-A* + DDP
CONFIGS['idbfirst_n500_d0.8'] = dict(lib='dmsplit_quota_d0.6_b0', models='models', n=4000,
                                     args=['--preset', 'cpu', '--batch', '1', '--delta', '0.8', '--max_motions', '500'], heu=True)

# 12-03 不能原地轉 (最小迴轉半徑 0.5 m, data/models_turn05): TIP 池只留全程 |ω|·R ≤ |v| 的基元 (chunks_dmsplit_tr05),
#   同 TIP 的挑選方法 (offline/distmatch/quota_library.py), 3 個種子; 搜尋參數同主設定 tip_s*
for _s in (0, 1, 2):
    CONFIGS[f'tiptr05_s{_s}'] = dict(CONFIGS[f'tip_s{_s}'], lib='tip_tr05' + (f'_s{_s}' if _s else ''), models='models_turn05')

# 12-06 Omron LD-90 (data/models_ld90s: LD-90 尺寸與運動限制): TIP 整套用 LD-90 重做
#   (訓練解 data/training_ld90s -> 池 chunks_dmsplit_ld90s -> quota_library.py β0, r0.3, cap0.6, min_prog0.3), N4000, 3 個種子; 搜尋參數同 tip_s*
for _s in (0, 1, 2):
    CONFIGS[f'tipld90s_s{_s}'] = dict(CONFIGS[f'tip_s{_s}'], lib='tip_ld90s' + (f'_s{_s}' if _s else ''), models='models_ld90s')
# 12-06 診斷: LD-90 失敗的圖都卡在起點 (top-K 只檢查依「往終點前進」排序的前 16 條, 全撞), 拿掉截斷 (= tipc_b15n1)
for _s in (0, 1, 2):
    CONFIGS[f'tipld90s_noK_s{_s}'] = dict(CONFIGS[f'tipc_b15n1_s{_s}'], lib='tip_ld90s' + (f'_s{_s}' if _s else ''), models='models_ld90s')
# 12-06 有退路的截斷 (--topk_fallback 1): 截斷後留下的全部撞到 -> 節點放回 open, 下次展開不截斷. Jackal 主設定 / LD-90 各 3 個種子
for _s in (0, 1, 2):
    CONFIGS[f'tipfb_s{_s}'] = dict(CONFIGS[f'tip_s{_s}'], args=CONFIGS[f'tip_s{_s}']['args'] + ['--topk_fallback', '1'])
    CONFIGS[f'tipld90s_fb_s{_s}'] = dict(CONFIGS[f'tipld90s_s{_s}'], args=CONFIGS[f'tipld90s_s{_s}']['args'] + ['--topk_fallback', '1'])
# 12-08 LD-90 速度上限 0.9 m/s (data/models_ld90v09) 的敏感度測試: TIP 庫照 tip_ld90s 流程重做 (offline/distmatch/build_tip_ld90v09.sh),
#   搜尋參數同 tipld90s_fb_s*
for _s in (0, 1, 2):
    CONFIGS[f'tipld90v09_fb_s{_s}'] = dict(CONFIGS[f'tipld90s_fb_s{_s}'], lib='tip_ld90v09' + (f'_s{_s}' if _s else ''), models='models_ld90v09')
# 12-08 出入站基元 (offline/distmatch/dock_library.py): 庫最前面放 80 條靜止->靜止的原地轉/倒退, 其餘取原庫前 3920 條, N 仍 4000
for _s in (0, 1, 2):
    for _v in ('ld90s', 'ld90v09'):
        CONFIGS[f'tip{_v}_fbdock_s{_s}'] = dict(CONFIGS[f'tip{_v}_fb_s{_s}'], lib=CONFIGS[f'tip{_v}_fb_s{_s}']['lib'] + '_dock')
# 12-08 靜止起步基元可旋轉 (--rest_rotate 1): 不加基元, 平移模式下起點靜止的基元套用時轉到節點朝向
for _s in (0, 1, 2):
    for _v in ('ld90s', 'ld90v09'):
        CONFIGS[f'tip{_v}_fbrr_s{_s}'] = dict(CONFIGS[f'tip{_v}_fb_s{_s}'], args=CONFIGS[f'tip{_v}_fb_s{_s}']['args'] + ['--rest_rotate', '1'])
    CONFIGS[f'tipfbrr_s{_s}'] = dict(CONFIGS[f'tipfb_s{_s}'], args=CONFIGS[f'tipfb_s{_s}']['args'] + ['--rest_rotate', '1'])

# 12-08 E1 硬體 x batch: 主設定 (LD-90 TIP s0, tipld90s_fb_s0) 只換執行的硬體與 batch.
#   gpu = GPU db-A* (--loop device); cpu{T} = 同一演算法的 CPU 版 (cpu_planner.cpp, -O3, OpenMP T 執行緒)
for _b in (1, 32):
    _a = [x for x in CONFIGS['tipld90s_fb_s0']['args']]
    _a[_a.index('--batch') + 1] = str(_b)
    CONFIGS[f'e1_gpu_b{_b}'] = dict(CONFIGS['tipld90s_fb_s0'], args=_a)
    for _t in (1, 6, 12):
        CONFIGS[f'e1_cpu{_t}_b{_b}'] = dict(CONFIGS['tipld90s_fb_s0'], args=_a + ['--backend', 'cpu', '--threads', str(_t)])

# 12-08 E1 補充: 庫大小 N 對硬體比值的影響 (使用者要的「N 增大試試」, 不是主設定). batch 32, 其餘同 tipld90s_fb_s0.
#   tip_ld90s_all = 同 tip_ld90s 的挑選 (r0.3, 種子 0) 挑到池用完 (前 4000 條和 tip_ld90s 逐位元相同)
#   tip_ld90s_r0  = 同上但不做全庫去重 (r 0), 才能到 8000 以上; 其 N4000 用來看 r 改變本身的影響
for _lib, _ns in [('tip_ld90s_all', (5974,)), ('tip_ld90s_r0', (4000, 8000, 16000))]:
    for _n in _ns:
        _a = list(CONFIGS['tipld90s_fb_s0']['args'])
        _k = 'all' if _lib.endswith('_all') else 'r0'
        CONFIGS[f'e1n_{_k}_n{_n}_gpu'] = dict(CONFIGS['tipld90s_fb_s0'], lib=_lib, n=_n, args=_a)
        for _t in (1, 6, 12):
            CONFIGS[f'e1n_{_k}_n{_n}_cpu{_t}'] = dict(CONFIGS['tipld90s_fb_s0'], lib=_lib, n=_n,
                                                      args=_a + ['--backend', 'cpu', '--threads', str(_t)])

# 12-09 E1 補充: 拿掉碰撞前截斷 (= tipld90s_noK_s0: 主設定去掉 top-K 與退路), 看剪枝對硬體比值的影響. batch 32, N4000
CONFIGS['e1k_noK_gpu'] = dict(CONFIGS['tipld90s_noK_s0'])
for _t in (1, 6, 12):
    CONFIGS[f'e1k_noK_cpu{_t}'] = dict(CONFIGS['tipld90s_noK_s0'],
                                       args=CONFIGS['tipld90s_noK_s0']['args'] + ['--backend', 'cpu', '--threads', str(_t)])

def run(cfg_name, cfg, m, envs, out, timelimit, heu_dir=HEU):
    res, traj = f'{out}/{m}_result.yaml', f'{out}/{m}_traj.yaml'
    lib = f'{PRIMS}/{cfg["lib"]}/jackal_primitives_{cfg.get("n", N)}_{cfg["lib"]}.bin'
    if not os.path.exists(lib):
        return dict(map=m, config=cfg_name, error='no library file')
    cmd = [BIN, '--env_file', f'{envs}/{m}.yaml', '--motionsFile', lib,
           '--models_base_path', f'{WP}/data/{cfg["models"]}', '--outFile', traj, '--results_file', res,
           '--search_timelimit', str(timelimit * 1000)] + cfg['args']
    if cfg.get('heu'):
        if not os.path.exists(f'{heu_dir}/{m}.yaml'):
            return dict(map=m, error='no heu map')
        cmd += ['--heu_map_file', f'{heu_dir}/{m}.yaml']
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if not os.path.exists(res):
        return dict(map=m, error=f'rc {p.returncode}: {p.stderr[-300:]}')
    d = yaml.safe_load(open(res))
    row = dict(map=m, config=cfg_name, status=d['status'], solved=d['solved'], cost=d['cost'],
               cost_search=d['cost_search'], time_search_ms=d['time_search'], time_sdf_ms=d['time_sdf'],
               time_upload_ms=d['time_upload'], time_load_ms=d['time_load'], time_verify_ms=d['time_verify'],
               coarse_verified=d['coarse_verified'], wall_s=wall)
    row.update(d['data'])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', default=['cpu_k1'])
    ap.add_argument('--envs', default=f'{WP}/data/envs/barn_test')
    ap.add_argument('--maps', nargs='+', default=None)
    ap.add_argument('--timelimit', type=float, default=120.0, help='s, 同 CPU 基準')
    ap.add_argument('--tag', default='', help='輸出資料夾後綴 (例如 _fab)')
    ap.add_argument('--heu_dir', default=HEU, help='roadmap 啟發函數檔的資料夾')
    ap.add_argument('--extra_args', default='', help='加在每個設定參數後面, 例如 "--loop host"')
    args = ap.parse_args()
    maps = args.maps or open(f'{args.envs}/maps.txt').read().split()
    for name in args.configs:
        out = f'{OUT}/{name}{args.tag}'
        os.makedirs(out, exist_ok=True)
        rows = []
        t0 = time.time()
        for i, m in enumerate(maps):
            cfg = dict(CONFIGS[name], args=CONFIGS[name]['args'] + shlex.split(args.extra_args))
            rows.append(run(name, cfg, m, args.envs, out, args.timelimit, args.heu_dir))
            if (i + 1) % 20 == 0 or i + 1 == len(maps):
                df = pd.DataFrame(rows)
                print(f'{name}: {i + 1}/{len(maps)} 張, 解出 {int(df.solved.sum()) if "solved" in df else 0}, '
                      f'{time.time() - t0:.0f} s', flush=True)
        pd.DataFrame(rows).to_csv(f'{OUT}/{name}{args.tag}.csv', index=False)


if __name__ == '__main__':
    main()
