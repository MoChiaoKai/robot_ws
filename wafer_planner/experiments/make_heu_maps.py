#!/usr/bin/env python3
"""
為每張地圖建一份共用的 roadmap 啟發式 (heuristic 1), 讓所有基元庫、所有 N 用同一份 (--heu_map_file), 比較才公平.
main_dbastar 沒給 --heu_map_file 時會自己建 roadmap 並寫到固定路徑 /tmp/dynoplan/tmp_heu_map.yaml,
所以這裡一張一張依序跑 (不能平行), 每張建完就複製出來. 搜尋時間給 1 ms, 只為了建 roadmap (每張約 2 s).
roadmap 只和地圖有關 (取樣 + 碰撞檢查), 用哪個基元庫建都一樣, 這裡固定用 long N=500.
用法: python3 make_heu_maps.py --envs <env 資料夾> --maps barn1 barn2 ... --out <bench>/heu_maps
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import argparse
import os
import shutil
import subprocess

WS = _WS
BUILD = f'{WS}/third_party/dynoplan/build'
LD = f'{WS}/third_party/pinocchio_3.9.0/lib:/opt/openrobots/lib:{WS}/third_party/crocoddyl_install/lib'
TMP = '/tmp/dynoplan/tmp_heu_map.yaml'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', required=True)
    ap.add_argument('--maps', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prims', default=f'{WS}/wafer_planner/data/primitives/long/jackal_primitives_500_long.bin')
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[],
                    help='其餘參數原樣傳給 main_dbastar (例如 fab 用 --num_sample_trials 30000 --max_size_heu_map 8000)')
    args = ap.parse_args()
    args.envs, args.out, args.prims = map(os.path.abspath, (args.envs, args.out, args.prims))   # main_dbastar 在 BUILD 執行
    os.makedirs(args.out, exist_ok=True)
    scratch = f'{args.out}/_build'
    os.makedirs(scratch, exist_ok=True)
    for k, m in enumerate(args.maps):
        dst = f'{args.out}/{m}.yaml'
        if os.path.exists(dst):
            continue
        if os.path.exists(TMP):
            os.remove(TMP)
        subprocess.run([f'{BUILD}/main_dbastar', '--env_file', f'{args.envs}/{m}.yaml', '--motionsFile', args.prims,
                        '--models_base_path', f'{WS}/wafer_planner/data/models/', '--delta', '0.8', '--heuristic', '1',
                        '--search_timelimit', '1', '--outFile', f'{scratch}/traj.yaml',
                        '--results_file', f'{scratch}/res.yaml'] + args.extra,
                       cwd=BUILD, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env=dict(os.environ, LD_LIBRARY_PATH=LD))
        with open(TMP) as f:
            assert f.read().count('x:') > 100, f'roadmap too small: {m}'
        shutil.copy(TMP, dst)
        print(f'{k + 1}/{len(args.maps)} {m}', flush=True)
    shutil.rmtree(scratch)


if __name__ == '__main__':
    main()
