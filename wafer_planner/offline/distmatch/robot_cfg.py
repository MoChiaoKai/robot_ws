"""
TIP 產生流程的車型設定 (12-06). 不設環境變數時和原本 Jackal 流程完全相同.
  DM_MODELS  車型資料夾 (含 jackal.yaml), 例如 data/models_ld90s/; 設了就從 yaml 讀速度上限與車體尺寸
  DM_BUILD   dynoplan 執行檔資料夾 (預設 third_party/dynoplan/build)
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import os

import yaml

WS = _WS
MODELS = os.environ.get('DM_MODELS', f'{WS}/wafer_planner/data/models/').rstrip('/') + '/'
BUILD = os.environ.get('DM_BUILD', f'{WS}/third_party/dynoplan/build')

if 'DM_MODELS' in os.environ:
    _m = yaml.safe_load(open(f'{MODELS}jackal.yaml'))
    V_MAX = float(_m['max_vel'])
    V_MIN = float(_m.get('min_vel', -V_MAX))
    W_MAX = float(_m['max_angular_vel'])
    _L, _W = (float(x) for x in _m['size'])
    BODY_C = _L / 4                                  # 車體方塊以兩個圓 (中心 ±L/4) 覆蓋
    R_BODY = (BODY_C ** 2 + (_W / 2) ** 2) ** 0.5
else:                                                # 原本 Jackal 的值
    V_MAX, V_MIN, W_MAX = 2.0, -2.0, 4.0
    BODY_C, R_BODY = 0.127, 0.25
