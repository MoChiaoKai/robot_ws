# GPU db-A* 詳細流程圖 (格式同 system_overview; 步驟照 planner.cu 的 k_search S1..S8). 輸出 gpu_dbastar_flow_detailed.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
OUT = f'{_WS}/wafer_planner/docs/figures/gpu_dbastar_flow_detailed.html'
W, H = 2000, 1600
BLUE, BOXS, GREEN, ORANGE, GRAY, RED = '#2f6db5', '#b4c4d8', '#5cae78', '#d0661c', '#6b7280', '#f07070'
o = []

def rect(x, y, w, h, color, dash=None, fill='none', rx=3):
    da = f' stroke-dasharray="{dash}"' if dash else ''
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{color}" stroke-width="3"{da}/>')

def box(x, y, w, h, lines, stroke=BOXS, size=29):
    rect(x, y, w, h, stroke, fill='#fff', rx=4)
    cy, n, lh = y + h / 2, len(lines), size * 1.35
    for k, t in enumerate(lines):
        o.append(f'<text x="{x + w / 2}" y="{cy + (k - (n - 1) / 2) * lh + size * 0.35:.1f}" font-size="{size}" text-anchor="middle" fill="#111">{t}</text>')

def line(pts, head=True, color=BLUE, width=2.6):
    d = 'M' + ' L'.join(f'{x} {y}' for x, y in pts)
    me = f' marker-end="url(#{ {BLUE: "hb", ORANGE: "ho"}[color] })"' if head else ''
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{me}/>')

def text(x, y, t, size, color, bold=False, anchor='middle', bg=False, rot=None):
    tr = f' transform="rotate({rot} {x} {y})"' if rot is not None else ''
    if bg:
        tw = len(t) * size * (0.56 if bold else 0.5)
        x0 = x - tw / 2 if anchor == 'middle' else x
        o.append(f'<rect x="{x0 - 12}" y="{y - size}" width="{tw + 24}" height="{size * 1.4}" fill="#fff"{tr}/>')
    fw = ' font-weight="700"' if bold else ''
    o.append(f'<text x="{x}" y="{y}" font-size="{size}"{fw} text-anchor="{anchor}" fill="{color}"{tr}>{t}</text>')

# ---- inputs ----
box(110, 78, 374, 92, ['Start &amp; Goal'])
box(590, 78, 320, 92, ['Map'])
for x, name, t in [(1063, 'Signed Distance Field', 'CUDA Texture Memory'), (1483, 'Motion Primitives', 'CUDA Global Memory')]:
    rect(x, 38, 407, 150, ORANGE, '18 10')
    text(x + 203, 50, t, 29, ORANGE, bold=True, bg=True)
    box(x + 17, 78, 374, 92, [name])
line([(910, 124), (1078, 124)])
line([(1267, 170), (1267, 212), (1687, 212), (1687, 170)], head=False, color=ORANGE, width=3)
line([(1477, 212), (1477, 246)], color=ORANGE, width=3)

# ---- kernel ----
rect(30, 250, 1940, 1218, RED, '22 12')
text(1000, 296, 'Persistent GPU Kernel', 40, RED, bold=True)
GX, GW, GH, STEP, Y0 = 110, 1780, 196, 262, 320
X4, W4, X3, W3 = [130, 586, 1042, 1498], 370, [130, 780, 1428], 440
groups = [
    ('Batch Node Selection', X3, W3, [['Top-32 per Warp'], ['Block &amp; Global Merge'], ['Goal &amp; Stop Check']]),
    ('Candidate Generation &amp; Ranking', X4, W4, [['(v, ω) Bin Lookup'], ['Connection Filter', '(distance ≤ αδ)'], ['Goal-Progress', 'Scoring'], ['Adaptive Top-K', 'Selection']]),
    ('SDF Collision Check', X4, W4, [['Transform to', 'Node Pose'], ['Bounds &amp; SDF Check'], ['Intermediate', 'Goal Check'], ['Cost &amp; Heuristic', 'Evaluation (g, h)']]),
    ('Duplicate Pruning &amp; Insertion', X4, W4, [['Existing-Node', 'Radius Query'], ['Same-Batch', 'Conflict Query'], ['Parallel Conflict', 'Resolution'], ['Cost Update &amp;', 'Node Insertion']]),
]
for i, (title, xs, w, names) in enumerate(groups):
    y = Y0 + i * STEP
    rect(GX, y, GW, GH, BLUE)
    text(1000, y + 42, title, 34, BLUE)
    for x, nm in zip(xs, names):
        box(x, y + 62, w, 114, nm)
    for a, b in zip(xs[:-1], xs[1:]):
        line([(a + w, y + 119), (b - 2, y + 119)])
    if i == 2:
        text((xs[1] + w + xs[2]) / 2, y + 108, 'free', 24, '#222')
for i, lab in enumerate(['popped nodes (≤ 32)', 'candidates', 'collision-free children']):
    y = Y0 + i * STEP + GH
    line([(1000, y), (1000, y + STEP - GH - 2)])
    text(1020, y + 42, lab, 26, '#222', anchor='start')
line([(297, 170), (297, Y0 - 2)])                                               # start & goal

# loop (left lane)
yb = Y0 + 3 * STEP + GH
line([(1000, yb), (1000, yb + 40), (70, yb + 40), (70, Y0 + 119), (GX - 2, Y0 + 119)])
text(530, yb + 49, 'Next Iteration', 26, '#222', bg=True)
# exit (right lane)
line([(1868, Y0 + 119), (1930, Y0 + 119), (1930, 1399), (1870, 1399)])
text(1939, 880, 'goal reached', 26, '#222', bg=True, rot=-90)
box(1498, 1354, 370, 90, ['Path Backtracking'])
line([(1683, 1444), (1683, 1500)])
box(1498, 1502, 370, 84, ['Coarse Trajectory'], stroke=GREEN)

def mk(i, c):
    return (f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
            f'<path d="M0 1.5 L10 5 L0 8.5 z" fill="{c}"/></marker>')
html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>GPU db-A* Detailed Flow</title>
<style>html,body{{margin:0;background:#fff;overflow:hidden}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>{mk('hb', BLUE)}{mk('ho', ORANGE)}</defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(o)}
</svg></body></html>'''
open(OUT, 'w').write(html)
