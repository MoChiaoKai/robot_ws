# 產生 primitive_generation_flow.html (使用者給的流程圖格式)
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
OUT = f'{_WS}/wafer_planner/docs/figures/primitive_generation_flow.html'
W, H = 2000, 1440
BLUE, GRAY, RED, BOXS, GREEN = '#2f6db5', '#6b7280', '#f07070', '#b9c3d3', '#5cae78'
COLS = [63, 562, 1061, 1560]; BW = 374
o = []

def box(x, y, w, h, lines, stroke=BOXS, size=30):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#fff" stroke="{stroke}" stroke-width="1.6"/>')
    cy = y + h / 2; n = len(lines); lh = size * 1.5
    for k, t in enumerate(lines):
        ty = cy + (k - (n - 1) / 2) * lh + size * 0.35
        o.append(f'<text x="{x + w / 2}" y="{ty:.1f}" font-size="{size}" text-anchor="middle" fill="#111">{t}</text>')

def arrow(pts, color=BLUE, width=2.4, head=True):
    d = 'M' + ' L'.join(f'{x} {y}' for x, y in pts)
    m = f' marker-end="url(#h{"b" if color == BLUE else ("g" if color == GRAY else "r")})"' if head else ''
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{m}/>')

def group(x, y, w, h, title, kind, ty=None):
    if kind == 'gray':
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" stroke="#8a8f98" stroke-width="2" stroke-dasharray="10 7"/>')
        o.append(f'<text x="{x + w / 2}" y="{y + 32}" font-size="32" text-anchor="middle" fill="{GRAY}">{title}</text>')
    elif kind == 'red':
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" stroke="{RED}" stroke-width="3" stroke-dasharray="20 11"/>')
        o.append(f'<text x="{x + w / 2}" y="{y + 38}" font-size="40" font-weight="700" text-anchor="middle" fill="{RED}">{title}</text>')
    else:
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="none" stroke="#2a6fc9" stroke-width="2"/>')
        o.append(f'<text x="{x + w / 2}" y="{ty or y + 36}" font-size="36" text-anchor="middle" fill="#1a73e8">{title}</text>')

def row(y, h, labels):
    for c, lab in zip(COLS, labels):
        box(c, y, BW, h, lab)
    for a, b in zip(COLS[:-1], COLS[1:]):
        arrow([(a + BW, y + h / 2), (b - 2, y + h / 2)])

# ---- Planning experience ----
group(32, 26, 1936, 190, 'Planning Experience (CPU)', 'gray')
TOP = [(63, ['Training Maps']), (812, ['db-A* + DDP Planning']), (1560, ['Training Solutions'])]
for x, lab in TOP:
    box(x, 84, BW, 100, lab)
arrow([(437, 134), (810, 134)]); arrow([(1186, 134), (1558, 134)])

# ---- Primitive generation ----
group(32, 262, 1936, 1024, 'Primitive Generation (Offline, CPU)', 'red')
# group 1: boundary-state pairs
g1y, g1h = 322, 360
group(48, g1y, 1904, g1h, 'Boundary-State Pair Sampling', 'blue')
cy = g1y + 210
box(COLS[0], cy - 70, BW, 140, ['Anchor Segment', 'Sampling'])
box(COLS[1], cy - 70, BW, 140, ['Endpoint', 'Velocity Check'])
ys = [cy - 92, cy, cy + 92]
for yy, lab in zip(ys, ['Direct', 'Cut', 'Rest']):
    box(COLS[2], yy - 38, BW, 76, [lab])
box(COLS[3], cy - 70, BW, 140, ['Slip Clipping'])
arrow([(COLS[0] + BW, cy), (COLS[1] - 2, cy)])
xb = (COLS[1] + BW + COLS[2]) / 2
arrow([(COLS[1] + BW, cy), (xb, cy)], head=False)
arrow([(xb, ys[0]), (xb, ys[2])], head=False)
for yy in ys:
    arrow([(xb, yy), (COLS[2] - 2, yy)])
xm = (COLS[2] + BW + COLS[3]) / 2
for yy in ys:
    arrow([(COLS[2] + BW, yy), (xm, yy)], head=False)
arrow([(xm, ys[0]), (xm, ys[2])], head=False)
arrow([(xm, cy), (COLS[3] - 2, cy)])
# group 2: BVP
g2y, g2h = g1y + g1h + 56, 232
group(48, g2y, 1904, g2h, 'Obstacle-Free BVP Primitive Generation', 'blue')
row(g2y + 70, 140, [['Fixed-Horizon BVP'], ['Free-Time', 'Re-Solve'], ['Feasibility Check'], ['Trajectory Cutting']])
# group 3: library selection
g3y, g3h = g2y + g2h + 56, 232
group(48, g3y, 1904, g3h, 'Library Selection', 'blue')
row(g3y + 70, 140, [['Canonical Form'], ['Collision Filter'], ['Progress Filter'], ['Quota Selection']])
arrow([(1000, g1y + g1h), (1000, g2y - 2)])
arrow([(1000, g2y + g2h), (1000, g3y - 2)])
# output
red_bottom = 262 + 1024
arrow([(1000, g3y + g3h), (1000, red_bottom + 46)])
box(813, red_bottom + 48, 374, 90, ['Motion Primitive Library'], stroke=GREEN, size=30)

# training solutions feed: pair sampling + library selection
arrow([(1747, 184), (1747, g1y - 2)], color=GRAY, width=3)
arrow([(1934, 134), (1984, 134), (1984, g3y + g3h / 2), (1954, g3y + g3h / 2)], color=GRAY, width=3)

svg = '\n'.join(o)
html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Primitive Generation Flow</title>
<style>html,body{{margin:0;background:#fff}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
  <marker id="hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1.5 L10 5 L0 8.5 z" fill="{BLUE}"/></marker>
  <marker id="hg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0 1.5 L10 5 L0 8.5 z" fill="{GRAY}"/></marker>
</defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{svg}
</svg></body></html>'''
open(OUT, 'w').write(html)
