# 兩張展開圖 (照使用者 draw.io 的版面), 紅色實線框 = 我的設計 (貢獻).
# 輸出 search_contrib.html / tip_generation_contrib.html; 渲染:
#   google-chrome --headless --hide-scrollbars --screenshot=X.png --window-size=W,H X.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
DIR = f'{_WS}/wafer_planner/docs/figures/'
BLUE, BOXS, GREEN, YELLOW, ORANGE, GRAY, RED = '#2f6db5', '#9fb3cc', '#3f9a60', '#e0b000', '#d0661c', '#6b7280', '#e03131'


class Fig:
    def __init__(self):
        self.o = []

    def text(self, x, y, t, size, color, bold=False, anchor='middle', rot=None, bgw=None):
        tr = f' transform="rotate({rot} {x} {y})"' if rot is not None else ''
        if bgw:
            x0 = x - bgw / 2 if anchor == 'middle' else x - 10
            self.o.append(f'<rect x="{x0}" y="{y - size}" width="{bgw}" height="{size * 1.4}" fill="#fff"{tr}/>')
        fw = ' font-weight="bold"' if bold else ''
        self.o.append(f'<text x="{x}" y="{y}" font-size="{size}"{fw} text-anchor="{anchor}" fill="{color}"{tr}>{t}</text>')

    def box(self, x, y, w, h, lines, size=28, stroke=BOXS):
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#fff" stroke="{stroke}" stroke-width="2.5"/>')
        lines = lines if isinstance(lines, list) else [lines]
        for k, s in enumerate(lines):
            self.text(x + w / 2, y + h / 2 + (k - (len(lines) - 1) / 2) * size * 1.3 + size * 0.35, s, size, '#111')

    def cyl(self, x, y, w, h, t, color, size=28):
        ry = 13
        self.o.append(f'<path d="M{x} {y + ry} L{x} {y + h - ry} A{w / 2} {ry} 0 0 0 {x + w} {y + h - ry} '
                      f'L{x + w} {y + ry}" fill="#fff" stroke="{color}" stroke-width="3"/>')
        self.o.append(f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}" fill="#fff" stroke="{color}" stroke-width="3"/>')
        self.text(x + w / 2, y + h / 2 + ry / 2 + size * 0.35, t, size, '#111')

    def line(self, pts, head=True, color=BLUE, width=2.6):
        d = 'M' + ' L'.join(f'{x} {y}' for x, y in pts)
        mk = f' marker-end="url(#{ {BLUE: "hb", ORANGE: "ho"}[color] })"' if head else ''
        self.o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{mk}/>')

    def frame(self, x, y, w, h, color, dash=None, width=2.5, rx=3):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="none" stroke="{color}" stroke-width="{width}"{da}/>')

    def contrib(self, x0, y0, x1, y1, tag, pad=14, side='right'):   # 紅色實線框 + 實驗編號
        self.frame(x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, RED, width=5, rx=10)
        bw, bh = 74, 40
        bx = x1 + pad - bw if side == 'right' else x0 - pad
        by = y0 - pad - bh / 2
        self.o.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="{RED}"/>')
        self.text(bx + bw / 2, by + bh / 2 + 10, tag, 28, '#fff', bold=True)

    def legend(self, x, y):
        self.frame(x, y - 26, 60, 36, RED, width=5, rx=8)
        self.text(x + 78, y, 'Proposed design (Ek = its ablation study)', 28, '#222', anchor='start')

    def write(self, name, W, H, title):
        def mk(i, c):
            return (f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
                    f'<path d="M0 1.5 L10 5 L0 8.5 z" fill="{c}"/></marker>')
        html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>html,body{{margin:0;background:#fff;overflow:hidden}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans","DejaVu Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>{mk('hb', BLUE)}{mk('ho', ORANGE)}</defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(self.o)}
</svg></body></html>'''
        open(DIR + name, 'w').write(html)


# ================= Global Kinodynamic Search =================
f = Fig()
f.cyl(160, 45, 380, 110, 'Start &amp; Goal', YELLOW)
f.cyl(640, 45, 360, 110, 'Map', YELLOW)
for x, name, lab in [(1060, 'Signed Distance Field', 'CUDA Texture Memory'), (1540, 'TIP Library', 'CUDA Global Memory')]:
    f.frame(x, 20, 420, 160, ORANGE, dash='16 9')
    f.text(x + 14, 48, lab, 24, ORANGE, bold=True, anchor='start')
    f.cyl(x + 20, 60, 380, 105, name, YELLOW)
f.line([(1000, 112), (1076, 112)])
f.line([(1270, 180), (1270, 205), (1750, 205), (1750, 180)], head=False, color=ORANGE, width=3)
f.line([(1510, 205), (1510, 236)], color=ORANGE, width=3)
f.line([(350, 155), (350, 236)])

f.frame(30, 240, 1940, 1125, GRAY, dash='20 11', width=3)
f.text(1000, 278, 'GPU Kernel', 32, GRAY, bold=True, bgw=220)
GX, GW, GH, STEP, Y0, BW, BH = 110, 1780, 200, 270, 300, 370, 110
X4, X3 = [140, 590, 1040, 1490], [140, 815, 1490]
rows = [
    ('Batch Node Selection', X3, ['Top-B per Warp', 'Block &amp; Global Merge', 'Goal Check']),
    ('Candidate Generation &amp; Ranking', X4, ['Bin Lookup', 'Connection Filter', 'Goal-Progress Scoring', ['Adaptive Top-K', 'Selection']]),
    ('Collision Check', X4[:2] + X4[3:], ['Transform to Node Pose', 'Bounds &amp; Footprint Check', ['Cost &amp; Heuristic', 'Evaluation']]),
    ('Duplicate Pruning &amp; Insertion', X4, [['Existing-Node', 'Radius Query'], ['Same-Batch', 'Conflict Query'], ['Parallel Conflict', 'Resolution'], ['Cost Update &amp;', 'Node Insertion']]),
]
for i, (title, xs, names) in enumerate(rows):
    y = Y0 + i * STEP
    f.frame(GX, y, GW, GH, BLUE)
    f.text(1000, y + 40, title, 32, BLUE, bold=True)
    for x, nm in zip(xs, names):
        f.box(x, y + 70, BW, BH, nm, size=27 if isinstance(nm, list) else 28)
    for a, b in zip(xs[:-1], xs[1:]):
        f.line([(a + BW, y + 125), (b - 2, y + 125)])
for i, lab in enumerate(['Popped Nodes', 'Candidates', 'Collision-free Candidates']):
    y = Y0 + i * STEP + GH
    f.line([(1000, y), (1000, y + STEP - GH - 2)])
    f.text(1018, y + 44, lab, 26, '#222', anchor='start')
# 貢獻
r = lambda i: (Y0 + i * STEP + 70, Y0 + i * STEP + 70 + BH)
f.contrib(X3[0], r(0)[0], X3[2] + BW, r(0)[1], 'E1')           # batch node selection (GPU parallel search)
f.contrib(X4[1], r(3)[0], X4[2] + BW, r(3)[1], 'E1')           # same-batch conflict + parallel resolution
f.contrib(X4[3], r(2)[0], X4[3] + BW, r(2)[1], 'E2')           # cost: jerk penalty
f.contrib(X4[0], r(1)[0], X4[0] + BW, r(1)[1], 'E4')           # binning
f.contrib(X4[2], r(1)[0], X4[3] + BW, r(1)[1], 'E5')           # scoring + adaptive top-K
# loop / exit
yb = Y0 + 3 * STEP + GH
f.line([(1000, yb), (1000, yb + 22), (70, yb + 22), (70, Y0 + 125), (GX - 2, Y0 + 125)])
f.text(540, yb + 31, 'Iteration Loop', 26, '#222', bgw=200)
f.line([(X3[2] + BW + 14, Y0 + 125), (1935, Y0 + 125), (1935, 1445), (1886, 1445)])
f.text(1944, 820, 'Goal Reached', 26, '#222', rot=-90, bgw=180)
f.cyl(1500, 1390, 380, 110, 'Coarse Trajectory', GREEN)
f.legend(60, 1455)
f.write('search_contrib.html', 2000, 1525, 'Global Kinodynamic Search')

# ================= Trajectory-Informed Primitive Generation =================
f = Fig()
f.cyl(90, 30, 380, 110, 'Training Trajectories', YELLOW)
g1y, g1h = 210, 400
f.frame(60, g1y, 1880, g1h, BLUE)
f.text(1000, g1y + 42, 'State Pair Sampling', 32, BLUE, bold=True)
cy = g1y + 230
f.box(100, cy - 60, 370, 120, 'Segment Sampling')
f.box(570, cy - 60, 370, 120, ['Endpoint', 'Velocity Check'])
f.line([(470, cy), (568, cy)])
f.line([(280, 140), (280, cy - 62)])
ys = [cy - 100, cy, cy + 100]
xb, bx = 1020, 1440
f.line([(940, cy), (xb, cy)], head=False)
f.line([(xb, ys[0]), (xb, ys[2])], head=False)
for yy, lab, cond in zip(ys, ['Rest', 'Cut', 'Direct'], ['at rest', 'opposite velocity', 'otherwise']):
    f.line([(xb, yy), (bx - 2, yy)])
    f.text((xb + bx) / 2, yy - 10, cond, 24, '#222')
    f.box(bx, yy - 38, 400, 76, lab)
xm = 1890
for yy in ys:
    f.line([(bx + 400, yy), (xm, yy)], head=False)
f.line([(xm, ys[0]), (xm, g1y + g1h + 70), (285, g1y + g1h + 70), (285, g1y + g1h + 168)])
lab_y = g1y + g1h + 79
f.o.append(f'<rect x="830" y="{lab_y - 30}" width="340" height="42" fill="#fff"/>')
f.text(1000, lab_y, 'State Pair (x<tspan baseline-shift="sub" font-size="20">0</tspan>, '
       'x<tspan baseline-shift="sub" font-size="20">T</tspan>, T)', 28, '#222')
g2y, g2h = g1y + g1h + 110, 230
f.frame(60, g2y, 1880, g2h, BLUE)
f.text(1000, g2y + 42, 'Primitive Synthesis &amp; Selection', 32, BLUE, bold=True)
cols = [100, 570, 1040, 1510]
for x, nm in zip(cols, ['Boundary Value Problem', 'Feasibility Check', 'Trajectory Splitting', ['Per-(v, ω) Cell', 'Quota Selection']]):
    f.box(x, g2y + 80, 370, 110, nm, size=27 if isinstance(nm, list) else 28)
for a, b in zip(cols[:-1], cols[1:]):
    f.line([(a + 370, g2y + 135), (b - 2, g2y + 135)])
f.line([(1695, g2y + 190), (1695, g2y + g2h + 56)])
f.cyl(1505, g2y + g2h + 58, 380, 110, 'TIP Library', GREEN)
f.contrib(60, g1y, 1940, g1y + g1h, 'E3', pad=16)              # state pair sampling (TIP vs uniform)
f.contrib(570, g2y + 80, 940, g2y + 190, 'E2', side='left')   # slip feasibility filter
f.contrib(1510, g2y + 80, 1880, g2y + 190, 'E3')               # per-(v, ω) cell quota selection
f.legend(60, g2y + g2h + 120)
f.write('tip_generation_contrib.html', 2000, g2y + g2h + 190, 'Trajectory-Informed Primitive Generation')
print(g2y + g2h + 190)
