# GPU db-A* 平行方式 (依 planner.cu 的 k_search). 四個階段的名字同 system_overview. 輸出 gpu_parallel_mapping.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
OUT = f'{_WS}/wafer_planner/docs/figures/gpu_parallel_mapping.html'
W, H = 2000, 1090
BLUE, BOXS, GREEN, GRAY, LBLUE, RED = '#2f6db5', '#b4c4d8', '#5cae78', '#6b7280', '#cfe0f5', '#d9534f'
o = []

def rect(x, y, w, h, stroke=BOXS, fill='#fff', sw=3, dash=None, rx=4):
    da = f' stroke-dasharray="{dash}"' if dash else ''
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>')

def text(x, y, t, size=22, color='#111', bold=False, anchor='middle', bg=False, rot=None):
    if bg:
        tw = len(t) * size * 0.52
        o.append(f'<rect x="{x - tw / 2 - 10}" y="{y - size}" width="{tw + 20}" height="{size * 1.45}" fill="#fff"/>')
    fw = ' font-weight="700"' if bold else ''
    tr = f' transform="rotate({rot} {x} {y})"' if rot is not None else ''
    o.append(f'<text x="{x}" y="{y}" font-size="{size}"{fw} text-anchor="{anchor}" fill="{color}"{tr}>{t}</text>')

def line(pts, head=True, color=BLUE, width=2.6, dash=None):
    d = 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in pts)
    me = f' marker-end="url(#{"hb" if color == BLUE else "hg"})"' if head else ''
    da = f' stroke-dasharray="{dash}"' if dash else ''
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{da}{me}/>')

def bez(p, t):
    (a, b), (c, d), (e, f), (g, h) = p
    u = 1 - t
    return (u**3 * a + 3 * u * u * t * c + 3 * u * t * t * e + t**3 * g, u**3 * b + 3 * u * u * t * d + 3 * u * t * t * f + t**3 * h)

# ---- kernel group ----
rect(30, 30, 1940, 880, stroke=BLUE, sw=3.5, rx=3)
text(1000, 78, 'Persistent Cooperative Kernel (Launched Once per Search)', 34, BLUE)
text(1000, 114, 'all thread blocks stay resident on the GPU (#SM × 5 blocks × 256 threads); stages are separated by grid-wide sync',
     22, GRAY)

PW, GAP, X0, PT, PB = 440, 46, 58, 140, 830
xs = [X0 + i * (PW + GAP) for i in range(4)]
heads = [['Batch Node', 'Selection'], ['Candidate Generation', '&amp; Ranking'], ['SDF Collision', 'Check'],
         ['Duplicate Pruning', '&amp; Insertion']]
unit = ['1 warp → 32 open nodes', '1 block → 1 popped node', '1 warp → 1 candidate', '1 warp → 1 child node']
sub = ['lane = node', 'thread = primitive', 'lane = circle × path segment (2 × 16)', 'lane = hash cell (27)']
notes = [['Bitonic sort per warp, merge per block;', 'block 0 merges all blocks, pops the', 'best B ≤ 32 nodes, checks the goal.'],
         ["Threads scan the node's (v, ω) bin,", 'keep αδ-close starts (prefix-sum', 'compaction), score → adaptive top-K.'],
         ['16 path segments for each of the 2', 'circles; SDF skips free length.', 'Warp vote: any lane hits → reject.'],
         ['Radius query over 27 neighbour cells;', 'same-batch conflicts kept in fixed', 'order; 1 thread per insert / update.']]
for i, x in enumerate(xs):
    rect(x, PT, PW, PB - PT)
    for k, t in enumerate(heads[i]):
        text(x + PW / 2, PT + 46 + k * 38, t, 30)
    line([(x, PT + 112), (x + PW, PT + 112)], head=False, color=BOXS, width=2)
    text(x + PW / 2, PT + 160, unit[i], 26, BLUE, bold=True)
    text(x + PW / 2, PT + 192, sub[i], 22, GRAY)
    for k, t in enumerate(notes[i]):
        text(x + 22, 742 + k * 30, t, 20, '#333', anchor='start')
for a, b in zip(xs[:-1], xs[1:]):
    line([(a + PW, PT + 56), (b - 2, PT + 56)])
    gx = (a + PW + b) / 2
    line([(gx, PT + 120), (gx, 460)], head=False, color=GRAY, width=2, dash='8 7')
    line([(gx, 580), (gx, PB)], head=False, color=GRAY, width=2, dash='8 7')
    text(gx + 7, 520, 'grid sync', 20, GRAY, rot=-90)

# ---- panel 1: node selection ----
x = xs[0]
text(x + 20, 372, 'open list (node pool)', 18, GRAY, anchor='start')
pat = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1]
for k, op in enumerate(pat):
    rect(x + 20 + k * 20, 382, 18, 26, stroke=BOXS, fill=LBLUE if op else '#eef0f3', sw=1.5, rx=2)
for s, lab in enumerate(['warp 0', 'warp 1', '…', 'warp W']):
    sx = x + 20 + s * 100
    line([(sx + 2, 414), (sx + 2, 420), (sx + 96, 420), (sx + 96, 414)], head=False, color=GRAY, width=1.6)
    text(sx + 49, 442, lab, 18, GRAY)
    rect(sx + 8, 462, 82, 34, stroke=BLUE, sw=2)
    text(sx + 49, 485, 'top 32', 18, BLUE)
    line([(sx + 49, 496), (x + 220, 556)], color=BLUE, width=1.8)
rect(x + 120, 558, 200, 38, stroke=BLUE, sw=2)
text(x + 220, 584, 'block merge', 20, BLUE)
line([(x + 220, 596), (x + 220, 632)], color=BLUE, width=1.8)
rect(x + 70, 634, 300, 38, stroke=BLUE, sw=2, fill=LBLUE)
text(x + 220, 660, 'block 0: pop B ≤ 32 nodes', 20, '#111')

# ---- panel 2: candidate generation & ranking ----
x = xs[1]
nx = [x + 70, x + 165, x + 260, x + 360]
for k, (cx, lab) in enumerate(zip(nx, ['n₁', 'n₂', '…', 'n_B'])):
    if lab == '…':
        text(cx, 386, '…', 24, GRAY)
        text(cx, 448, '…', 22, GRAY)
        continue
    o.append(f'<circle cx="{cx}" cy="{378}" r="17" fill="{LBLUE}" stroke="{BLUE}" stroke-width="2"/>')
    text(cx, 385, lab.replace('n_B', 'n<tspan font-size="13" dy="4">B</tspan>'), 18)
    line([(cx, 395), (cx, 418)], color=BLUE, width=1.8)
    rect(cx - 40, 420, 80, 32, stroke=BLUE, sw=2)
    text(cx, 442, f'block {k + 1}' if k < 2 else 'block B', 17, BLUE)
# zoom of block 2
line([(nx[1] - 40, 452), (x + 20, 480)], head=False, color=GRAY, width=1.4, dash='5 5')
line([(nx[1] + 40, 452), (x + 420, 480)], head=False, color=GRAY, width=1.4, dash='5 5')
rect(x + 20, 480, 400, 225, stroke=GRAY, sw=1.6, dash='6 5')
gx0, gy0, cs = x + 40, 520, 24
for r in range(5):
    for c in range(5):
        rect(gx0 + c * cs, gy0 + r * cs, cs, cs, stroke=BOXS, fill=LBLUE if (r, c) == (2, 2) else '#fff', sw=1.3, rx=0)
text(gx0 + 60, gy0 + 150, '(v, ω) bins', 17, GRAY)
text(gx0 + 2, gy0 - 10, 'ω →', 15, GRAY, anchor='start')
line([(gx0 + 2.5 * cs + 10, gy0 + 2.5 * cs), (x + 205, 600)], color=GRAY, width=1.6)
ox, oy = x + 215, 600
import math
for k in range(9):
    a = math.radians(-60 + k * 15)
    ex, ey = ox + 175 * math.cos(a), oy + 175 * math.sin(a) * 0.55
    cx1, cy1 = ox + 80, oy
    keep = k in (3, 4, 5)
    o.append(f'<path d="M{ox} {oy} Q{cx1} {cy1} {ex:.1f} {ey:.1f}" fill="none" stroke="{BLUE if keep else "#c3c9d2"}" '
             f'stroke-width="{3 if keep else 1.8}"/>')
o.append(f'<circle cx="{ox}" cy="{oy}" r="5" fill="#111"/>')
text(x + 300, 512, 'thread i tests primitive i', 17, GRAY)
text(x + 385, 690, 'top-K', 18, BLUE, bold=True)

# ---- panel 3: SDF collision check ----
x = xs[2]
rect(x + 255, 395, 120, 70, stroke='#9aa3ad', fill='#d5d9de', sw=1.5, rx=2)
text(x + 315, 437, 'obstacle', 17, '#555')
P = [(x + 40, 610), (x + 170, 615), (x + 230, 500), (x + 410, 485)]
n = 8
pts = [bez(P, t / n) for t in range(n + 1)]
for k in range(n):
    sub_pts = [bez(P, (k + j / 6) / n) for j in range(7)]
    line(sub_pts, head=False, color=BLUE if k % 2 == 0 else '#8fb3e0', width=6)
for px_, py_ in pts:
    o.append(f'<circle cx="{px_:.1f}" cy="{py_:.1f}" r="4" fill="#fff" stroke="#111" stroke-width="1.6"/>')
for k, lab in [(0, 'lanes 0, 16'), (7, 'lanes 15, 31')]:
    mx, my = bez(P, (k + 0.5) / n)
    text(mx, my - 16 if k == 0 else my + 30, lab, 17, GRAY)
# car footprint (2 circles) on one point
fx, fy = bez(P, 0.62)
for d in (-14, 14):
    o.append(f'<circle cx="{fx + d * 0.85:.1f}" cy="{fy - d * 0.5:.1f}" r="15" fill="none" stroke="#444" stroke-width="1.8"/>')
text(fx + 40, fy + 40, 'footprint: 2 circles', 16, '#444', anchor='start')
# warp vote
for k in range(32):
    rect(x + 44 + k * 11, 686, 9, 14, stroke='none', fill=GREEN, sw=0, rx=1)
text(x + 220, 676, 'warp vote over 32 lanes → free', 17, GRAY)

# ---- panel 4: duplicate pruning & insertion ----
x = xs[3]
cs, fx0, fy0 = 36, x + 70, 470
for L, (dx, dy) in enumerate([(40, -40), (20, -20), (0, 0)]):
    for r in range(3):
        for c in range(3):
            front = L == 2
            rect(fx0 + dx + c * cs, fy0 + dy + r * cs, cs, cs, stroke=BOXS if not front else BLUE,
                 fill='#fff' if not front else ('#e8f0fa' if (r, c) != (1, 1) else LBLUE), sw=1.5, rx=0)
            if front:
                text(fx0 + c * cs + cs / 2, fy0 + r * cs + cs / 2 + 6, str(r * 3 + c), 16, BLUE)
o.append(f'<circle cx="{fx0 + 1.5 * cs + 8}" cy="{fy0 + 1.5 * cs - 6}" r="5" fill="{RED}"/>')
o.append(f'<circle cx="{fx0 + 1.5 * cs + 8}" cy="{fy0 + 1.5 * cs - 6}" r="44" fill="none" stroke="{RED}" stroke-width="1.8" stroke-dasharray="5 4"/>')
text(fx0 + 54, fy0 + 140, '3 × 3 × 3 hash cells', 17, GRAY)
text(fx0 + 54, fy0 + 162, '(x, y, θ)', 17, GRAY)
# steps on right
steps = [('old nodes', 'warp, 27 lanes'), ('same batch', 'warp ballot'), ('resolve', 'parallel rounds'), ('insert', '1 thread / child')]
sy = 430
for k, (a, b) in enumerate(steps):
    yy = sy + k * 68
    rect(x + 258, yy, 166, 52, stroke=BLUE, sw=2, fill=LBLUE if k == 3 else '#fff')
    text(x + 341, yy + 22, a, 18, '#111')
    text(x + 341, yy + 44, b, 15, GRAY)
    if k < 3:
        line([(x + 341, yy + 52), (x + 341, yy + 66)], color=BLUE, width=1.6)

# ---- loop + exit ----
ly = 872
line([(xs[3] + PW / 2, PB), (xs[3] + PW / 2, ly), (xs[0] + 300, ly), (xs[0] + 300, PB + 2)])
text(1000, ly + 8, 'Next Iteration', 24, '#222', bg=True)
ex = xs[0] + 110
line([(ex, PB), (ex, 968)])
text(ex + 14, 950, 'goal reached', 22, '#222', anchor='start')
rect(xs[0] - 6, 970, 380, 92)
text(xs[0] + 184, 1025, 'Path Backtracking (on GPU)', 26)
line([(xs[0] + 374, 1016), (xs[1] - 2, 1016)])
rect(xs[1], 970, 440, 92, stroke=GREEN)
text(xs[1] + 220, 1008, 'Coarse Trajectory', 26)
text(xs[1] + 220, 1042, '(copied to CPU once)', 20, GRAY)

def mk(i, c):
    return (f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
            f'<path d="M0 1.5 L10 5 L0 8.5 z" fill="{c}"/></marker>')
html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>GPU Parallel Mapping</title>
<style>html,body{{margin:0;background:#fff;overflow:hidden}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>{mk('hb', BLUE)}{mk('hg', GRAY)}</defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(o)}
</svg></body></html>'''
open(OUT, 'w').write(html)
