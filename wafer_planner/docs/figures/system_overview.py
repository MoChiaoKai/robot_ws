# 系統總覽圖 (使用者的 overview 格式). 最佳化方法未定, 用 MPPI / MBD 共通的名稱. 輸出 system_overview.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
OUT = f'{_WS}/wafer_planner/docs/figures/system_overview.html'
W, H = 2000, 1360
BLUE, BOXS, GREEN, ORANGE, GRAY, RED = '#2f6db5', '#b4c4d8', '#5cae78', '#d0661c', '#6b7280', '#f07070'
o = []

def box(x, y, w, h, lines, stroke=BOXS, size=30):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#fff" stroke="{stroke}" stroke-width="3"/>')
    cy, n, lh = y + h / 2, len(lines), size * 1.4
    for k, t in enumerate(lines):
        o.append(f'<text x="{x + w / 2}" y="{cy + (k - (n - 1) / 2) * lh + size * 0.35:.1f}" font-size="{size}" '
                 f'text-anchor="middle" fill="#111">{t}</text>')

def line(pts, head=True, color=BLUE, width=2.6):
    d = 'M' + ' L'.join(f'{x} {y}' for x, y in pts)
    mk = {BLUE: 'hb', ORANGE: 'ho', GRAY: 'hg'}[color]
    me = f' marker-end="url(#{mk})"' if head else ''
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{me}/>')

def group(x, y, w, h, color, dash=None):
    da = f' stroke-dasharray="{dash}"' if dash else ''
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="none" stroke="{color}" stroke-width="3"{da}/>')

def text(x, y, t, size, color, bold=False, anchor='middle', bg=False):
    if bg:
        tw = len(t.replace('&amp;', '&')) * size * (0.6 if bold else 0.52)
        x0 = x - tw / 2 if anchor == 'middle' else x
        o.append(f'<rect x="{x0 - 12}" y="{y - size}" width="{tw + 24}" height="{size * 1.45}" fill="#fff"/>')
    fw = ' font-weight="700"' if bold else ''
    o.append(f'<text x="{x}" y="{y}" font-size="{size}"{fw} text-anchor="{anchor}" fill="{color}">{t}</text>')

BW, BH = 374, 96
# ---- offline ----
group(640, 30, 1330, 190, GRAY, '14 8')
text(1305, 72, 'Offline Library Construction (CPU)', 32, GRAY)
for x, t in [(657, 'Training Solutions'), (1129, 'Primitive Generation'), (1580, '(v, ω) Binning')]:
    box(x, 100, BW, BH, [t])
line([(657 + BW, 148), (1127, 148)]); line([(1129 + BW, 148), (1578, 148)])

# ---- inputs + GPU memory ----
box(47, 342, BW, BH, ['Start &amp; Goal'])
box(560, 342, BW, BH, ['Map'])
group(1063, 300, 407, 156, ORANGE, '18 10'); group(1563, 300, 407, 156, ORANGE, '18 10')
box(1080, 342, BW, BH, ['Signed Distance Field'])
box(1580, 342, BW, BH, ['Motion Primitives'])
text(1081, 312, 'CUDA Texture Memory', 30, ORANGE, bold=True, anchor='start', bg=True)
text(1581, 312, 'CUDA Global Memory', 30, ORANGE, bold=True, anchor='start', bg=True)
line([(560 + BW, 390), (1078, 390)])                                   # map -> SDF
line([(1935, 196), (1935, 340)], color=GRAY, width=3)                   # library -> GPU memory
line([(1267, 438), (1267, 478), (1767, 478), (1767, 438)], head=False, color=ORANGE, width=3)
line([(1516, 478), (1516, 560)], color=ORANGE, width=3)

# ---- GPU execution ----
group(30, 500, 1940, 715, RED, '22 12')
text(1000, 543, 'GPU Execution', 40, RED, bold=True, bg=True)
# search
group(47, 562, 1906, 292, BLUE)
text(1000, 603, 'Global Kinodynamic Search (db-A*)', 36, BLUE)
xs = [63, 562, 1061, 1560]; by, bh = 625, 150
for x, nm in zip(xs, [['Batch Node', 'Selection'], ['Candidate Generation', '&amp; Ranking'],
                      ['SDF Collision', 'Check'], ['Duplicate Pruning', '&amp; Insertion']]):
    box(x, by, BW, bh, nm)
for a, b in zip(xs[:-1], xs[1:]):
    line([(a + BW, by + bh / 2), (b - 2, by + bh / 2)])
line([(234, 438), (234, 560)])
ly = by + bh + 45
line([(xs[-1] + BW / 2, by + bh), (xs[-1] + BW / 2, ly), (xs[0] + BW / 2, ly), (xs[0] + BW / 2, by + bh + 2)])
text(1000, ly + 9, 'Iteration Loop', 26, '#222', bg=True)
# hand-over
line([(1000, 854), (1000, 928)])
text(1020, 900, 'Coarse Trajectory (goal reached)', 26, '#222', anchor='start')
# refinement
group(47, 930, 1906, 268, BLUE)
text(1000, 971, 'Sampling-Based Trajectory Refinement', 36, BLUE)
rx, rw, ry, rh = [150, 780, 1410], 440, 995, 130
for x, nm in zip(rx, [['Coarse-Path', 'Initialization'], ['Parallel Trajectory', 'Sampling'], ['Cost-Weighted', 'Update']]):
    box(x, ry, rw, rh, nm)
for a, b in zip(rx[:-1], rx[1:]):
    line([(a + rw, ry + rh / 2), (b - 2, ry + rh / 2)])
ly2 = ry + rh + 40
line([(rx[2] + rw / 2, ry + rh), (rx[2] + rw / 2, ly2), (rx[1] + rw / 2, ly2), (rx[1] + rw / 2, ry + rh + 2)])
text((rx[1] + rx[2] + rw) / 2, ly2 + 9, 'Iteration Loop', 26, '#222', bg=True)

# ---- output ----
line([(1000, 1198), (1000, 1250)])
box(813, 1252, BW, 92, ['Refined Trajectory'], stroke=GREEN)

def mk(i, c):
    return (f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
            f'<path d="M0 1.5 L10 5 L0 8.5 z" fill="{c}"/></marker>')
html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>System Overview</title>
<style>html,body{{margin:0;background:#fff;overflow:hidden}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>{mk('hb', BLUE)}{mk('ho', ORANGE)}{mk('hg', GRAY)}</defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(o)}
</svg></body></html>'''
open(OUT, 'w').write(html)
