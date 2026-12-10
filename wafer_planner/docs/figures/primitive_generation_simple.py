# 兩排簡化版: 上排 boundary-state pair, 下排 obstacle-free 生成. 輸出 primitive_generation_simple.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
OUT = f'{_WS}/wafer_planner/docs/figures/primitive_generation_simple.html'
W, H = 2000, 800
BLUE, GRAY, BOXS, GREEN = '#2f6db5', '#6b7280', '#b9c3d3', '#5cae78'
o = []

def box(x, y, w, h, lines, stroke=BOXS, size=28):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#fff" stroke="{stroke}" stroke-width="1.8"/>')
    cy, n, lh = y + h / 2, len(lines), size * 1.4
    for k, t in enumerate(lines):
        o.append(f'<text x="{x + w / 2}" y="{cy + (k - (n - 1) / 2) * lh + size * 0.35:.1f}" font-size="{size}" '
                 f'text-anchor="middle" fill="#111">{t}</text>')

def line(pts, head=True, color=BLUE):
    d = 'M' + ' L'.join(f'{x} {y}' for x, y in pts)
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"'
             f'{" marker-end=&quot;url(#h)&quot;".replace("&quot;", chr(34)) if head else ""}/>')

def group(x, y, w, h, title):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#f7faff" stroke="#2a6fc9" stroke-width="2"/>')
    o.append(f'<text x="{x + w / 2}" y="{y + 42}" font-size="32" text-anchor="middle" fill="#1a73e8">{title}</text>')

def label(x, y, t, size=22, anchor='start', bg=False):
    if bg:
        import re; w = len(re.sub('<[^>]+>', '', t)) * size * 0.52
        o.append(f'<rect x="{x - w / 2 - 12}" y="{y - size}" width="{w + 24}" height="{size * 1.45}" fill="#fff"/>')
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="#333">{t}</text>')

# ---- row 1: boundary-state pair sampling ----
group(340, 30, 1620, 410, 'Boundary-State Pair Sampling')
cy = 260
box(30, cy - 55, 270, 110, ['Training', 'Solutions'], stroke='#8a8f98')
box(380, cy - 55, 280, 110, ['Segment Sampling'])
box(740, cy - 55, 280, 110, ['Endpoint', 'Velocity Check'])
line([(300, cy), (378, cy)]); line([(660, cy), (738, cy)])
sx, bx, bw = 1070, 1400, 280
ys = [cy - 110, cy, cy + 110]
line([(1020, cy), (sx, cy)], head=False); line([(sx, ys[0]), (sx, ys[2])], head=False)
for yy, name, cond in zip(ys, ['Rest', 'Cut', 'Direct'], ['at rest', 'opposite velocity', 'otherwise']):
    box(bx, yy - 40, bw, 80, [name])
    line([(sx, yy), (bx - 2, yy)])
    label(sx + 18, yy - 10, cond)
mx = 1760
for yy in ys:
    line([(bx + bw, yy), (mx, yy)], head=False)
# ---- row 2: obstacle-free primitive generation ----
group(30, 520, 1570, 250, 'Obstacle-Free Primitive Generation')
xs = [60, 440, 820, 1200]
for x, lab in zip(xs, [['Boundary Value', 'Problem'], ['Feasibility Check'], ['Trajectory Cutting'], ['Filter &amp; Selection']]):
    box(x, 600, 280, 110, lab)
for a, b in zip(xs[:-1], xs[1:]):
    line([(a + 280, 655), (b - 2, 655)])
box(1680, 600, 280, 110, ['Motion Primitive', 'Library'], stroke=GREEN)
line([(1480, 655), (1678, 655)])

# pair output: merge, down, back to the left, into row 2
py = 482
line([(mx, ys[0]), (mx, py), (200, py), (200, 598)])
label(980, py + 8, 'Boundary-State Pair (x<tspan baseline-shift="sub" font-size="17">0</tspan>, x<tspan baseline-shift="sub" font-size="17">T</tspan>, T)', size=24, anchor='middle', bg=True)


html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Primitive Generation (Simple)</title>
<style>html,body{{margin:0;background:#fff}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs><marker id="h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1.5 L10 5 L0 8.5 z" fill="{BLUE}"/></marker></defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(o)}
</svg></body></html>'''
open(OUT, 'w').write(html)
