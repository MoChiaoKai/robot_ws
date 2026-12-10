# Segment sampling 單張示意圖 (簡報用): 訓練軌跡上取一段 T 步 -> state pair (x0, xT, T). 輸出 segment_sampling.html
# 渲染 (透明背景): google-chrome --headless --default-background-color=00000000 --screenshot=segment_sampling.png --window-size=900,760 segment_sampling.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import math

OUT = f'{_WS}/wafer_planner/docs/figures/segment_sampling_wide.html'
W, H = 1150, 330
BLUE, RED, GRAY, LGRAY = '#2f6db5', '#e05555', '#9ca3af', '#d1d5db'
o = []


def text(x, y, t, size, color='#111', bold=False, anchor='middle'):
    fw = ' font-weight="bold"' if bold else ''
    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{fw} text-anchor="{anchor}" fill="{color}">{t}</text>')


def X(i):
    return f'<tspan font-style="italic">x</tspan><tspan baseline-shift="sub" font-size="70%">{i}</tspan>'


def bez(p, t):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = p
    u = 1 - t
    return (u**3 * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t**3 * x3,
            u**3 * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t**3 * y3)


def curve(p, color, width, t0=0.0, t1=1.0, n=80):
    pts = [bez(p, t0 + (t1 - t0) * k / n) for k in range(n + 1)]
    d = 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in pts)
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')



P = ((40, 270), (440, 290), (360, 40), (780, 50))        # 一條訓練軌跡
T0, T1 = 0.36, 0.64                                       # 取出來的窗
curve(P, GRAY, 8)
curve(P, BLUE, 16, t0=T0, t1=T1)
for t, lab, dx, dy in [(T0, X(0), -10, 70), (T1, X('T'), 30, -38)]:
    px, py = bez(P, t)
    o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="16" fill="{RED}" stroke="#fff" stroke-width="4"/>')
    text(px + dx, py + dy, lab, 50, RED, bold=True)
mx, my = bez(P, (T0 + T1) / 2)
text(mx - 28, my - 14, '<tspan font-style="italic">T</tspan>', 50, BLUE, bold=True, anchor='end')
text(810, 200, f'({X(0)}, {X("T")}, <tspan font-style="italic">T</tspan>)', 50, RED, bold=True, anchor='start')

html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Segment Sampling</title>
<style>html,body{{margin:0;background:transparent;overflow:hidden}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans","DejaVu Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
{chr(10).join(o)}
</svg></body></html>'''
open(OUT, 'w').write(html)
