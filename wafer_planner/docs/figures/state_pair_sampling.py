# State pair 取法示意圖 (簡報用, 對應 offline/distmatch/sample_pairs.py 的 split policy). 輸出 state_pair_sampling.html
# 渲染: google-chrome --headless --screenshot=state_pair_sampling.png --window-size=2000,800 state_pair_sampling.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import math

OUT = f'{_WS}/wafer_planner/docs/figures/state_pair_sampling.html'
W, H = 2000, 800
BLUE, RED, GRAY, LGRAY, ORANGE, GREEN = '#2f6db5', '#e05555', '#9ca3af', '#d1d5db', '#d97706', '#3f9a60'
o = []


def text(x, y, t, size, color='#111', bold=False, anchor='middle', italic=False):
    fw = ' font-weight="bold"' if bold else ''
    fs = ' font-style="italic"' if italic else ''
    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{fw}{fs} text-anchor="{anchor}" fill="{color}">{t}</text>')


def X(i, T='T'):   # x_0 / x_T 的 SVG 寫法
    return f'<tspan font-style="italic">x</tspan><tspan baseline-shift="sub" font-size="70%">{i}</tspan>'


def bez(p, t):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = p
    u = 1 - t
    x = u**3 * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t**3 * x3
    y = u**3 * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t**3 * y3
    dx = 3 * u * u * (x1 - x0) + 6 * u * t * (x2 - x1) + 3 * t * t * (x3 - x2)
    dy = 3 * u * u * (y1 - y0) + 6 * u * t * (y2 - y1) + 3 * t * t * (y3 - y2)
    n = math.hypot(dx, dy) or 1
    return x, y, dx / n, dy / n


def curve(p, color, width=6, dash=None, t0=0.0, t1=1.0, n=60):
    pts = [bez(p, t0 + (t1 - t0) * k / n)[:2] for k in range(n + 1)]
    d = 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ''
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"{da}/>')


def arrow(x, y, ux, uy, color, L=58):
    """速度箭頭: 從 (x,y) 沿 (ux,uy) 畫 L 長."""
    ex, ey = x + ux * L, y + uy * L
    o.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{color}" stroke-width="5" marker-end="url(#a_{color[1:]})"/>')


def state(x, y, ux, uy, v, label, lx, ly, color=RED):
    """端點: 圓點 + 速度箭頭 (v=+1 前進, -1 倒車, 0 靜止) + 標籤."""
    if v > 0:
        arrow(x, y, ux, uy, GREEN)
    elif v < 0:
        arrow(x, y, -ux, -uy, ORANGE)
    o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{color}" stroke="#fff" stroke-width="3"/>')
    text(x + lx, y + ly, label, 34, color, bold=True)


def panel(i, title, sub):
    x0 = 20 + i * 495
    o.append(f'<rect x="{x0}" y="20" width="470" height="690" rx="10" fill="#fff" stroke="{LGRAY}" stroke-width="3"/>')
    text(x0 + 235, 72, title, 36, BLUE, bold=True)
    for k, s in enumerate(sub):
        text(x0 + 235, 640 + k * 38, s, 27, '#333')
    return x0


# ---- (a) Segment Sampling ----
x = panel(0, 'Segment Sampling', ['Random window of T steps', 'on a training trajectory'])
for r in [(x + 40, 130, 150, 110), (x + 330, 400, 110, 130), (x + 50, 300, 120, 90)]:
    o.append(f'<rect x="{r[0]}" y="{r[1]}" width="{r[2]}" height="{r[3]}" rx="6" fill="{LGRAY}"/>')
P = ((x + 60, 590), (x + 330, 600), (x + 120, 340), (x + 420, 140))
curve(P, GRAY, 6)
curve(P, BLUE, 10, t0=0.38, t1=0.68)
for t, lab, lx, ly in [(0.38, X(0), -46, 10), (0.68, X('T'), 48, 12)]:
    px, py, ux, uy = bez(P, t)
    o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="11" fill="{RED}" stroke="#fff" stroke-width="3"/>')
    text(px + lx, py + ly, lab, 34, RED, bold=True)
text(x + 420, 125, 'goal', 26, GRAY, anchor='middle')
text(x + 60, 580, 'start', 26, GRAY, anchor='middle')
text(x + 215, 455, 'T steps', 28, BLUE, bold=True, anchor='end')

# ---- (b) Direct ----
x = panel(1, 'Direct', ['Both moving, same direction:', 'use the two endpoints'])
P = ((x + 70, 520), (x + 210, 520), (x + 240, 230), (x + 360, 210))
curve(P, BLUE, 8)
px, py, ux, uy = bez(P, 0)
state(px, py, ux, uy, +1, X(0), -10, 55)
px, py, ux, uy = bez(P, 1)
state(px, py, ux, uy, +1, X('T'), -20, 55)
text(x + 235, 580, f'({X(0)}, {X("T")}, <tspan font-style="italic">T</tspan>)', 34, RED, bold=True)

# ---- (c) Cut ----
x = panel(2, 'Cut', ['Opposite velocities: cut at', 'the gear change, keep one piece'])
A = ((x + 60, 520), (x + 170, 520), (x + 240, 380), (x + 250, 260))     # 前進到換檔點
B = ((x + 250, 260), (x + 260, 380), (x + 330, 470), (x + 420, 470))     # 換檔後倒車離開
curve(B, GRAY, 7, dash='14 10')
curve(A, BLUE, 8)
px, py, ux, uy = bez(A, 0)
state(px, py, ux, uy, +1, X(0), -10, 55)
cx, cy, _, _ = bez(A, 1)
text(cx, cy - 30, 'gear change', 26, RED, bold=True)
o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="{RED}" stroke="#fff" stroke-width="3"/>')
text(cx + 52, cy + 4, X('T'), 34, RED, bold=True, anchor='start')
px, py, ux, uy = bez(B, 1)
arrow(px, py, -ux, -uy, ORANGE)
o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="{GRAY}"/>')
text(px - 50, py + 45, 'window end', 24, GRAY)
text(x + 235, 580, f'({X(0)}, {X("T")}, <tspan font-style="italic">T</tspan>)', 34, RED, bold=True)

# ---- (d) Rest ----
x = panel(3, 'Rest', ['Endpoint at rest: keep it at rest,', 'perturb the other end'])
P = ((x + 90, 520), (x + 200, 520), (x + 230, 270), (x + 340, 230))
Q = ((x + 90, 520), (x + 210, 520), (x + 280, 350), (x + 370, 340))
curve(P, GRAY, 7, dash='14 10')
curve(Q, BLUE, 8)
px, py, ux, uy = bez(P, 1)
o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="{GRAY}"/>')
arrow(px, py, ux, uy, GRAY, L=46)
text(px - 20, py - 25, 'window end', 24, GRAY)
px, py, ux, uy = bez(Q, 0)
state(px, py, ux, uy, 0, X(0), 0, 55)
text(px, py - 30, 'v = 0', 26, '#333', italic=True)
px, py, ux, uy = bez(Q, 1)
state(px, py, ux, uy, +1, X('T'), -30, 55)
text(x + 235, 580, f'({X(0)}, {X("T")}, <tspan font-style="italic">T</tspan>)', 34, RED, bold=True)

# ---- legend ----
ly = 760
def leg_arrow(x, c, lab):
    arrow(x, ly - 9, 1, 0, c, L=60); text(x + 80, ly, lab, 27, '#333', anchor='start')
leg_arrow(330, GREEN, 'forward velocity')
leg_arrow(720, ORANGE, 'reverse velocity')
o.append(f'<line x1="1110" y1="{ly - 9}" x2="1170" y2="{ly - 9}" stroke="{GRAY}" stroke-width="6" stroke-dasharray="14 10"/>')
text(1190, ly, 'part of the window not used', 27, '#333', anchor='start')
html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>State Pair Sampling</title>
<style>html,body{{margin:0;background:#fff;overflow:hidden}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans","DejaVu Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
{''.join(f'<marker id="a_{c[1:]}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{c}"/></marker>' for c in (GREEN, ORANGE, GRAY))}
</defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(o)}
</svg></body></html>'''
open(OUT, 'w').write(html)
