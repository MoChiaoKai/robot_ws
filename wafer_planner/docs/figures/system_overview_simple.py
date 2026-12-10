# 簡化版系統總覽 (簡報用): 只有三塊 ①②③, 細節留給展開圖. 輸出 system_overview_simple.html
# 渲染: google-chrome --headless --screenshot=system_overview_simple.png --window-size=2000,1130 system_overview_simple.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
OUT = f'{_WS}/wafer_planner/docs/figures/system_overview_simple.html'
W, H = 2000, 1130
BLUE, BOXS, GREEN, YELLOW, GRAY, RED = '#2f6db5', '#2f6db5', '#3f9a60', '#e0b000', '#6b7280', '#f07070'
o = []

def text(x, y, t, size, color, bold=False, anchor='middle'):
    fw = ' font-weight="bold"' if bold else ''
    o.append(f'<text x="{x}" y="{y}" font-size="{size}"{fw} text-anchor="{anchor}" fill="{color}">{t}</text>')

def box(x, y, w, h, t, size=34):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#fff" stroke="{BOXS}" stroke-width="3.5"/>')
    lines = t if isinstance(t, list) else [t]
    for k, s in enumerate(lines):
        text(x + w / 2, y + h / 2 + (k - (len(lines) - 1) / 2) * size * 1.3 + size * 0.35, s, size, '#111', bold=True)

def cyl(x, y, w, h, t, color, size=30):
    ry = 14
    o.append(f'<path d="M{x} {y + ry} L{x} {y + h - ry} A{w / 2} {ry} 0 0 0 {x + w} {y + h - ry} '
             f'L{x + w} {y + ry}" fill="#fff" stroke="{color}" stroke-width="3"/>')
    o.append(f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}" fill="#fff" stroke="{color}" stroke-width="3"/>')
    text(x + w / 2, y + h / 2 + ry / 2 + size * 0.35, t, size, '#111')

def line(pts, color=BLUE, width=3):
    d = 'M' + ' L'.join(f'{x} {y}' for x, y in pts)
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" marker-end="url(#h)"/>')

def group(x, y, w, h, color, label, dash='14 8', size=32):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
    text(x + 20, y + size + 8, label, size, color, bold=True, anchor='start')

# ---- Offline ----
group(30, 30, 1940, 220, GRAY, 'Offline')
cyl(120, 100, 420, 120, 'Training Trajectories', YELLOW)
box(720, 100, 560, 120, ['① Trajectory-Informed', 'Primitives (TIP)'])
cyl(1460, 100, 420, 120, 'Motion Primitive Library', YELLOW)
line([(540, 160), (716, 160)]); line([(1280, 160), (1456, 160)])

# ---- Online ----
group(30, 290, 1940, 820, GRAY, 'Online')
cyl(150, 370, 420, 110, 'Start &amp; Goal', YELLOW)
cyl(790, 370, 420, 110, 'Map', YELLOW)
group(555, 505, 890, 205, RED, 'GPU', dash='18 10', size=28)
box(590, 570, 820, 120, '② Global Kinodynamic Search')
line([(360, 480), (360, 630), (586, 630)])            # start & goal
line([(1000, 480), (1000, 566)])                      # map
line([(1670, 220), (1670, 630), (1414, 630)])         # library
line([(1000, 690), (1000, 806)])
text(1020, 760, 'Coarse Trajectory', 28, '#222', anchor='start')
box(590, 810, 820, 120, '③ Local Trajectory Optimization')
line([(1000, 930), (1000, 976)])
cyl(790, 980, 420, 110, 'Control Output', GREEN)

html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>System Overview (Simple)</title>
<style>html,body{{margin:0;background:#fff;overflow:hidden}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans","DejaVu Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs><marker id="h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1.5 L10 5 L0 8.5 z" fill="{BLUE}"/></marker></defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(o)}
</svg></body></html>'''
open(OUT, 'w').write(html)
