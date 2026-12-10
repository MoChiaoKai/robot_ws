# GPU db-A* 流程圖 (使用者的格式: 淺框方塊、藍色實線群組、粗體藍標題). 輸出 dbastar_flow.html
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
OUT = f'{_WS}/wafer_planner/docs/figures/dbastar_flow.html'
W, H = 2000, 880
BLUE, BOXS, GREEN, ORANGE = '#2f6db5', '#b4c4d8', '#5cae78', '#d0661c'
o = []

def box(x, y, w, h, lines, stroke=BOXS, size=28):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#fff" stroke="{stroke}" stroke-width="3"/>')
    cy, n, lh = y + h / 2, len(lines), size * 1.35
    for k, t in enumerate(lines):
        o.append(f'<text x="{x + w / 2}" y="{cy + (k - (n - 1) / 2) * lh + size * 0.35:.1f}" font-size="{size}" '
                 f'text-anchor="middle" fill="#111">{t}</text>')

def line(pts, head=True, color=BLUE, width=2.4):
    d = 'M' + ' L'.join(f'{x} {y}' for x, y in pts)
    mk = ' marker-end="url(#hb)"' if head and color == BLUE else (' marker-end="url(#ho)"' if head else '')
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{mk}/>')

def group(x, y, w, h, title, color=BLUE, dash=False):
    da = ' stroke-dasharray="16 9"' if dash else ''
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="none" stroke="{color}" stroke-width="3.5"{da}/>')
    o.append(f'<text x="{x + w / 2}" y="{y + 44}" font-size="34" font-weight="700" text-anchor="middle" fill="{color}">{title}</text>')

def label(x, y, t, size=24):
    w = len(t) * size * 0.5
    o.append(f'<rect x="{x - w / 2 - 14}" y="{y - size}" width="{w + 28}" height="{size * 1.5}" fill="#fff"/>')
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="middle" fill="#222">{t}</text>')

# ---- inputs ----
box(60, 70, 290, 110, ['Start &amp; Goal'])
group(1010, 20, 930, 220, 'GPU Memory (Uploaded Once per Map)', color=ORANGE, dash=True)
box(1040, 100, 420, 110, ['Binned Motion Primitives'])
box(1490, 100, 420, 110, ['Signed Distance Field'])

# ---- search loop ----
gy, gh = 300, 380
group(30, gy, 1910, gh, 'Search Loop (One Persistent GPU Kernel)')
xs = [60, 370, 680, 990, 1300, 1610]; bw, by, bh = 280, gy + 90, 140
names = [['Batch Node', 'Selection'], ['Candidate', 'Generation'], ['Candidate', 'Ranking'], ['SDF Collision', 'Check'],
         ['Duplicate', 'Pruning'], ['Node', 'Insertion']]
for x, nm in zip(xs, names):
    box(x, by, bw, bh, nm)
for a, b in zip(xs[:-1], xs[1:]):
    line([(a + bw, by + bh / 2), (b - 2, by + bh / 2)])
# feeds
line([(205, 180), (205, by - 2)])
line([(1475, 240), (1475, gy - 2)], color=ORANGE, width=3)
# iteration loop
ly = by + bh + 70
line([(xs[-1] + bw / 2, by + bh), (xs[-1] + bw / 2, ly), (260, ly), (260, by + bh + 2)])
label(1000, ly + 8, 'Next Iteration')
# exit
ex = 120
line([(ex, by + bh), (ex, gy + gh + 58)])
label(ex + 95, gy + gh + 34, 'goal reached', size=22)
box(60, gy + gh + 60, 290, 110, ['Path Backtracking'])
line([(350, gy + gh + 115), (448, gy + gh + 115)])
box(450, gy + gh + 60, 290, 110, ['Coarse Trajectory'], stroke=GREEN)

html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>GPU db-A* Flow</title>
<style>html,body{{margin:0;background:#fff}} body{{width:{W}px;height:{H}px}} text{{font-family:"Liberation Sans",Arial,Helvetica,sans-serif}}</style>
</head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
<marker id="hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1.5 L10 5 L0 8.5 z" fill="{BLUE}"/></marker>
<marker id="ho" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0 1.5 L10 5 L0 8.5 z" fill="{ORANGE}"/></marker>
</defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(o)}
</svg></body></html>'''
open(OUT, 'w').write(html)
