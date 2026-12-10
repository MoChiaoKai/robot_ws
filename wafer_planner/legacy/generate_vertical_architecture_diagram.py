#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Publication-Grade System Architecture Diagram
- 100% English academic terminology aligned with robotics & motion planning
- Substantially enlarged fonts across all titles, headers, and descriptions
- Zero numerical values or raw numbers in any descriptions
- Pure qualitative functional descriptions explaining what each step does
- Clean 3-pillar architectural symmetry across Precomputation, Global Search, and Local Optimization
- Clean white card aesthetic without blue badges
- Proportional card sizing strictly scaled to number of content lines
- Flow arrows perfectly centered vertically in the middle of cards
- Stage 1 and Stage 2 have strictly identical Title -> Subtitle -> Cards spacing
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
import os

font_bold_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
font_regular_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

if os.path.exists(font_bold_path):
    font_bold = FontProperties(fname=font_bold_path)
else:
    font_bold = FontProperties(family='sans-serif', weight='bold')

if os.path.exists(font_regular_path):
    font_regular = FontProperties(fname=font_regular_path)
else:
    font_regular = FontProperties(family='sans-serif', weight='normal')

def draw_text(ax, x, y, text, color='#1A365D', size=13, weight='normal', ha='center', va='center', zorder=10, bbox=None):
    fp = font_bold.copy() if weight in ['bold', 'heavy'] else font_regular.copy()
    fp.set_size(size)
    return ax.text(x, y, text, fontproperties=fp, color=color, ha=ha, va=va, zorder=zorder, bbox=bbox)

def create_vertical_diagram(save_path):
    # Publication-grade balanced aspect ratio: 16.5 x 14.8 inches at 300 DPI
    fig = plt.figure(figsize=(16.5, 14.8), dpi=300)
    fig.patch.set_facecolor('#F8FAFC')
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Color Palette: Modern Academic Navy, Slate, Cobalt & Forest Green
    c_navy       = '#1A365D'  # Deep Navy: container borders, major titles
    c_blue       = '#2B6CB0'  # Medium Blue: connectors, flow lines, section subtitles
    c_black      = '#111827'  # High-contrast deep black for descriptions
    c_box_bg     = '#FFFFFF'  # Card background
    c_box_border = '#CBD5E0'  # Neutral card border
    c_cont_bg    = '#F8FAFC'  # Container fill
    c_green_acc  = '#22543D'  # Final output container header
    c_green_bdr  = '#68D391'  # Soft green card border

    # =========================================================================
    # TOP HEADER SECTION (Enlarged fonts, harmonious visual spacing matching Stage 1)
    # =========================================================================
    draw_text(ax, 50, 98.0, "Autonomous Kinodynamic Motion Planning Architecture",
              color=c_navy, size=27.0, weight='bold')
    draw_text(ax, 50, 95.2, "Offline Assets & Inputs   →   Online Real-Time Planning   →   Control Output",
              color=c_blue, size=15.0, weight='bold')

    # Box Drawing Helper
    def draw_box(x, y, w, h, bg=c_box_bg, border=c_box_border, border_w=1.4):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6",
                             facecolor=bg, edgecolor=border, linewidth=border_w, zorder=3)
        ax.add_patch(box)
        return box

    # Container Helper
    def draw_container(x, y, w, h, title, edge_col, bg_col=c_cont_bg):
        container = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                   facecolor=bg_col, edgecolor=edge_col, linewidth=2.0, zorder=1)
        ax.add_patch(container)
        
        header_h = 2.6
        header_w = w - 1.6
        header_x = x + 0.8
        header_y = y + h - header_h - 0.5
        tag = FancyBboxPatch((header_x, header_y), header_w, header_h,
                             boxstyle="round,pad=0.1,rounding_size=0.4",
                             facecolor=edge_col, edgecolor='none', zorder=2)
        ax.add_patch(tag)
        draw_text(ax, x + w/2, header_y + header_h/2, title,
                  color='#FFFFFF', size=16.5, weight='bold')
        return container

    arrow_kw = dict(arrowstyle="Simple,tail_width=2.8,head_width=8.5,head_length=10.5", zorder=5)
    small_arrow_kw = dict(arrowstyle="Simple,tail_width=2.0,head_width=6.5,head_length=8.5", zorder=5)
    bbox_white = dict(boxstyle="round,pad=0.45", facecolor='white', edgecolor='#CBD5E0', linewidth=1.2)

    # Grid alignment constants for 3 symmetric columns
    c_w = 27.6
    x1, x2, x3 = 6.2, 36.2, 66.2
    xc1, xc2, xc3 = 20.0, 50.0, 80.0

    # =========================================================================
    # PART 1: OFFLINE ASSETS & MISSION INPUTS (Top, y: 81.2 ~ 93.6, h: 12.4)
    # Clean white cards without blue badge; Height 6.8 proportional to single bullet
    # =========================================================================
    draw_container(4, 81.2, 92, 12.4, "OFFLINE ASSETS & INPUTS", c_blue, '#F8FAFC')

    part1_items = [
        (x1, xc1, "Motion Primitives", "Precomputed trajectories"),
        (x2, xc2, "Distance Field", "Obstacle distance map"),
        (x3, xc3, "Task", "Start & goal configuration"),
    ]

    for x_pos, x_center, title, line1 in part1_items:
        # Card Box (Height 6.8, starts at 82.2, top at 89.0)
        draw_box(x_pos, 82.2, c_w, 6.8)
        # Title
        draw_text(ax, x_center, 87.1, title, color=c_navy, size=16.8, weight='bold')
        # Separator line
        ax.plot([x_pos + 1.5, x_pos + c_w - 1.5], [85.7, 85.7], color='#E2E8F0', lw=1.2, zorder=4)
        # Description
        draw_text(ax, x_center, 83.9, f"• {line1}", color=c_black, size=14.5, weight='bold')

    # Downward Arrow from Assets to Planning Phase
    ax.add_patch(patches.FancyArrowPatch((50.0, 81.2), (50.0, 77.2), color=c_blue, **arrow_kw))

    # =========================================================================
    # PART 2: ONLINE REAL-TIME MOTION PLANNING ENGINE (Middle, y: 25.8 ~ 77.2, h: 51.4)
    # =========================================================================
    draw_container(4, 25.8, 92, 51.4, "ONLINE REAL-TIME MOTION PLANNING", c_navy, '#FFFFFF')

    # -------------------------------------------------------------------------
    # STAGE 1: Global Kinodynamic Search (GPU DB-A*) (y: 49.6 ~ 73.2, h: 23.6)
    # Balanced Title -> Subtitle -> Cards spacing
    # -------------------------------------------------------------------------
    st1_box = FancyBboxPatch((5.5, 49.6), 90.5, 23.6, boxstyle="round,pad=0.2,rounding_size=0.6",
                             facecolor='#F8FAFC', edgecolor=c_blue, linewidth=1.6, zorder=2)
    ax.add_patch(st1_box)
    draw_text(ax, 50.0, 71.8, "Global Kinodynamic Search (GPU DB-A*)",
              color=c_navy, size=17.0, weight='bold')
    draw_text(ax, 50.0, 69.7, "Explores state space in parallel to find a kinodynamically feasible coarse trajectory",
              color=c_blue, size=14.0, weight='bold')

    # Stage 1 - 3 Balanced Cards (Height 9.8, starts at 57.6, top at 67.4)
    st1_cards = [
        (x1, xc1, "Parallel Node Expansion",
         "Dispatches active nodes to GPU",
         "Expands motion primitives"),
        (x2, xc2, "Collision Detection & Pruning",
         "Evaluates obstacle clearance",
         "Prunes unsafe & dominated paths"),
        (x3, xc3, "Intermediate Segment Connection",
         "Explores multi-branch biased paths",
         "Connects segments for optimal path"),
    ]

    for x_pos, x_center, title, line1, line2 in st1_cards:
        # Card Box (Height 9.8)
        draw_box(x_pos, 57.6, c_w, 9.8, bg='#FFFFFF', border=c_box_border)
        # Title
        draw_text(ax, x_center, 65.5, title, color=c_navy, size=16.8, weight='bold')
        # Separator line
        ax.plot([x_pos + 1.5, x_pos + c_w - 1.5], [64.1, 64.1], color='#E2E8F0', lw=1.2, zorder=4)
        # Description lines
        draw_text(ax, x_center, 62.3, f"• {line1}", color=c_black, size=14.5, weight='bold')
        draw_text(ax, x_center, 59.5, f"• {line2}", color=c_black, size=14.5, weight='bold')

    # Horizontal flow arrows between cards strictly in the vertical MIDDLE of cards (57.6 + 9.8/2 = 62.5)
    ax.add_patch(patches.FancyArrowPatch((33.9, 62.5), (36.1, 62.5), color=c_blue, **small_arrow_kw))
    ax.add_patch(patches.FancyArrowPatch((63.9, 62.5), (66.1, 62.5), color=c_blue, **small_arrow_kw))

    # Stage 1 Feedback Loop
    # Drops down vertically from bottom center of Card 3 (xc3 = 80.0)
    p_f1 = patches.FancyArrowPatch((80.0, 57.6), (80.0, 53.4), arrowstyle="-", color=c_blue, linewidth=2.0, zorder=4)
    ax.add_patch(p_f1)
    # Horizontal segment connecting back to the left (plain line)
    p_f2 = patches.FancyArrowPatch((80.0, 53.4), (20.0, 53.4), arrowstyle="-", color=c_blue, linewidth=2.0, zorder=4)
    ax.add_patch(p_f2)
    # Enters vertically into bottom center of Card 1 (xc1 = 20.0) with solid arrow pointing into Card 1
    p_f3 = patches.FancyArrowPatch((20.0, 53.4), (20.0, 57.6), color=c_blue, **small_arrow_kw)
    ax.add_patch(p_f3)
    draw_text(ax, 50.0, 53.4, "Iteration until the Limit",
              color=c_blue, size=13.0, weight='bold', bbox=bbox_white)

    # Downward Transition from Global Search to Local Optimization
    ax.add_patch(patches.FancyArrowPatch((50.0, 49.6), (50.0, 45.6), color=c_blue, **arrow_kw))

    # -------------------------------------------------------------------------
    # STAGE 2: Local Trajectory Optimization (GPU MPPI) (y: 27.6 ~ 45.6, h: 18.0)
    # Strictly identical Title -> Subtitle -> Cards spacing aligned with Stage 1
    # -------------------------------------------------------------------------
    st2_box = FancyBboxPatch((5.5, 27.6), 90.5, 18.0, boxstyle="round,pad=0.2,rounding_size=0.6",
                             facecolor='#F8FAFC', edgecolor=c_blue, linewidth=1.6, zorder=2)
    ax.add_patch(st2_box)
    draw_text(ax, 50.0, 44.2, "Local Trajectory Optimization (GPU MPPI)",
              color=c_navy, size=17.0, weight='bold')
    draw_text(ax, 50.0, 42.1, "Perturbs control inputs in parallel to synthesize a smooth and feasible trajectory",
              color=c_blue, size=14.0, weight='bold')

    # Stage 2 - 3 Balanced Cards (Height 9.8, starts at 30.0, top at 39.8; gap from subtitle is exactly 2.3)
    st2_cards = [
        (x1, xc1, "Nominal Trajectory Seeding",
         "Initializes with coarse path",
         "Prevents local minima trapping"),
        (x2, xc2, "Massive Parallel Rollouts",
         "Perturbs control inputs on GPU",
         "Evaluates dynamics & obstacle cost"),
        (x3, xc3, "Optimal Control Synthesis",
         "Computes cost importance weights",
         "Synthesizes smooth motor commands"),
    ]

    for x_pos, x_center, title, line1, line2 in st2_cards:
        # Card Box (Height 9.8)
        draw_box(x_pos, 30.0, c_w, 9.8, bg='#FFFFFF', border=c_box_border)
        # Title
        draw_text(ax, x_center, 37.9, title, color=c_navy, size=16.8, weight='bold')
        # Separator line
        ax.plot([x_pos + 1.5, x_pos + c_w - 1.5], [36.5, 36.5], color='#E2E8F0', lw=1.2, zorder=4)
        # Description lines
        draw_text(ax, x_center, 34.7, f"• {line1}", color=c_black, size=14.5, weight='bold')
        draw_text(ax, x_center, 31.9, f"• {line2}", color=c_black, size=14.5, weight='bold')

    # Horizontal flow arrows between cards strictly in the vertical MIDDLE of cards (30.0 + 9.8/2 = 34.9)
    ax.add_patch(patches.FancyArrowPatch((33.9, 34.9), (36.1, 34.9), color=c_blue, **small_arrow_kw))
    ax.add_patch(patches.FancyArrowPatch((63.9, 34.9), (66.1, 34.9), color=c_blue, **small_arrow_kw))

    # Downward Arrow from Online Planning to Output
    ax.add_patch(patches.FancyArrowPatch((50.0, 25.8), (50.0, 21.8), color=c_green_acc, **arrow_kw))

    # =========================================================================
    # PART 3: SYSTEM OPTIMAL EXECUTION OUTPUT (Bottom, y: 6.8 ~ 21.8, h: 15.0)
    # Proportionally balanced output container with clean vertical margins
    # =========================================================================
    draw_container(4, 6.8, 92, 15.0, "SYSTEM OPTIMAL EXECUTION OUTPUT", c_green_acc, '#F0FFF4')

    # Single Centered Card: Control Output (Height 7.4)
    draw_box(28.15, 8.6, 43.7, 7.4, bg='#FFFFFF', border=c_green_bdr)
    draw_text(ax, 50.0, 12.3, "Control Output", color=c_green_acc, size=19.5, weight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Publication-grade architecture diagram successfully generated: {save_path}")

if __name__ == '__main__':
    target = f'{_WS}/docs/system_architecture_vertical.png'
    create_vertical_diagram(target)
