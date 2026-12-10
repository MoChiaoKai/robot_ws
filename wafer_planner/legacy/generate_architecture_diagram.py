#!/usr/bin/env python3
"""
Generate publication-grade System Architecture Diagram for Master Thesis
Two-Stage Motion Planner: GPU-Accelerated DB-A* + Crocoddyl DDP Trajectory Optimization
Using Noto Sans CJK for crisp Traditional Chinese & English typography
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties

font_bold_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
font_regular_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_bold = FontProperties(fname=font_bold_path)
font_regular = FontProperties(fname=font_regular_path)

def draw_text(ax, x, y, text, color='#1D3557', size=10, weight='normal', ha='center', va='center', zorder=5, rotation=0):
    fp = font_bold.copy() if weight in ['bold', 'heavy'] else font_regular.copy()
    fp.set_size(size)
    return ax.text(x, y, text, color=color, fontproperties=fp, ha=ha, va=va, zorder=zorder, rotation=rotation)

def create_diagram(save_path):
    fig = plt.figure(figsize=(24, 15), dpi=300)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    bg_color = '#F8F9FA'
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    c_navy = '#1D3557'
    c_blue = '#457B9D'
    c_teal = '#2A9D8F'
    c_orange = '#E76F51'
    c_purple = '#6A0572'
    c_dark = '#212529'
    c_green = '#2D6A4F'

    # 1. Main Title Banner
    title_box = FancyBboxPatch((2, 91.5), 96, 7.0, boxstyle="round,pad=0.5,rounding_size=1.0",
                               facecolor=c_navy, edgecolor='none', zorder=2)
    ax.add_patch(title_box)
    draw_text(ax, 50, 95.8, "Two-Stage Kinodynamic Motion Planning System Architecture",
              color='#FFFFFF', size=19, weight='bold')
    draw_text(ax, 50, 93.0, "端到端雙階段運動規劃總架構：GPU 批次前沿展開 DB-A* 搜尋 ＋ Crocoddyl DDP 軌跡平滑優化",
              color='#A8DADC', size=13, weight='normal')

    # Card Drawing Helper
    def draw_card(x, y, w, h, title, subtitle, bg_col, edge_col, title_bg=None):
        card = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                              facecolor=bg_col, edgecolor=edge_col, linewidth=1.5, zorder=2)
        ax.add_patch(card)
        if title:
            bar_color = title_bg if title_bg else edge_col
            t_bar = FancyBboxPatch((x, y + h - 4.2), w, 4.2, boxstyle="round,pad=0.1,rounding_size=0.6",
                                   facecolor=bar_color, edgecolor='none', zorder=3)
            ax.add_patch(t_bar)
            draw_text(ax, x + w/2, y + h - 2.1, title, color='#FFFFFF', size=11.5, weight='bold')
        if subtitle:
            draw_text(ax, x + w/2, y + h - 5.6, subtitle, color=edge_col, size=9, weight='bold')
        return card

    # ==========================================
    # SECTION 1: SYSTEM INPUTS (Left Column, x: 2 ~ 22)
    # ==========================================
    draw_card(2, 4, 20, 85.5, "1. 系統輸入端 (System Inputs)", "", '#FFFFFF', c_blue)

    inputs = [
        ("BARN 2D 障礙物地圖\n(Occupancy Grid)", "4.5m × 4.5m (30×30 網格)\n0.15m 實體空間解析度", 74.0, '#EBF2F7'),
        ("2D 距離場 (SDF 紋理)\n(Signed Distance Field)", "4 MB 浮點數距離場陣列\n常駐 GPU L2 快取 / 紋理單元", 58.0, '#EBF2F7'),
        ("運動基元庫 (Primitives)\n(Offline Motion Primitives)", "8,000 條 Jackal 二階可行基元\nSoA 扁平化與 SE(2) 正規化", 42.0, '#EBF2F7'),
        ("機器人動力學與物理模型\n(2nd-order Unicycle)", "車長寬 0.508m × 0.430m\n傾倒極限 ac ≤ 16.87 m/s²", 26.0, '#EBF2F7'),
        ("任務規劃起訖狀態\n(Start & Goal States)", "x_start: (0.075, 0.525, π/2)\nx_goal:  (4.425, 1.725, 0.0)", 10.0, '#EBF2F7'),
    ]

    for name, desc, y_pos, bg in inputs:
        sub_card = FancyBboxPatch((3.5, y_pos), 17, 12.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                                  facecolor=bg, edgecolor='#BEE3F8', linewidth=1.2, zorder=3)
        ax.add_patch(sub_card)
        draw_text(ax, 12, y_pos + 9.0, name, color=c_navy, size=10, weight='bold')
        draw_text(ax, 12, y_pos + 3.8, desc, color='#4A5568', size=8.5)

    # ==========================================
    # SECTION 2: STAGE 1 - GPU DB-A* (Center, x: 25 ~ 73)
    # ==========================================
    draw_card(25, 27, 48, 62.5, "2. 階段一：GPU 批次前沿展開 DB-A* 搜尋 (GPU Batch Frontier DB-A*)",
              "全顯存端到端並行拓撲搜尋 (Zero-Copy in GPU VRAM Pipeline)", '#FFFFFF', c_teal)

    # 2.1 State Binning & Frontier
    sub_top = FancyBboxPatch((27, 72.5), 44, 11.5, boxstyle="round,pad=0.2,rounding_size=0.6",
                             facecolor='#E6FFFA', edgecolor='#38B2AC', linewidth=1.2, zorder=3)
    ax.add_patch(sub_top)
    draw_text(ax, 49, 81.0, "批次前沿隊列 (Open List) ＆ 2D 動態狀態分桶 (Dynamic State Binning)",
              color='#234E52', size=11, weight='bold')
    draw_text(ax, 49, 76.0, "• 每輪提取 Top-256 個前沿父節點 (Beam Frontier) 派發至 256 個 CUDA Blocks\n• 根據 (v_k, ω_k) 動態查表 7×9 速度網格，匹配單桶平均 127 條高可行性基元",
              color='#2D3748', size=9.0)

    # 2.2 CUDA Kernel Architecture Box
    draw_card(27, 36.5, 44, 33.5, "", "", '#FAFAFA', '#CBD5E0')
    draw_text(ax, 49, 67.5, "CUDA 並行展開核心 <<< 256 Blocks, 128 Threads >>> (全晶片 32,768 線程同時推演)",
              color=c_navy, size=10.5, weight='bold')

    k_steps = [
        ("Shared Memory", "父節點廣播", "Thread 0 載入父節點\nS_parent 至共享記憶體\n1ns 內廣播全 Block", 28.2, '#F7FAFC', c_blue),
        ("Texture Memory", "O(1) 紋理碰撞檢查", "呼叫 tex2D(sdfTex, x, y)\n硬體免費雙線性插值\n徹底消除顯存讀取延遲", 39.1, '#F7FAFC', c_teal),
        ("Constant Memory", "動力學與傾倒約束", "常數硬體廣播車體限制\n|v × ω| ≤ 16.87 m/s²\n違規與碰撞標記為無效", 50.0, '#F7FAFC', c_purple),
        ("Global Memory", "5D 網格無鎖去重", "end_pose 映射 5D 柵格\natomicMin 寫入最小 g 值\n剔除同區域劣質重複節點", 60.9, '#F7FAFC', c_orange),
    ]

    for title, subtitle, desc, x_pos, bg, border in k_steps:
        card_k = FancyBboxPatch((x_pos, 38.5), 10.0, 26.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                                facecolor=bg, edgecolor=border, linewidth=1.2, zorder=3)
        ax.add_patch(card_k)
        draw_text(ax, x_pos + 5.0, 62.5, title, color=border, size=8.8, weight='bold')
        draw_text(ax, x_pos + 5.0, 59.0, subtitle, color=c_dark, size=8.5, weight='bold')
        draw_text(ax, x_pos + 5.0, 48.0, desc, color='#4A5568', size=7.8)

    # 2.3 Global Radix Sort & Top-K Box
    sub_sort = FancyBboxPatch((27, 29.0), 44, 5.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                              facecolor='#EBF8FF', edgecolor='#3182CE', linewidth=1.2, zorder=3)
    ax.add_patch(sub_sort)
    draw_text(ax, 49, 31.8, "NVIDIA CUB DeviceRadixSort: 全顯存高速基數排序 (f = g + 1.5h) ＆ 提取次輪 Top-K 前沿",
              color='#2B6CB0', size=9.2, weight='bold')

    # ==========================================
    # SECTION 3: STAGE 2 - CROCODDYL (Right Top, x: 76 ~ 98)
    # ==========================================
    draw_card(76, 47, 22, 42.5, "3. 階段二：軌跡平滑優化 (Crocoddyl DDP)",
              "基於差分動態規劃之二階平滑 (Stage 2: Trajectory Optimization)", '#FFFFFF', c_orange)

    st2_items = [
        ("初始猜測生成 (Initial Guess)", "接收階段一輸出之基元拼接鏈\n允許含微小有界不連續量 δ", 76.5, '#FFF5F5', '#FEB2B2'),
        ("DDP / FDDP 求解器", "全非線性二階動力學約束\n多打靶法 (Multiple Shooting)", 63.0, '#FFF5F5', '#FEB2B2'),
        ("代價函數與平滑度正則化", "min ∫ (||u||² + ||u̇||² + w_obs·SDF)\n消除速度跳變，確保馬達平順響應", 49.5, '#FFF5F5', '#FEB2B2'),
    ]

    for name, desc, y_pos, bg, border in st2_items:
        card_s2 = FancyBboxPatch((77.5, y_pos), 19, 11.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                                 facecolor=bg, edgecolor=border, linewidth=1.2, zorder=3)
        ax.add_patch(card_s2)
        draw_text(ax, 87, y_pos + 8.2, name, color='#C53030', size=9.5, weight='bold')
        draw_text(ax, 87, y_pos + 3.8, desc, color='#4A5568', size=8.2)

    # ==========================================
    # SECTION 4: FINAL OUTPUT (Right Bottom, x: 76 ~ 98)
    # ==========================================
    draw_card(76, 4, 22, 40.5, "4. 系統輸出端 (Final Output)",
              "可直接執行之高品質連續軌跡", '#FFFFFF', c_green)

    out_card = FancyBboxPatch((77.5, 6.5), 19, 33.5, boxstyle="round,pad=0.2,rounding_size=0.6",
                              facecolor='#F0FFF4', edgecolor='#9AE6B4', linewidth=1.5, zorder=3)
    ax.add_patch(out_card)
    draw_text(ax, 87, 36.8, "AMR 最優控制與狀態軌跡", color='#22543D', size=11, weight='bold')

    out_desc = (
        "狀態軌跡 x*(t):\n"
        "  [x(t), y(t), θ(t), v(t), ω(t)]^T\n\n"
        "控制指令 u*(t):\n"
        "  [a(t), α(t)]^T (線加速度 / 角加速度)\n\n"
        "品質保證指標：\n"
        "  ✓ 100% 安全無碰撞 (SDF Distance > R)\n"
        "  ✓ 運動力學二階連續 (C¹ Smooth)\n"
        "  ✓ 嚴格滿足車身側向傾倒加速度極限\n"
        "  ✓ 毫秒級端到端規劃響應時間 (<50ms)"
    )
    draw_text(ax, 87, 20.5, out_desc, color='#2D3748', size=8.8)

    # ==========================================
    # SECTION 5: HARDWARE ACCELERATION SPEC (Bottom Center, x: 25 ~ 73)
    # ==========================================
    draw_card(25, 4, 48, 20.5, "硬體適配與延遲隱藏機制 (NVIDIA RTX 5080 Blackwell, 84 SMs, 64MB L2)", "", '#FFFFFF', c_purple)

    hw_specs = [
        ("巨量 L2 快取 (64 MB)", "8,000 條基元 (1.6MB) ＋\n4MB SDF 地圖 100% 常駐晶片\n存取延遲從 200ns 降至 15ns", 26.5, '#FAF5FF', '#D6BCFA'),
        ("延遲隱藏 (Latency Hiding)", "每 SM 常駐 3 個 Blocks (384 線程)\n查表發呆時瞬切計算\n達成算力 100% 飽和利用", 42.0, '#FAF5FF', '#D6BCFA'),
        ("全晶片 Zero-Copy 閉環", "展開、碰撞、排序、去重\n全程封閉於顯存管線\n零 PCIe Host-Device 拷貝延遲", 57.5, '#FAF5FF', '#D6BCFA')
    ]
    for h_title, h_desc, x_pos, bg, border in hw_specs:
        card_h = FancyBboxPatch((x_pos, 6.0), 14.5, 14.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                                facecolor=bg, edgecolor=border, linewidth=1.2, zorder=3)
        ax.add_patch(card_h)
        draw_text(ax, x_pos + 7.25, 17.5, h_title, color=c_purple, size=9.0, weight='bold')
        draw_text(ax, x_pos + 7.25, 11.5, h_desc, color='#4A5568', size=8.0)

    # ==========================================
    # ARROWS & DATAFLOW CONNECTORS
    # ==========================================
    arrow_style = "Simple,tail_width=2.5,head_width=7,head_length=9"
    kw_arr_blue = dict(arrowstyle=arrow_style, color=c_blue, zorder=5)
    kw_arr_teal = dict(arrowstyle=arrow_style, color=c_teal, zorder=5)
    kw_arr_orange = dict(arrowstyle=arrow_style, color=c_orange, zorder=5)
    kw_arr_green = dict(arrowstyle=arrow_style, color='#38A169', zorder=5)

    # Input to Stage 1
    p1 = patches.FancyArrowPatch((22, 60), (25, 60), **kw_arr_blue)
    ax.add_patch(p1)

    # Sub_top to Kernel
    p2 = patches.FancyArrowPatch((49, 72.5), (49, 70.0), **kw_arr_teal)
    ax.add_patch(p2)

    # Kernel to Sort
    p3 = patches.FancyArrowPatch((49, 36.5), (49, 34.5), **kw_arr_teal)
    ax.add_patch(p3)

    # Stage 1 to Stage 2
    p4 = patches.FancyArrowPatch((73, 68), (76, 68), **kw_arr_orange)
    ax.add_patch(p4)
    draw_text(ax, 74.5, 70.5, "粗拓撲基元鏈\n(Initial Path)", color=c_orange, size=8.5, weight='bold')

    # Stage 2 to Output
    p5 = patches.FancyArrowPatch((87, 47), (87, 44.5), **kw_arr_green)
    ax.add_patch(p5)
    draw_text(ax, 89.5, 45.8, "優化平滑解", color='#2F855A', size=8.5, weight='bold', ha='left')

    # Iteration loop inside Stage 1 (Sort back to Top)
    p_loop = patches.FancyArrowPatch((27, 31.5), (25.5, 31.5), arrowstyle="-", color='#3182CE', linewidth=1.8, zorder=5)
    ax.add_patch(p_loop)
    p_loop_up = patches.FancyArrowPatch((25.5, 31.5), (25.5, 78.0), arrowstyle="-", color='#3182CE', linewidth=1.8, zorder=5)
    ax.add_patch(p_loop_up)
    p_loop_in = patches.FancyArrowPatch((25.5, 78.0), (27, 78.0), arrowstyle="->", color='#3182CE', linewidth=1.8, zorder=5)
    ax.add_patch(p_loop_in)
    draw_text(ax, 24.3, 55.0, "次輪迭代 Top-256 Beam\n(未達 Goal 前重複展開)", color='#2B6CB0', size=8.5, weight='bold', ha='right', rotation=90)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Architecture diagram successfully generated and saved to: {save_path}")

if __name__ == '__main__':
    create_diagram(f'{_WS}/docs/system_architecture.png')
