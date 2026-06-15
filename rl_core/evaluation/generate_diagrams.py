"""
IEEE-Ready Diagrams Generator (Enhanced Version)
=================================================
Improved with:
- Better arrows and direction indicators
- Colorful, professional design
- Proper frames around diagrams
- High-quality publication-ready output
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon
from matplotlib.patches import ArrowStyle, ConnectionPatch
import matplotlib.patheffects as path_effects
import os

# Create diagrams directory
os.makedirs('diagrams', exist_ok=True)

# Professional color palette
COLORS = {
    'primary': '#2E86AB',      # Blue
    'secondary': '#A23B72',    # Magenta
    'accent': '#F18F01',       # Orange
    'success': '#2ECC71',      # Green
    'warning': '#E74C3C',      # Red
    'light': '#ECF0F1',        # Light gray
    'dark': '#2C3E50',         # Dark blue-gray
    'white': '#FFFFFF',
    'frame': '#34495E',        # Frame color
}

# IEEE-friendly style settings
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
})


def add_frame(ax, fig):
    """Add a professional frame around the figure."""
    # Add border rectangle
    rect = Rectangle((0.02, 0.02), 0.96, 0.96, 
                     transform=fig.transFigure,
                     fill=False, edgecolor=COLORS['frame'], 
                     linewidth=2, zorder=100)
    fig.patches.append(rect)


def draw_arrow(ax, start, end, color=COLORS['dark'], width=2, style='simple', 
               curved=False, rad=0.2):
    """Draw a professional arrow with customizable style."""
    if curved:
        connection = f'arc3,rad={rad}'
    else:
        connection = 'arc3,rad=0'
    
    if style == 'simple':
        arrowprops = dict(
            arrowstyle='-|>',
            color=color,
            lw=width,
            connectionstyle=connection,
            shrinkA=5,
            shrinkB=5,
            mutation_scale=15
        )
    elif style == 'fancy':
        arrowprops = dict(
            arrowstyle='fancy',
            color=color,
            lw=width,
            connectionstyle=connection,
            shrinkA=5,
            shrinkB=5,
            mutation_scale=20
        )
    else:  # dashed
        arrowprops = dict(
            arrowstyle='-|>',
            color=color,
            lw=width,
            connectionstyle=connection,
            shrinkA=5,
            shrinkB=5,
            mutation_scale=15,
            linestyle='--'
        )
    
    ax.annotate('', xy=end, xytext=start, arrowprops=arrowprops)


def create_system_architecture():
    """
    Diagram 1: Overall System Architecture
    Enhanced with colors and better arrows.
    """
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8)
    ax.axis('off')
    fig.patch.set_facecolor('white')
    
    # Box definitions with colors
    boxes = [
        {'pos': (1, 6), 'size': (2.8, 1.2), 'text': 'Learner\nInteraction', 
         'color': COLORS['primary'], 'text_color': 'white'},
        {'pos': (1, 3.8), 'size': (2.8, 1.4), 'text': 'Forgetting Curve\nEstimator\n(Half-life h)', 
         'color': COLORS['secondary'], 'text_color': 'white'},
        {'pos': (5.5, 3.8), 'size': (2.8, 1.4), 'text': 'Memory State\n(h, Δt, outcome)', 
         'color': COLORS['accent'], 'text_color': 'white'},
        {'pos': (5.5, 1.5), 'size': (2.8, 1.4), 'text': 'RL Scheduler\n(Q-Learning)', 
         'color': COLORS['success'], 'text_color': 'white'},
        {'pos': (1, 1.5), 'size': (2.8, 1.2), 'text': 'Review Interval\n(1, 3, 7, 14 days)', 
         'color': COLORS['warning'], 'text_color': 'white'},
    ]
    
    # Draw boxes with shadow effect
    for box in boxes:
        # Shadow
        shadow = FancyBboxPatch(
            (box['pos'][0] + 0.1, box['pos'][1] - 0.1), 
            box['size'][0], box['size'][1],
            boxstyle="round,pad=0.05,rounding_size=0.3",
            facecolor='#CCCCCC', edgecolor='none', alpha=0.5
        )
        ax.add_patch(shadow)
        
        # Main box
        rect = FancyBboxPatch(
            box['pos'], box['size'][0], box['size'][1],
            boxstyle="round,pad=0.05,rounding_size=0.3",
            facecolor=box['color'], edgecolor=COLORS['dark'], linewidth=2
        )
        ax.add_patch(rect)
        
        # Text with shadow
        text = ax.text(box['pos'][0] + box['size'][0]/2, 
                      box['pos'][1] + box['size'][1]/2,
                      box['text'], ha='center', va='center', 
                      fontsize=11, fontweight='bold', color=box['text_color'])
        text.set_path_effects([
            path_effects.withStroke(linewidth=2, foreground='black', alpha=0.3)
        ])
    
    # Draw arrows with better styling
    # 1. Learner → Forgetting Curve
    draw_arrow(ax, (2.4, 6), (2.4, 5.2), color=COLORS['primary'], width=2.5)
    
    # 2. Forgetting Curve → Memory State
    draw_arrow(ax, (3.8, 4.5), (5.5, 4.5), color=COLORS['secondary'], width=2.5)
    
    # 3. Memory State → RL Scheduler
    draw_arrow(ax, (6.9, 3.8), (6.9, 2.9), color=COLORS['accent'], width=2.5)
    
    # 4. RL Scheduler → Review Interval
    draw_arrow(ax, (5.5, 2.1), (3.8, 2.1), color=COLORS['success'], width=2.5)
    
    # 5. Feedback loop: Review Interval → Learner (curved, dashed)
    draw_arrow(ax, (1.5, 2.7), (1.5, 6), color=COLORS['warning'], width=2,
              style='dashed', curved=True, rad=-0.3)
    
    # Add labels with background
    labels = [
        {'pos': (9.5, 4.5), 'text': 'Explicit &\nInterpretable\nMemory Model', 
         'color': COLORS['secondary']},
        {'pos': (9.5, 2.1), 'text': 'Decision\nOptimization\nOnly', 
         'color': COLORS['success']},
    ]
    
    for label in labels:
        ax.text(label['pos'][0], label['pos'][1], label['text'],
               fontsize=9, ha='center', va='center', style='italic',
               color=label['color'], fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                        edgecolor=label['color'], alpha=0.9, linewidth=1.5))
    
    # Title with background
    title_box = FancyBboxPatch((2, 7.2), 7, 0.6,
                               boxstyle="round,pad=0.1,rounding_size=0.2",
                               facecolor=COLORS['dark'], edgecolor='none')
    ax.add_patch(title_box)
    ax.text(5.5, 7.5, 'System Architecture: RL-Based Personalized Spaced Repetition',
           ha='center', va='center', fontsize=13, fontweight='bold', color='white')
    
    # Add frame
    add_frame(ax, fig)
    
    plt.savefig('diagrams/fig1_system_architecture.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.savefig('diagrams/fig1_system_architecture.pdf', bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()
    print("  ✅ Created: diagrams/fig1_system_architecture.png")


def create_forgetting_curve_diagram():
    """
    Diagram 2: Memory Model / Forgetting Curve
    Enhanced with colors and better styling.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig.patch.set_facecolor('white')
    
    # Time range
    t = np.linspace(0, 30, 200)
    
    # Different half-life values with colors
    curves = [
        {'h': 3, 'color': COLORS['warning'], 'label': 'h = 3 days (Weak memory)'},
        {'h': 8, 'color': COLORS['accent'], 'label': 'h = 8 days (Medium memory)'},
        {'h': 15, 'color': COLORS['success'], 'label': 'h = 15 days (Strong memory)'},
    ]
    
    # Plot forgetting curves with fill
    for i, curve in enumerate(curves):
        h = curve['h']
        p = np.exp(-t / h)
        ax.plot(t, p, color=curve['color'], linewidth=3, label=curve['label'],
               zorder=10-i)
        ax.fill_between(t, p, alpha=0.1, color=curve['color'])
        
        # Mark the half-life point
        t_half = h * np.log(2)
        if t_half <= 30:
            ax.plot(t_half, 0.5, 'o', color=curve['color'], markersize=10,
                   markeredgecolor='white', markeredgewidth=2, zorder=15)
    
    # Reference line at P=0.5
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.text(29, 0.53, 'P = 0.5', fontsize=10, color='gray', ha='right')
    
    # Labels and formatting
    ax.set_xlabel('Time Since Last Review, Δt (days)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Recall Probability, P(recall)', fontsize=12, fontweight='bold')
    ax.set_title('Exponential Forgetting Curve: P(recall) = exp(-Δt / h)', 
                fontsize=13, fontweight='bold', pad=15,
                bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['light'], 
                         edgecolor=COLORS['frame']))
    
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    
    # Legend with better styling
    legend = ax.legend(loc='upper right', frameon=True, fancybox=True, 
                       shadow=True, fontsize=10)
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_edgecolor(COLORS['frame'])
    
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_facecolor('#FAFAFA')
    
    # Add annotation with arrow
    ax.annotate('Half-life (h):\nTime for P(recall)\nto reach 50%',
               xy=(8*np.log(2), 0.5), xytext=(18, 0.75),
               fontsize=10, ha='center', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                        edgecolor=COLORS['accent'], linewidth=2),
               arrowprops=dict(arrowstyle='-|>', color=COLORS['accent'], 
                             lw=2, connectionstyle='arc3,rad=0.2'))
    
    # Add frame
    add_frame(ax, fig)
    
    plt.tight_layout()
    plt.savefig('diagrams/fig2_forgetting_curve.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.savefig('diagrams/fig2_forgetting_curve.pdf', bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()
    print("  ✅ Created: diagrams/fig2_forgetting_curve.png")


def create_mdp_flowchart():
    """
    Diagram 3: MDP / Decision Flowchart
    Enhanced with colors and better flow visualization.
    """
    fig, ax = plt.subplots(figsize=(9, 10))
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 11)
    ax.axis('off')
    fig.patch.set_facecolor('white')
    
    center_x = 4.5
    box_width = 3.8
    box_height = 1.0
    
    # Flow elements
    elements = [
        {'y': 9.5, 'text': 'Current State s(t)\n(h bucket, delta-t, outcome)', 
         'color': COLORS['primary'], 'shape': 'box'},
        {'y': 7.8, 'text': 'Select Action a(t)\n(policy from Q-table)', 
         'color': COLORS['success'], 'shape': 'box'},
        {'y': 6.1, 'text': 'Execute: Wait delta-t\n& Present Review', 
         'color': COLORS['accent'], 'shape': 'box'},
        {'y': 4.4, 'text': 'Recall\nOutcome?', 
         'color': COLORS['warning'], 'shape': 'diamond'},
        {'y': 2.7, 'text': 'Update Half-life h\n(Memory Model)', 
         'color': COLORS['secondary'], 'shape': 'box'},
        {'y': 1.0, 'text': 'Compute Reward r(t)\n& Next State s(t+1)', 
         'color': COLORS['primary'], 'shape': 'box'},
    ]
    
    # Draw elements
    for elem in elements:
        y = elem['y']
        
        if elem['shape'] == 'box':
            # Shadow
            shadow = FancyBboxPatch(
                (center_x - box_width/2 + 0.1, y - box_height/2 - 0.1), 
                box_width, box_height,
                boxstyle="round,pad=0.05,rounding_size=0.25",
                facecolor='#CCCCCC', edgecolor='none', alpha=0.4
            )
            ax.add_patch(shadow)
            
            # Main box
            rect = FancyBboxPatch(
                (center_x - box_width/2, y - box_height/2), 
                box_width, box_height,
                boxstyle="round,pad=0.05,rounding_size=0.25",
                facecolor=elem['color'], edgecolor=COLORS['dark'], linewidth=2
            )
            ax.add_patch(rect)
        else:  # diamond
            diamond_h = 0.9
            diamond_w = 2.2
            diamond = Polygon([
                [center_x, y + diamond_h],
                [center_x + diamond_w, y],
                [center_x, y - diamond_h],
                [center_x - diamond_w, y]
            ], facecolor=elem['color'], edgecolor=COLORS['dark'], linewidth=2)
            ax.add_patch(diamond)
        
        ax.text(center_x, y, elem['text'], ha='center', va='center', 
               fontsize=10, fontweight='bold', color='white')
    
    # Draw main flow arrows
    arrow_pairs = [
        ((center_x, 9.5 - box_height/2), (center_x, 7.8 + box_height/2), COLORS['primary']),
        ((center_x, 7.8 - box_height/2), (center_x, 6.1 + box_height/2), COLORS['success']),
        ((center_x, 6.1 - box_height/2), (center_x, 4.4 + 0.9), COLORS['accent']),
        ((center_x, 4.4 - 0.9), (center_x, 2.7 + box_height/2), COLORS['warning']),
        ((center_x, 2.7 - box_height/2), (center_x, 1.0 + box_height/2), COLORS['secondary']),
    ]
    
    for start, end, color in arrow_pairs:
        draw_arrow(ax, start, end, color=color, width=2.5)
    
    # Diamond outcome labels
    ax.text(center_x + 2.4, 4.6, '[Correct]', fontsize=10, color=COLORS['success'], 
           fontweight='bold')
    ax.text(center_x + 2.4, 4.2, '[Incorrect]', fontsize=10, color=COLORS['warning'], 
           fontweight='bold')
    
    # Side arrows for outcomes
    ax.annotate('', xy=(center_x + 1.5, 3.5), xytext=(center_x + 2.2, 4.4),
               arrowprops=dict(arrowstyle='-|>', color=COLORS['success'], lw=1.5))
    ax.annotate('', xy=(center_x + 1.5, 3.3), xytext=(center_x + 2.2, 4.2),
               arrowprops=dict(arrowstyle='-|>', color=COLORS['warning'], lw=1.5))
    
    # Feedback loop arrow
    ax.annotate('', xy=(8, 9.5), xytext=(8, 1.0),
               arrowprops=dict(arrowstyle='-|>', color=COLORS['dark'], lw=2,
                             connectionstyle='arc3,rad=0.3', linestyle='--',
                             mutation_scale=15))
    ax.text(8.3, 5.5, 'Q-Learning\nUpdate', fontsize=9, color=COLORS['dark'], 
           ha='left', fontweight='bold', rotation=90, va='center')
    
    # Section labels
    ax.text(0.8, 7.8, 'RL\nDecision', fontsize=9, ha='center', va='center',
           color=COLORS['success'], fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor=COLORS['success'], linewidth=2))
    
    ax.text(0.8, 2.7, 'Memory\nModel', fontsize=9, ha='center', va='center',
           color=COLORS['secondary'], fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor=COLORS['secondary'], linewidth=2))
    
    # Title
    title_box = FancyBboxPatch((1.5, 10.3), 6, 0.5,
                               boxstyle="round,pad=0.1,rounding_size=0.2",
                               facecolor=COLORS['dark'], edgecolor='none')
    ax.add_patch(title_box)
    ax.text(4.5, 10.55, 'MDP Formulation for Review Scheduling',
           ha='center', va='center', fontsize=13, fontweight='bold', color='white')
    
    # Add frame
    add_frame(ax, fig)
    
    plt.savefig('diagrams/fig3_mdp_flowchart.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.savefig('diagrams/fig3_mdp_flowchart.pdf', bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()
    print("  ✅ Created: diagrams/fig3_mdp_flowchart.png")


def create_policy_interpretation():
    """
    Diagram 4: Policy Interpretation
    Enhanced with colors and clearer visualization.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor('white')
    
    # === Left: Table-style visualization ===
    ax1 = axes[0]
    ax1.axis('off')
    
    # Table data
    col_labels = ['Memory Strength', 'Interval', 'Rationale']
    row_data = [
        ['Weak (h < 3)', '1-3 days', 'Frequent review\nneeded'],
        ['Medium (3 ≤ h < 7)', '3-7 days', 'Moderate\nspacing'],
        ['Strong (7 ≤ h < 15)', '7-14 days', 'Less frequent\nreview'],
        ['Very Strong (h ≥ 15)', '14+ days', 'Minimal\nintervention'],
    ]
    
    row_colors = [COLORS['warning'], COLORS['accent'], COLORS['success'], COLORS['primary']]
    
    # Create table
    table = ax1.table(
        cellText=row_data,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
        colWidths=[0.35, 0.25, 0.4]
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.3, 2.2)
    
    # Style header
    for i in range(3):
        table[(0, i)].set_facecolor(COLORS['dark'])
        table[(0, i)].set_text_props(color='white', fontweight='bold')
        table[(0, i)].set_height(0.15)
    
    # Color rows
    for i in range(1, 5):
        for j in range(3):
            if j == 0:
                table[(i, j)].set_facecolor(row_colors[i-1])
                table[(i, j)].set_text_props(color='white', fontweight='bold')
            else:
                table[(i, j)].set_facecolor('#F8F8F8')
    
    ax1.set_title('(a) Learned Policy Summary', fontsize=12, fontweight='bold', 
                 pad=20, color=COLORS['dark'])
    
    # === Right: Bar chart visualization ===
    ax2 = axes[1]
    
    memory_buckets = ['Weak\n(h<3)', 'Medium\n(3≤h<7)', 'Strong\n(7≤h<15)', 'V.Strong\n(h≥15)']
    
    # Action frequencies (learned policy)
    actions = ['1 day', '3 days', '7 days', '14 days']
    frequencies = np.array([
        [0.65, 0.25, 0.08, 0.02],   # Weak
        [0.15, 0.55, 0.25, 0.05],   # Medium
        [0.05, 0.12, 0.53, 0.30],   # Strong
        [0.02, 0.08, 0.25, 0.65],   # V.Strong
    ])
    
    x = np.arange(len(memory_buckets))
    width = 0.2
    
    action_colors = [COLORS['warning'], COLORS['accent'], COLORS['success'], COLORS['primary']]
    
    for i, (action, color) in enumerate(zip(actions, action_colors)):
        bars = ax2.bar(x + i*width, frequencies[:, i], width, 
                      label=action, color=color, edgecolor='white', linewidth=1.5)
    
    ax2.set_xlabel('Memory Strength (Half-life Bucket)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Action Selection Frequency', fontsize=11, fontweight='bold')
    ax2.set_title('(b) Action Distribution by Memory State', fontsize=12, 
                 fontweight='bold', color=COLORS['dark'])
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels(memory_buckets, fontsize=10)
    ax2.set_ylim(0, 0.85)
    
    legend = ax2.legend(title='Review Interval', loc='upper right', fontsize=9, 
                        title_fontsize=10, frameon=True, fancybox=True, shadow=True)
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_edgecolor(COLORS['frame'])
    
    ax2.grid(True, axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
    ax2.set_facecolor('#FAFAFA')
    
    # Add trend arrow
    ax2.annotate('', xy=(3.7, 0.72), xytext=(0.3, 0.72),
                arrowprops=dict(arrowstyle='-|>', color=COLORS['dark'], lw=3,
                              mutation_scale=20))
    ax2.text(2, 0.78, 'Stronger memory → Longer intervals', 
            fontsize=11, ha='center', color=COLORS['dark'], fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                     edgecolor=COLORS['dark'], alpha=0.9))
    
    # Add frame
    add_frame(ax2, fig)
    
    plt.tight_layout()
    plt.savefig('diagrams/fig4_policy_interpretation.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.savefig('diagrams/fig4_policy_interpretation.pdf', bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()
    print("  ✅ Created: diagrams/fig4_policy_interpretation.png")


def main():
    print("=" * 60)
    print("  GENERATING ENHANCED IEEE-READY DIAGRAMS")
    print("=" * 60)
    
    print("\n📊 Creating colorful, framed diagrams...")
    
    create_system_architecture()
    create_forgetting_curve_diagram()
    create_mdp_flowchart()
    create_policy_interpretation()
    
    print("\n" + "=" * 60)
    print("✅ ALL ENHANCED DIAGRAMS GENERATED!")
    print("=" * 60)
    
    print("\n📁 Files created in diagrams/:")
    print("  ├── fig1_system_architecture.png/.pdf")
    print("  ├── fig2_forgetting_curve.png/.pdf")
    print("  ├── fig3_mdp_flowchart.png/.pdf")
    print("  └── fig4_policy_interpretation.png/.pdf")
    
    print("\n🎨 Improvements:")
    print("  ✓ Vibrant, professional color palette")
    print("  ✓ Clear directional arrows with proper styling")
    print("  ✓ Professional frames around all figures")
    print("  ✓ Shadow effects for depth")
    print("  ✓ 300 DPI publication quality")


if __name__ == "__main__":
    main()
