from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
P = Path(__file__).parent / 'english/figures'
font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.unicode_minus': False, 'font.size': 12})

def save(fig, name):
    fig.savefig(P / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), layout='constrained')
for ax, name, old, new in zip(axes, ['J4: both runs improve', 'J5: both runs worsen'], [[0.156, 0.15], [0.155, 0.144]], [[0.1, 0.126], [0.165, 0.159]]):
    x = np.arange(2)
    for off, val, label, color in [(-0.18, old, 'Previous', '#789aaa'), (0.18, new, 'Candidate', '#d6ad6c')]:
        bars = ax.bar(x + off, val, 0.36, label=label, color=color)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
    ax.set_xticks(x, ['15:43:48', '15:48:52'])
    ax.set_ylim(0, 0.205)
    ax.set_ylabel('Joint-angle RMSE (deg)')
    ax.set_title(name)
    ax.grid(axis='y', alpha=0.2)
    ax.legend(fontsize=10)
save(fig, '14_response_selection.png')
fig, axes = plt.subplots(2, 1, figsize=(12, 4.2), layout='constrained')
ax = axes[0]
for start, end, label, col in [(0, 8, 'Initial recovery', '#d9e7ef'), (8, 18, 'After disturbance 1', '#bdd3e1'), (18, 30, 'After disturbance 2', '#99b9cd')]:
    ax.broken_barh([(start, end - start)], (0.25, 0.45), facecolors=col)
    ax.text((start + end) / 2, 0.47, label, ha='center', va='center')
for t in [8, 18]:
    ax.axvline(t, color='#ba623a', ls='--')
    ax.text(t, 0.82, 'Impulse', ha='center', color='#ba623a')
ax.set_title('Simulation: distance, speed and duration tested in each window', loc='left')
ax.set_xlim(0, 45)
ax.set_ylim(0, 1)
ax.set_yticks([])
ax.set_xticks([0, 8, 18, 30, 45])
ax.set_xlabel('Time (s)')
ax = axes[1]
for start, dur, label, col in [(0, 30, 'Closed loop: infer, write, log', '#bdd3e1'), (30, 15, 'Read only: hold, log', '#e7d9ba')]:
    ax.broken_barh([(start, dur)], (0.25, 0.45), facecolors=col)
    ax.text(start + dur / 2, 0.47, label, ha='center', va='center', fontsize=9)
ax.axvline(30, color='#ba623a', ls='--')
ax.set_title('Hardware: tail stops policy and writes, with no automatic return', loc='left')
ax.set_xlim(0, 45)
ax.set_ylim(0, 1)
ax.set_yticks([])
ax.set_xticks([0, 8, 18, 30, 45])
ax.set_xlabel('Time (s)')
save(fig, '15_protocol.png')
fig, ax = plt.subplots(figsize=(12, 4.1))
ax.axis('off')
labels = [('Network', 'Gate closed', 'Memory unchanged'), ('Command', 'Soft slew continues', 'Target may change'), ('Motor', 'Hysteresis + delay', 'Joint may still move'), ('Ball', 'Inertia, friction, tilt', 'Ball may still move')]
for i, (title, action, meaning) in enumerate(labels):
    x = 0.115 + i * 0.255
    ax.text(x, 0.8, title, ha='center', fontsize=15, color='#326782')
    ax.text(x, 0.55, action, ha='center', bbox=dict(boxstyle='round,pad=.55', fc='#e6eef3', ec='#6e91a6'))
    ax.text(x, 0.31, meaning, ha='center', fontsize=10)
    if i < 3:
        ax.annotate('', xy=(x + 0.175, 0.55), xytext=(x + 0.08, 0.55), arrowprops=dict(arrowstyle='->', color='#326782', lw=1.5))
ax.text(0.5, 0.06, 'Read-only tail: no inference or writes; torque retained; ball and encoders logged', ha='center', fontsize=10)
ax.set_xlim(-0.02, 1)
ax.set_ylim(0, 1)
save(fig, '16_wait_layers.png')