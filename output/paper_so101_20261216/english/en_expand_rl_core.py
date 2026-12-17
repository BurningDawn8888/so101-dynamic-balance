from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
P = Path(__file__).parent / 'english'
font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.unicode_minus': False})

def save(fig, name):
    fig.savefig(P / 'figures' / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def box(ax, x, y, text):
    ax.text(x, y, text, ha='center', va='center', bbox=dict(boxstyle='round,pad=.55', fc='#e6eef3', ec='#537c96'), fontsize=10)

def arrow(ax, a, b):
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', color='#537c96', lw=1.6))
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('off')
ax.set(xlim=(0, 1), ylim=(0, 1))
for x, y, t in [(0.16, 0.75, 'Parallel environments\nBall, arm, delay, friction'), (0.5, 0.75, 'Actor policy\nHistory to actions'), (0.84, 0.75, 'Execution + feedback\nShaping, motion, reward'), (0.84, 0.25, 'Trajectory batch\nStates, actions, returns'), (0.5, 0.25, 'PPO update\nAdvantage, clipped objective'), (0.16, 0.25, 'Updated policy\nResample and evaluate')]:
    box(ax, x, y, t)
for a, b in [((0.29, 0.75), (0.37, 0.75)), ((0.64, 0.75), (0.73, 0.75)), ((0.84, 0.61), (0.84, 0.39)), ((0.72, 0.25), (0.63, 0.25)), ((0.36, 0.25), (0.29, 0.25)), ((0.16, 0.39), (0.16, 0.61))]:
    arrow(ax, a, b)
save(fig, '17_ppo_loop.png')
fig, ax = plt.subplots(figsize=(12, 4.7))
ax.axis('off')
ax.set(xlim=(0, 1), ylim=(0, 1))
for x, y, t in [(0.16, 0.8, '4 observation frames\n14 features each: 56 total'), (0.5, 0.8, 'Policy network\n128 → 128, ELU'), (0.84, 0.8, 'Candidate wrist targets\nand update gate z'), (0.29, 0.4, 'z > 0: update\ng ← candidate target'), (0.72, 0.4, 'z ≤ 0: hold\ng ← previous memory'), (0.5, 0.1, 'Memory g → soft slew → sent target u → motor response')]:
    box(ax, x, y, t)
for a, b in [((0.29, 0.8), (0.39, 0.8)), ((0.61, 0.8), (0.74, 0.8)), ((0.84, 0.66), (0.72, 0.53)), ((0.77, 0.66), (0.33, 0.53)), ((0.29, 0.27), (0.39, 0.17)), ((0.72, 0.27), (0.61, 0.17))]:
    arrow(ax, a, b)
save(fig, '18_memory_gate.png')
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout='constrained')
e = np.linspace(-2, 2, 500)
dt = 0.05
omega = 2.0
eps = 0.5
soft = np.sign(e) * np.minimum(abs(e), omega * dt * np.tanh(abs(e) / eps))
hard = np.sign(e) * np.minimum(abs(e), omega * dt)
axes[0].plot(e, hard, label='Hard slew limit', color='#ad8554', ls='--')
axes[0].plot(e, soft, label='V12 soft slew', color='#326782')
axes[0].set(xlabel='Memory minus sent target e (deg)', ylabel='Target increment Δu (deg)', title='Formula: Δt = 0.05 s')
axes[0].legend()
t = np.arange(0, 2.05, dt)
u1 = [0.0]
u2 = [0.0]
for _ in t[1:]:
    err = 1 - u1[-1]
    u1.append(u1[-1] + np.sign(err) * min(abs(err), omega * dt))
    err = 1 - u2[-1]
    u2.append(u2[-1] + np.sign(err) * min(abs(err), omega * dt * np.tanh(abs(err) / eps)))
axes[1].plot(t, u1, '--', color='#ad8554', label='Hard slew limit')
axes[1].plot(t, u2, color='#326782', label='V12 soft slew')
axes[1].axhline(1, color='grey', lw=0.7)
axes[1].set(xlabel='Time (s)', ylabel='Sent target (deg)', title='Fixed 1 deg target: illustration')
axes[1].legend()
for ax in axes:
    ax.grid(alpha=0.2)
save(fig, '19_soft_slew.png')
fig, ax = plt.subplots(figsize=(12, 5.2))
ax.axis('off')
ax.set(xlim=(0, 1), ylim=(0, 1))
steps = [('V2—V5', 'Response fit, braking, curriculum', 'New gains; old conditions may worsen'), ('V6—V7', 'Initial velocity + repeated impulses', 'Recovery with frequent movement'), ('V8—V9', 'Update gate + target memory', 'Semantics and sampling matter'), ('V10—V11', 'Recovery first → movement economy', 'Fewer reversals ≠ less motion'), ('V12', 'Soft slew + physical-motion cost', 'Nominal gains; transfer still limited')]
for i, (v, change, result) in enumerate(steps):
    y = 0.9 - i * 0.18
    ax.text(0.1, y, v, ha='center', va='center', color='#326782', weight='bold')
    ax.text(0.43, y, change, ha='center', va='center', fontsize=10)
    ax.text(0.81, y, result, ha='center', va='center', fontsize=9)
    ax.axhline(y - 0.075, xmin=0.03, xmax=0.99, lw=0.7, color='#d7e1e8')
    if i < 4:
        arrow(ax, (0.1, y - 0.04), (0.1, y - 0.13))
save(fig, '20_version_path.png')