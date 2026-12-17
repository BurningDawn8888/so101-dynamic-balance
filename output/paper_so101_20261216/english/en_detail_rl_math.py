from pathlib import Path
import re, json, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
P = Path(__file__).parent / 'english'
ROOT = P.parents[2]
font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.unicode_minus': False})

def save(fig, name):
    fig.savefig(P / 'figures' / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
fig, ax = plt.subplots(figsize=(12, 4.7))
ax.axis('off')
ax.set(xlim=(0, 1), ylim=(0, 1))

def box(x, y, t, c='#e6eef3'):
    ax.text(x, y, t, ha='center', va='center', bbox=dict(boxstyle='round,pad=.6', fc=c, ec='#537c96'), fontsize=9)

def arrow(a, b):
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', lw=1.4, color='#537c96'))
box(0.12, 0.5, '56 inputs\n4 × 14 history\nNo normalization')
for y in [0.77, 0.25]:
    box(0.39, y, 'Dense 128\nELU')
    box(0.63, y, 'Dense 128\nELU')
    arrow((0.24, 0.5), (0.3, y))
    arrow((0.47, y), (0.55, y))
box(0.88, 0.77, 'Actor: 3 means\nμ4, μ5, μz')
box(0.88, 0.25, 'Critic: 1 value\nV(s)')
arrow((0.71, 0.77), (0.77, 0.77))
arrow((0.71, 0.25), (0.77, 0.25))
ax.text(0.6, 0.52, 'Independent MLPs; no shared weights; no recurrence', ha='center', fontsize=10, color='#326782')
ax.text(0.57, 0.04, 'Actor also learns 3 state-independent standard deviations; critic is training-only', ha='center', fontsize=9)
save(fig, '21_network_exact.png')
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout='constrained')
d = np.linspace(0, 0.115, 300)
axes[0].plot(d * 1000, 5 * np.exp(-np.maximum(d - 0.025, 0) / 0.04), color='#326782')
axes[0].axvline(25, ls='--', color='grey')
axes[0].set(xlabel='Center distance (mm)', ylabel='Weighted center term, before Δt', title='Center tolerance: 25 mm')
axes[1].plot(d * 1000, np.minimum(1.2 * d, 0.07) * 1000, color='#326782')
axes[1].set(xlabel='Center distance (mm)', ylabel='Desired return speed (mm/s)', title='Slower return near the center')
e = np.linspace(0, 0.3, 300)
axes[2].plot(e * 1000, -1.2 * np.minimum((np.maximum(e - 0.025, 0) / 0.07) ** 2, 16), color='#b5673e')
axes[2].axvline(25, ls='--', color='grey')
axes[2].set(xlabel='Desired-velocity error (mm/s)', ylabel='Weighted speed term, before Δt', title='Speed-error tolerance: 25 mm/s')
for a in axes:
    a.grid(alpha=0.2)
save(fig, '22_reward_shapes.png')
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
d = np.linspace(0, 0.115, 200)
v = np.linspace(0, 0.16, 200)
D, V = np.meshgrid(d, v)
E = 0.15 + 0.85 * np.exp(-(D / 0.045) ** 2 - (V / 0.08) ** 2)
im = axes[0].imshow(E, origin='lower', extent=[0, 115, 0, 160], aspect='auto', vmin=0.15, vmax=1, cmap='Blues')
fig.colorbar(im, ax=axes[0], label='Economy weight E')
axes[0].set(xlabel='Center distance (mm)', ylabel='Ball speed (mm/s)', title='Stronger economy near rest at center')
means = np.linspace(-0.7, 0.7, 300)
import math
prob = np.array([0.5 * (1 + math.erf(x / (0.238 * math.sqrt(2)))) for x in means])
axes[1].plot(means, prob, color='#326782')
axes[1].axhline(0.5, ls='--', color='grey')
axes[1].set(xlabel='Gate mean μz', ylabel='Update probability P(z > 0)', title='Probability with learned σz≈0.238')
axes[1].grid(alpha=0.2)
save(fig, '23_wait_weight.png')