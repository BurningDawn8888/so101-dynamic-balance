from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / 'english/figures'
OUT.mkdir(parents=True, exist_ok=True)
font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.unicode_minus': False, 'font.size': 11, 'savefig.dpi': 180})

def save(fig, name):
    fig.savefig(OUT / name, bbox_inches='tight', facecolor='white')
    plt.close(fig)
photos = Path('C:/Users/ted88/.codex/codex-remote-attachments/01a26293-7df2-75e3-92cd-265daefd496f/0BD54A86-AFB5-4ABF-85C3-D0B53FED2427')
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), layout='constrained')
for a, p, title in zip(ax, [photos / '2-照片-2.jpg', photos / '1-照片-1.jpg'], ['Side: complete arm and tray mounting', 'Top: upper finger visible, lower finger occluded']):
    im = Image.open(p)
    if '2-' in p.name:
        im = im.crop((240, 500, 780, 840))
    else:
        im = im.crop((130, 80, 770, 610))
    a.imshow(im)
    a.set_title(title)
    a.axis('off')
save(fig, '01_real.png')
fig, ax = plt.subplots(1, 2, figsize=(10, 4.1), layout='constrained')
for a, n, t in zip(ax, ['isaac_side.png', 'isaac_top.png'], ['Accepted model: side view', 'Accepted model: top view']):
    a.imshow(Image.open(ROOT / 'docs/so101_ab/accepted_static_20261216' / n))
    a.set_title(t)
    a.axis('off')
save(fig, '02_static.png')
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis('off')
items = [('Hardware tests', 'Small motions, onset\nLiner, manual pose'), ('Geometry review', 'Real/model zeros\nGripper, tray, contact'), ('Response model', 'Short to long logs\nSeven runs, holdout'), ('Policy evolution', 'Recovery to waiting\nSoft slew, motion cost'), ('Hardware review', '30 s control\n15 s read-only tail')]
for i, (h, b) in enumerate(items):
    x = 0.1 + i * 0.2
    ax.text(x, 0.6, h, ha='center', va='center', fontsize=13, bbox=dict(boxstyle='round,pad=.6', fc='#e5eff5', ec='#46708d'))
    ax.text(x, 0.27, b, ha='center', va='center', fontsize=11)
    if i < 4:
        ax.annotate('', xy=(x + 0.135, 0.6), xytext=(x + 0.075, 0.6), arrowprops=dict(arrowstyle='->', color='#46708d'))
ax.set(xlim=(0, 1), ylim=(0, 1))
save(fig, '03_process.png')
fig, ax = plt.subplots(figsize=(10, 3.7))
ax.axis('off')
nodes = [(0.09, 0.65, 'Camera + encoders\nBall and joint states'), (0.32, 0.65, '4-frame history\n14 × 4 = 56 features'), (0.55, 0.65, 'PPO policy\nWrist targets + gate'), (0.8, 0.65, 'Memory + soft slew\n±5 deg, ≤2 deg/s'), (0.8, 0.18, 'Real motors + ball\nor simulated response'), (0.32, 0.18, 'Logging + evaluation\nRecovery, hold, travel')]
for x, y, s in nodes:
    ax.text(x, y, s, ha='center', va='center', fontsize=11, bbox=dict(boxstyle='round,pad=.6', fc='#eef3f5', ec='#52758a'))
for p, q in [((0.18, 0.65), (0.23, 0.65)), ((0.41, 0.65), (0.46, 0.65)), ((0.65, 0.65), (0.69, 0.65)), ((0.8, 0.48), (0.8, 0.34)), ((0.68, 0.18), (0.44, 0.18)), ((0.2, 0.18), (0.09, 0.48))]:
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='->', lw=1.5))
ax.set(xlim=(-0.02, 1), ylim=(-0.02, 1))
save(fig, '04_control.png')
versions = {'V10': 'wait_recovery_v10_eval', 'V11': 'economical_recovery_v11_eval', 'V12': 'soft_recovery_v12_eval'}
data = {k: json.loads((ROOT / 'output' / v / 'seed_comparison.json').read_text(encoding='utf-8')) for k, v in versions.items()}
fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout='constrained')
metrics = [('All three recoveries (%)', lambda d: d['all_three_recoveries'] / d['rollouts'] * 100), ('Command travel (deg / 30 s)', lambda d: d['means']['mean_travel_deg']), ('Sampled joint travel (deg / 30 s)', lambda d: d['means']['mean_measured_travel_20hz_deg']), ('Target-memory hold (%)', lambda d: d['means']['network_hold_fraction'] * 100)]
for ax, (title, fn) in zip(axes.flat, metrics):
    for j, (name, ds) in enumerate(data.items()):
        vals = [fn(next((d for d in ds if d['profile'] == p))) for p in ['nominal', 'stress']]
        bars = ax.bar(np.arange(2) + (j - 1) * 0.24, vals, 0.24, label=name, color=['#789aaa', '#d6ad6c', '#326782'][j])
        ax.bar_label(bars, fmt='%.1f', fontsize=9, padding=2)
    ax.set_xticks([0, 1], ['Nominal', 'Stress'])
    ax.set_title(title)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.grid(axis='y', alpha=0.2)
axes[0, 0].legend(ncol=3, fontsize=9, loc='upper center')
save(fig, '05_sim.png')
rows = [json.loads(x) for x in (ROOT / 'logs/real/so101_neural/live_20261216_191727.jsonl').read_text(encoding='utf-8').splitlines()]
inf = [r for r in rows if r['event'] == 'inference']
tail = [r for r in rows if r['event'] == 'post_observation' and r['valid_ball']]
origin = inf[0]['result']['t_s']
t = np.array([r['result']['t_s'] - origin for r in inf])
o = np.array([r['result']['observation'][-14:] for r in inf])
xy = o[:, :2] * 1000
speed = np.linalg.norm(o[:, 2:4], axis=1) * 1000
mat = np.array(json.loads((ROOT / 'docs/so101_ab/local_mapping_20261216.json').read_text(encoding='utf-8'))['rectified_camera_mm_to_tray_m'])
tail = list({r['camera_frame_s']: r for r in tail}.values())
tt = np.array([r['camera_frame_s'] - origin for r in tail])
tx = np.array([mat @ r['camera_xy_mm'] * 1000 for r in tail])
hold = np.array([not r['result']['update_target'] for r in inf])
fig, axes = plt.subplots(3, 1, figsize=(10, 6.3), sharex=True, layout='constrained')
axes[0].plot(t, np.linalg.norm(xy, axis=1), label='Closed loop')
axes[0].plot(tt, np.linalg.norm(tx, axis=1), color='#238463', label='Read-only tail')
axes[0].axhline(30, ls=':', c='gray')
axes[0].set_ylabel('Center distance (mm)')
axes[0].legend(ncol=2)
axes[1].plot(t, speed, c='#8551a2')
axes[1].axhline(40, ls=':', c='gray')
axes[1].set_ylabel('Speed (mm/s)')
axes[2].step(t, hold.astype(int), where='post', c='#c38336')
axes[2].set_ylabel('Target memory')
axes[2].set_yticks([0, 1], ['Update', 'Hold'])
axes[2].set_xlabel('Time from first control sample (s)')
for a in axes:
    a.axvline(30, c='black', ls='--')
    a.axvspan(30, 45, color='#238463', alpha=0.07)
    a.grid(alpha=0.18)
save(fig, '06_real_time.png')
fig, ax = plt.subplots(1, 2, figsize=(10, 4.8), layout='constrained')
for a, points, title, color in zip(ax, [xy, tx], ['30 s closed-loop trajectory', '15 s read-only trajectory'], ['#326782', '#238463']):
    a.plot(points[:, 0], points[:, 1], c=color, lw=1, alpha=0.8)
    a.scatter(*points[0], marker='o', s=50, label='Start', c='#d58b35')
    a.scatter(*points[-1], marker='X', s=65, label='End', c='#b44242')
    a.add_patch(plt.Circle((0, 0), 30, fill=False, ls=':', color='gray'))
    a.scatter(0, 0, c='black', marker='+')
    a.set(xlim=(-90, 90), ylim=(-90, 90), xlabel='Tray x (mm)', ylabel='Tray y (mm)', title=title)
    a.set_aspect('equal')
    a.grid(alpha=0.15)
    a.legend(fontsize=9)
save(fig, '07_real_xy.png')
batch = json.loads((ROOT / 'output/v12_real_20261216/batch.json').read_text(encoding='utf-8'))
batch = [b for b in batch if b['complete']]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
x = np.arange(len(batch))
labels = [b['file'][14:20] for b in batch]
axes[0].bar(x - 0.18, [sum(b['command_travel_deg']) for b in batch], 0.36, label='Command', color='#326782')
axes[0].bar(x + 0.18, [sum(b['encoder_travel_sampled_deg']) for b in batch], 0.36, label='Encoder', color='#d6ad6c')
axes[0].set_ylabel('Total wrist travel (deg)')
axes[0].legend()
axes[1].bar(x, [b['tail']['end_radius_mm'] for b in batch], color='#238463')
axes[1].axhline(30, ls=':', c='gray')
axes[1].set_ylabel('Final tail radius (mm)')
for a in axes:
    a.set_xticks(x, labels, rotation=25)
    a.set_xlabel('Trial start time (hhmmss)')
    a.grid(axis='y', alpha=0.2)
save(fig, '08_batch.png')
print('8 figures generated', OUT)