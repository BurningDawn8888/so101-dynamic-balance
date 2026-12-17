from pathlib import Path
import json, re, hashlib, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from PIL import Image, ImageDraw, ImageFont
OUT = Path(__file__).parent
ROOT = OUT.parents[1]
F = OUT / 'english/figures'
font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.unicode_minus': False, 'font.size': 11})
run = ROOT / 'logs/rsl_rl/so101_soft_recovery_v12/2026-12-16_18-10-06_soft_slew_physical_effort'
a = EventAccumulator(str(run))
a.Reload()
fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
metrics = [('Train/mean_reward', 'Mean episode reward'), ('Loss/value', 'Value-function loss'), ('Episode_Reward/physical_effort', 'Physical-motion reward term (cost)'), ('Episode_Termination/ball_lost', 'Training ball-loss termination fraction')]
saved = {}
for ax, (tag, title) in zip(axes.flat, metrics):
    vals = a.Scalars(tag)
    x = np.array([v.step for v in vals])
    y = np.array([v.value for v in vals])
    saved[tag] = [{'step': int(v.step), 'value': v.value} for v in vals]
    ax.plot(x, y, color='#326782', lw=0.9)
    ax.set_title(title)
    ax.set_xlabel('PPO update index')
    ax.grid(alpha=0.2)
fig.savefig(F / '09_training_history.png', dpi=180, bbox_inches='tight')
plt.close(fig)
log = (ROOT / 'output/seven_run_response_20261216/train_v12.console.txt').read_text(encoding='utf-8')
log = re.sub('\\x1b\\[[0-9;]*m', '', log)
matches = list(re.finditer('Learning iteration\\s+399/400', log))
start = matches[-1].start() if matches else log.rfind('Run name:')
excerpt = log[start:log.index('Training time:', start) + len('Training time: 747.72 seconds')]
lines = [l.strip() for l in excerpt.splitlines() if l.strip() and (not set(l.strip()) <= {'-', '#'})]
selected = [l for l in lines if any((t in l for t in ['Learning iteration', 'Total steps', 'Mean reward:', 'Mean episode length:', 'physical_effort:', 'ball_lost:', 'Training time:', 'Run name:']))]
im = Image.new('RGB', (1500, 430), '#f5f7f8')
d = ImageDraw.Draw(im)
cf = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 27)
mf = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', 25)
d.text((30, 20), 'V12 training log excerpt (archived text, not a historical screenshot)', font=cf, fill='#193b50')
for j, l in enumerate(selected):
    d.text((30, 75 + j * 34), l, font=mf, fill='#222222')
im.save(F / '10_training_log.png')