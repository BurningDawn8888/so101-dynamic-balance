"""Summarize response identification and frozen reference checks, offline."""
import hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/seven_run_response_20261216'
fit=json.loads((OUT/'fit.json').read_text());curves=json.loads((OUT/'curves.json').read_text())
mapping=json.loads((ROOT/'docs/so101_ab/local_mapping_20261216.json').read_text())
hashes={rel:hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected for rel,expected in mapping['source_hashes'].items()}
assert all(hashes.values()),hashes
report={'frozen_mapping_source_hashes_match':hashes,'physical_replays':{}}
for stamp in ('154348','154852'):
    physical=json.loads((OUT/f'physics_{stamp}.json').read_text())
    report['physical_replays'][stamp]={k:physical[k] for k in ('actual_rmse_deg','buffer_rmse_deg','pose_sha256','no_joint_state_override_after_initialization')}
    c=curves[stamp];fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
    for j,name in enumerate(('wrist_flex','wrist_roll')):
        axes[j].plot(c['t_s'],np.array(c['measured'])[:,j],label='Real encoder')
        axes[j].plot(physical['real_time_s'],np.array(physical['actual_at_real_times'])[:,j],label='Updated physical simulation')
        axes[j].plot(c['t_s'],c[name]['v5'],alpha=.6,label='Previous response filter')
        axes[j].set_ylabel(f'J{j+4} offset (deg)');axes[j].legend();axes[j].grid(alpha=.25)
    axes[-1].set_xlabel('Time from first command (s)');fig.suptitle(f'Held-out trajectory {stamp}: frozen pose, replayed commands')
    fig.savefig(OUT/f'heldout_{stamp}.png',dpi=130);plt.close(fig)
(OUT/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
