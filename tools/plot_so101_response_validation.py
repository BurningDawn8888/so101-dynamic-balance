"""Plot actual physics response versus real measurements; offline only."""
import json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'output/mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
nom=json.loads((ROOT/'logs/validation/real_response_physics_nominal.json').read_text())
ideal=json.loads((ROOT/'logs/validation/real_response_physics_ideal.json').read_text())
t=nom['real_time_s'];real=np.array(nom['real_measured_offset_deg'])
fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
for j,ax in enumerate(axes):
    ax.step(t,real[:,j],where='post',color='black',label='Real encoder')
    ax.plot(t,np.array(ideal['actual_at_real_times'])[:,j],color='darkorange',label='Original physical drive')
    ax.plot(t,np.array(nom['actual_at_real_times'])[:,j],color='steelblue',label='Corrected physical drive')
    ax.set(ylabel='Offset (degrees)',title=f"J{j+4}: actual physics RMSE {ideal['actual_rmse_deg'][j]:.3f} -> {nom['actual_rmse_deg'][j]:.3f} degrees")
    ax.grid(alpha=.25);ax.legend()
axes[-1].set_xlabel('Time since first command (s)')
fig.suptitle('Recorded motor commands replayed through physics; accepted pose unchanged')
out=ROOT/'output/real_actuator_fit_20261216/physics_validation.png'
fig.savefig(out,dpi=160);print(out)
