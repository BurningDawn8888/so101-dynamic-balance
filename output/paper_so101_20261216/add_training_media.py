from pathlib import Path
import json,re,hashlib,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).parent;ROOT=OUT.parents[1]
F=OUT/'figures';font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc');plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':11})
run=ROOT/'logs/rsl_rl/so101_soft_recovery_v12/2026-12-16_18-10-06_soft_slew_physical_effort'
a=EventAccumulator(str(run));a.Reload()
fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
metrics=[('Train/mean_reward','平均回合奖励'),('Loss/value','价值函数损失'),('Episode_Reward/physical_effort','实际关节运动奖励项（负代价）'),('Episode_Termination/ball_lost','训练掉球终止比例')]
saved={}
for ax,(tag,title) in zip(axes.flat,metrics):
    vals=a.Scalars(tag);x=np.array([v.step for v in vals]);y=np.array([v.value for v in vals]);saved[tag]=[{'step':int(v.step),'value':v.value} for v in vals]
    ax.plot(x,y,color='#326782',lw=.9);ax.set_title(title);ax.set_xlabel('PPO 更新编号');ax.grid(alpha=.2)
fig.savefig(F/'09_training_history.png',dpi=180,bbox_inches='tight');plt.close(fig)
(OUT/'media/training_scalars.json').write_text(json.dumps(saved,indent=2),encoding='utf-8')
log=(ROOT/'output/seven_run_response_20261216/train_v12.console.txt').read_text(encoding='utf-8')
log=re.sub(r'\x1b\[[0-9;]*m','',log)
matches=list(re.finditer(r'Learning iteration\s+399/400',log));start=matches[-1].start() if matches else log.rfind('Run name:')
excerpt=log[start:log.index('Training time:',start)+len('Training time: 747.72 seconds')]
lines=[l.strip() for l in excerpt.splitlines() if l.strip() and not set(l.strip())<={'-','#'}]
selected=[l for l in lines if any(t in l for t in ['Learning iteration','Total steps','Mean reward:','Mean episode length:','physical_effort:','ball_lost:','Training time:','Run name:'])]
im=Image.new('RGB',(1500,430),'#f5f7f8');d=ImageDraw.Draw(im);cf=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',27);mf=ImageFont.truetype('C:/Windows/Fonts/consola.ttf',25)
d.text((30,20),'V12 原始训练控制台摘录（归档文本重排，非当时屏幕录像）',font=cf,fill='#193b50')
for j,l in enumerate(selected):d.text((30,75+j*34),l,font=mf,fill='#222222')
im.save(F/'10_training_log.png')

def make_profile(profile,index):
    folder=OUT/'media'/profile;manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'));frames=manifest['frames'];label='名义条件' if profile=='nominal' else '压力条件'
    annotated=folder/'annotated';annotated.mkdir(exist_ok=True)
    titlefont=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
    for i,f in enumerate(frames):
        im=Image.open(folder/f['file']).convert('RGB');d=ImageDraw.Draw(im);d.rectangle((0,0,1280,75),fill='#edf2f5')
        decision='保持记忆目标' if f['hold'] else '更新目标'
        d.text((18,8),f"V12 {label} | 场景 {f['scene_index']+1}/22 | t={f['time_s']:.2f}s | {decision}",font=titlefont,fill='#18394f')
        radius=np.linalg.norm(f['ball_xy_mm']);d.text((18,40),f"r={radius:.1f} mm   v={f['speed_mm_s']:.1f} mm/s | 已保存评估轨迹重放，非重新训练",font=titlefont,fill='#18394f')
        im.save(annotated/f'frame_{i:04d}.png')
    # Fixed sampling times, including both disturbances; not chosen for visual success.
    wanted=[.05,8.05,9.05,18.05,19.05,29.95];chosen=[min(range(len(frames)),key=lambda i:abs(frames[i]['time_s']-t)) for t in wanted]
    sheet=Image.new('RGB',(1920,1620),'white')
    for j,k in enumerate(chosen):
        im=Image.open(annotated/f'frame_{k:04d}.png').resize((960,540))
        d=ImageDraw.Draw(im);d.rectangle((0,0,960,64),fill='#edf2f5');f=frames[k]
        summary=f"t={f['time_s']:.2f}s    r={np.linalg.norm(f['ball_xy_mm']):.1f}mm    v={f['speed_mm_s']:.1f}mm/s"
        d.text((14,12),summary,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',30),fill='#18394f')
        sheet.paste(im,((j%2)*960,(j//2)*540))
    sheet.save(F/f'{index}_replay_{profile}.png')
    subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate','10','-i',str(annotated/'frame_%04d.png'),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(OUT/f'V12_{profile}_replay_30s.mp4')],check=True)
    return {'profile':profile,'source_sha256':manifest['source_sha256'],'frames':len(frames),'fps':10,'selected_times_s':[frames[k]['time_s'] for k in chosen]}
if __name__=='__main__':
    result=[make_profile('nominal','11'),make_profile('stress','12')]
    (OUT/'media/media_index.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(result)
