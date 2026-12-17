from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
P=Path(__file__).parent/'figures'
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':12})
def save(fig,name):
    fig.savefig(P/name,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
for ax,name,old,new in zip(axes,['J4：两轮均改善','J5：两轮均退化'],[[.156,.150],[.155,.144]],[[.100,.126],[.165,.159]]):
    x=np.arange(2)
    for off,val,label,color in [(-.18,old,'原响应','#789aaa'),(.18,new,'新候选','#d6ad6c')]:
        bars=ax.bar(x+off,val,.36,label=label,color=color);ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=11)
    ax.set_xticks(x,['15:43:48','15:48:52']);ax.set_ylim(0,.205);ax.set_ylabel('关节角 RMSE（°）');ax.set_title(name);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=10)
save(fig,'14_response_selection.png')
fig,axes=plt.subplots(2,1,figsize=(10,4.2),layout='constrained')
ax=axes[0]
for start,end,label,col in [(0,8,'初始运动恢复','#d9e7ef'),(8,18,'第一次扰动后恢复','#bdd3e1'),(18,30,'第二次扰动后恢复','#99b9cd')]:
    ax.broken_barh([(start,end-start)],(.25,.45),facecolors=col);ax.text((start+end)/2,.47,label,ha='center',va='center')
for t in [8,18]:ax.axvline(t,color='#ba623a',ls='--');ax.text(t,.82,'扰动',ha='center',color='#ba623a')
ax.set_title('仿真评估：三个窗口分别满足距离、速度及持续时间条件',loc='left')
ax.set_xlim(0,45);ax.set_ylim(0,1);ax.set_yticks([]);ax.set_xticks([0,8,18,30,45]);ax.set_xlabel('时间（秒）')
ax=axes[1]
for start,dur,label,col in [(0,30,'策略闭环控制：推理、目标写入、记录','#bdd3e1'),(30,15,'只读：保持末目标、记录','#e7d9ba')]:
    ax.broken_barh([(start,dur)],(.25,.45),facecolors=col);ax.text(start+dur/2,.47,label,ha='center',va='center',fontsize=11)
ax.axvline(30,color='#ba623a',ls='--');ax.set_title('实机运行：末段停止策略和写入，不自动回位',loc='left');ax.set_xlim(0,45);ax.set_ylim(0,1);ax.set_yticks([]);ax.set_xticks([0,8,18,30,45]);ax.set_xlabel('时间（秒）')
save(fig,'15_protocol.png')
fig,ax=plt.subplots(figsize=(10,4.1));ax.axis('off')
labels=[('网络层','更新门关闭','记忆目标不变'),('发送层','软限速继续执行','发送目标可能变化'),('电机层','存在迟滞与延迟','关节可能继续运动'),('滚球层','惯性、摩擦与倾斜','球可能继续移动')]
for i,(title,action,meaning) in enumerate(labels):
    x=.115+i*.255
    ax.text(x,.80,title,ha='center',fontsize=15,color='#326782')
    ax.text(x,.55,action,ha='center',bbox=dict(boxstyle='round,pad=.55',fc='#e6eef3',ec='#6e91a6'))
    ax.text(x,.31,meaning,ha='center',fontsize=12)
    if i<3:ax.annotate('',xy=(x+.175,.55),xytext=(x+.08,.55),arrowprops=dict(arrowstyle='->',color='#326782',lw=1.5))
ax.text(.5,.06,'只读尾段：停止网络推理和目标写入；保持扭矩；继续观察球与编码器',ha='center',fontsize=12)
ax.set_xlim(-.02,1);ax.set_ylim(0,1)
save(fig,'16_wait_layers.png')
