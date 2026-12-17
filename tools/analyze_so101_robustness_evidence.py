"""Read existing real logs only; empirical timing/tracking proxies, not identification."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/so101_ab'
LINER={'j5_negative_20261215_153323_243760','j5_negative_20261215_153650_250025','j5_negative_20261215_153904_966329'}
def stats(values):
    a=np.asarray(values,dtype=float)
    return None if not len(a) else dict(n=len(a),p50=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max()))
results=[]
for p in sorted((ROOT/'logs/real/so101_wrist_frames').glob('*.jsonl')):
    if not p.name.startswith(('j4_','j5_','live_')): continue
    rows=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
    c=[r for r in rows if r.get('event')=='control'];cam=[r for r in rows if r.get('event')=='camera' and r.get('frame_s') is not None]
    if not c: continue
    joint='wrist_flex' if p.name.startswith('j4') else 'wrist_roll'
    sends=[r for r in c if joint+'.pos' in r.get('sent_deg',{})]
    if not sends: continue
    sent=None;last_change=None;errors=[];paired=[]
    for r in c:
        if joint+'.pos' in r.get('sent_deg',{}):
            new=r['sent_deg'][joint+'.pos']
            if new!=sent: last_change=r['t_s']
            sent=new
        if sent is not None:
            measured=r['measured_deg'][joint];errors.append(measured-sent)
            paired.append((r['t_s'],sent,measured))
    plateau=[];begin=0
    for i in range(1,len(paired)+1):
        if i==len(paired) or abs(paired[i][2]-paired[begin][2])>1e-7:
            block=np.array(paired[begin:i])
            plateau.append({'duration_s':float(block[-1,0]-block[0,0]),'sent_excursion_deg':float(np.ptp(block[:,1]))})
            begin=i
    best=max(plateau,key=lambda x:x['sent_excursion_deg'])
    ct=[r['t_s'] for r in c];ft=sorted(set(r['frame_s'] for r in cam))
    result=dict(file=p.relative_to(ROOT).as_posix(),joint=joint,controls=len(c),sends=len(sends),camera_frames=len(cam),
        surface_group='liner_confirmed' if p.stem in LINER else 'unlabelled_or_other_reference',
        measured_start=rows[0].get('measured_deg'),base=rows[0].get('base_deg'),
        control_interval_ms=stats(np.diff(ct)*1000),frame_interval_ms=stats(np.diff(ft)*1000),
        read_start_to_publish_ms=stats([(r['t_s']-r['frame_s'])*1000 for r in cam]),
        read_start_to_feedback_ms=stats([(r['t_s']-r['frame_s'])*1000 for r in c if r.get('frame_s') is not None]),
        tracking_abs_error_deg=stats(np.abs(errors)),end_feedback_minus_sent_deg=float(errors[-1]),
        final_sent_hold_s=float(c[-1]['t_s']-last_change),largest_unchanged_feedback_target_excursion=best)
    if p.stem in LINER and cam:
        valid=[r for r in cam if r.get('x_mm') is not None]
        start_x=float(np.median([r['x_mm'] for r in valid if r['frame_s']<=valid[0]['frame_s']+1]))
        onset=None
        for a,b in zip(valid,valid[1:]):
            if a['x_mm']<=start_x-5 and b['x_mm']<=start_x-5: onset=a;break
        if onset:
            before=[r for r in c if r['t_s']<=onset['frame_s']]
            if before: result['liner_detected_motion_offset_deg']=float(before[-1]['measured_deg'][joint]-rows[0]['measured_deg'][joint])
    results.append(result)
payload={'method':'ZOH only after first logged sent_deg; clocks software, not exposure; plateau is unchanged encoder proxy.', 'runs':results}
(OUT/'ROBUSTNESS_EVIDENCE_20261216.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
lines=['# 鲁棒性证据与敏感性范围（2026-12-16）','','仅离线读取已有日志；没有新实机测试、GPU运行或姿态修改。完整逐文件数值见 `ROBUSTNESS_EVIDENCE_20261216.json`，生成器 `tools/analyze_so101_robustness_evidence.py`。','',
'## 软件时序与反馈代理','',
'空 `sent_deg` 不表示零指令。只从首次实际发送记录起，以最近已发送值零阶保持。反馈随后读取，因此配对不是硬件同步。相机 `frame_s` 为软件读帧起点，缺少曝光时间戳。以下读帧→发布和读帧→反馈有重叠，不能相加；帧间隔不是相机绝对延迟。','',
'|文件|帧间隔P50/P95 ms|发布耗时P50/P95 ms|反馈年龄P50/P95 ms|目标跟踪绝对误差P50/P95 °|末残差° / 最后目标保持s|','|---|---:|---:|---:|---:|---:|']
def pair(x): return '无' if x is None else f"{x['p50']:.1f}/{x['p95']:.1f}"
for r in results:
    lines.append(f"|{Path(r['file']).stem}|{pair(r['frame_interval_ms'])}|{pair(r['read_start_to_publish_ms'])}|{pair(r['read_start_to_feedback_ms'])}|{pair(r['tracking_abs_error_deg'])}|{r['end_feedback_minus_sent_deg']:+.3f} / {r['final_sent_hold_s']:.3f}|")
lines+=['','## J4/J5：能说明什么','',
'日志中的目标变化而编码器暂时不变、换向后的残差，可作为“有效响应不理想”的证据。JSON保留每段最大未变反馈期间的目标跨度与时长，但这不是硬件死区：量化、负载、采样、静摩擦、软件限速和真实迟滞都可能产生同样现象。最后目标保持通常不足一秒，不能按稳态偏置校准。',
'已有 `README.md` 的旧三次J5等效迟滞拟合最优延迟25 ms，上/下行各0.4°；误差在最优110%内组合覆盖25–75 ms、上行0.3–0.4°、下行0.4°。这是局部等效模型拟合容许集，不是置信区间或纯通信延迟，也没有独立辨识J4。J4只有一次有效正向标定，不能将J5拟合复制成J4实测。',
'`ACTUATOR_IDENTIFIABILITY_20261216.md` 已指出带垫片J5负向末段反馈−发送约−0.35至−0.49°，正向另次为+0.30°，J4正向回程末段+1.58°；这支持方向/历史相关残差的敏感性评估，不确定唯一死区。','',
'## 加垫片前后','',
'可靠标记的三次带垫片J5−为15:33:23、15:36:50、15:39:04（见 `J5_LINER_20261215.md`）。相同起始J5反馈88.396°，检测偏移−1.14、−0.79、−0.79°；检测至过中心线0.609–0.625秒。脚本按连续两帧横向位移≥5mm重算，数值写JSON。',
'原纸板早间数据：10:49相对J5偏移达3.25°仍静止，11:09仅2.20°已越过中心（`README.md`）。与垫片组相比起滚更早的现象成立，但起点、基准、运动历史均有变化，不能单独归因为垫片、更不能把关节偏移转换成库仑滑动摩擦系数。表面材料标签没有逐日志自动记录；未明确标记的试验不强行归组。','',
'## 建议敏感性网格（评估假设，不是已辨识物性）','',
'|维度|建议第一轮|依据及界限|','|---|---|---|',
'|观测总陈旧度|0、50、100、150 ms|覆盖约31/47ms发布与47/78ms反馈软件年龄，加余量；曝光/缓存未知，150ms是压力假设|',
'|采样频率|30、20、10 Hz；另5 Hz旧链路压力对照|当前记录约29Hz；旧记录约5Hz，不应混成现相机常态|',
'|执行器有效目标延迟|0、25、75、150 ms|25–75ms来自旧J5等效拟合；0为理想对照、150为外推压力|',
'|方向相关play宽度|0、0.2、0.4、0.8°|0.3–0.4°仅旧J5局部模型证据，0.8°是压力假设；J4另单列0、0.8、1.6°偏置敏感性而非已测死区|',
'|固定/逐回合偏置|J5 ±0.5°；J4 ±1.6°|取短窗残差量级，不当静态标定真值；避免同一残差同时重复算入play和偏置|',
'|球面物性|现有摩擦参数×0.5/1/2，分别改变静/动摩擦；恢复系数0/.05/.2|纯探索网格，实测无法给可靠摩擦/恢复系数区间；不要把0.79°当坡角换算|',
'|观测噪声/丢帧|暂列待证，不声称实测标准差|球真实静止与检测抖动未解耦，现日志不足辨识噪声或丢帧概率|','',
'先逐项扫参记录回中/末速/掉盘与连续稳定，再组合影响最大的因素；相同8场景只能作对照，不算大样本。后续加入未见起点和初速度。无需为整理以上范围再做整轮J5标定；不能把未辨识范围写成实机部署保证。']
(OUT/'ROBUSTNESS_EVIDENCE_20261216.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Analyzed',len(results),'runs')
for r in results:
    if r['surface_group']=='liner_confirmed':print(Path(r['file']).name,r.get('liner_detected_motion_offset_deg'),r['frame_interval_ms'])
