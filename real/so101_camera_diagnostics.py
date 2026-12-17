"""Offline camera telemetry aggregation for the policy GUI."""
from collections import deque
import queue
import time

class CameraDiagnostics:
    def __init__(self):
        self.queue = queue.SimpleQueue()
        self.latest = None
        self.published = deque(maxlen=128)

    def drain(self, record, start):
        # Snapshot the backlog; camera production cannot extend this control tick.
        for _ in range(self.queue.qsize()):
            try:
                row = self.queue.get_nowait()
            except queue.Empty:
                break
            self.latest = row
            if row['stage'] == 'publish' and row['status'] == 'completed':
                self.published.append(row)
            record(**dict(row, t_s=row['monotonic_s']-start))

    def describe(self, frame_s, now=None):
        now = time.monotonic() if now is None else now
        last = self.latest or {}
        stage_names = {'initialization':'初始化','open':'打开相机','warmup':'启动预热',
            'acquisition':'采集图像','raw_display':'原图显示','markers':'识别标记',
            'homography':'计算托盘位置','warp':'校正图像','ball':'识别球',
            'display':'显示画面','publish':'提交有效帧'}
        matched = next((p for p in reversed(self.published) if p.get('capture_started_s') == frame_s), {})
        details = dict(last_stage=last.get('stage'), last_status=last.get('status'),
            last_stage_event_age_ms=None if not last else max(0,1000*(now-last['monotonic_s'])),
            frame_age_ms=None if frame_s is None else max(0,1000*(now-frame_s)),
            acquisition_ms=matched.get('acquisition_ms'), processing_ms=matched.get('processing_ms'),
            since_publish_ms=None if not matched else max(0,1000*(now-matched['monotonic_s'])),
            seen_ids=last.get('seen_ids'), missing_ids=last.get('missing_ids'))
        # A new capture has no marker result yet; retain explicitly labelled last result.
        if details['seen_ids'] is None and self.published:
            details['seen_ids'] = self.published[-1].get('seen_ids')
            details['missing_ids'] = self.published[-1].get('missing_ids')
        def ms(value): return '未记录' if value is None else f'{value:.0f} ms'
        name=stage_names.get(last.get('stage'),'尚无阶段记录')
        state={'started':'开始后尚未完成','completed':'已完成','error':'报错'}.get(last.get('status'),'')
        text=(f"最后阶段：{name}{state}，距该记录 {ms(details['last_stage_event_age_ms'])}；"
              f"最后标记结果：已识别 {details['seen_ids']}，缺失 {details['missing_ids']}；"
              f"当前使用帧：采集 {ms(details['acquisition_ms'])}，处理 {ms(details['processing_ms'])}，"
              f"发布后等待/控制耗时 {ms(details['since_publish_ms'])}。未据此判定相机断开。")
        return details, text
