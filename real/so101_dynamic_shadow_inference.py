"""Offline / tail inference from GUI telemetry. No robot or camera IO.

Outputs are counterfactual wrist offsets, NEVER motor commands. History is
oldest-first, first observation backfilled, matching Isaac CircularBuffer.
"""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ('wrist_flex', 'wrist_roll')

def actor_from_checkpoint(path, input_dim=48, output_dim=2):
    state = torch.load(path, map_location='cpu', weights_only=False)['actor_state_dict']
    if any('normaliz' in k.lower() for k in state):
        raise ValueError('Normalization requires explicit support')
    ids = sorted(int(k.split('.')[1]) for k in state if k.startswith('mlp.') and k.endswith('.weight'))
    layers = []
    for n, i in enumerate(ids):
        w, b = state[f'mlp.{i}.weight'], state[f'mlp.{i}.bias']
        layer = torch.nn.Linear(w.shape[1], w.shape[0])
        layer.load_state_dict({'weight': w, 'bias': b})
        layers.append(layer)
        if n < len(ids)-1:
            layers.append(torch.nn.ELU())
    if not layers or layers[0].in_features != input_dim or layers[-1].out_features != output_dim:
        raise ValueError(f'Expected {input_dim} inputs and {output_dim} outputs')
    return torch.nn.Sequential(*layers).eval()

class Shadow:
    def __init__(self, actor, mapping):
        self.actor = actor
        self.ref = np.array([mapping['real_reference_deg'][j] for j in JOINTS])
        self.sign = np.array([mapping['increment_sign'][j] for j in JOINTS])
        self.matrix = np.array(mapping['rectified_camera_mm_to_tray_m'])
        self.camera = deque(maxlen=8)
        self.control = deque(maxlen=8)
        self.history = deque(maxlen=4)
        self.offset = np.zeros(2)
        self.last = None
        self.next_tick = None
        if self.matrix.shape != (2, 2) or not np.isfinite(self.matrix).all():
            raise ValueError('Invalid camera mapping')
        if not np.isfinite(self.ref).all() or not np.isin(self.sign, [-1, 1]).all():
            raise ValueError('Invalid joint reference/sign')

    @staticmethod
    def velocity(samples):
        ts = np.array([p[0] for p in samples]); ts -= ts.mean()
        if len(ts) < 2 or np.ptp(ts) < .04:
            raise ValueError('velocity warmup')
        return ts @ np.array([p[1] for p in samples]) / (ts @ ts)

    def reset_inference(self):
        self.history.clear(); self.offset[:] = 0; self.last = None; self.next_tick = None

    def make_observation(self, v, q, dq):
        return np.concatenate((self.camera[-1][1], v, q, dq, self.offset, [0, 1]))

    def advance_action(self, raw, dt):
        self.offset += np.clip(np.clip(raw, -1, 1)*math.radians(5)-self.offset, -math.radians(2)*dt, math.radians(2)*dt)
        return {}

    def feed(self, row):
        t = float(row['t_s'])
        if not math.isfinite(t) or t < 0:
            raise ValueError('Invalid telemetry timestamp')
        if row['event'] == 'camera':
            ft = float(row['frame_s'])
            if not math.isfinite(ft):
                raise ValueError('Invalid camera timestamp')
            xy = self.matrix @ np.array([row['x_mm'], row['y_mm']])
            if row['markers'] >= 3 and np.isfinite(xy).all() and 0 <= t-ft < .25:
                if not self.camera or ft > self.camera[-1][0]:
                    self.camera.append((ft, xy))
            return None
        if row['event'] != 'control':
            return None
        q = np.deg2rad((np.array([row['measured_deg'][j] for j in JOINTS])-self.ref)*self.sign)
        if row.get('sent_deg'):
            raise ValueError('Trace contains motor writes; not read-only capture')
        if not np.isfinite(q).all() or not row.get('status') or any(row['status'].values()):
            raise ValueError('Invalid encoder/status')
        if self.control and t <= self.control[-1][0]:
            raise ValueError('Nonmonotonic control timestamp')
        self.control.append((t, q))
        if self.next_tick is not None and t < self.next_tick:
            return None
        try:
            if not self.camera or not 0 <= t-self.camera[-1][0] <= .25:
                raise ValueError('Missing/stale camera')
            v = self.velocity(self.camera); dq = self.velocity(self.control)
            if self.last is not None and t-self.last > .25:
                raise ValueError('Control gap')
        except ValueError as exc:
            self.reset_inference()
            return dict(event='skipped', t_s=t, reason=str(exc))
        obs = self.make_observation(v, q, dq)
        if not self.history:
            self.history.extend([obs.copy() for _ in range(3)])
        self.history.append(obs)
        flat = np.concatenate(self.history)
        with torch.inference_mode():
            raw = self.actor(torch.tensor(flat, dtype=torch.float32)[None])[0].numpy()
        if not np.isfinite(raw).all():
            raise ValueError('Nonfinite actor output')
        dt = .05 if self.last is None else t-self.last
        tick = t if self.next_tick is None else self.next_tick
        self.next_tick = tick + .05
        while self.next_tick <= t:
            self.next_tick += .05
        self.last = t
        extra=self.advance_action(raw,dt)
        return dict(event='shadow', t_s=t, nominal_tick_s=tick, dt_s=dt, tick_lateness_s=t-tick, camera_age_s=t-self.camera[-1][0], observation=flat.tolist(), raw_action=raw.tolist(), hypothetical_offset_deg=np.rad2deg(self.offset).tolist(), actual_command_deg=row.get('command_deg'), sent_to_motor=False,**extra)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', type=Path)
    p.add_argument('--follow-directory', type=Path, help='Wait for a newly created preview JSONL, then tail it')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--mapping', type=Path, default=ROOT/'docs/so101_ab/local_mapping_20261216.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tail-seconds', type=float, default=0)
    a = p.parse_args()
    if bool(a.trace) == bool(a.follow_directory):
        p.error('Choose trace or follow-directory')
    engine = Shadow(actor_from_checkpoint(a.checkpoint), json.loads(a.mapping.read_text()))
    if a.follow_directory:
        previous = set(a.follow_directory.glob('preview_*.jsonl'))
        deadline = time.monotonic()+120
        print('READY: waiting for new preview trace (no hardware IO)', flush=True)
        while time.monotonic() < deadline:
            new = set(a.follow_directory.glob('preview_*.jsonl'))-previous
            if new:
                a.trace = min(new, key=lambda f: f.stat().st_mtime)
                break
            time.sleep(.05)
        else:
            raise SystemExit('No new preview trace within 120 seconds')
        a.tail_seconds = max(a.tail_seconds, 20)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    end = time.monotonic()+a.tail_seconds
    count = 0
    with a.trace.open(encoding='utf-8') as src, a.output.open('x', encoding='utf-8', buffering=1) as dst:
        calibration = ROOT/'logs/camera/so101_tray_ball_tracker/marker_to_tray.json'
        dst.write(json.dumps(dict(event='metadata', trace=str(a.trace), checkpoint=str(a.checkpoint), checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(), mapping_sha256=hashlib.sha256(a.mapping.read_bytes()).hexdigest(), calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(), no_hardware_io=True, counterfactual_action_history=True))+'\n')
        while True:
            pos = src.tell(); line = src.readline()
            if not line or not line.endswith('\n'):
                src.seek(pos)
                if time.monotonic() >= end: break
                time.sleep(.02); continue
            incoming = json.loads(line)
            if incoming['event'] == 'end':
                break
            inference_start = time.monotonic()
            row = engine.feed(incoming)
            if row:
                row['processing_ms'] = (time.monotonic()-inference_start)*1000
                row['inference_wall_time'] = time.time()
                dst.write(json.dumps(row)+'\n')
                count += row['event'] == 'shadow'
    print(json.dumps(dict(shadow_samples=count, output=str(a.output), sent_to_motor=False)))
    if count == 0:
        raise SystemExit('No valid synchronized inference samples')

if __name__ == '__main__':
    main()
