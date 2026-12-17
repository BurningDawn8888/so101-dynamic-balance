"""GUI run integration with fake camera, fake bus and fake model only."""
import sys, json, hashlib, tempfile, threading, queue, time, unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'real'))
import so101_neural_policy_gui as gui

class CameraIntegration(unittest.TestCase):
 def test_stale_frame_records_stages_and_stops_before_write(self):
  q=dict.fromkeys(gui.ARM,0.)
  class Bus:
   def sync_read(self,*args,**kwargs): return dict(q)
   def sync_write(self,*args,**kwargs): raise AssertionError('No motor writes allowed')
  def fake_camera(stop,publish,diagnostics=None):
   now=time.monotonic(); ft=now-.25
   diagnostics(dict(event='camera_diagnostic',stage='publish',status='completed',monotonic_s=now-.20,sequence=1,capture_started_s=ft,acquisition_ms=20.,processing_ms=30.,seen_ids=[0,1,2,3],missing_ids=[]))
   diagnostics(dict(event='camera_diagnostic',stage='acquisition',status='started',monotonic_s=now-.19,sequence=2,capture_started_s=now-.19))
   publish((ft,0.,0.,4))
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp); folder=root/'docs/so101_ab'; folder.mkdir(parents=True)
   (folder/'local_mapping_20261216.json').write_text(json.dumps({'increment_sign':dict.fromkeys(gui.WRISTS,1),'source_hashes':{}}))
   checkpoint=root/'fake.pt'; checkpoint.write_bytes(b'offline')
   app=gui.App.__new__(gui.App)
   app.stop=threading.Event(); app.events=queue.Queue(); app.base=q; app.measured=q
   with patch.multiple(gui,ROOT=root,LOG_DIR=root/'logs',CHECKPOINT=checkpoint,HASH=hashlib.sha256(b'offline').hexdigest(),actor_from_checkpoint=lambda p:None,Shadow=lambda *a:SimpleNamespace(feed=lambda *a:None)),patch.object(gui.wrist,'camera',fake_camera):
    with self.assertRaisesRegex(ValueError,'150 ms') as caught: app.run(Bus(),'live')
   self.assertIn('采集图像开始后尚未完成',str(caught.exception))
   rows=[json.loads(line) for line in next((root/'logs').glob('*.jsonl')).read_text(encoding='utf-8').splitlines()]
   self.assertEqual(sum(r['event']=='camera_diagnostic' for r in rows),2)
   timeout=next(r for r in rows if r['event']=='camera_timeout')
   self.assertEqual(timeout['acquisition_ms'],20.)
   self.assertEqual(timeout['processing_ms'],30.)
   self.assertEqual(timeout['missing_ids'],[])
   self.assertGreater(timeout['since_publish_ms'],150.)
   self.assertEqual(rows[-1]['event'],'fault')
   self.assertFalse(any(r['event']=='send_attempt' for r in rows))

if __name__=='__main__': unittest.main()
