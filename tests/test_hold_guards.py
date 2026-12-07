import importlib.util
from pathlib import Path
import time
import unittest
p=Path(__file__).resolve().parents[1]/'src/touch3_keys.py'
spec=importlib.util.spec_from_file_location('driver',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Bus:
 def __init__(self):self.sent=[]
 def tx(self,*a):self.sent.append(a);return True
class Guards(unittest.TestCase):
 def fixture(self):
  b=Bus();j={n:m.Joint(n,s) for n,s in m.SPEC.items()}
  for x in j.values():x.last_rx=time.time()
  c=m.Ctl(b,j,0);c.refresh=lambda:None
  return b,j,c
 def test_outside_limit_never_enables_any_joint(self):
  b,j,c=self.fixture();c.lims={'J3':(1,2)}
  self.assertFalse(c.enable());self.assertEqual(b.sent,[])
 def test_existing_enabled_or_fault_state_rejected(self):
  for state in [1,8]:
   b,j,c=self.fixture();j['J3'].err=state
   self.assertFalse(c.enable());self.assertEqual(b.sent,[])
 def test_stale_feedback_rejected(self):
  b,j,c=self.fixture();j['J2'].last_rx=0
  self.assertFalse(c.enable());self.assertEqual(b.sent,[])
 def test_hold_only_blocks_jog(self):
  b,j,c=self.fixture();c.enabled=True;c.hold_only=True;c.jog('J2',1)
  self.assertEqual(j['J2'].jog,0);self.assertEqual(b.sent,[])
if __name__=='__main__':unittest.main()
