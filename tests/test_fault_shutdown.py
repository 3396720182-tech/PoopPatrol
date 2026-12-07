import unittest
from test_hold_guards import m
import time

class Bus:
 def __init__(self): self.sent=[]; self.fail=None
 def tx(self,cid,data):
  self.sent.append((cid,data))
  return self.fail != len(self.sent)
 def rx_all(self): return []

class FaultShutdown(unittest.TestCase):
 def fixture(self):
  b=Bus(); j={n:m.Joint(n,s) for n,s in m.SPEC.items()}
  for x in j.values():
   x.last_rx=time.time(); x.pmax=12.5; x.vmax_dev=10; x.tmax=28; x.err=1; x.lo=-1; x.hi=1
  c=m.Ctl(b,j,0); c.enabled=True; c.t_en=time.time()
  return b,j,c
 def assert_shutdown(self,b,c):
  self.assertFalse(c.enabled)
  self.assertEqual(b.sent[-4:],[(i,m.CMD_DISABLE) for i in (1,2,3,7)])
 def test_stale_feedback_sends_only_disable(self):
  b,j,c=self.fixture();j['J2'].last_rx=0;c.step(.004)
  self.assert_shutdown(b,c);self.assertEqual(len(b.sent),4)
 def test_failed_control_send_stops_batch(self):
  b,j,c=self.fixture();b.fail=1;c.step(.004)
  self.assert_shutdown(b,c);self.assertEqual(len(b.sent),5)
 def test_unexpected_disabled_joint_stops(self):
  b,j,c=self.fixture();j['J3'].err=0;c.step(.004)
  self.assert_shutdown(b,c);self.assertEqual(len(b.sent),4)
 def test_failed_enable_rolls_back_all(self):
  b,j,c=self.fixture();c.enabled=False
  for x in j.values(): x.err=0
  c.refresh=lambda:None;b.fail=2
  self.assertFalse(c.enable());self.assert_shutdown(b,c)
 def test_missing_enable_confirmation_rolls_back(self):
  b,j,c=self.fixture();c.enabled=False
  for x in j.values(): x.err=0
  c.refresh=lambda:None
  self.assertFalse(c.enable());self.assert_shutdown(b,c)
 def test_confirmed_enable_succeeds(self):
  b,j,c=self.fixture();c.enabled=False
  for x in j.values():x.err=0
  c.refresh=lambda:None
  def poll():
   for x in j.values():x.err=1;x.last_rx=time.time()
  c.poll=poll
  self.assertTrue(c.enable());self.assertTrue(c.enabled)
  self.assertEqual([x for x in b.sent if x[1]==m.CMD_ENABLE],[(i,m.CMD_ENABLE) for i in (1,2,3,7)])
  # each enable is immediately followed by a hold frame to the same motor
  for k in range(0,8,2):
   self.assertEqual(b.sent[k][1],m.CMD_ENABLE);self.assertEqual(b.sent[k+1][0],b.sent[k][0]);self.assertNotEqual(b.sent[k+1][1],m.CMD_DISABLE)
 def test_feedback_arriving_during_enable_sends_is_accepted(self):
  b,j,c=self.fixture();c.enabled=False
  for x in j.values():x.err=0
  c.refresh=lambda:None
  orig=b.tx
  def tx(cid,data):
   r=orig(cid,data)
   if data==m.CMD_ENABLE: j[{1:'J1',2:'J2',3:'J3',7:'J7'}[cid]].err=1; j[{1:'J1',2:'J2',3:'J3',7:'J7'}[cid]].last_rx=time.time()
   return r
  b.tx=tx; c.poll=lambda:None
  self.assertTrue(c.enable())
 def test_hold_frame_failure_rolls_back(self):
  b,j,c=self.fixture();c.enabled=False
  for x in j.values():x.err=0
  c.refresh=lambda:None;b.fail=2
  self.assertFalse(c.enable());self.assert_shutdown(b,c)
 def test_timed_hold_stops_on_fault(self):
  b,j,c=self.fixture();c.enabled=False
  for x in j.values():x.err=0
  c.refresh=lambda:None
  def poll():
   for x in j.values():x.err=1;x.last_rx=time.time()
  c.poll=poll
  orig=c.enable
  def en():
   ok=orig(); c.fault='J2 反馈超时'; c.enabled=False; return ok
  c.enable=en
  s=m.timed_hold(c,5.0)
  self.assertTrue(s['enabled']);self.assertLess(s['held_s'],1.0);self.assertIn('超时',s['fault'])
  self.assertEqual(set(s['joints']),{'J1','J2','J3','J7'})
 def test_stdin_eof_quits(self):
  import io,sys,types
  b,j,c=self.fixture()
  r,w=__import__('os').pipe();__import__('os').close(w)
  old=sys.stdin;sys.stdin=__import__('os').fdopen(r)
  fake=types.SimpleNamespace(tcgetattr=lambda fd:None,tcsetattr=lambda *a:None,TCSADRAIN=0)
  sys.modules['termios']=fake;sys.modules['tty']=types.SimpleNamespace(setcbreak=lambda fd:None)
  try:
   m.read_keys(c)
  finally:
   sys.stdin=old;del sys.modules['termios'];del sys.modules['tty']
  self.assertFalse(c.run);self.assertIn('输入流关闭',c.fault)
 def test_disable_failure_is_reported(self):
  b,j,c=self.fixture();b.fail=1
  self.assertFalse(c.disable());self.assertIn('失能',c.fault)

if __name__=='__main__':unittest.main()
