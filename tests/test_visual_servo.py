import sys,time,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import visual_servo as v

class VisualServoTests(unittest.TestCase):
 def fixture(self):
  now=time.time();ref=[0.,270.,0.];f=[20.,30.,10.,15.]
  samples=[{'q_deg':ref,'features_px':f}]
  columns=[[10,0,2,0],[0,10,0,2],[0,0,10,10]]
  for k in range(3):
   q=ref.copy();q[k]+=.2
   samples.append({'q_deg':q,'features_px':[f[i]+.2*columns[k][i] for i in range(4)]})
  model=v.fit(samples,now,'fixed-camera-layout')
  obs={'time':now,'layout':'fixed-camera-layout','q_deg':ref,'features_px':f,'views_clear':True,'frame_ids':['g1','w1']}
  return model,obs
 def test_suggests_bounded_step_that_reduces_predicted_error(self):
  m,o=self.fixture();p=v.propose(m,o,now=o['time'])
  self.assertEqual(p['status'],'proposal_only');self.assertLess(p['predicted_error_px'],p['error_px'])
  self.assertLessEqual(sum(x*x for x in p['delta_deg'])**.5,.30000001)
 def test_missing_or_stale_observation_is_rejected(self):
  m,o=self.fixture();o['time']-=10
  with self.assertRaises(ValueError):v.propose(m,o)
 def test_occlusion_is_rejected(self):
  m,o=self.fixture();o['views_clear']=False
  with self.assertRaises(ValueError):v.propose(m,o)
 def test_no_motion_outside_mapping_neighborhood(self):
  m,o=self.fixture();o['q_deg'][0]+=4
  with self.assertRaises(ValueError):v.propose(m,o)
 def test_changed_camera_layout_is_rejected(self):
  m,o=self.fixture();o['layout']='moved-camera'
  with self.assertRaises(ValueError):v.propose(m,o)
 def test_rank_deficient_mapping_is_rejected(self):
  samples=[{'q_deg':[0,0,0],'features_px':[0,0,0,0]}, {'q_deg':[.2,0,0],'features_px':[1,0,0,0]}, {'q_deg':[0,.2,0],'features_px':[0,1,0,0]}, {'q_deg':[0,0,.2],'features_px':[0,0,0,0]}]
  with self.assertRaises(ValueError):v.fit(samples,time.time(),'x')
 def test_nonfinite_input_is_rejected(self):
  m,o=self.fixture();o['features_px'][0]=float('nan')
  with self.assertRaises(ValueError):v.propose(m,o)
 def test_zero_error_does_not_close_gripper(self):
  m,o=self.fixture();o['features_px']=[0,0,0,0]
  p=v.propose(m,o,now=o['time']);self.assertEqual(p['status'],'aligned_requires_depth_and_grasp_check')
  self.assertEqual(p['delta_deg'],[0,0,0]);self.assertNotIn('J7',p)
if __name__=='__main__':unittest.main()
