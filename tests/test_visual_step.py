import sys,time,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from visual_step import SimulatedArm, StepRunner, demonstration

class StepTests(unittest.TestCase):
 def fixture(self):
  arm=SimulatedArm([0.,270.,0.]);runner=StepRunner(arm)
  p={'status':'proposal_only','joints':['J1','J2','J3'],'start_q_deg':[0.,270.,0.],'delta_deg':[.2,0.,0.],'expires_at':2.,'frame_ids':['g1','w1']}
  return arm,runner,p
 def test_one_step_then_requires_new_images(self):
  arm,r,p=self.fixture();result=r.apply(p)
  self.assertEqual(result['status'],'awaiting_new_images');self.assertFalse(result['executed_on_hardware'])
  self.assertAlmostEqual(arm.q[0],.2)
  with self.assertRaises(ValueError):r.apply(p)
 def test_expired_proposal_never_moves(self):
  arm,r,p=self.fixture();p['expires_at']=-1
  with self.assertRaises(ValueError):r.apply(p)
  self.assertEqual(arm.moves,0)
 def test_changed_pose_never_moves(self):
  arm,r,p=self.fixture();arm.q[0]=1
  with self.assertRaises(ValueError):r.apply(p)
  self.assertEqual(arm.moves,0)
 def test_j7_injection_never_moves(self):
  arm,r,p=self.fixture();p['joints']=['J1','J2','J7']
  with self.assertRaises(ValueError):r.apply(p)
  self.assertEqual(arm.moves,0)
 def test_overlarge_step_never_moves(self):
  arm,r,p=self.fixture();p['delta_deg']=[2.,0.,0.]
  with self.assertRaises(ValueError):r.apply(p)
  self.assertEqual(arm.moves,0)
 def test_feedback_loss_aborts_batch(self):
  arm,r,p=self.fixture();arm.fail_at=3;result=r.apply(p)
  self.assertEqual(result['status'],'aborted');self.assertTrue(arm.stopped)
  self.assertEqual(arm.moves,3)
 def test_no_hardware_backend_is_accepted(self):
  arm,r,p=self.fixture();arm.mode='hardware'
  with self.assertRaises(ValueError):r.apply(p)
  self.assertEqual(arm.moves,0)
 def test_smooth_speed_is_bounded(self):
  arm,r,p=self.fixture();r.apply(p)
  self.assertLessEqual(arm.max_speed_deg_s,.500001)
class ClosedLoopDemoTests(unittest.TestCase):
 def test_multistep_synthetic_loop_converges_without_gripping(self):
  result=demonstration()
  self.assertFalse(result['executed_on_hardware'])
  self.assertLessEqual(max(abs(x) for x in result['final_features_px']),3.)
  self.assertLessEqual(result['max_simulated_speed_deg_s'],.500001)
  self.assertEqual(result['steps'][-1]['status'],'aligned_requires_depth_and_grasp_check')
if __name__=='__main__':unittest.main()
