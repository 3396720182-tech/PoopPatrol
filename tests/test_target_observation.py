import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from target_observation import locate_yellow
class TargetTests(unittest.TestCase):
 def image(self,rects):
  data=bytearray([240,240,240]*32*18)
  for x0,y0,x1,y1 in rects:
   for y in range(y0,y1):
    for x in range(x0,x1):data[(y*32+x)*3:(y*32+x)*3+3]=bytes([240,210,20])
  return bytes(data)
 def test_real_roi_selection_excludes_yellow_arm(self):
  r=locate_yellow(self.image([(22,1,26,7),(5,12,10,17)]),32,18,(0,.6,.55,1),min_area=4)
  self.assertEqual(r['bbox_px'],[5,12,10,17]);self.assertEqual(r['status'],'visible')
 def test_partial_target_has_no_full_target_center(self):
  r=locate_yellow(self.image([(12,0,18,3)]),32,18,(0,0,1,1),min_area=4)
  self.assertEqual(r['status'],'clipped');self.assertIsNone(r['target_center_px'])
 def test_no_yellow_returns_not_found(self):
  self.assertEqual(locate_yellow(self.image([]),32,18,(0,0,1,1),min_area=4)['status'],'not_found')
 def test_two_objects_are_ambiguous(self):
  r=locate_yellow(self.image([(2,3,7,8),(20,10,25,15)]),32,18,(0,0,1,1),min_area=4)
  self.assertEqual(r['status'],'ambiguous');self.assertIsNone(r['target_center_px'])
 def test_wrong_byte_count_rejected(self):
  with self.assertRaises(ValueError):locate_yellow(b'bad',32,18,(0,0,1,1))
if __name__=='__main__':unittest.main()
