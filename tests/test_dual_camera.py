import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import dual_camera as d
class CameraTests(unittest.TestCase):
 def test_names_avoid_webcam_after_replug(self):
  s='AVFoundation video devices:\n[x] [0] MacBook Air相机\n[x] [1] Insta360 Ace Pro 2\nAVFoundation audio devices:\n[x] [0] Insta360 Ace Pro 2\n'
  self.assertEqual(d.choose_ace(s),'1')
 def test_missing_ace_is_rejected(self):
  with self.assertRaises(RuntimeError):d.choose_ace('AVFoundation video devices:\n[0] webcam')
 def test_partial_image_is_rejected(self):
  with self.assertRaises(ValueError):d.jpeg_size(b'\xff\xd8incomplete')
 def test_dimensions_are_extracted(self):
  self.assertEqual(d.jpeg_size(bytes.fromhex('ffd8ffc00008080438078000ffd9')),(1920,1080))
if __name__=='__main__':unittest.main()
