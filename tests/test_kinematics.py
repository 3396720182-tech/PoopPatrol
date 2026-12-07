import importlib.util, math, unittest
from pathlib import Path
p = Path(__file__).resolve().parents[1] / 'src/kinematics.py'
spec = importlib.util.spec_from_file_location('kin', p); k = importlib.util.module_from_spec(spec); spec.loader.exec_module(k)

class Kin(unittest.TestCase):
    def test_j3_hard_stop_is_urdf_upper_limit(self):
        self.assertAlmostEqual(k.enc_to_q({"J1": 0, "J2": 274.86, "J3": -0.08})["J3"], math.radians(0.08), places=6)
    def test_j2_wraps_into_urdf_range(self):
        self.assertAlmostEqual(math.degrees(k.enc_to_q({"J1": 0, "J2": 274.86, "J3": 0})["J2"]), 85.14, places=2)
        self.assertAlmostEqual(math.degrees(k.enc_to_q({"J1": 0, "J2": 371.45, "J3": 0})["J2"]), -11.45, places=2)
    def test_rest_pose_upper_arm_up_forearm_down(self):
        f = k.fk({"J1": 0.30, "J2": 274.86, "J3": -0.08})
        self.assertGreater(f["upper_elev_deg"], 80); self.assertLess(f["tool_elev_deg"], -80)
    def test_grasp_pose_tip_near_table(self):
        self.assertLess(abs(k.fk({"J1": 11.66, "J2": 232.85, "J3": 38.0})["tip"][2]), 0.03)
    def test_ik_roundtrip_and_same_turn(self):
        ref = {"J1": 11.66, "J2": 232.85, "J3": 38.0}
        e = k.ik(k.fk(ref)["tip"], ref)
        for n in ref: self.assertAlmostEqual(e[n], ref[n], places=6)
    def test_vertical_lift_keeps_xy(self):
        ref = {"J1": 11.66, "J2": 232.85, "J3": 38.0}
        t = k.fk(ref)["tip"]; e = k.ik((t[0], t[1], t[2] + 0.08), ref); t2 = k.fk(e)["tip"]
        self.assertAlmostEqual(t2[0], t[0], places=6); self.assertAlmostEqual(t2[2], t[2] + 0.08, places=6)
    def test_unreachable_and_limits(self):
        with self.assertRaises(ValueError): k.ik((1.0, 0, 0.1), {"J1": 0, "J2": 274.86, "J3": 0})

if __name__ == '__main__': unittest.main()
