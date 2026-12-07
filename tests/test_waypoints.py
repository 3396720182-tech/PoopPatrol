import math, time, threading, unittest
from test_hold_guards import m
from test_fault_shutdown import Bus

START = {"J1": 0.43, "J2": 274.77, "J3": 0.25, "J7": -69.36}

class Plan(unittest.TestCase):
    def test_rel_and_return(self):
        s = m.plan_waypoints({"points": [{"J1": 5, "rel": True}, {"J1": -5, "rel": True}]}, START, 15)
        self.assertAlmostEqual(s[0]["to"]["J1"], 5.43); self.assertAlmostEqual(s[1]["to"]["J1"], 0.43)
        self.assertGreaterEqual(s[0]["t"], 1.5 * 5 / 20)
    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            m.plan_waypoints({"points": [{"J2": 300}, {"J2": 274.77}]}, START, 15)
    def test_must_return_to_start(self):
        with self.assertRaises(ValueError):
            m.plan_waypoints({"points": [{"J3": 10}]}, START, 15)
        m.plan_waypoints({"points": [{"J3": 10}]}, START, 15, allow_end_elsewhere=True)
    def test_unknown_joint_rejected(self):
        with self.assertRaises(ValueError):
            m.plan_waypoints({"points": [{"J4": 1}]}, START, 15)
    def test_speed_cap(self):
        with self.assertRaises(ValueError):
            m.plan_waypoints({"max_dps": 90, "points": []}, START, 15)

class Limits(unittest.TestCase):
    def test_j3_below_hard_stop_rejected(self):
        with self.assertRaises(ValueError):
            m.plan_waypoints({"points": [{"J3": -8, "rel": True}, {"J3": 8, "rel": True}]}, START, 15)
    def test_return_to_start_on_hard_stop_allowed(self):
        st = dict(START, J3=-0.09835622484507116)
        m.plan_waypoints({"points": [{"J3": 15, "rel": True}, {"J3": -15, "rel": True}]}, st, 20)
        with self.assertRaises(ValueError):
            m.plan_waypoints({"points": [{"J3": -3, "rel": True}, {"J3": 3, "rel": True}]}, st, 20)
    def fixture(self):
        b = Bus(); j = {n: m.Joint(n, s) for n, s in m.SPEC.items()}
        for x in j.values():
            x.pmax = 12.5; x.vmax_dev = 10; x.tmax = 28; x.err = 1; x.last_rx = time.time(); x.lo = -2; x.hi = 2
        c = m.Ctl(b, j, 15); c.enabled = True; c.external = True; c.t_en = time.time() - 10
        return j, c
    def test_wrapped_torque_near_tmax_faults(self):
        j, c = self.fixture(); j["J3"].tau = 24.77   # 实测溢出绕回值
        for _ in range(80):
            for x in j.values(): x.last_rx = time.time()
            c.step(0.004)
            if not c.enabled: break
        self.assertFalse(c.enabled); self.assertIn("J3 力矩", c.fault)
    def test_stall_tracking_error_faults(self):
        j, c = self.fixture(); j["J3"].cmd = math.radians(-7); j["J3"].q = math.radians(-0.65)
        for _ in range(100):
            for x in j.values(): x.last_rx = time.time()
            c.step(0.004)
            if not c.enabled: break
        self.assertFalse(c.enabled); self.assertIn("跟踪误差", c.fault)

class Run(unittest.TestCase):
    def test_tracks_and_finishes(self):
        b = Bus(); j = {n: m.Joint(n, s) for n, s in m.SPEC.items()}
        for x in j.values():
            x.pmax = 12.5; x.vmax_dev = 10; x.tmax = 28; x.err = 1; x.last_rx = time.time()
            x.q = math.radians(START[x.name]); x.lo = x.q - 1; x.hi = x.q + 1
        c = m.Ctl(b, j, 15); c.enabled = True
        segs = m.plan_waypoints({"points": [{"J1": 3, "rel": True, "t": 0.2, "hold": 0},
                                            {"J1": -3, "rel": True, "t": 0.2, "hold": 0}]}, START, 15)
        s = m.run_waypoints(c, segs)
        self.assertEqual(s["segments_done"], 2); self.assertEqual(s["fault"], "")
        self.assertAlmostEqual(math.degrees(j["J1"].cmd), 0.43, places=3)
        self.assertTrue(c.external)
    def test_fault_stops(self):
        b = Bus(); j = {n: m.Joint(n, s) for n, s in m.SPEC.items()}
        for x in j.values():
            x.pmax = 12.5; x.vmax_dev = 10; x.tmax = 28; x.err = 1; x.q = math.radians(START[x.name])
        c = m.Ctl(b, j, 15); c.enabled = False; c.fault = "J2 反馈超时"
        segs = m.plan_waypoints({"points": [{"J1": 3, "rel": True}, {"J1": -3, "rel": True}]}, START, 15)
        s = m.run_waypoints(c, segs)
        self.assertEqual(s["segments_done"], 0); self.assertIn("超时", s["fault"])
    def test_external_step_sends_given_cmd_and_j7_no_tracking_fault(self):
        b = Bus(); j = {n: m.Joint(n, s) for n, s in m.SPEC.items()}
        for x in j.values():
            x.pmax = 12.5; x.vmax_dev = 10; x.tmax = 28; x.err = 1; x.last_rx = time.time(); x.lo = -2; x.hi = 2
        c = m.Ctl(b, j, 15); c.enabled = True; c.external = True; c.t_en = time.time() - 10
        j["J7"].cmd = 0.5   # 夹爪指令比实际多 28°, 不应判跟踪故障
        for _ in range(100):
            for x in j.values(): x.last_rx = time.time()
            c.step(0.004)
        self.assertEqual(c.fault, ""); self.assertTrue(c.enabled)

if __name__ == "__main__":
    unittest.main()
