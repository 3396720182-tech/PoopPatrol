import unittest, time
from test_hold_guards import m
from test_fault_shutdown import Bus


class ExternalInterp(unittest.TestCase):
    """外部(grasp_servo 50 Hz)给定 cmd/cmd_v 时, 驱动 250 Hz 发帧按 cmd_v 插值, 消除台阶; 外推最多 EXTRAP_MAX 秒。"""
    def fixture(self):
        b = Bus(); j = {n: m.Joint(n, s) for n, s in m.SPEC.items()}
        for x in j.values():
            x.last_rx = time.time(); x.pmax = 12.5; x.vmax_dev = 10; x.tmax = 28; x.err = 1; x.lo = -1; x.hi = 1
        c = m.Ctl(b, j, 0); c.enabled = True; c.t_en = time.time(); c.external = True
        sent = {}
        for x in j.values():
            x.frame = (lambda name: (lambda kp, kd, p, v, t: sent.__setitem__(name, p) or b"\0" * 8))(x.name)
        return j, c, sent

    def test_interpolates_between_updates(self):
        j, c, sent = self.fixture()
        j["J1"].cmd, j["J1"].cmd_v, j["J1"].cmd_t = 0.1, 1.0, time.time() - 0.012
        c.step(0.004)
        self.assertAlmostEqual(sent["J1"], 0.112, delta=0.002)
        self.assertEqual(j["J1"].cmd, 0.1)            # 不改写上层的 cmd

    def test_extrapolation_capped_when_caller_stalls(self):
        j, c, sent = self.fixture()
        j["J2"].cmd, j["J2"].cmd_v, j["J2"].cmd_t = 0.2, 1.0, time.time() - 5.0
        c.step(0.004)
        self.assertAlmostEqual(sent["J2"], 0.2 + m.EXTRAP_MAX, places=6)

    def test_no_timestamp_means_no_extrapolation(self):
        j, c, sent = self.fixture()                    # run_waypoints 等旧路径不设 cmd_t
        j["J3"].cmd, j["J3"].cmd_v = 0.3, 1.0
        c.step(0.004)
        self.assertAlmostEqual(sent["J3"], 0.3, places=9)

    def test_interpolated_target_respects_limits(self):
        j, c, sent = self.fixture()
        j["J1"].cmd, j["J1"].cmd_v, j["J1"].cmd_t = 0.995, 1.0, time.time() - 0.02
        c.step(0.004)
        self.assertLessEqual(sent["J1"], 1.0)


class FrictionFeedforward(unittest.TestCase):
    """外部模式按指令速度方向加库仑摩擦前馈 fric*tanh(cmd_v/FRIC_V0): 静止为 0, 方向随指令平滑翻转, 不看实测速度。"""
    def fixture(self):
        b = Bus(); j = {n: m.Joint(n, s) for n, s in m.SPEC.items()}
        for x in j.values():
            x.last_rx = time.time(); x.pmax = 12.5; x.vmax_dev = 10; x.tmax = 28; x.err = 1; x.lo = -1; x.hi = 1
        c = m.Ctl(b, j, 0); c.enabled = True; c.t_en = time.time(); c.external = True
        tff = {}
        for x in j.values():
            x.frame = (lambda name: (lambda kp, kd, p, v, t: tff.__setitem__(name, t) or b"\0" * 8))(x.name)
        return j, c, tff

    def test_zero_at_rest_full_when_moving_sign_follows_command(self):
        j, c, tff = self.fixture()
        j["J2"].cmd_v, j["J3"].cmd_v, j["J1"].cmd_v = 0.0, 0.05, -0.05
        j["J2"].dq = 0.3                                   # 实测速度不参与
        c.step(0.004)
        ti = {n: j[n].ti for n in j}
        self.assertAlmostEqual(tff["J2"], ti["J2"], places=9)
        self.assertAlmostEqual(tff["J3"] - ti["J3"], m.SPEC["J3"]["fric"], delta=0.01)
        self.assertAlmostEqual(tff["J1"] - ti["J1"], -m.SPEC["J1"]["fric"], delta=0.01)
        self.assertNotIn("fric", m.SPEC["J7"])             # 夹爪不加

    def test_smooth_near_zero_velocity(self):
        j, c, tff = self.fixture()
        out = []
        for v in (-0.002, -0.001, 0.0, 0.001, 0.002):
            j["J2"].cmd_v = v; j["J2"].ti = 0.0
            c.step(0.0)
            out.append(tff["J2"])
        steps = [abs(out[i + 1] - out[i]) for i in range(4)]
        self.assertLess(max(steps), 0.2)                   # 0.06°/s 级的指令变化只带来小的力矩变化, 无开关跳变
        self.assertLess(out[0], 0); self.assertGreater(out[-1], 0)
