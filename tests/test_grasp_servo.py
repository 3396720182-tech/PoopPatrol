import importlib.util, math, sys, unittest
from pathlib import Path
src = Path(__file__).resolve().parents[1] / 'src'
spec = importlib.util.spec_from_file_location('gs', src / 'grasp_servo.py'); gs = importlib.util.module_from_spec(spec); spec.loader.exec_module(gs)

class Core(unittest.TestCase):
    def test_jacobian_and_servo_converges_on_linear_model(self):
        Jtrue = [[-0.02, 0.5], [0.003, -4.0]]           # cx/deg, cx/m ; cy/deg, cy/m
        f0 = {"cx": 0.2, "cy": -0.3}
        f1 = {"cx": f0["cx"] + Jtrue[0][0] * 3, "cy": f0["cy"] + Jtrue[1][0] * 3}
        f2 = {"cx": f0["cx"] + Jtrue[0][1] * 0.02, "cy": f0["cy"] + Jtrue[1][1] * 0.02}
        J = gs.estimate_jacobian(f0, f1, f2, 3.0, 0.02)
        for i in range(2):
            for j in range(2): self.assertAlmostEqual(J[i][j], Jtrue[i][j])
        cx, cy, dt = 0.2, -0.3, 0.02
        for _ in range(1500):
            vj1, vr = gs.servo_velocity(J, (cx, cy), 0.8, 6.0, 0.03)
            cx += (Jtrue[0][0] * vj1 + Jtrue[0][1] * vr) * dt
            cy += (Jtrue[1][0] * vj1 + Jtrue[1][1] * vr) * dt
        self.assertLess(math.hypot(cx, cy), 0.01)
    def test_tiny_probe_motion_rejected(self):
        f = {"cx": 0, "cy": 0}
        with self.assertRaises(gs.Abort):
            gs.estimate_jacobian(f, f, {"cx": 0, "cy": 0.1}, 3.0, 0.02)
    def test_collinear_probe_rejected(self):
        with self.assertRaises(gs.Abort):
            gs.estimate_jacobian({"cx": 0, "cy": 0}, {"cx": 0.1, "cy": 0.1}, {"cx": 0.2, "cy": 0.2}, 3.0, 0.02)
    def test_velocity_clamped(self):
        vj1, vr = gs.servo_velocity([[0.001, 0], [0, 0.001]], (0.4, 0.4), 1.0, 6.0, 0.03)
        self.assertEqual(abs(vj1), 6.0); self.assertEqual(abs(vr), 0.03)
    def test_descent_target_interpolates(self):
        ref = {"above": {"cx": 0.0, "cy": -0.2, "area": 0.02}, "grasp": {"cx": 0.1, "cy": 0.2, "area": 0.10}}
        self.assertEqual(gs.descent_target(ref, 0.01)[:2], (0.0, -0.2))
        tx, ty, s = gs.descent_target(ref, 0.06); self.assertAlmostEqual(s, 0.5); self.assertAlmostEqual(ty, 0.0)
        self.assertEqual(gs.descent_target(ref, 0.5)[2], 1.0)
    def test_grip_detector(self):
        d = gs.GripDetector()
        self.assertFalse(d.update(0.2, -60, -59, 0.02))
        hits = [d.update(0.9, -60, -58, 0.02) for _ in range(10)]
        self.assertTrue(hits[-1]); self.assertFalse(hits[0])
        d2 = gs.GripDetector()
        self.assertTrue(any(d2.update(0.1, -61, -50, 0.02) for _ in range(10)))   # 力矩小但位置滞后
    def test_workspace(self):
        w = gs.Workspace(-90, 90)
        w.check(10, 0.19, 0.02); w.check(89, 0.2, 0.1)
        for args in [(95, 0.2, 0.1), (-91, 0.2, 0.1), (0, 0.2, 0.0), (0, 0.05, 0.03), (0, 0.6, 0.1)]:
            with self.assertRaises(gs.Abort): w.check(*args)
        w.check(0, 0.03, 0.072)    # 折叠姿态
    def test_rest_and_start_pose_inside_workspace(self):
        w = gs.Workspace()
        for e in (gs.REST, dict(gs.REST, J3=gs.REST["J3"] + 15), dict(gs.REST, J3=gs.REST["J3"] + 50)):
            t = gs.kin.fk(e)["tip"]; w.check(e["J1"], math.hypot(t[0], t[1]), t[2])

class FixedDrop(unittest.TestCase):
    def test_moves_up_then_across_then_down(self):
        m = gs.drop_moves((10.0, 0.30, 0.10), (-40.0, 0.35, 0.15), 0.08)
        self.assertEqual([x[3] for x in m], ["up-safe", "to-drop-above", "down-to-drop"])
        self.assertAlmostEqual(m[0][2], 0.13)
        self.assertEqual(m[1][2], 0.0)
        self.assertAlmostEqual(m[1][0], -50.0); self.assertAlmostEqual(m[1][1], 0.05)
        self.assertAlmostEqual(m[2][2], -0.08)
        end = 0.10 + sum(x[2] for x in m); self.assertAlmostEqual(end, 0.15)

    def test_never_descends_before_reaching_above(self):
        m = gs.drop_moves((0.0, 0.3, 0.40), (30.0, 0.3, 0.15), 0.08)
        self.assertEqual(m[0][2], 0.0)          # 已高于安全高度: 不下降
        self.assertAlmostEqual(m[2][2], -0.25)  # 到正上方后才下降

    def test_check_drop_pose(self):
        ws = gs.Workspace()
        e = gs.kin.ik((0.30, 0.0, 0.15), {"J1": 0, "J2": 274.86, "J3": 0.3})
        j1, r, z = gs.check_drop_pose({"enc": e}, ws, 0.08)
        self.assertAlmostEqual(r, 0.30, 3); self.assertAlmostEqual(z, 0.15, 3)
        low = gs.kin.ik((0.30, 0.0, 0.01), {"J1": 0, "J2": 274.86, "J3": 0.3})
        with self.assertRaises(ValueError):
            gs.check_drop_pose({"enc": low}, ws, 0.08)
        with self.assertRaises(ValueError):        # 折叠位不能当投放位
            gs.check_drop_pose({"enc": dict(gs.REST)}, ws, 0.08)
        side = gs.kin.ik((0.0, -0.30, 0.15), {"J1": 0, "J2": 274.86, "J3": 0.3})
        with self.assertRaises(ValueError):        # J1=-90 在窗口边; 再偏就拒绝
            gs.check_drop_pose({"enc": dict(side, J1=-100.0)}, ws, 0.08)


class TransportPath(unittest.TestCase):
    """运送三段(升/平移/降)合成一条圆角连续曲线: 中间不停, 末段竖直, 起止 0 速。"""
    CUR, DROP, HOVER, D = (-95.0, 0.30, -0.10), (-2.546, 0.1728, 0.0823), 0.08, 0.03

    def _path(self, cur=None, drop=None):
        return gs.transport_path(cur or self.CUR, drop or self.DROP, self.HOVER, d_blend=self.D, dt=0.02)

    @staticmethod
    def _w(p, k):
        return (math.radians(p[0]) * k, p[1], p[2])

    def test_endpoints_exact(self):
        p = self._path()
        for a, b in zip(p[0], self.CUR): self.assertAlmostEqual(a, b, 6)
        for a, b in zip(p[-1], self.DROP): self.assertAlmostEqual(a, b, 6)

    def test_continuous_no_mid_stop_and_bounded(self):
        p, dt, k = self._path(), 0.02, 0.30
        w = [self._w(q, k) for q in p]
        v = [math.dist(w[i], w[i + 1]) / dt for i in range(len(w) - 1)]
        self.assertLess(v[0], 0.002); self.assertLess(v[-1], 0.002)       # 起止近 0 速
        n = len(v)
        self.assertGreater(min(v[n // 10: n - n // 10]), 0.004)          # 中间段不减速到停
        self.assertLess(max(v), 0.045)
        acc = [abs(v[i + 1] - v[i]) / dt for i in range(n - 1)]
        self.assertLess(max(acc), 0.065)                                  # a_max 0.05 + 离散误差
        dj1 = [abs(p[i + 1][0] - p[i][0]) / dt for i in range(len(p) - 1)]
        self.assertLess(max(dj1), 8.0 * 1.05)
        # 比原三段(各自起停 + 0.5 s 校正)明显更快
        self.assertLess(len(p) * dt, 34.0)

    def test_final_descent_vertical_and_slow(self):
        p, dt = self._path(), 0.02
        zs = self.DROP[2] + self.HOVER
        # 偏离投放位正上方的点都不低于 zs - d (不会斜着切进框沿)
        for q in p:
            off = abs(q[0] - self.DROP[0]) > 1e-6 or abs(q[1] - self.DROP[1]) > 1e-6
            if off and abs(q[0] - self.CUR[0]) > 1e-6:
                self.assertGreaterEqual(q[2], zs - self.D - 1e-6)
        # 投放位上方 4 cm 内为竖直慢降
        top = max(range(len(p)), key=lambda i: p[i][2])
        last = [q for q in p[top:] if q[2] < self.DROP[2] + 0.04]
        self.assertTrue(last)
        self.assertTrue(all(abs(q[0] - self.DROP[0]) < 1e-9 and abs(q[1] - self.DROP[1]) < 1e-9 for q in last))
        vz = [abs(p[i + 1][2] - p[i][2]) / dt for i in range(top, len(p) - 1) if p[i][2] < self.DROP[2] + 0.04]
        self.assertLess(max(vz), 0.0155)

    def test_rise_vertical_until_near_safe_height(self):
        p = self._path()
        zs = self.DROP[2] + self.HOVER
        for q in p:
            off_cur = abs(q[0] - self.CUR[0]) > 1e-6 or abs(q[1] - self.CUR[1]) > 1e-6
            off_drop = abs(q[0] - self.DROP[0]) > 1e-6 or abs(q[1] - self.DROP[1]) > 1e-6
            if off_cur and off_drop:                                     # 既不在起点竖线也不在投放位竖线上
                self.assertGreaterEqual(q[2], zs - self.D - 1e-6)

    def test_already_above_safe_height(self):
        p = gs.transport_path((30.0, 0.3, 0.40), (0.0, 0.3, 0.15), 0.08, d_blend=0.03, dt=0.02)
        for a, b in zip(p[-1], (0.0, 0.3, 0.15)): self.assertAlmostEqual(a, b, 6)
        zmin_off = min(q[2] for q in p if abs(q[0]) > 1e-6)
        self.assertGreaterEqual(zmin_off, 0.40 - 0.03 - 1e-6)            # 到正上方附近才下降

    def test_corner_shrinks_on_short_segments(self):
        p = gs.transport_path((-10.0, 0.25, 0.155), (-8.0, 0.25, 0.10), 0.06, d_blend=0.03, dt=0.02)
        for a, b in zip(p[-1], (-8.0, 0.25, 0.10)): self.assertAlmostEqual(a, b, 6)


class JacobianCheck(unittest.TestCase):
    def test_good_runs_pass_bad_rejected(self):
        self.assertTrue(gs.jacobian_ok([[0.00716, -0.0159], [0.00137, 1.40]]))    # dog7
        self.assertTrue(gs.jacobian_ok([[0.0083, -0.047], [0.0, 1.47]]))          # dog5 (0.032)
        self.assertFalse(gs.jacobian_ok([[0.00744, -0.125], [-0.00089, 0.834]]))  # dog8 裁切
        self.assertFalse(gs.jacobian_ok([[0.0048, -0.24], [0.0, 1.34]]))          # dog1 耦合大


class Scan(unittest.TestCase):
    def test_small_then_alternating_within_window(self):
        self.assertEqual(gs.scan_order(0.3, -90, 90, 40, 10)[:4], [10.3, -9.7, 20.3, -19.7])
        o = gs.scan_order(0.3, -90, 90, 90, 15)
        self.assertTrue(all(-90 <= v <= 90 for v in o)); self.assertEqual(len(o), 12)
    def test_window_edge_clipped(self):
        o = gs.scan_order(80, -90, 90, 40, 10)
        self.assertNotIn(100, o); self.assertIn(90, o); self.assertIn(40, o)

if __name__ == '__main__': unittest.main()


class J2Turn(unittest.TestCase):
    """上电后 J2 原始编码器可能与 REST 差整圈 (实测 2026-12-07 装狗后折叠位读 -77.76 而非 274.x)。"""
    def test_offset_maps_raw_to_rest_turn(self):
        self.assertEqual(gs.j2_turn_offset(-77.76), 360.0)
        self.assertEqual(gs.j2_turn_offset(274.77), 0.0)
        self.assertEqual(gs.j2_turn_offset(274.77 - 720), 720.0)
        self.assertEqual(gs.j2_turn_offset(-101.34), 360.0)

    def test_robot_canonical_readback_and_raw_command(self):
        class FakeJ:
            def __init__(s, q): s.q = s.cmd = math.radians(q); s.cmd_v = 0.0; s.tau = 0.0
        class FakeCtl:
            def __init__(s): s.j = {"J1": FakeJ(0.32), "J2": FakeJ(-77.76), "J3": FakeJ(0.03), "J7": FakeJ(-69.3)}; s.lock = __import__("threading").Lock()
        r = gs.Robot.__new__(gs.Robot)
        r.ctl = FakeCtl(); r.off = gs.Robot._turn_offsets(r.ctl.j)
        self.assertAlmostEqual(r.enc()["J2"], 282.24, places=6)
        self.assertAlmostEqual(r.cmd()["J2"], 282.24, places=6)
        self.assertLess(abs(r.cmd()["J2"] - gs.REST["J2"]), 10.0)   # 回 REST 只需几度, 不是 352°
        r._set({"J2": 284.0}, {})
        self.assertAlmostEqual(math.degrees(r.ctl.j["J2"].cmd), -76.0, places=6)   # 下发回原始那一圈
        self.assertAlmostEqual(r.cmd()["J2"], 284.0, places=6)


class Dog(unittest.TestCase):
    """2026-12-07 装狗: 右侧 = J1 负向, 地面在底座下 ~167 mm, 低于底座平面时须离 J1 轴足够远(避开狗身)。"""
    def test_side_rule(self):
        w = gs.Workspace(-160, 5, z_floor=-0.18, z_side=0.0, r_side=0.22)
        w.check(-93, 0.298, -0.167); w.check(-2.5, 0.173, 0.082); w.check(0.3, 0.029, 0.072)
        for args in [(-93, 0.20, -0.05), (-93, 0.3, -0.19), (10, 0.3, 0.1), (-165, 0.3, 0.1)]:
            with self.assertRaises(gs.Abort): w.check(*args)

    def test_rest_plan_lifts_then_folds_then_turns(self):
        self.assertEqual([s[0] for s in gs.rest_plan(-93, 0.298, -0.087)], ["lift", "fold", "j1"])
        self.assertAlmostEqual(gs.rest_plan(-93, 0.298, -0.087)[0][1], 0.187, places=6)
        self.assertEqual([s[0] for s in gs.rest_plan(-2.5, 0.173, 0.162)], ["fold", "j1"])
        self.assertEqual([s[0] for s in gs.rest_plan(-90, 0.108, 0.09)], ["fold", "j1"])   # 起始位附近不抬

    def test_fold_path_stays_above_platform(self):
        g = {"J1": -92.97, "J2": 185.59, "J3": 86.35}
        for j1, r, z in ((-93, 0.298, 0.10), (-2.5, 0.173, 0.162)):
            a = math.radians(j1); e0 = gs.kin.ik((r * math.cos(a), r * math.sin(a), z), g)
            for i in range(21):
                f = i / 20; p = {n: e0[n] + (gs.REST[n] - e0[n]) * f for n in ("J2", "J3")}; p["J1"] = j1
                self.assertGreater(gs.kin.fk(p)["tip"][2], 0.06)

    def test_j1_driver_limits(self):
        self.assertEqual(gs.j1_driver_lims(-150, 5), (-152.0, 7.0))
        self.assertEqual(gs.j1_driver_lims(-175, 5)[0], -161.5)   # URDF ±161.8° 内


class Smooth(unittest.TestCase):
    """dog4: J3 被驱动 起点±100° 截断; 用户反馈运动一顿一顿, 要求平滑。"""
    def test_joint_abs_lims_cover_far_reach(self):
        lim = gs.joint_abs_lims(360.0)                      # 原始 J2 = 规范值 - 360
        self.assertLessEqual(lim["J3"][0], 0.0); self.assertGreaterEqual(lim["J3"][1], 150.0)
        self.assertTrue(lim["J2"][0] <= 182.0 - 360 and 274.86 - 360 <= lim["J2"][1])
        self.assertTrue(lim["J3"][0] <= 106.3 <= lim["J3"][1])   # dog4 远处物体需要 J3≈106°

    def test_accel_limit(self):
        self.assertAlmostEqual(gs.accel_limit(0.0, 1.0, 10.0, 0.02), 0.2)
        self.assertAlmostEqual(gs.accel_limit(0.5, 0.45, 10.0, 0.02), 0.45)

    def test_profile_starts_and_ends_at_rest(self):
        self.assertEqual(gs.smooth_profile(0.0)[1], 0.0); self.assertEqual(gs.smooth_profile(1.0), (1.0, 0.0))
        self.assertAlmostEqual(gs.smooth_profile(0.5)[0], 0.5)

    def test_descend_vz_continuous(self):
        f = lambda e, z: gs.descend_vz(e, 0.012, z, -0.164)
        self.assertAlmostEqual(f(0.0, 0.0), -0.012); self.assertEqual(f(0.09, 0.0), 0.0)
        self.assertAlmostEqual(f(0.06, 0.0), -0.006)                     # 误差介于两阈值间线性减速, 不是开/关
        self.assertGreater(f(0.0, -0.160), f(0.0, -0.10))                # 接近停止高度减速 (更接近 0)
        self.assertLess(f(0.0, -0.1639), 0.0)                            # 末段仍保持最低速度, 不会卡住
