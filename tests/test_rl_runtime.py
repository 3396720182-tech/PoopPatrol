"""RL 运动控制板端闭环单测: 假机械臂 / 假时钟, 覆盖到点、推理超预算、非数输出、越界、喊停。不连硬件。"""
import math, sys, unittest
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from rl import controller, policy, spec  # noqa: E402
from vla import safety  # noqa: E402

START = {"J1": -90.0, "J2": 260.0, "J3": 90.0, "J7": -69.0}
GOAL = spec.tip_xyz({"J1": -75.0, "J2": 250.0, "J3": 100.0})


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)


class FakeRobot:
    def __init__(self, start=None):
        self._cmd = dict(start or START)
        self.sets = []
        self.ctl = SimpleNamespace(fault=None)

    def enc(self):
        return dict(self._cmd)

    def cmd(self):
        return dict(self._cmd)

    def guard(self):
        pass

    def _set(self, pos, vel):
        for n, v in pos.items():                     # 与真 Robot._set 一致: 单步跳变 > 3° 拒绝
            if abs(v - self._cmd[n]) > 3.0:
                raise AssertionError(f"{n} jump {v - self._cmd[n]}")
        self._cmd.update(pos)
        self.sets.append((dict(pos), dict(vel)))


def make_guard():
    def ws_check(j1, r, z):
        if z < -0.165:
            raise safety.Unsafe(f"尖端 {z * 1000:.0f} mm 低于地面")
    lims = {"J1": (-160.0, 5.0), "J2": (160.0, 380.0), "J3": (-1.0, 160.0)}
    return safety.ActionGuard(limits=lims, tip_fn=spec.tip_jrz, ws_check=ws_check)


def make_ctl(robot, pol, clock, **kw):
    return controller.RlMotionController(robot, pol, make_guard(), GOAL, clock=clock.time, sleep=clock.sleep, **kw)


class ConstPolicy:
    name = "const"

    def __init__(self, a, clock=None, delay=0.0):
        self.a, self.clock, self.delay = a, clock, delay

    def infer(self, obs):
        if self.clock:
            self.clock.t += self.delay
        return list(self.a)


class Controller(unittest.TestCase):
    def test_baseline_reaches_goal_smoothly(self):
        clk, robot = FakeClock(), FakeRobot()
        res = make_ctl(robot, policy.BaselinePolicy(), clk).run(10.0)
        self.assertEqual(res["reason"], "reached")
        self.assertLess(res["final_dist_mm"], 10.0)
        self.assertEqual(robot._cmd["J7"], START["J7"])          # 夹爪不归 RL 管
        for pos, vel in robot.sets:
            self.assertNotIn("J7", pos)
            for n, v in vel.items():
                self.assertLessEqual(abs(v), 30.0 + 1e-6)
        self.assertIsNotNone(res["infer_ms_p50"])

    def test_velocity_ramps_with_accel_limit(self):
        clk, robot = FakeClock(), FakeRobot()
        make_ctl(robot, ConstPolicy([1.0, 0.0, 0.0]), clk).run(0.2)
        vels = [s[1]["J1"] for s in robot.sets if "J1" in s[1] and s[1]["J1"] != 0]
        self.assertAlmostEqual(vels[0], 150.0 * spec.DT, places=4)
        for a, b in zip(vels, vels[1:]):
            self.assertLessEqual(b - a, 150.0 * spec.DT + 1e-6)

    def test_nan_action_is_unsafe(self):
        clk = FakeClock()
        with self.assertRaises(safety.Unsafe):
            make_ctl(FakeRobot(), ConstPolicy([float("nan"), 0, 0]), clk).run(1.0)

    def test_policy_exception_is_unsafe(self):
        class Boom:
            def infer(self, obs):
                raise RuntimeError("bpu gone")
        with self.assertRaises(safety.Unsafe):
            make_ctl(FakeRobot(), Boom(), FakeClock()).run(1.0)

    def test_late_inference_brakes_then_aborts(self):
        clk, robot = FakeClock(), FakeRobot()
        events = []
        ctl = make_ctl(robot, ConstPolicy([1.0, 0, 0], clock=clk, delay=0.03), clk, infer_budget=0.015, max_miss=3,
                       log=events)
        with self.assertRaises(safety.Unsafe):
            ctl.run(2.0)
        self.assertEqual(sum(e["event"] == "late" for e in events), 3)
        self.assertEqual(robot._cmd["J1"], START["J1"])           # 超预算的拍一律不按策略动

    def test_workspace_violation_is_unsafe(self):
        clk = FakeClock()
        robot = FakeRobot({"J1": -90.0, "J2": 200.0, "J3": 140.0, "J7": -69.0})
        z0 = spec.tip_jrz(robot.cmd())[2]
        self.assertGreater(z0, -0.165)
        # 一直往 J3 展开方向推, 尖端最终扎向地面 -> 安全层拒绝
        with self.assertRaises(safety.Unsafe):
            make_ctl(robot, ConstPolicy([0.0, -1.0, 1.0]), clk).run(10.0)
        self.assertGreaterEqual(spec.tip_jrz(robot.cmd())[2], -0.165)

    def test_stop_request_brakes_then_calls_stop_point(self):
        clk, robot = FakeClock(), FakeRobot()
        state = {"n": 0}

        def stop_requested():
            state["n"] += 1
            return state["n"] > 20

        class Stop(Exception):
            pass

        def should_stop():
            if state["n"] > 20:
                raise Stop()
        ctl = make_ctl(robot, ConstPolicy([1.0, 0, 0]), clk, stop_requested=stop_requested, should_stop=should_stop)
        with self.assertRaises(Stop):
            ctl.run(5.0)
        self.assertFalse(ctl.guard.moving())

    def test_timeout(self):
        clk = FakeClock()
        res = make_ctl(FakeRobot(), ConstPolicy([0, 0, 0]), clk).run(0.5)
        self.assertEqual(res["reason"], "time")

    def assert_braked(self, robot):
        """最后一次带速度的下发之前, J1 速度按加速度上限逐拍下降到 0, 不是从最高速直接停。"""
        v = [s[1]["J1"] for s in robot.sets if "J1" in s[1]]
        peak = max(range(len(v)), key=lambda i: v[i])
        tail = v[peak:]
        self.assertAlmostEqual(v[peak], 30.0, places=6)
        self.assertAlmostEqual(tail[-1], 0.0, places=6)
        for x, y in zip(tail, tail[1:]):
            self.assertLessEqual(x - y, 150.0 * spec.DT + 1e-6)

    def test_timeout_brakes_instead_of_hard_stop(self):
        clk, robot = FakeClock(), FakeRobot()
        ctl = make_ctl(robot, ConstPolicy([1.0, 0, 0]), clk)
        self.assertEqual(ctl.run(1.0)["reason"], "time")
        self.assertFalse(ctl.guard.moving())
        self.assert_braked(robot)

    def test_policy_failure_while_moving_brakes_then_raises(self):
        clk, robot = FakeClock(), FakeRobot()

        class FailLater:
            n = 0

            def infer(self, obs):
                self.n += 1
                return [1.0, 0, 0] if self.n < 40 else [float("nan"), 0, 0]
        ctl = make_ctl(robot, FailLater(), clk)
        with self.assertRaises(safety.Unsafe):
            ctl.run(5.0)
        self.assertFalse(ctl.guard.moving())
        self.assert_braked(robot)


class StepVelocity(unittest.TestCase):
    def test_caps_vmax_and_missing_joint_decelerates(self):
        g = make_guard()
        cur = {"J1": -90.0, "J2": 260.0, "J3": 90.0}
        for _ in range(100):
            cur = g.step_velocity({"J1": 999.0, "J2": -999.0}, cur, 0.02)
        self.assertAlmostEqual(g.v["J1"], 30.0, places=6)
        self.assertAlmostEqual(g.v["J2"], -30.0, places=6)
        self.assertEqual(g.v["J3"], 0.0)
        cur = g.step_velocity({}, cur, 0.02)
        self.assertAlmostEqual(g.v["J1"], 30.0 - 150.0 * 0.02, places=6)

    def test_window_clamps(self):
        g = make_guard()
        cur = {"J1": 4.9, "J2": 260.0, "J3": 90.0}
        g.v["J1"] = 30.0
        new = g.step_velocity({"J1": 30.0}, cur, 0.02)
        self.assertEqual(new["J1"], 5.0)


class RunEntry(unittest.TestCase):
    def setUp(self):
        import importlib.util
        sp = importlib.util.spec_from_file_location("rl_run", SRC / "rl_run.py")
        self.rr = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(self.rr)

    def test_vmax_must_be_in_range(self):
        import argparse
        for bad in ("0", "-5", "31"):
            with self.assertRaises(argparse.ArgumentTypeError):
                self.rr.positive_vmax(bad)
        self.assertEqual(self.rr.positive_vmax("20"), 20.0)

    def test_goal_parse_and_workspace_check(self):
        a = self.rr.parser().parse_args(["ping", "--goal=-90,0.35,-0.12"])
        self.assertEqual(a.goal, (-90.0, 0.35, -0.12))
        self.assertEqual(len(self.rr.check_goal(a, self.rr.make_ws(a))), 3)
        a = self.rr.parser().parse_args(["ping", "--goal=-90,0.35,-0.30"])   # 地面以下
        with self.assertRaises(self.rr.gs.Abort):
            self.rr.check_goal(a, self.rr.make_ws(a))

    def test_broken_model_fails_before_enable(self):
        import tempfile, numpy as np
        with tempfile.TemporaryDirectory() as d:
            path = d + "/nan.npz"
            np.savez(path, W0=np.zeros((3, spec.OBS_DIM), np.float32), b0=np.array([np.nan, 0, 0], np.float32))
            with self.assertRaises(policy.PolicyLoadError):
                self.rr.load_checked_policy(path)
        self.assertEqual(self.rr.load_checked_policy("baseline").name, "baseline")


class Latency(unittest.TestCase):
    def test_stats(self):
        s = controller.latency_stats([0.001] * 99 + [0.010])
        self.assertEqual(s["infer_ms_p50"], 1.0)
        self.assertEqual(s["infer_ms_max"], 10.0)
        self.assertIsNone(controller.latency_stats([])["infer_ms_p50"])


if __name__ == "__main__":
    unittest.main()
