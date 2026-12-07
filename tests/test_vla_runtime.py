"""VLA 运行时单测: 闭环控制器(假机械臂/假相机/假时钟)与示教数据录制。不连硬件、不连网络。"""
import json, math, sys, tempfile, time, unittest
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from vla import spec, safety, client, controller, recorder  # noqa: E402

REST = {"J1": 0.30, "J2": 274.86, "J3": 0.30, "J7": -69.0}


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeRobot:
    def __init__(self, start=None):
        self._cmd = dict(start or REST)
        self.sets = []
        self.ctl = SimpleNamespace(j={"J7": SimpleNamespace(tau=0.0)})

    def enc(self):
        return dict(self._cmd)

    def cmd(self):
        return dict(self._cmd)

    def guard(self):
        pass

    def _set(self, pos, vel):
        for n, v in pos.items():   # 与真 Robot._set 一致: 单步跳变 > 3° 拒绝
            if abs(v - self._cmd[n]) > 3.0:
                raise AssertionError(f"{n} jump {v - self._cmd[n]}")
        self._cmd.update(pos)
        self.sets.append((dict(pos), dict(vel)))


class FakeCam:
    def __init__(self, clock=time.time, frozen_at=None):
        self.seq = 0
        self.clock, self.frozen_at = clock, frozen_at

    def latest(self, key="feat"):
        self.seq += 1
        t = self.frozen_at if self.frozen_at is not None else self.clock()
        return self.seq, t, None, "frame-%d" % self.seq


class ScriptedPolicy:
    """每次返回一段把 J1 带到 target 的动作块(向量空间)。"""

    def __init__(self, target_enc, n=10, fail=False):
        self.vec = spec.enc_to_vec(target_enc)
        self.n, self.fail, self.calls = n, fail, []

    def infer(self, state, jpeg, prompt, command=None):
        self.calls.append((list(state), jpeg, prompt, command))
        if self.fail:
            raise client.PolicyError("server down")
        return [list(self.vec) for _ in range(self.n)]


def make(policy, clock, robot=None, stop=None, cam=None, **kw):
    robot = robot or FakeRobot()
    guard = safety.ActionGuard(tip_fn=None, ws_check=None)
    ctl = controller.VlaController(
        robot, cam or FakeCam(clock.time), policy, guard, safety.GripperGuard(), "pick up the yellow block",
        encode=lambda fr: fr.encode(), clock=clock.time, sleep=clock.sleep,
        should_stop=stop or (lambda: None), threaded=False, **kw)
    return ctl, robot


class Controller(unittest.TestCase):
    def test_follows_policy_with_rate_limit(self):
        clock = FakeClock()
        pol = ScriptedPolicy(dict(REST, J1=-10.0))
        ctl, robot = make(pol, clock)
        res = ctl.run(max_seconds=2.0)
        self.assertEqual(res["reason"], "time")
        self.assertAlmostEqual(robot.cmd()["J1"], -10.0, places=3)
        self.assertGreaterEqual(res["inferences"], 2)
        self.assertEqual(pol.calls[0][2], "pick up the yellow block")
        self.assertEqual(pol.calls[0][1], b"frame-1")
        # 每拍 J1 变化不超过 vmax*dt (默认 30°/s * 0.02 s)
        prev = REST["J1"]
        for pos, _ in robot.sets:
            self.assertLessEqual(abs(pos["J1"] - prev), 0.6 + 1e-9)
            prev = pos["J1"]

    def test_policy_never_answers_aborts_after_startup_timeout(self):
        clock = FakeClock()
        ctl, robot = make(ScriptedPolicy(REST, fail=True), clock, startup_timeout=1.5, hold_timeout=0.3)
        t0 = clock.t
        with self.assertRaises(safety.Unsafe):
            ctl.run(max_seconds=5.0)
        self.assertTrue(1.5 <= clock.t - t0 < 1.7)        # 第一块之前按 startup_timeout, 不按 hold_timeout
        self.assertTrue(all(abs(p["J1"] - REST["J1"]) < 1e-9 for p, _ in robot.sets))

    def test_policy_loss_mid_run_brakes_then_aborts(self):
        clock = FakeClock()
        pol = ScriptedPolicy(dict(REST, J1=-15.0))
        ctl, robot = make(pol, clock, hold_timeout=0.5)
        orig = pol.infer

        def flaky(*a, **kw):
            if pol.calls:          # 第一次之后服务挂掉
                pol.fail = True
            return orig(*a, **kw)
        pol.infer = flaky
        with self.assertRaises(safety.Unsafe):
            ctl.run(max_seconds=10.0)
        # 动作块用完后按加速度减速: 相邻两拍速度变化不超过 amax*dt (150°/s^2 * 0.02 s)
        js = [REST["J1"]] + [p["J1"] for p, _ in robot.sets]
        vs = [(b - a) / 0.02 for a, b in zip(js, js[1:])]
        self.assertTrue(all(abs(b - a) <= 3.0 * 1.2 for a, b in zip(vs, vs[1:])))   # 到点收尾一拍有离散误差
        self.assertAlmostEqual(vs[-1], 0.0, places=6)

    def test_stale_camera_never_feeds_policy(self):
        clock = FakeClock()
        pol = ScriptedPolicy(REST)
        ctl, _ = make(pol, clock, cam=FakeCam(clock.time, frozen_at=clock.t - 2.0), startup_timeout=0.5)
        with self.assertRaises(safety.Unsafe):
            ctl.run(max_seconds=5.0)
        self.assertEqual(pol.calls, [])
        self.assertTrue(any("未更新" in e.get("msg", "") for e in ctl.log))

    def test_stop_request_brakes_before_should_stop(self):
        clock = FakeClock()

        class Stop(Exception):
            pass
        flag = {"req": False, "speed_at_stop": None}
        ctl, robot = make(ScriptedPolicy(dict(REST, J1=-15.0)), clock,
                          stop_requested=lambda: flag["req"])

        def should_stop():
            if flag["req"]:
                flag["speed_at_stop"] = max(abs(v) for v in ctl.guard.v.values())
                raise Stop()
        ctl.should_stop = should_stop
        orig_sleep = clock.sleep

        def sleep(s):
            orig_sleep(s)
            if clock.t - 1000.0 > 0.3:
                flag["req"] = True
        ctl.sleep = sleep
        with self.assertRaises(Stop):
            ctl.run(max_seconds=5.0)
        self.assertLess(flag["speed_at_stop"], 0.05)
        self.assertEqual(robot.sets[-1][1], {})            # 最后一拍不带速度前馈

    def test_policy_receives_state_and_command(self):
        clock = FakeClock()
        pol = ScriptedPolicy(REST)
        ctl, _ = make(pol, clock)
        ctl.run(max_seconds=0.1)
        state, _, _, command = pol.calls[0]
        self.assertEqual(state, spec.enc_to_vec(REST))
        self.assertEqual(command, spec.enc_to_vec(REST))

    def test_gripper_contact_caps_close_command(self):
        clock = FakeClock()
        robot = FakeRobot(dict(REST, J7=-45.0))
        robot.enc = lambda: dict(robot._cmd, J7=min(robot._cmd["J7"], -40.0))   # 物体挡住, 实测停在 -40
        robot.ctl.j["J7"].tau = 1.0
        ctl, robot = make(ScriptedPolicy(dict(REST, J7=-10.0)), clock, robot=robot)
        ctl.grip = safety.GripperGuard(tau_on=0.6, hold_s=0.1, extra_deg=10.0)
        ctl.run(max_seconds=2.0)
        self.assertTrue(ctl.grip.contact)
        self.assertLessEqual(robot.cmd()["J7"], -40.0 + 10.0 + 1e-9)
        j7 = [-45.0] + [p["J7"] for p, _ in robot.sets]
        self.assertTrue(all(abs(b - a) <= safety.MAX_STEP_DEG + 1e-9 for a, b in zip(j7, j7[1:])))

    def test_unsafe_chunk_aborts(self):
        clock = FakeClock()
        ctl, _ = make(ScriptedPolicy(dict(REST, J1=-80.0)), clock)   # 离当前 80°, 超过 max_jump
        with self.assertRaises(safety.Unsafe):
            ctl.run(max_seconds=2.0)

    def test_should_stop_propagates(self):
        clock = FakeClock()

        class Stop(Exception):
            pass
        n = {"k": 0}

        def stop():
            n["k"] += 1
            if n["k"] > 5:
                raise Stop()
        ctl, _ = make(ScriptedPolicy(REST), clock, stop=stop)
        with self.assertRaises(Stop):
            ctl.run(max_seconds=5.0)

    def test_done_flag_ends_episode(self):
        clock = FakeClock()

        class DonePolicy(ScriptedPolicy):
            def infer(self, state, jpeg, prompt, command=None):
                super().infer(state, jpeg, prompt, command)
                raise controller.EpisodeDone()
        ctl, _ = make(DonePolicy(REST), clock)
        self.assertEqual(ctl.run(max_seconds=5.0)["reason"], "done")


    def test_threaded_inference_real_clock(self):
        import time
        pol = ScriptedPolicy(dict(REST, J1=-3.0))
        robot = FakeRobot()
        ctl = controller.VlaController(robot, FakeCam(), pol, safety.ActionGuard(), safety.GripperGuard(), "p",
                                       encode=lambda fr: fr.encode(), threaded=True)
        res = ctl.run(max_seconds=0.4)
        self.assertEqual(res["reason"], "time")
        self.assertGreaterEqual(res["inferences"], 1)
        self.assertLess(robot.cmd()["J1"], REST["J1"])

    def test_threaded_unsafe_chunk_surfaces_in_main_loop(self):
        ctl = controller.VlaController(FakeRobot(), FakeCam(), ScriptedPolicy(dict(REST, J1=-80.0)),
                                       safety.ActionGuard(), safety.GripperGuard(), "p",
                                       encode=lambda fr: fr.encode(), threaded=True)
        with self.assertRaises(safety.Unsafe):
            ctl.run(max_seconds=2.0)


class Recorder(unittest.TestCase):
    def test_writer_layout_and_meta(self):
        with tempfile.TemporaryDirectory() as d:
            w = recorder.EpisodeWriter(d, "pick up the yellow block", fps=10, episode_id="ep_test")
            for i in range(3):
                w.add(i * 0.1, [0.0, 1.0, -1.0, 0.0], [0.0, 1.0, -1.0, 0.5], b"\xff\xd8%d" % i, phase="search")
            path = w.close(success=True, notes={"src": "grasp_servo"})
            p = Path(path)
            steps = [json.loads(l) for l in (p / "steps.jsonl").read_text().splitlines()]
            self.assertEqual([s["i"] for s in steps], [0, 1, 2])
            self.assertEqual(steps[2]["action"], [0.0, 1.0, -1.0, 0.5])
            self.assertEqual((p / "frames" / "000002.jpg").read_bytes(), b"\xff\xd82")
            meta = json.loads((p / "meta.json").read_text())
            self.assertEqual(meta["n_steps"], 3)
            self.assertTrue(meta["success"])
            self.assertEqual(meta["task"], "pick up the yellow block")
            self.assertEqual(meta["state_names"], list(spec.STATE_NAMES))

    def test_recorder_tick_samples_state_and_command(self):
        with tempfile.TemporaryDirectory() as d:
            robot = FakeRobot()
            robot._cmd["J1"] = -5.0
            w = recorder.EpisodeWriter(d, "t", fps=10, episode_id="ep")
            rec = recorder.Recorder(robot, lambda: FakeCam(), w, encode=lambda fr: fr.encode(), phase_fn=lambda: "track")
            rec.tick(1.0)
            rec.tick(1.1)
            p = Path(w.close(success=None))
            steps = [json.loads(l) for l in (p / "steps.jsonl").read_text().splitlines()]
            self.assertEqual(len(steps), 2)
            self.assertAlmostEqual(steps[0]["state"][0], math.radians(-5.0), places=5)   # 落盘保留 6 位小数
            self.assertEqual(steps[0]["phase"], "track")

    def test_recorder_skips_while_motors_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            robot = FakeRobot()
            robot.ctl.enabled = False
            w = recorder.EpisodeWriter(d, "t", fps=10, episode_id="ep")
            rec = recorder.Recorder(robot, lambda: FakeCam(), w, encode=lambda fr: b"x")
            rec.tick(1.0)
            self.assertEqual(w.n, 0)
            robot.ctl.enabled = True
            rec.tick(1.1)
            self.assertEqual(w.n, 1)
            w.close(success=None)

    def test_recorder_skips_when_no_camera_frame(self):
        with tempfile.TemporaryDirectory() as d:
            w = recorder.EpisodeWriter(d, "t", fps=10, episode_id="ep")
            rec = recorder.Recorder(FakeRobot(), lambda: None, w, encode=lambda fr: b"x")
            rec.tick(1.0)
            self.assertEqual(w.n, 0)
            w.close(success=False)


if __name__ == "__main__":
    unittest.main()
