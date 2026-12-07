"""VLA 工作站工具单测: 策略服务请求处理、录制数据读取与 LeRobot 特征定义 (不需要 torch / lerobot)。"""
import base64, json, sys, tempfile, unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from vla import spec, recorder, server, convert_lerobot  # noqa: E402


class Server(unittest.TestCase):
    def payload(self, **kw):
        p = {"state": [0.1, 1.2, -0.5, 0.0], "image_jpeg_b64": base64.b64encode(b"jpg").decode(), "prompt": "p",
             "meta": {"step": 0}}
        p.update(kw)
        return p

    def test_hold_backend_returns_current_state_chunk(self):
        b = server.HoldBackend(chunk=5)
        resp = server.handle_infer(self.payload(), b, decode_jpeg=lambda raw: ("img", raw))
        self.assertEqual(resp["actions"], [[0.1, 1.2, -0.5, 0.0]] * 5)

    def test_hold_backend_prefers_command(self):
        b = server.HoldBackend(chunk=2)
        cmd = [0.1, 1.2, -0.5, 0.9]
        resp = server.handle_infer(self.payload(meta={"step": 3, "command": cmd}), b, decode_jpeg=lambda raw: raw)
        self.assertEqual(resp["actions"], [cmd] * 2)
        with self.assertRaises(server.BadRequest):
            server.handle_infer(self.payload(meta={"step": 3, "command": [1]}), b, decode_jpeg=lambda raw: raw)

    def test_reset_called_on_first_step(self):
        calls = []

        class B(server.HoldBackend):
            def reset(self):
                calls.append("reset")
        b = B(chunk=1)
        server.handle_infer(self.payload(), b, decode_jpeg=lambda raw: raw)
        server.handle_infer(self.payload(meta={"step": 1}), b, decode_jpeg=lambda raw: raw)
        self.assertEqual(calls, ["reset"])

    def test_bad_requests_raise(self):
        b = server.HoldBackend()
        for bad in (self.payload(state=[1, 2]), self.payload(prompt=3), {"state": [0, 0, 0, 0]}):
            with self.assertRaises(server.BadRequest):
                server.handle_infer(bad, b, decode_jpeg=lambda raw: raw)

    def test_health(self):
        h = server.health(server.HoldBackend(chunk=7))
        self.assertTrue(h["ok"])
        self.assertEqual(h["chunk"], 7)
        self.assertEqual(h["action_names"], list(spec.ACTION_NAMES))


class Convert(unittest.TestCase):
    def make_eps(self, d):
        for i, ok in enumerate((True, False, None)):
            w = recorder.EpisodeWriter(d, "pick up the yellow block", episode_id=f"ep_{i}")
            for k in range(2):
                w.add(k * 0.1, [0.0, 1.0, -1.0, 0.0], [0.0, 1.0, -1.0, 1.0], b"jpg")
            w.close(success=ok)

    def test_iter_episodes_filters_success(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_eps(d)
            all_eps = list(convert_lerobot.iter_episodes(d, only_success=False))
            ok_eps = list(convert_lerobot.iter_episodes(d, only_success=True))
            self.assertEqual(len(all_eps), 3)
            self.assertEqual([m["task"] for m, _, _ in ok_eps], ["pick up the yellow block"])
            meta, steps, ep_dir = ok_eps[0]
            self.assertEqual(len(steps), 2)
            self.assertTrue((Path(ep_dir) / "frames" / "000001.jpg").exists())

    def test_skips_empty_episode(self):
        with tempfile.TemporaryDirectory() as d:
            recorder.EpisodeWriter(d, "t", episode_id="ep_empty").close(success=True)
            self.assertEqual(list(convert_lerobot.iter_episodes(d, only_success=False)), [])

    def test_features_match_spec(self):
        f = convert_lerobot.features(use_videos=True)
        self.assertEqual(f[spec.STATE_KEY]["shape"], (4,))
        self.assertEqual(f[spec.ACTION_KEY]["names"], list(spec.ACTION_NAMES))
        self.assertEqual(f[spec.IMAGE_KEY]["shape"], (spec.IMAGE_HW[0], spec.IMAGE_HW[1], 3))
        self.assertEqual(f[spec.IMAGE_KEY]["dtype"], "video")
        self.assertEqual(convert_lerobot.features(use_videos=False)[spec.IMAGE_KEY]["dtype"], "image")


class RunCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        s = importlib.util.spec_from_file_location("vla_run_t", SRC / "vla_run.py")
        cls.vr = importlib.util.module_from_spec(s)
        s.loader.exec_module(cls.vr)

    def test_guard_uses_dog_window_and_workspace(self):
        from vla import safety
        vr = self.vr
        a = vr.parser().parse_args(["run"])
        ws = vr.gs.Workspace(a.j1_min, a.j1_max, z_floor=a.z_floor, z_side=a.z_side, r_side=a.r_side)
        g = vr.build_guard(a, ws)
        self.assertEqual(g.lims["J1"], (-160.0, 5.0))
        self.assertEqual(g.lims["J2"], (160.0, 380.0))
        ref = {"J1": -90.0, "J2": 274.86, "J3": 0.3, "J7": -69.0}
        near_body = dict(vr.gs.kin.ik((0.0, -0.15, -0.10), ref), J7=-69.0)   # 狗身禁区: 低于底座且离轴 < 0.22 m
        with self.assertRaises(safety.Unsafe):
            g.check_pose(near_body)

    def test_outdir_parsing(self):
        vr = self.vr
        self.assertEqual(vr.outdir_of(["--ref", "r.json", "--outdir", "/tmp/a"]), "/tmp/a")
        self.assertEqual(vr.outdir_of(["--outdir=/tmp/b", "--place", "fixed"]), "/tmp/b")
        self.assertEqual(vr.outdir_of([]), "/tmp/servo")

    def test_run_result_success_and_stale_file(self):
        import os, time
        vr = self.vr
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "run.json")
            json.dump({"result": {"grasped": True, "notes": ["发现目标"]}}, open(p, "w"))
            self.assertTrue(vr.read_run_result(p, time.time() - 5)[1])
            self.assertFalse(vr.read_run_result(p, time.time() + 5)[1])     # 上一轮遗留的文件
            json.dump({"result": {"grasped": True, "notes": ["ABORT 运送失败"]}}, open(p, "w"))
            self.assertFalse(vr.read_run_result(p, time.time() - 5)[1])
            self.assertFalse(vr.read_run_result(os.path.join(d, "none.json"), 0)[1])

    def test_policy_selection(self):
        vr = self.vr
        c = vr.build_policy(vr.parser().parse_args(["ping", "--server", "http://h:9000/", "--timeout", "3"]))
        self.assertEqual((c.url, c.timeout), ("http://h:9000", 3.0))


if __name__ == "__main__":
    unittest.main()
