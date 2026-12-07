"""VLA 纯逻辑单测: 状态/动作编码、安全过滤、夹爪接触保护、动作块时间融合、策略客户端解码。不连硬件、不连网络。"""
import importlib.util, json, math, sys, unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from vla import spec, safety, chunking, client  # noqa: E402

_s = importlib.util.spec_from_file_location("gs_for_vla", SRC / "grasp_servo.py")
gs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(gs)

REST = {"J1": 0.30, "J2": 274.86, "J3": 0.30, "J7": -69.0}


class Spec(unittest.TestCase):
    def test_constants_match_grasp_servo(self):
        self.assertEqual(spec.J7_OPEN, gs.J7_OPEN)
        self.assertEqual(spec.J7_CLOSE, gs.J7_CLOSE_LIMIT)

    def test_gripper_norm_roundtrip_and_clip(self):
        self.assertAlmostEqual(spec.gripper_to_norm(spec.J7_OPEN), 0.0)
        self.assertAlmostEqual(spec.gripper_to_norm(spec.J7_CLOSE), 1.0)
        self.assertEqual(spec.gripper_to_norm(-200.0), 0.0)
        self.assertEqual(spec.gripper_to_norm(50.0), 1.0)
        for g in (0.0, 0.25, 0.7, 1.0):
            self.assertAlmostEqual(spec.gripper_to_norm(spec.norm_to_gripper(g)), g)

    def test_state_vector_roundtrip_keeps_j2_turn(self):
        v = spec.enc_to_vec(REST)
        self.assertEqual(len(v), len(spec.STATE_NAMES))
        back = spec.vec_to_enc(v, REST)
        for n in REST:
            self.assertAlmostEqual(back[n], REST[n], places=6)
        # 上电后 J2 原始读数差整圈: 向量相同, 按参考读数选回同一圈
        raw = dict(REST, J2=REST["J2"] - 360.0)
        self.assertAlmostEqual(spec.enc_to_vec(raw)[1], v[1], places=9)
        self.assertAlmostEqual(spec.vec_to_enc(v, raw)["J2"], raw["J2"], places=6)

    def test_vec_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            spec.vec_to_enc([0.0, 0.0, 0.0], REST)


def make_guard(**kw):
    ws = gs.Workspace(-160.0, 5.0, z_floor=-0.18, z_side=0.0, r_side=0.22)

    def ws_check(j1, r, z):
        try:
            ws.check(j1, r, z)
        except gs.Abort as ex:
            raise safety.Unsafe(str(ex))
    return safety.ActionGuard(tip_fn=spec.tip_of, ws_check=ws_check, **kw)


class Guard(unittest.TestCase):
    BIG_A = {"J1": 1e9, "J2": 1e9, "J3": 1e9, "J7": 1e9}

    def test_step_rate_limits_each_joint(self):
        g = make_guard(vmax={"J1": 30.0, "J2": 30.0, "J3": 30.0, "J7": 60.0}, amax=self.BIG_A)
        cur = dict(REST)
        out = g.step(dict(REST, J1=-50.0, J7=-20.0), cur, 0.02)
        self.assertAlmostEqual(out["J1"], REST["J1"] - 0.6)
        self.assertAlmostEqual(out["J7"], REST["J7"] + 1.2)
        self.assertAlmostEqual(out["J2"], REST["J2"])
        # 已接近目标时直接到位
        g.reset()
        out2 = g.step(dict(REST, J1=REST["J1"] - 0.1), cur, 0.02)
        self.assertAlmostEqual(out2["J1"], REST["J1"] - 0.1)

    def test_step_accel_limited_and_settles_without_overshoot(self):
        g = make_guard(vmax={"J1": 30.0}, amax={"J1": 150.0})
        cur, dt, tgt = dict(REST), 0.02, -20.0
        cur = g.step(dict(REST, J1=tgt), cur, dt)
        self.assertAlmostEqual(cur["J1"], REST["J1"] - 150.0 * dt * dt)   # 从静止起步: 第一拍只加速到 a*dt
        prev_v = g.v["J1"]
        for _ in range(200):
            cur = g.step(dict(REST, J1=tgt), cur, dt)
            self.assertLessEqual(abs(g.v["J1"] - prev_v), 150.0 * dt * 1.1)   # 收尾一拍允许约 10% 离散误差
            self.assertGreaterEqual(cur["J1"], tgt - 1e-6)
            prev_v = g.v["J1"]
        self.assertAlmostEqual(cur["J1"], tgt, places=3)
        self.assertFalse(g.moving())

    def test_brake_decelerates_to_zero(self):
        g = make_guard(vmax={"J1": 30.0}, amax={"J1": 150.0})
        cur, dt = dict(REST), 0.02
        for _ in range(30):
            cur = g.step(dict(REST, J1=-60.0), cur, dt)
        v0 = abs(g.v["J1"])
        self.assertAlmostEqual(v0, 30.0)
        n = 0
        while g.moving():
            cur = g.brake(cur, dt)
            n += 1
        self.assertEqual(n, math.ceil(v0 / (150.0 * dt)))

    def test_clip_step_caps_external_override(self):
        g = make_guard()
        self.assertAlmostEqual(g.clip_step("J7", -20.0, -40.0, 0.02), -40.0 + safety.MAX_STEP_DEG)

    def test_step_never_exceeds_driver_jump_guard(self):
        g = make_guard(vmax={"J1": 1000.0, "J2": 1000.0, "J3": 1000.0, "J7": 1000.0}, amax=self.BIG_A)
        out = g.step(dict(REST, J1=-90.0), dict(REST), 0.1)
        self.assertLessEqual(abs(out["J1"] - REST["J1"]), safety.MAX_STEP_DEG + 1e-9)

    def test_step_clamps_to_joint_limits(self):
        g = make_guard()
        cur = dict(REST, J1=4.9)
        out = g.step(dict(REST, J1=30.0), cur, 0.02)
        self.assertLessEqual(out["J1"], 5.0)

    def test_chunk_non_finite_is_unsafe(self):
        g = make_guard()
        with self.assertRaises(safety.Unsafe):
            g.validate_chunk([dict(REST, J1=float("nan"))], current=REST)

    def test_chunk_far_from_current_is_unsafe(self):
        g = make_guard(max_jump_deg=20.0)
        with self.assertRaises(safety.Unsafe):
            g.validate_chunk([dict(REST, J1=-60.0)], current=REST)

    def test_chunk_truncated_at_first_out_of_window_step(self):
        g = make_guard()
        chunk = [dict(REST, J1=-1.0), dict(REST, J1=-2.0), dict(REST, J1=40.0), dict(REST, J1=-3.0)]
        ok = g.validate_chunk(chunk, current=REST)
        self.assertEqual([c["J1"] for c in ok], [-1.0, -2.0])

    def test_chunk_truncated_when_tip_enters_dog_body_zone(self):
        g = make_guard(max_jump_deg=360.0)
        good = gs.kin.ik((0.30 * math.cos(math.radians(-90)), 0.30 * math.sin(math.radians(-90)), -0.10), REST)
        bad = gs.kin.ik((0.15 * math.cos(math.radians(-90)), 0.15 * math.sin(math.radians(-90)), -0.10), REST)
        good, bad = dict(good, J7=-69.0), dict(bad, J7=-69.0)
        self.assertEqual(len(g.validate_chunk([good, good, bad, good], current=good)), 2)
        with self.assertRaises(safety.Unsafe):
            g.validate_chunk([bad, good], current=good)

    def test_gripper_target_clamped_into_range(self):
        g = make_guard()
        ok = g.validate_chunk([dict(REST, J7=-100.0), dict(REST, J7=0.0)], current=REST)
        self.assertEqual(ok[0]["J7"], spec.J7_OPEN)
        self.assertEqual(ok[1]["J7"], spec.J7_CLOSE)


class Gripper(unittest.TestCase):
    def test_contact_caps_closing_and_release_reopens(self):
        gg = safety.GripperGuard(tau_on=0.6, hold_s=0.1, extra_deg=20.0, release_deg=5.0)
        dt = 0.02
        # 空夹: 无力矩, 指令原样通过
        self.assertEqual(gg.filter(-30.0, -40.0, 0.1, dt), -30.0)
        # 碰到物体: 力矩持续超阈值 hold_s 后, 指令封顶在 接触角 + extra
        out = None
        for _ in range(10):
            out = gg.filter(-10.0, -45.0, 0.9, dt)
        self.assertTrue(gg.contact)
        self.assertAlmostEqual(out, -25.0)
        self.assertAlmostEqual(gg.filter(-10.0, -44.0, 0.2, dt), -25.0)
        # 策略要求张开 (低于接触角 release_deg): 解除封顶
        self.assertEqual(gg.filter(-69.0, -44.0, 0.2, dt), -69.0)
        self.assertFalse(gg.contact)

    def test_short_torque_spike_is_ignored(self):
        gg = safety.GripperGuard(tau_on=0.6, hold_s=0.15)
        gg.filter(-10.0, -40.0, 1.0, 0.02)
        self.assertEqual(gg.filter(-10.0, -40.0, 0.1, 0.02), -10.0)
        self.assertFalse(gg.contact)


class Chunks(unittest.TestCase):
    def test_interpolates_within_single_chunk(self):
        b = chunking.ChunkBuffer(fps=10)
        b.add(100.0, [{"J1": 0.0}, {"J1": 1.0}, {"J1": 2.0}])
        self.assertAlmostEqual(b.action_at(100.05)["J1"], 0.5)
        self.assertAlmostEqual(b.action_at(100.2)["J1"], 2.0)
        self.assertIsNone(b.action_at(99.0))
        self.assertIsNone(b.action_at(100.31))
        self.assertAlmostEqual(b.remaining(100.1), 0.1)

    def test_temporal_ensemble_weights_older_chunk_more(self):
        b = chunking.ChunkBuffer(fps=10, m=0.5)
        b.add(0.0, [{"J1": 0.0}] * 5)
        b.add(0.1, [{"J1": 10.0}] * 5)
        w_old, w_new = 1.0, math.exp(-0.5)
        self.assertAlmostEqual(b.action_at(0.2)["J1"], 10.0 * w_new / (w_old + w_new))

    def test_prune_drops_finished_chunks_and_caps_count(self):
        b = chunking.ChunkBuffer(fps=10, max_chunks=2)
        for k in range(4):
            b.add(k * 0.1, [{"J1": float(k)}] * 3)
        self.assertEqual(len(b), 2)
        b.prune(10.0)
        self.assertEqual(len(b), 0)
        self.assertEqual(b.remaining(10.0), 0.0)

    def test_rejects_empty_chunk(self):
        with self.assertRaises(ValueError):
            chunking.ChunkBuffer().add(0.0, [])


class Client(unittest.TestCase):
    def test_decode_actions_accepts_both_keys_and_1d(self):
        self.assertEqual(client.decode_actions({"actions": [[1, 2, 3, 0.5]]}), [[1.0, 2.0, 3.0, 0.5]])
        self.assertEqual(client.decode_actions({"action": [1, 2, 3, 0.5]}), [[1.0, 2.0, 3.0, 0.5]])

    def test_decode_actions_validates(self):
        for bad in ({}, {"actions": []}, {"actions": [[1, 2]]}, {"actions": [[1, 2, 3, "x"]]},
                    {"actions": [[1, 2, 3, float("inf")]]}, {"actions": [[0, 0, 0, 0]] * 1000}):
            with self.assertRaises(client.PolicyError):
                client.decode_actions(bad)

    def test_http_client_payload_and_response(self):
        sent = {}

        def post(url, body, timeout):
            sent.update(url=url, body=json.loads(body.decode()), timeout=timeout)
            return json.dumps({"actions": [[0.1, 0.2, 0.3, 0.0]] * 3}).encode()
        c = client.HttpPolicyClient("http://gpu-host:8000", timeout=1.5, post=post)
        acts = c.infer([0.0, 1.0, -1.0, 0.0], b"\xff\xd8jpeg", "pick up the yellow block")
        self.assertEqual(len(acts), 3)
        self.assertEqual(sent["url"], "http://gpu-host:8000/infer")
        self.assertEqual(sent["timeout"], 1.5)
        self.assertEqual(sent["body"]["prompt"], "pick up the yellow block")
        self.assertEqual(sent["body"]["state"], [0.0, 1.0, -1.0, 0.0])
        self.assertTrue(sent["body"]["image_jpeg_b64"])

    def test_http_client_wraps_transport_errors(self):
        def post(url, body, timeout):
            raise OSError("connection refused")
        with self.assertRaises(client.PolicyError):
            client.HttpPolicyClient("http://x:1", post=post).infer([0, 0, 0, 0], b"", "p")


if __name__ == "__main__":
    unittest.main()
