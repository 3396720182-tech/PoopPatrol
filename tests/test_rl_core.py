"""RL 运动策略核心单测: 观测/动作定义、仿真环境、推理后端、BPU 导出配置。不连硬件, 不需要 torch / onnx / hobot_dnn。"""
import json, math, os, sys, tempfile, types, unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from rl import env as env_mod, export, policy, spec  # noqa: E402

POSE = {"J1": -90.0, "J2": 260.0, "J3": 90.0}


def random_weights(seed=0, hidden=(16, 16)):
    rng = np.random.default_rng(seed)
    dims = (spec.OBS_DIM,) + tuple(hidden) + (spec.ACT_DIM,)
    w = {}
    for i in range(len(dims) - 1):
        w[f"W{i}"] = rng.normal(0, 0.5, (dims[i + 1], dims[i])).astype(np.float32)
        w[f"b{i}"] = rng.normal(0, 0.1, dims[i + 1]).astype(np.float32)
    return w


class Spec(unittest.TestCase):
    def test_obs_shape_and_range(self):
        goal = spec.goal_from_jrz(-90.0, 0.35, -0.12)
        obs = spec.make_obs(POSE, {"J1": 45.0}, goal, [0.2, 5.0, -0.1])
        self.assertEqual(len(obs), spec.OBS_DIM)
        self.assertTrue(all(abs(x) <= 1.5 for x in obs))
        self.assertEqual(obs[3], 1.0)              # 速度夹到 1
        self.assertEqual(obs[13], 1.0)             # 上一拍动作夹到 1

    def test_decode_inverts_make_obs(self):
        goal = spec.tip_xyz({"J1": -80.0, "J2": 255.0, "J3": 95.0})
        enc, err, g = spec.decode_obs(spec.make_obs(POSE, {}, goal, [0, 0, 0]))
        for n in spec.JOINTS:
            self.assertAlmostEqual(enc[n], POSE[n], places=9)
        tip = spec.tip_xyz(POSE)
        for i in range(3):
            self.assertAlmostEqual(err[i], goal[i] - tip[i], places=9)
            self.assertAlmostEqual(g[i], goal[i], places=9)

    def test_goal_jrz_roundtrip(self):
        j1, r, z = spec.tip_jrz(POSE)
        x, y, zz = spec.goal_from_jrz(j1, r, z)
        self.assertTrue(np.allclose((x, y, zz), spec.tip_xyz(POSE), atol=1e-9))

    def test_action_to_vel_clips_and_rejects_nan(self):
        v = spec.action_to_vel([2.0, -0.5, 0.0])
        self.assertEqual(v, {"J1": spec.VMAX, "J2": -0.5 * spec.VMAX, "J3": 0.0})
        with self.assertRaises(ValueError):
            spec.action_to_vel([float("nan"), 0, 0])
        with self.assertRaises(ValueError):
            spec.action_to_vel([0, 0])


class Env(unittest.TestCase):
    def test_reset_is_deterministic_and_valid(self):
        e1, e2 = env_mod.ReachEnv(seed=3), env_mod.ReachEnv(seed=3)
        o1, i1 = e1.reset(seed=7)
        o2, i2 = e2.reset(seed=7)
        self.assertEqual(i1["goal"], i2["goal"])
        self.assertEqual(o1.shape, (spec.OBS_DIM,))
        self.assertIsNone(env_mod.ws_reason(e1.ws, e1.q_cmd))
        self.assertGreaterEqual(e1.dist(), e1.min_goal_dist)

    def test_domain_randomization_ranges(self):
        e = env_mod.ReachEnv(seed=0)
        for k in range(30):
            _, info = e.reset(seed=k)
            p = info["params"]
            self.assertTrue(0.03 <= p["tau"] <= 0.12 and 0.05 <= p["stick_deg"] <= 0.3)
            self.assertIn(p["latency"], (0, 1, 2))
        self.assertEqual(env_mod.ReachEnv(seed=0, randomize=False).reset()[1]["params"], env_mod.NOMINAL)

    def test_accel_limit_and_window(self):
        e = env_mod.ReachEnv(seed=1, randomize=False)
        e.reset(seed=1)
        e.queue = []                                # 去掉时延, 直接看限加速度
        e.step([1.0, 0.0, 0.0])
        self.assertAlmostEqual(e.v["J1"], env_mod.AMAX * e.dt, places=6)
        e.q_cmd["J1"] = spec.LIMITS["J1"][1] - 0.01
        e.v["J1"] = spec.VMAX
        e.step([1.0, 0.0, 0.0])
        self.assertLessEqual(e.q_cmd["J1"], spec.LIMITS["J1"][1])

    def test_stiction_blocks_tiny_motion(self):
        e = env_mod.ReachEnv(seed=1, randomize=False)
        e.reset(seed=1)
        q0 = dict(e.q)
        e.q_cmd = {n: q0[n] + 0.5 * env_mod.NOMINAL["stick_deg"] for n in spec.JOINTS}
        e.queue = []
        e.step([0.0, 0.0, 0.0])
        self.assertEqual(e.q, q0)

    def test_workspace_violation_terminates(self):
        e = env_mod.ReachEnv(seed=2, randomize=False)
        e.reset(seed=2)
        e.q_cmd = {"J1": -90.0, "J2": 200.0, "J3": 150.0}   # 尖端扎到地面以下
        self.assertIsNotNone(env_mod.ws_reason(e.ws, e.q_cmd))
        _, r, term, _, info = e.step([0, 0, 0])
        self.assertTrue(term)
        self.assertIsNotNone(info["violation"])
        self.assertLess(r, -9.0)

    def test_violation_penalty_exceeds_idling(self):
        """越界惩罚不小于剩余回合原地不动的距离惩罚, 故意越界不划算。"""
        e = env_mod.ReachEnv(seed=2, randomize=False)
        e.reset(seed=2)
        d0 = e.dist()
        e.q_cmd = {"J1": -90.0, "J2": 200.0, "J3": 150.0}
        _, r, term, _, _ = e.step([0, 0, 0])
        self.assertTrue(term)
        self.assertLess(r, -2.0 * d0 * (e.max_steps - 1) * 0.9)

    def test_task_is_solvable_by_analytic_baseline(self):
        """环境可解: 解析基线在域随机化下也能大概率到点 (RL 策略的对照下限)。"""
        res = env_mod.evaluate(policy.BaselinePolicy(), episodes=30, seed=0)
        self.assertGreaterEqual(res["success_rate"], 0.75)
        self.assertLess(res["median_final_dist_mm"], 10.0)

    def test_reward_prefers_closer(self):
        e = env_mod.ReachEnv(seed=4, randomize=False)
        obs, _ = e.reset(seed=4)
        pol = policy.BaselinePolicy()
        rewards = []
        for _ in range(60):
            obs, r, term, trunc, _ = e.step(pol.infer(obs.tolist()))
            rewards.append(r)
            if term or trunc:
                break
        self.assertGreater(np.mean(rewards[-5:]), np.mean(rewards[:5]))


class Policies(unittest.TestCase):
    def test_numpy_mlp_matches_manual_forward(self):
        w = random_weights()
        p = policy.NumpyMLPPolicy(weights=w)
        x = np.linspace(-1, 1, spec.OBS_DIM).astype(np.float32)
        h = np.tanh(w["W0"] @ x + w["b0"])
        h = np.tanh(w["W1"] @ h + w["b1"])
        y = np.clip(w["W2"] @ h + w["b2"], -1, 1)
        self.assertTrue(np.allclose(p.infer(x.tolist()), y, atol=1e-6))

    def test_numpy_mlp_rejects_wrong_dims(self):
        w = random_weights()
        w["W0"] = w["W0"][:, :5]
        with self.assertRaises(policy.PolicyLoadError):
            policy.NumpyMLPPolicy(weights=w)

    def test_numpy_mlp_rejects_mismatched_hidden_layers(self):
        w = random_weights()
        w["W1"] = w["W1"][:, :7]
        with self.assertRaises(policy.PolicyLoadError):
            policy.NumpyMLPPolicy(weights=w)

    def test_nan_output_is_not_silently_clipped(self):
        w = random_weights()
        w["b2"] = np.array([np.nan, 0, 0], np.float32)
        with self.assertRaises(ValueError):
            policy.NumpyMLPPolicy(weights=w).infer([0.0] * spec.OBS_DIM)

    def test_npz_roundtrip_and_loader_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.npz")
            np.savez(path, meta=json.dumps({"algo": "PPO"}), **random_weights())
            p = policy.load_policy(path)
            self.assertEqual(p.name, "npz")
            self.assertEqual(p.meta["algo"], "PPO")
            self.assertEqual(policy.load_policy("baseline").name, "baseline")
            with self.assertRaises(policy.PolicyLoadError):
                policy.load_policy(os.path.join(d, "missing.bin"))
            bad = os.path.join(d, "p.pt")
            Path(bad).write_bytes(b"x")
            with self.assertRaises(policy.PolicyLoadError):
                policy.load_policy(bad)

    def test_bpu_backend_with_fake_hobot_dnn(self):
        ref = policy.NumpyMLPPolicy(weights=random_weights())
        seen = {}

        class FakeModel:
            def forward(self, x):
                seen["shape"], seen["dtype"] = x.shape, x.dtype
                y = np.asarray(ref.infer(x.reshape(-1).tolist()), np.float32).reshape(1, spec.ACT_DIM)
                return [types.SimpleNamespace(buffer=y)]

        dnn = types.SimpleNamespace(load=lambda path: [FakeModel()])
        bpu = policy.BpuPolicy("model.bin", dnn=dnn)
        obs = [0.1] * spec.OBS_DIM
        self.assertEqual(bpu.infer(obs), ref.infer(obs))
        self.assertEqual(seen["shape"], (1, spec.OBS_DIM, 1, 1))
        self.assertEqual(seen["dtype"], np.float32)

    def test_bpu_backend_without_hobot_dnn_fails_clearly(self):
        sys.modules.pop("hobot_dnn", None)
        with self.assertRaises(policy.PolicyLoadError):
            policy.BpuPolicy("model.bin")

    def test_baseline_moves_tip_toward_goal(self):
        goal = spec.tip_xyz({"J1": -80.0, "J2": 255.0, "J3": 95.0})
        a = policy.BaselinePolicy().infer(spec.make_obs(POSE, {}, goal, [0, 0, 0]))
        self.assertLessEqual(max(abs(x) for x in a), 1.0 + 1e-9)
        nxt = {n: POSE[n] + 0.01 * a[i] * spec.VMAX for i, n in enumerate(spec.JOINTS)}
        self.assertLess(math.dist(spec.tip_xyz(nxt), goal), math.dist(spec.tip_xyz(POSE), goal))


class Export(unittest.TestCase):
    def test_calibration_obs_from_closed_loop(self):
        obs = export.calibration_obs(n=50, seed=1)
        self.assertEqual(obs.shape, (50, spec.OBS_DIM))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.all(np.abs(obs) <= 1.5))
        self.assertGreater(obs[:, 6:9].std(), 0.01)    # 尖端误差有分布, 不是一堆零

    def test_bpu_build_dir(self):
        with tempfile.TemporaryDirectory() as d:
            onnx = os.path.join(d, "rl_policy.onnx")
            Path(onnx).write_bytes(b"fake-onnx")
            out = os.path.join(d, "build")
            yaml = export.write_bpu_build(onnx, out, n_cal=12, seed=0)
            text = Path(yaml).read_text()
            for key in ("march: 'bayes-e'", "onnx_model: 'rl_policy.onnx'", f"input_shape: '1x{spec.OBS_DIM}x1x1'",
                        "input_type_rt: 'featuremap'", "norm_type: 'no_preprocess'", "cal_data_type: 'float32'"):
                self.assertIn(key, text)
            cal = sorted(os.listdir(os.path.join(out, "calibration_data")))
            self.assertEqual(len(cal), 12)
            x = np.fromfile(os.path.join(out, "calibration_data", cal[0]), np.float32)
            self.assertEqual(x.size, spec.OBS_DIM)
            self.assertTrue(os.path.exists(os.path.join(out, "rl_policy.onnx")))
            meta = json.loads(Path(out, "build_meta.json").read_text())
            self.assertEqual(meta["n_cal"], 12)

    def test_compare_reports_error(self):
        a = policy.NumpyMLPPolicy(weights=random_weights(0))
        res = export.compare(a, a, export.calibration_obs(n=10))
        self.assertEqual(res["max_abs"], 0.0)


try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False


@unittest.skipUnless(HAVE_ORT, "需要 onnx + onnxruntime")
class OnnxExport(unittest.TestCase):
    def test_onnx_matches_numpy_reference(self):
        import onnx
        w = random_weights(5, hidden=(64, 64))
        model = export.build_onnx(w)
        ops = {n.op_type for n in model.graph.node}
        self.assertLessEqual(ops, {"Flatten", "Gemm", "Tanh", "Clip"})
        self.assertEqual(model.opset_import[0].version, export.OPSET)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.onnx")
            onnx.save(model, path)
            res = export.compare(policy.NumpyMLPPolicy(weights=w), policy.load_policy(path), export.calibration_obs(40))
        self.assertLess(res["max_abs"], 1e-5)


if __name__ == "__main__":
    unittest.main()
