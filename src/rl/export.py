"""RL 策略导出: 浮点权重 (.npz) -> ONNX -> 地瓜 BPU 量化编译 (.bin)。

  python3 -m rl.export onnx  --npz policy.npz --out rl_policy.onnx          # 需要 onnx (不需要 torch)
  python3 -m rl.export bpu   --onnx rl_policy.onnx --out bpu_build/          # 生成 hb_mapper 配置 + 校准数据 (numpy)
  python3 -m rl.export check --npz policy.npz --onnx rl_policy.onnx          # 需要 onnxruntime: ONNX 与 npz 逐样本对比

然后在地瓜 OpenExplorer 工具链 (Docker) 里:
  cd bpu_build && hb_mapper checker --model-type onnx --march bayes-e --model rl_policy.onnx
  hb_mapper makertbin --model-type onnx --config rl_policy_bpu.yaml       # -> model_output/rl_policy_bpu.bin
板端:
  python3 rl_run.py bench --policy rl_policy_bpu.bin --ref policy.npz    # BPU 延迟 + 与浮点模型的量化误差

ONNX 结构: obs (1, OBS_DIM, 1, 1) -> Flatten -> [Gemm -> Tanh] x N -> Gemm -> Clip[-1, 1] -> action (1, ACT_DIM)。
输入用 4 维 NCHW featuremap, 与 hb_mapper 的 featuremap 输入约定一致; 观测已在 spec 里缩放到约 [-1, 1], 不需要额外预处理。
opset 11, 只用 BPU 支持的 Gemm / Tanh / Clip / Flatten。
"""
import argparse, json, os, sys

import numpy as np

from . import env as env_mod, spec
from .policy import NumpyMLPPolicy

OPSET = 11
MARCH = "bayes-e"              # RDK X5 BPU 架构
INPUT_NAME, OUTPUT_NAME = "obs", "action"


def build_onnx(weights):
    """weights: {W0, b0, ...} -> onnx.ModelProto。"""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    layers = NumpyMLPPolicy(weights=weights).layers
    inits, nodes = [], [helper.make_node("Flatten", [INPUT_NAME], ["x0"], axis=1)]
    x = "x0"
    for i, (W, b) in enumerate(layers):
        inits += [numpy_helper.from_array(W.astype(np.float32), f"W{i}"),
                  numpy_helper.from_array(b.astype(np.float32), f"b{i}")]
        y = f"g{i}"
        nodes.append(helper.make_node("Gemm", [x, f"W{i}", f"b{i}"], [y], transB=1))
        if i < len(layers) - 1:
            nodes.append(helper.make_node("Tanh", [y], [f"h{i}"]))
            x = f"h{i}"
        else:
            x = y
    inits += [numpy_helper.from_array(np.array(-1.0, np.float32), "lo"),
              numpy_helper.from_array(np.array(1.0, np.float32), "hi")]
    nodes.append(helper.make_node("Clip", [x, "lo", "hi"], [OUTPUT_NAME]))
    graph = helper.make_graph(
        nodes, "pooppatrol_rl_motion",
        [helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, [1, spec.OBS_DIM, 1, 1])],
        [helper.make_tensor_value_info(OUTPUT_NAME, TensorProto.FLOAT, [1, spec.ACT_DIM])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="pooppatrol.rl")
    model.ir_version = 7       # 兼容 hb_mapper 自带的 onnx / onnxruntime 版本
    onnx.checker.check_model(model)
    return model


def calibration_obs(n=200, seed=0):
    """校准样本取自仿真闭环 (解析基线策略驱动 + 域随机化), 覆盖真实运行时的观测分布, 而不是均匀随机数。"""
    from .policy import BaselinePolicy
    env, pol = env_mod.ReachEnv(seed=seed, randomize=True), BaselinePolicy()
    rng = np.random.default_rng(seed)
    out, k = [], 0
    while len(out) < n:
        obs, _ = env.reset(seed=seed + k)
        k += 1
        while True:
            if rng.random() < 0.2:
                out.append(obs.copy())
            a = np.clip(np.asarray(pol.infer(obs.tolist())) + rng.normal(0, 0.2, spec.ACT_DIM), -1, 1)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc or len(out) >= n:
                break
    return np.stack(out[:n]).astype(np.float32)


def hb_mapper_yaml(onnx_name, prefix="rl_policy_bpu", cal_dir="calibration_data", working_dir="model_output"):
    return f"""# hb_mapper makertbin --model-type onnx --config {prefix}.yaml
# RL 运动策略 -> RDK X5 BPU (由 rl/export.py 生成)
model_parameters:
  onnx_model: '{onnx_name}'
  march: '{MARCH}'
  working_dir: '{working_dir}'
  output_model_file_prefix: '{prefix}'
input_parameters:
  input_name: '{INPUT_NAME}'
  input_shape: '1x{spec.OBS_DIM}x1x1'
  input_type_train: 'featuremap'
  input_layout_train: 'NCHW'
  input_type_rt: 'featuremap'
  input_layout_rt: 'NCHW'
  norm_type: 'no_preprocess'
calibration_parameters:
  cal_data_dir: '{cal_dir}'
  cal_data_type: 'float32'
  calibration_type: 'default'
compiler_parameters:
  compile_mode: 'latency'
  optimize_level: 'O3'
"""


def write_bpu_build(onnx_path, out_dir, n_cal=200, seed=0, prefix="rl_policy_bpu"):
    """在 out_dir 生成: ONNX 副本、hb_mapper yaml、calibration_data/*.bin (每个样本 1xOBS_DIMx1x1 float32)。"""
    import shutil
    os.makedirs(out_dir, exist_ok=True)
    onnx_name = os.path.basename(onnx_path)
    if os.path.abspath(onnx_path) != os.path.abspath(os.path.join(out_dir, onnx_name)):
        shutil.copyfile(onnx_path, os.path.join(out_dir, onnx_name))
    cal_dir = os.path.join(out_dir, "calibration_data")
    os.makedirs(cal_dir, exist_ok=True)
    obs = calibration_obs(n_cal, seed)
    for i, o in enumerate(obs):
        o.reshape(1, spec.OBS_DIM, 1, 1).astype(np.float32).tofile(os.path.join(cal_dir, f"obs_{i:04d}.bin"))
    yaml_path = os.path.join(out_dir, f"{prefix}.yaml")
    with open(yaml_path, "w") as f:
        f.write(hb_mapper_yaml(onnx_name, prefix))
    meta = {"obs_dim": spec.OBS_DIM, "act_dim": spec.ACT_DIM, "ctrl_hz": spec.CTRL_HZ, "n_cal": int(len(obs)),
            "obs_min": obs.min(0).round(4).tolist(), "obs_max": obs.max(0).round(4).tolist()}
    with open(os.path.join(out_dir, "build_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return yaml_path


def compare(ref, other, obs):
    """两个策略在同一批观测上的最大 / 平均绝对误差 (动作空间, [-1, 1])。"""
    d = np.array([np.abs(np.asarray(ref.infer(o.tolist())) - np.asarray(other.infer(o.tolist()))) for o in obs])
    return {"max_abs": round(float(d.max()), 5), "mean_abs": round(float(d.mean()), 5), "n": int(len(obs))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("onnx", "bpu", "check"))
    ap.add_argument("--npz")
    ap.add_argument("--onnx")
    ap.add_argument("--out")
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.mode == "onnx":
        import onnx
        model = build_onnx(NumpyMLPPolicy(a.npz).weights())
        onnx.save(model, a.out or "rl_policy.onnx")
        print("ONNX", a.out or "rl_policy.onnx")
    elif a.mode == "bpu":
        print("BPU_BUILD", write_bpu_build(a.onnx, a.out or "bpu_build", a.n_cal, a.seed))
    else:
        from .policy import OnnxPolicy
        print("CHECK", json.dumps(compare(NumpyMLPPolicy(a.npz), OnnxPolicy(a.onnx), calibration_obs(a.n_cal, a.seed))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
