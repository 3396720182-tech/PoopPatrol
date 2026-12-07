"""RL 运动策略训练 (工作站): ReachEnv 仿真 + 域随机化 + PPO (stable-baselines3)。

  pip install "stable-baselines3>=2.3" gymnasium onnx onnxruntime
  cd src
  python3 -m rl.train --steps 3000000 --envs 16 --out runs/rl_reach          # -> runs/rl_reach/policy.npz
  python3 -m rl.export onnx --npz runs/rl_reach/policy.npz --out runs/rl_reach/rl_policy.onnx
  python3 -m rl.export bpu  --onnx runs/rl_reach/rl_policy.onnx --out runs/rl_reach/bpu_build

训练结束自动在固定种子的评估集上对比 RL 策略与解析基线 (成功率 / 到点用时 / 工作空间越界次数), 写进 eval.json。
网络: [64, 64] Tanh MLP (SB3 PPO 默认激活), 部署取确定性动作 (均值) 并夹到 [-1, 1], 与 rl.policy.NumpyMLPPolicy 逐层一致。
"""
import argparse, json, os, sys

import numpy as np

from . import env as env_mod, spec
from .policy import BaselinePolicy, NumpyMLPPolicy


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


def make_gym_env(seed, randomize=True):
    import gymnasium as gym

    class GymReach(gym.Env):
        metadata = {}

        def __init__(self):
            self.inner = env_mod.ReachEnv(seed=seed, randomize=randomize)
            self.observation_space = gym.spaces.Box(-1.5, 1.5, (spec.OBS_DIM,), np.float32)
            self.action_space = gym.spaces.Box(-1.0, 1.0, (spec.ACT_DIM,), np.float32)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            return self.inner.reset(seed=seed)

        def step(self, action):
            return self.inner.step(action)

    return GymReach()


def sb3_to_npz_weights(model):
    """SB3 PPO MlpPolicy -> {W0, b0, ...}: policy_net 的 Linear 层 + action_net。"""
    import torch.nn as nn
    lins = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)] + [model.policy.action_net]
    w = {}
    for i, l in enumerate(lins):
        w[f"W{i}"] = l.weight.detach().cpu().numpy().astype(np.float32)
        w[f"b{i}"] = l.bias.detach().cpu().numpy().astype(np.float32)
    return w


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=16, help="并行仿真环境数 (>1 时用多进程)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-randomize", action="store_true", help="关闭域随机化 (只用于对照实验)")
    ap.add_argument("--eval-episodes", type=int, default=200)
    ap.add_argument("--out", default="runs/rl_reach")
    a = ap.parse_args(argv)

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    os.makedirs(a.out, exist_ok=True)
    fns = [lambda i=i: make_gym_env(a.seed + 1000 * i, not a.no_randomize) for i in range(a.envs)]
    venv = SubprocVecEnv(fns) if a.envs > 1 else DummyVecEnv(fns)   # 1 个环境时不开子进程, 便于调试
    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=4096, gamma=0.99, gae_lambda=0.95, learning_rate=3e-4,
                ent_coef=0.0, clip_range=0.2, policy_kwargs={"net_arch": [64, 64]}, seed=a.seed, verbose=1,
                tensorboard_log=os.path.join(a.out, "tb") if _has("tensorboard") else None)
    model.learn(total_timesteps=a.steps)
    model.save(os.path.join(a.out, "ppo_model"))

    weights = sb3_to_npz_weights(model)
    meta = {"algo": "PPO", "steps": a.steps, "seed": a.seed, "randomize": not a.no_randomize,
            "obs_dim": spec.OBS_DIM, "act_dim": spec.ACT_DIM, "ctrl_hz": spec.CTRL_HZ}
    npz = os.path.join(a.out, "policy.npz")
    np.savez(npz, meta=json.dumps(meta), **weights)

    # 部署形态 (numpy 参考实现) 与 SB3 确定性动作逐样本核对, 防止导出时层序 / 激活搞错
    pol = NumpyMLPPolicy(npz)
    obs, _ = env_mod.ReachEnv(seed=123).reset()
    sb3_a = np.clip(model.predict(obs, deterministic=True)[0], -1, 1)
    assert np.allclose(sb3_a, pol.infer(obs.tolist()), atol=1e-4), "npz 导出与 SB3 输出不一致"

    ev = {"rl": env_mod.evaluate(pol, a.eval_episodes, seed=10_000),
          "baseline": env_mod.evaluate(BaselinePolicy(), a.eval_episodes, seed=10_000)}
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump({"meta": meta, "eval": ev}, f, ensure_ascii=False, indent=1)
    print("EVAL", json.dumps(ev, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
