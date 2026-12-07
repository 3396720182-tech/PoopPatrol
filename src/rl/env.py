"""ReachEnv: Touch R1 三轴到点仿真环境 (纯 numpy, 接口同 gymnasium: reset / step)。

建模的是板端真实执行链路, 让策略在训练时就面对上机后的约束:
  策略动作 (期望关节速度) --[推理时延 0~2 拍]--> 安全层限加速度 (同 ActionGuard 150°/s²) --> 积分成位置指令
  --> 关节跟踪 (一阶滞后 tau) + 静摩擦死区 (低速爬行 / stick-slip, 真机提速时定位到的根因) --> 实测关节角 (+ 编码器噪声)
域随机化 (randomize=True): tau、摩擦死区、时延、速度增益每回合随机, 缩小仿真到真机的差距。
工作空间与真机同一套规则 (grasp_servo.Workspace, 装狗默认参数): 越界即回合失败。

奖励: 距离惩罚 + 动作平滑惩罚 + 到点奖励; 越界惩罚 >= 剩余回合的距离惩罚 (杜绝"故意越界提前结束"); 尖端在 tol 内且速度近零连续 settle 拍 = 成功。
"""
import importlib.util, math, os

import numpy as np

from . import spec

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location("rl_gs", os.path.join(_SRC, "grasp_servo.py"))
gs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(gs)

AMAX = 150.0                   # 度/s², 同 vla.safety.DEFAULT_AMAX / grasp_servo A_JOINT_MAX
SAMPLE_RANGE = {"J1": (-150.0, -30.0), "J2": (200.0, 340.0), "J3": (10.0, 150.0)}
NOMINAL = {"tau": 0.06, "stick_deg": 0.15, "latency": 1, "gain": 1.0}


def make_workspace():
    return gs.Workspace(**spec.WORKSPACE)


def ws_reason(ws, enc, margin_z=0.0):
    """尖端是否在工作空间内: 合格返回 None, 否则返回原因。"""
    j1, r, z = spec.tip_jrz(enc)
    try:
        ws.check(j1, r, z - margin_z)
    except gs.Abort as ex:
        return str(ex)
    return None


class ReachEnv:
    def __init__(self, seed=None, randomize=True, max_steps=300, tol=0.01, settle=10, goal_span=35.0,
                 min_goal_dist=0.04, obs_noise_deg=0.05):
        self.rng = np.random.default_rng(seed)
        self.randomize, self.max_steps, self.tol, self.settle = randomize, max_steps, tol, settle
        self.span, self.min_goal_dist, self.noise = goal_span, min_goal_dist, obs_noise_deg
        self.ws = make_workspace()
        self.dt = spec.DT
        self.observation_shape = (spec.OBS_DIM,)
        self.action_shape = (spec.ACT_DIM,)

    # ------------------------------------------------------------ 采样
    def _sample_config(self, around=None):
        for _ in range(1000):
            if around is None:
                e = {n: self.rng.uniform(*SAMPLE_RANGE[n]) for n in spec.JOINTS}
            else:
                e = {n: float(np.clip(around[n] + self.rng.uniform(-self.span, self.span), *spec.LIMITS[n]))
                     for n in spec.JOINTS}
            if ws_reason(self.ws, e, margin_z=0.015) is None:
                return e
        raise RuntimeError("采样不到合格姿态")

    def _sample_params(self):
        if not self.randomize:
            return dict(NOMINAL)
        return {"tau": self.rng.uniform(0.03, 0.12), "stick_deg": self.rng.uniform(0.05, 0.3),
                "latency": int(self.rng.integers(0, 3)), "gain": self.rng.uniform(0.9, 1.1)}

    # ------------------------------------------------------------ 接口
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.p = self._sample_params()
        while True:
            start = self._sample_config()
            g = self._sample_config(around=start)
            goal = spec.tip_xyz(g)
            if math.dist(goal, spec.tip_xyz(start)) >= self.min_goal_dist:
                break
        self.q_cmd, self.q = dict(start), dict(start)
        self.v = {n: 0.0 for n in spec.JOINTS}
        self.goal = goal
        self.prev = [0.0] * spec.ACT_DIM
        self.queue = [[0.0] * spec.ACT_DIM for _ in range(self.p["latency"])]
        self.t, self.n_ok = 0, 0
        return self._obs(), {"params": dict(self.p), "goal": goal}

    def measured(self):
        """带编码器噪声的实测关节角 (策略看到的)。"""
        return {n: self.q[n] + self.rng.normal(0.0, self.noise) for n in spec.JOINTS}

    def _obs(self):
        return np.asarray(spec.make_obs(self.measured(), self.v, self.goal, self.prev), dtype=np.float32)

    def dist(self):
        return math.dist(spec.tip_xyz(self.q), self.goal)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if not np.all(np.isfinite(a)):
            raise ValueError("动作含非数")
        self.queue.append(list(a))
        applied = self.queue.pop(0)
        dt = self.dt
        for i, n in enumerate(spec.JOINTS):
            # 安全层: 限加速度 + 关节窗口 (撞窗口速度清零)
            u = applied[i] * spec.VMAX * self.p["gain"]
            v = self.v[n] + float(np.clip(u - self.v[n], -AMAX * dt, AMAX * dt))
            lo, hi = spec.LIMITS[n]
            new = min(hi, max(lo, self.q_cmd[n] + v * dt))
            self.v[n] = (new - self.q_cmd[n]) / dt
            self.q_cmd[n] = new
            # 关节跟踪: 一阶滞后 + 静摩擦死区
            e = self.q_cmd[n] - self.q[n]
            if abs(e) > self.p["stick_deg"]:
                self.q[n] += (e - math.copysign(self.p["stick_deg"], e)) * min(1.0, dt / self.p["tau"])
        self.t += 1
        d = self.dist()
        da = a - np.asarray(self.prev)
        reward = -2.0 * d - 0.05 * float(da @ da) - 0.01 * float(a @ a)
        self.prev = list(a)
        info = {"dist": d, "success": False, "violation": None}
        terminated = False
        why = ws_reason(self.ws, self.q_cmd)
        if why:
            # 越界惩罚不小于"剩余步数都停在原地"的距离惩罚, 否则策略会学到故意越界提前结束回合
            reward -= 10.0 + 2.0 * d * (self.max_steps - self.t)
            info["violation"] = why
            terminated = True
        else:
            still = max(abs(v) for v in self.v.values()) < 2.0
            self.n_ok = self.n_ok + 1 if (d < self.tol and still) else 0
            if d < self.tol:
                reward += 0.5
            if self.n_ok >= self.settle:
                reward += 10.0
                info["success"] = True
                terminated = True
        truncated = not terminated and self.t >= self.max_steps
        return self._obs(), reward, terminated, truncated, info


def evaluate(policy, episodes=50, seed=0, randomize=True, **env_kw):
    """在 ReachEnv 里跑 policy (有 infer(obs) -> action 的对象), 返回成功率 / 用时 / 越界次数。"""
    env = ReachEnv(seed=seed, randomize=randomize, **env_kw)
    ok, viol, times, finals = 0, 0, [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=seed + k)
        while True:
            obs, _, term, trunc, info = env.step(policy.infer(obs.tolist()))
            if term or trunc:
                break
        finals.append(info["dist"])
        if info["success"]:
            ok += 1
            times.append(env.t * env.dt)
        if info["violation"]:
            viol += 1
    return {"episodes": episodes, "success_rate": ok / episodes, "violations": viol,
            "mean_time_s": round(sum(times) / len(times), 3) if times else None,
            "median_final_dist_mm": round(1000 * sorted(finals)[len(finals) // 2], 2)}
