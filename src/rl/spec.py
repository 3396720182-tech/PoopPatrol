"""RL 运动策略的观测 / 动作定义。

角度一律用编码器角 (度, J2 为 REST 那一圈, 与 grasp_servo.Robot.cmd() 同口径); 尖端位置为 base 坐标 (m)。

观测 (OBS_DIM = 15, 已缩放到约 [-1, 1], 推理端不再做归一化, 便于 BPU int8 量化):
  [0:3]   关节位置   (q - Q_CENTER) / Q_HALF
  [3:6]   关节速度   当前指令速度 / VMAX
  [6:9]   尖端误差   (goal - tip) / ERR_SCALE, 夹到 [-1, 1]
  [9:12]  目标位置   goal / GOAL_SCALE
  [12:15] 上一拍动作
动作 (ACT_DIM = 3): J1/J2/J3 期望关节速度, [-1, 1] x VMAX (度/s)。夹爪不归 RL 管, 仍由力觉夹取流程负责。
"""
import importlib.util, math, os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


kin = _load("rl_kin", os.path.join(os.path.dirname(_HERE), "kinematics.py"))

JOINTS = ("J1", "J2", "J3")
CTRL_HZ = 50
DT = 1.0 / CTRL_HZ
OBS_DIM = 15
ACT_DIM = 3
VMAX = 30.0                    # 度/s, 与 vla.safety.DEFAULT_VMAX 一致, 低于 grasp_servo 关节峰速 45°/s

# 关节窗口 (编码器角): J1 装狗右侧窗口, J2/J3 同 grasp_servo.joint_abs_lims(0)
LIMITS = {"J1": (-160.0, 5.0), "J2": (160.0, 380.0), "J3": (-1.0, 160.0)}
Q_CENTER = {n: (lo + hi) / 2 for n, (lo, hi) in LIMITS.items()}
Q_HALF = {n: (hi - lo) / 2 for n, (lo, hi) in LIMITS.items()}
ERR_SCALE = 0.25               # m
GOAL_SCALE = 0.5               # m

# 工作空间, 与 vla_run / grasp_servo 装狗默认参数一致 (z_floor 地面上方 2 mm, 底座平面以下离 J1 轴 >= 0.22 m)
WORKSPACE = {"j1_min": -160.0, "j1_max": 5.0, "z_floor": -0.165, "z_side": 0.0, "r_side": 0.22}


def tip_xyz(enc):
    """编码器角 dict -> 尖端 base 坐标 (x, y, z)。"""
    return kin.fk(enc)["tip"]


def tip_jrz(enc):
    """编码器角 dict -> (J1 度, 离 J1 轴 r, 高度 z), 与 grasp_servo.Robot.tip 同口径。"""
    x, y, z = tip_xyz(enc)
    return enc["J1"], math.hypot(x, y), z


def goal_from_jrz(j1_deg, r, z):
    """(J1 度, r, z) -> base 坐标 (x, y, z), 与 grasp_servo 的目标表示互转。"""
    a = math.radians(j1_deg)
    return (r * math.cos(a), r * math.sin(a), z)


def _clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def make_obs(enc, vel_dps, goal, prev_action):
    """enc: 编码器角 dict; vel_dps: 当前指令速度 dict (度/s); goal: (x, y, z); prev_action: 长度 3。"""
    tip = tip_xyz(enc)
    obs = [(enc[n] - Q_CENTER[n]) / Q_HALF[n] for n in JOINTS]
    obs += [_clip(vel_dps.get(n, 0.0) / VMAX) for n in JOINTS]
    obs += [_clip((g - t) / ERR_SCALE) for g, t in zip(goal, tip)]
    obs += [g / GOAL_SCALE for g in goal]
    obs += [_clip(float(a)) for a in prev_action]
    return obs


def decode_obs(obs):
    """make_obs 的逆 (用于联调用的解析策略): -> (enc dict, 尖端误差 (m, 已夹限), goal)。"""
    enc = {n: obs[i] * Q_HALF[n] + Q_CENTER[n] for i, n in enumerate(JOINTS)}
    err = tuple(obs[6 + i] * ERR_SCALE for i in range(3))
    goal = tuple(obs[9 + i] * GOAL_SCALE for i in range(3))
    return enc, err, goal


def action_to_vel(action):
    """策略输出 -> 关节期望速度 dict (度/s)。非数抛 ValueError, 由调用方当作不安全处理。"""
    if len(action) != ACT_DIM:
        raise ValueError(f"动作维度 {len(action)} != {ACT_DIM}")
    out = {}
    for n, a in zip(JOINTS, action):
        a = float(a)
        if not math.isfinite(a):
            raise ValueError("动作含非数")
        out[n] = _clip(a) * VMAX
    return out
