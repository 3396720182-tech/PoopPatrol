"""VLA 观测 / 动作定义。

状态与动作同一套 4 维向量 (与 LeRobot 数据集 observation.state / action 对齐):
  [j1, j2, j3, gripper]
  j1..j3   URDF 关节角 (rad), 由编码器角经 kinematics.enc_to_q 换算; J2 已消除上电整圈差
  gripper  夹爪闭合程度 0 = 张开 (J7_OPEN) ~ 1 = 最紧指令 (J7_CLOSE), 线性映射
动作 = 绝对目标 (不是增量), 按 FPS 等间隔排成长度 CHUNK 的动作块; action[k] 对应观测时刻 + k/FPS。

上层 (grasp_servo.Robot) 的编码器读数一律是 REST 那一圈的度数, 本模块与之互转。
"""
import importlib.util, math, os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


kin = _load("vla_kin", os.path.join(os.path.dirname(_HERE), "kinematics.py"))

ROBOT_TYPE = "touch_r1"
FPS = 10                       # 观测/动作频率 (Hz)
CHUNK = 10                     # 动作块长度 (1 s)
STATE_NAMES = ("j1", "j2", "j3", "gripper")
ACTION_NAMES = STATE_NAMES
STATE_KEY = "observation.state"
IMAGE_KEY = "observation.images.wrist"
ACTION_KEY = "action"
IMAGE_HW = (180, 320)          # 录制/上传的末端相机图像尺寸 (原始 1280x720 等比缩小)

J7_OPEN = -69.0                # 与 grasp_servo.J7_OPEN 一致
J7_CLOSE = -10.0               # 与 grasp_servo.J7_CLOSE_LIMIT 一致 (夹紧扫描的最远指令)
JOINTS = ("J1", "J2", "J3", "J7")


def gripper_to_norm(j7_deg):
    g = (j7_deg - J7_OPEN) / (J7_CLOSE - J7_OPEN)
    return max(0.0, min(1.0, g))


def norm_to_gripper(g):
    g = max(0.0, min(1.0, float(g)))
    return J7_OPEN + g * (J7_CLOSE - J7_OPEN)


def enc_to_vec(enc):
    """编码器读数 dict(J1/J2/J3/J7, 度) -> 状态向量。"""
    q = kin.enc_to_q(enc)
    return [q["J1"], q["J2"], q["J3"], gripper_to_norm(enc["J7"])]


def vec_to_enc(vec, ref_enc):
    """动作向量 -> 编码器目标 dict(度)。J2 取与 ref_enc 同一圈的表示。"""
    if len(vec) != len(ACTION_NAMES):
        raise ValueError(f"动作维度 {len(vec)} != {len(ACTION_NAMES)}")
    e = kin.q_to_enc({"J1": float(vec[0]), "J2": float(vec[1]), "J3": float(vec[2])}, ref_enc)
    e["J7"] = norm_to_gripper(vec[3])
    return e


def tip_of(enc):
    """编码器目标 -> (J1 度, 尖端离 J1 轴 r 米, 尖端高度 z 米), 与 grasp_servo.Robot.tip 同口径。"""
    t = kin.fk(enc)["tip"]
    return enc["J1"], math.hypot(t[0], t[1]), t[2]
