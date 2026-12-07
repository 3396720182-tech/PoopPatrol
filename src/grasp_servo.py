#!/usr/bin/env python3
"""末端相机视觉伺服抓取黄色物体 (板端单进程: 相机 + HSV 黄色检测 + 电机控制)。

思路 (用户 2026-12-07):
  J1 左右转把黄色物体对到画面目标列; J2/J3 (经 kinematics IK 做前探 r / 升降 z) 逼近;
  物体在画面里占到参考大小即停; J7 夹紧时检测力矩爬升判定夹住, 不再加力。
  初始位 = 折叠姿态 + J3 稍外抬; 看不到就继续抬 J3 扩大视野。不需要外部相机和场景标定。
参考特征 (ref): 机械臂自己到示教抓取点上方/抓取点拍图记录 (对准目标与“夹得住”的大小)。
图像雅可比: 每次运行开始时自动小幅试探 J1 与 r 测得, 不人工标定。

子命令 (板端, 与 touch3_keys.py / kinematics.py 同目录):
  vision  --seconds N            只看相机, 不碰电机
  ref     --grasp J1,J2,J3       到示教抓取点上方/抓取点拍参考, 回折叠
  run     --ref ref.json         完整视觉伺服抓取一轮
安全: 继承驱动的使能确认/力矩/卡滞/超时失能; 另加工作空间(尖端高度/半径/J1 范围)、
速度上限、视觉丢失中止、总时限; 任何异常 -> 尝试收回折叠 -> 失能。
"""
import argparse, importlib.util, json, math, os, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


kin = _load("kin", "kinematics.py")

REST = {"J1": 0.30, "J2": 274.86, "J3": 0.30}
J7_OPEN = -69.0


def j1_driver_lims(j1_min, j1_max, margin=2.0, urdf=161.5):
    """驱动层 J1 绝对限位(度): 窗口外留 margin, 且不超出 URDF ±161.8°。替代驱动默认的 起点±rng。"""
    return max(j1_min - margin, -urdf), min(j1_max + margin, urdf)


def rest_plan(j1, r, z, z_safe=0.10, r_out=0.15):
    """回零位分段: 伸出且低于 z_safe 时先竖直升到 z_safe; 再在当前 J1 折叠 J2/J3; 最后在折叠位转 J1。
    避免关节插值时 J1 大转角与折叠同时发生, 尖端扫过底座下方的狗身。"""
    steps = []
    if r >= r_out and z < z_safe:
        steps.append(("lift", z_safe - z))
    return steps + [("fold",), ("j1",)]


def j2_turn_offset(raw_deg):
    """J2 原始编码器读数 -> 与 REST 同一圈所需加的整圈偏移(度)。J2 合法区间约 [159, 381](REST 那一圈),
    上电后原始表示可能差整圈 (2026-12-07 装狗重新上电后折叠位读 -77.76)。"""
    return 360.0 * round((REST["J2"] - raw_deg) / 360.0)
J7_CLOSE_LIMIT = -10.0       # 夹紧扫描的最远指令 (历史读数行程至少到 -8)
DT = 0.02                    # 50 Hz 运动循环


# ---------------------------------------------------------------- 纯逻辑 (可离线测试)
class Abort(Exception):
    pass


# 喊停 (鼠标左键 -> mouse_trigger 发 SIGUSR1): 不在半路急刹, 而是在动作边界抛一次 Abort ——
# move_joints / path_move 段开始前; track 中途先按加速度限幅减速到 0 再抛。之后 safe_retreat 正常收回零位。
STOP = {"req": False, "fired": False}


def request_stop(*_):
    STOP["req"] = True


def stop_point():
    if STOP["req"] and not STOP["fired"]:
        STOP["fired"] = True
        raise Abort("用户喊停 (鼠标左键)")


ARM_LOCK = "/tmp/touchr1-arm.lock"


def take_arm_lock(path=ARM_LOCK):
    """同一时间只允许一个进程控制机械臂 (按键触发与 SSH 手动运行互斥)。返回需保持打开的文件对象。"""
    import fcntl
    f = open(path, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise Abort("机械臂正被另一个程序控制")
    return f


def solve2(J, e):
    """解 2x2 J * x = e。"""
    (a, b), (c, d) = J
    det = a * d - b * c
    if abs(det) < 1e-12:
        raise Abort("图像雅可比奇异")
    return ((d * e[0] - b * e[1]) / det, (-c * e[0] + a * e[1]) / det)


def jacobian_ok(J, max_coupling=0.1, min_r_gain=0.9):
    """装狗实测正常值: |J01|/J11 <= 0.05, J11 1.2~1.5 (dog3/5/6/7); 异常值出现在目标被画面裁切时(dog8 0.15 / 0.83)。"""
    return J[1][1] >= min_r_gain and abs(J[0][1]) <= max_coupling * J[1][1]


def estimate_jacobian(f0, f_j1, f_r, d_j1, d_r):
    """由试探前后特征估计 [[dcx/dJ1, dcx/dr], [dcy/dJ1, dcy/dr]] (J1 度, r 米)。"""
    J = [[(f_j1["cx"] - f0["cx"]) / d_j1, (f_r["cx"] - f0["cx"]) / d_r],
         [(f_j1["cy"] - f0["cy"]) / d_j1, (f_r["cy"] - f0["cy"]) / d_r]]
    (a, b), (c, d) = J
    det = a * d - b * c
    # 要求两个试探各自产生足够图像位移, 且两方向不共线
    if math.hypot(a, c) * d_j1 < 0.01 or math.hypot(b, d) * d_r < 0.01:
        raise Abort(f"试探引起的图像位移太小, J={J}")
    if abs(det) < 0.2 * math.hypot(a, c) * math.hypot(b, d):
        raise Abort(f"J1 与前探在图像中几乎共线, J={J}")
    return J


def servo_velocity(J, err, gain, vmax_j1, vmax_r):
    """IBVS: u = -gain * J^-1 * err, 限幅。返回 (dJ1/dt 度/s, dr/dt m/s)。"""
    x = solve2(J, err)
    vj1 = max(-vmax_j1, min(vmax_j1, -gain * x[0]))
    vr = max(-vmax_r, min(vmax_r, -gain * x[1]))
    return vj1, vr


ACC_J1 = 40.0      # 度/s^2   笛卡尔跟踪的加速度上限 (平滑, 避免一顿一顿带着狗晃); 实际用 acc_lims() 按 SPEED 放大
ACC_RZ = 0.08      # m/s^2
SPEED = 1.0        # 全局速度系数(--speed, 默认 4): 各项速度/加速度按此放大并各自封顶; 1 = 2026-12-07 dog7 及以前的节奏
V_JOINT_MAX, A_JOINT_MAX = 45.0, 150.0   # move_joints 关节峰速 度/s, 峰加速度 度/s^2 (封顶)


def spd(v, cap):
    """按 SPEED 放大并封顶。"""
    return min(v * SPEED, cap)


def acc_lims():
    return spd(ACC_J1, 150.0), spd(ACC_RZ, 0.3), spd(ACC_RZ, 0.3)


def wait_s(t, floor=0.1):
    """静止等待时间按 SPEED 缩短, 不低于 floor。"""
    return max(floor, t / SPEED)


def accel_limit(v_prev, v_tgt, a_max, dt):
    return v_prev + max(-a_max * dt, min(a_max * dt, v_tgt - v_prev))


def smooth_profile(s):
    """五次 smootherstep: 返回 (位置比例, d位置/ds)。起止速度、加速度都为 0 (提速后不在起停处冲击)。
    峰值 d位置/ds = 1.875 (s=0.5), 峰值加速度系数 5.77。"""
    s = max(0.0, min(1.0, s))
    return s * s * s * (10 - 15 * s + 6 * s * s), 30 * s * s * (1 - s) * (1 - s)


def descend_vz(err, speed, z, z_stop, e_full=0.04, e_zero=0.08, slow_zone=0.03, min_frac=0.25):
    """下压竖直速度: 对准误差 <=e_full 全速, >=e_zero 停, 之间线性; 距停止高度 slow_zone 内减速到 min_frac。"""
    k_err = max(0.0, min(1.0, (e_zero - err) / (e_zero - e_full)))
    k_z = max(min_frac, min(1.0, (z - z_stop) / slow_zone))
    return -speed * k_err * k_z


def joint_abs_lims(j2_off):
    """驱动层 J2/J3 绝对限位(原始编码器, 度)。J2 规范值 [160, 380] 即 URDF [-20°, 200°]; J3 [-1, 160]
    (折叠硬限位约 -0.1~-0.65)。替代 起点±100°: dog4 远处物体需 J3≈106°, 被截在 100.3° 中止。"""
    return {"J2": (160.0 - j2_off, 380.0 - j2_off), "J3": (-1.0, 160.0)}


def descent_target(ref, area):
    """下压过程中按面积进度在 above/grasp 参考特征间插值目标像素。"""
    a0, a1 = ref["above"]["area"], ref["grasp"]["area"]
    s = 0.0 if a1 <= a0 else max(0.0, min(1.0, (area - a0) / (a1 - a0)))
    return (ref["above"]["cx"] + s * (ref["grasp"]["cx"] - ref["above"]["cx"]),
            ref["above"]["cy"] + s * (ref["grasp"]["cy"] - ref["above"]["cy"]), s)


class GripDetector:
    """夹爪接触检测: 力矩超过阈值持续 hold_s, 或跟踪滞后超过 lag_deg 持续 hold_s。"""

    def __init__(self, tau_on=0.6, lag_deg=4.0, hold_s=0.15):
        self.tau_on, self.lag, self.hold = tau_on, lag_deg, hold_s
        self.t = 0.0

    def update(self, tau, q_deg, cmd_deg, dt):
        hit = abs(tau) >= self.tau_on or (cmd_deg - q_deg) >= self.lag
        self.t = self.t + dt if hit else 0.0
        return self.t >= self.hold


class Workspace:
    def __init__(self, j1_min=-90.0, j1_max=90.0, z_floor=0.008, r_min_low=0.12, z_low=0.06,
                 r_max=0.52, z_max=0.40, z_side=None, r_side=0.22):
        self.j1_min, self.j1_max = j1_min, j1_max
        self.z_side, self.r_side = z_side, r_side   # 装狗: 低于 z_side(底座平面)时须离 J1 轴 >= r_side, 避开狗身
        self.z_floor, self.r_min_low, self.z_low, self.r_max, self.z_max = z_floor, r_min_low, z_low, r_max, z_max

    def check(self, j1, r, z):
        if not self.j1_min - 1e-6 <= j1 <= self.j1_max + 1e-6:
            raise Abort(f"J1 {j1:.1f}° 超出允许窗口 [{self.j1_min}, {self.j1_max}]")
        if z < self.z_floor:
            raise Abort(f"尖端高度 {z * 1000:.0f} mm 低于下限 {self.z_floor * 1000:.0f} mm")
        if z > self.z_max or r > self.r_max:
            raise Abort(f"尖端 r={r * 1000:.0f} z={z * 1000:.0f} mm 超出工作空间")
        if z < self.z_low and r < self.r_min_low:
            raise Abort(f"低位时尖端离 J1 轴仅 {r * 1000:.0f} mm")
        if self.z_side is not None and z < self.z_side and r < self.r_side:
            raise Abort(f"低于底座平面时尖端离 J1 轴仅 {r * 1000:.0f} mm (须 >= {self.r_side * 1000:.0f}, 避开狗身)")
        if r < 0.015:
            raise Abort("尖端过于靠近 J1 轴")


def avg_features(fs):
    fs = [f for f in fs if f]
    if not fs:
        return None
    out = {k: sum(f[k] for f in fs) / len(fs) for k in ("cx", "cy", "area")}
    out.update(clipped=any(f["clipped"] for f in fs), n=len(fs))
    return out


# ---------------------------------------------------------------- 视觉
YELLOW = ((18, 45, 70), (40, 255, 255))   # S 70->45: 装狗后地面强光过曝, 物体 S 中位 62~70 (2026-12-07 survey1)
ORANGE = ((2, 120, 90), (16, 255, 255))


def shape_ok(a, w, h, hull_area, min_solidity, min_fill, aspect):
    return (a / max(hull_area, 1e-9) >= min_solidity and a / max(w * h, 1) >= min_fill
            and aspect[0] <= w / max(h, 1) <= aspect[1])


def detect_union(frame, cv2, np, hsv_range, min_area=0.002):
    """所有该颜色像素的整体质心/包围盒(用于橙桶: 被夹物体遮住桶中部时, 可见桶沿被切成多块)。"""
    small = cv2.resize(frame, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_range[0], hsv_range[1])
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] < min_area * 320 * 180:
        return None
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return {"cx": m["m10"] / m["m00"] / 320 - 0.5, "cy": m["m01"] / m["m00"] / 180 - 0.5,
            "area": m["m00"] / (320 * 180), "bbox": [x0 / 320, y0 / 180, (x1 - x0 + 1) / 320, (y1 - y0 + 1) / 180],
            "clipped": bool(x0 <= 0 or y0 <= 0 or x1 >= 319 or y1 >= 179)}


def detect(frame, cv2, np, min_area=0.002, hsv_range=YELLOW, min_solidity=0.0, min_fill=0.0, aspect=(0.0, 99.0)):
    """HSV 指定颜色中满足形状约束的最大连通域。返回归一化中心 (cx,cy ∈ [-0.5,0.5])、面积比例、是否被边缘裁切。
    形状约束用于排除地面黄黑警示胶带(实测凸度 0.55-0.65、填充 0.3-0.6、宽高比常>2; 物体约 0.98/0.8/0.9-1.4)。"""
    small = cv2.resize(frame, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_range[0], hsv_range[1])
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    def pick(m):
        cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        for cand in sorted(cnts, key=cv2.contourArea, reverse=True):
            a = cv2.contourArea(cand)
            if a < min_area * 320 * 180:
                return None
            x, y, w, h = cv2.boundingRect(cand)
            if shape_ok(a, w, h, cv2.contourArea(cv2.convexHull(cand)), min_solidity, min_fill, aspect):
                return cand
        return None
    c = pick(mask)
    if c is None:
        # 补检: 物体在地面亮斑里过曝时中心发白(V≈255, S<45), 黄色掩码成缺口圆环, 凸度 0.68 被形状过滤拒掉(dog14 对准时丢失)。
        # 只在原检测为空时: 把紧挨黄色像素的过曝近白像素补进来并闭合小缺口, 形状过滤不变。
        # 板端 119 张历史图验证: 只新增 dog14/abort.jpg 一处(位置正确), 原来能检到的图结果不变。
        bright = cv2.inRange(hsv, (0, 0, 235), (180, 80, 255))
        near = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        m2 = cv2.bitwise_or(mask, cv2.bitwise_and(bright, near))
        m2 = cv2.morphologyEx(m2, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        c = pick(m2)
    if c is None:
        return None
    a = cv2.contourArea(c)
    m = cv2.moments(c)
    x, y, w, h = cv2.boundingRect(c)
    return {"cx": m["m10"] / m["m00"] / 320 - 0.5, "cy": m["m01"] / m["m00"] / 180 - 0.5,
            "area": a / (320 * 180), "bbox": [x / 320, y / 180, w / 320, h / 180],
            "clipped": x <= 0 or y <= 0 or x + w >= 320 or y + h >= 180}


def ring_white_fraction(frame, feat, cv2, np, margin=0.12):
    """被夹物体周围一圈(左右与前方, 不含下方夹指区)中白色像素比例。用于判断落点是否已离开白纸。"""
    small = cv2.resize(frame, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 60)
    x, y, w, h = feat["bbox"]
    x0, x1 = max(0.0, x - margin), min(1.0, x + w + margin)
    y0, y1 = max(0.0, y - margin), min(1.0, y + h * 0.6)
    X0, X1, Y0, Y1 = int(x0 * 320), int(x1 * 320), int(y0 * 180), int(y1 * 180)
    m = np.zeros((180, 320), bool)
    m[Y0:Y1, X0:X1] = True
    m[int(y * 180):int((y + h) * 180) + 1, int(x * 320):int((x + w) * 320) + 1] = False   # 去掉物体本身
    # 物体正下方、两指之间的窄条(夹指在物体左右两侧之外): run3 落点白纸边缘就在这里
    m[int((y + h) * 180):min(180, int((y + h + margin) * 180)), int(x * 320):int((x + w) * 320) + 1] = True
    n = int(m.sum())
    return 1.0 if n < 50 else float(white[m].sum()) / n


def ring_orange_fraction(frame, feat, cv2, np, margin=0.6):
    """黄色目标包围盒外扩 margin 倍的一圈里橙色像素比例。框(橙色)里的物体被橙色包围:
    实测在框里 0.24(3 张), 地面 21 轮找到时 ≤ 0.09。用于搜索时忽略已放进框里的物体(dog15 误把框里的物体当目标)。"""
    small = cv2.resize(frame, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    x, y, w, h = [int(round(v * k)) for v, k in zip(feat["bbox"], (320, 180, 320, 180))]
    mx, my = int(w * margin) + 2, int(h * margin) + 2
    X0, Y0, X1, Y1 = max(0, x - mx), max(0, y - my), min(320, x + w + mx), min(180, y + h + my)
    o = cv2.inRange(hsv[Y0:Y1, X0:X1], ORANGE[0], ORANGE[1]) > 0
    ring = np.ones_like(o)
    ring[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = False
    return float(o[ring].mean()) if ring.any() else 0.0


IN_BOX_ORANGE = 0.15


def plan_dark_spot(frame, feat, cv2, np, jaw_y=0.62, clear_scale=0.75):
    """在物体未被夹持的画面里找离物体最近、且四周 clear 半径内全为深色的点。
    返回 (cx, cy) 归一化坐标与所需净空半径, 找不到返回 None。深色: V<90 且非白。"""
    small = cv2.resize(frame, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    dark = ((hsv[:, :, 2] < 90).astype(np.uint8))
    dark[int(jaw_y * 180):, :] = 0                      # 夹指区(黑色)不可当落点
    dark[0, :] = dark[-1, :] = 0
    dark[:, 0] = dark[:, -1] = 0
    dt = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
    x, y, w, h = feat["bbox"]
    R = clear_scale * max(w * 320, h * 180)             # 物体半径 + 余量 (像素, 320x180)
    ys, xs = np.nonzero(dt >= R)
    if len(xs) == 0:
        return None
    ox, oy = (feat["cx"] + 0.5) * 320, (feat["cy"] + 0.5) * 180
    i = int(np.argmin((xs - ox) ** 2 + (ys - oy) ** 2))
    return (xs[i] / 320 - 0.5, ys[i] / 180 - 0.5, R)


class Camera:
    def __init__(self, dev="/dev/video0", w=1280, h=720):
        import cv2, numpy as np
        self.cv2, self.np = cv2, np
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.frame, self.t, self.seq, self.feat = None, 0.0, 0, None
        self.feat_s = self.feat_o = None
        self.want_orange = False
        self.run = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            feat = detect(f, self.cv2, self.np, 0.002, YELLOW, min_solidity=0.75)
            feat_s = detect(f, self.cv2, self.np, 0.002, YELLOW, min_solidity=0.85, min_fill=0.62, aspect=(0.5, 2.0))
            feat_o = detect_union(f, self.cv2, self.np, ORANGE) if self.want_orange else None
            with self.lock:
                self.frame, self.t, self.feat, self.feat_s, self.feat_o = f, time.time(), feat, feat_s, feat_o
                self.seq += 1

    def latest(self, key="feat"):
        with self.lock:
            return self.seq, self.t, getattr(self, key), self.frame

    def wait_new(self, after_seq, timeout=1.0, key="feat"):
        t0 = time.time()
        while time.time() - t0 < timeout:
            s, t, f, fr = self.latest(key)
            if s > after_seq:
                return s, t, f, fr
            time.sleep(0.005)
        raise Abort("相机超时无新帧")

    def sample(self, n=5, settle=0.0, key="feat"):
        time.sleep(settle)
        s = self.latest()[0]
        out = []
        for _ in range(n):
            s, _, f, _ = self.wait_new(s, key=key)
            out.append(f)
        return avg_features(out)

    def ring_orange(self, key="feat_s"):
        _, _, f, fr = self.latest(key)
        if f is None or fr is None:
            return None
        return ring_orange_fraction(fr, f, self.cv2, self.np)

    def ring_white(self):
        s, _, f, fr = self.latest()
        if f is None or fr is None:
            return None
        return ring_white_fraction(fr, f, self.cv2, self.np)

    def save(self, path, note=""):
        _, _, f, fr = self.latest()
        if fr is None:
            return
        img = fr.copy()
        if f:
            H, W = img.shape[:2]
            x, y, w, h = f["bbox"]
            self.cv2.rectangle(img, (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H)), (0, 0, 255), 2)
            self.cv2.circle(img, (int((f["cx"] + .5) * W), int((f["cy"] + .5) * H)), 6, (0, 0, 255), -1)
        self.cv2.putText(img, note, (10, 30), self.cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        self.cv2.imwrite(path, img)

    def close(self):
        self.run = False
        self.th.join(2.0)          # 等采集线程退出 cap.read() 再释放, 否则 OpenCV C++ terminate
        self.cap.release()


# ---------------------------------------------------------------- 机械臂
class Robot:
    def __init__(self, drv, can="can1", rng=75.0, ws=None, log=None, j1_lim=None):
        self.drv = drv
        bus = drv.Bus(can)
        joints = {n: drv.Joint(n, drv.SPEC[n]) for n in drv.SPEC}
        for jt in joints.values():
            if not jt.load(bus):
                raise Abort(f"{jt.name} 无回复")
        lims = {"J1": tuple(math.radians(v) for v in j1_lim)} if j1_lim else None
        self.ctl = drv.Ctl(bus, joints, rng, lims=lims)
        self.ctl.hold_only = True
        self.ctl.refresh()
        if any(time.time() - jt.last_rx > 0.5 or jt.err != 0 for jt in joints.values()):
            raise Abort("启动前须四电机反馈新鲜且全部失能")
        self.off = self._turn_offsets(joints)   # 上层一律用 REST 那一圈的读数, 下发时换回原始
        for n, (lo, hi) in joint_abs_lims(self.off["J2"]).items():
            self.ctl.lims[n] = (math.radians(lo), math.radians(hi))
        self.th = threading.Thread(target=self.ctl.loop, daemon=True)
        self.th.start()
        self.ws, self.log = ws, log if log is not None else []

    @staticmethod
    def _turn_offsets(joints):
        return {n: (j2_turn_offset(math.degrees(jt.q)) if n == "J2" else 0.0) for n, jt in joints.items()}

    # 读数 (度, J2 已换算到 REST 那一圈)
    def enc(self):
        return {n: math.degrees(jt.q) + self.off[n] for n, jt in self.ctl.j.items()}

    def cmd(self):
        return {n: math.degrees(jt.cmd) + self.off[n] for n, jt in self.ctl.j.items()}

    def ok(self):
        return self.ctl.enabled and not self.ctl.fault

    def guard(self):
        if not self.ok():
            raise Abort("驱动故障/已失能: " + (self.ctl.fault or "未使能"))

    def enable(self):
        if not self.ctl.enable():
            raise Abort("使能失败: " + self.ctl.fault)
        with self.ctl.lock:
            self.ctl.external = True

    def _set(self, tgt_deg, vel_dps):
        with self.ctl.lock:
            for n, v in tgt_deg.items():
                jt = self.ctl.j[n]
                new = math.radians(v - self.off[n])
                if abs(new - jt.cmd) > math.radians(3.0):
                    raise Abort(f"{n} 单步指令跳变 {math.degrees(new - jt.cmd):.1f}°")
                jt.cmd = new
                jt.cmd_v = math.radians(vel_dps.get(n, 0.0))
                jt.cmd_t = time.time()   # 驱动据此在 250 Hz 帧之间插值 (见 touch3_keys EXTRAP_MAX)

    def tip(self, e=None):
        e = e or self.cmd()
        t = kin.fk(e)["tip"]
        return e["J1"], math.hypot(t[0], t[1]), t[2]

    def ik_rz(self, j1, r, z, ref):
        if self.ws:
            self.ws.check(j1, r, z)
        a = math.radians(j1)
        try:
            return kin.ik((r * math.cos(a), r * math.sin(a), z), ref)
        except ValueError as ex:
            raise Abort(f"IK: {ex}")

    def move_joints(self, target, t, extra_check=None):
        """关节空间 smoothstep 运动 (target 可含 J1/J2/J3/J7 任意子集)。"""
        stop_point()
        start = self.cmd()
        tgt = {n: target.get(n, start[n]) for n in start}
        d = max(abs(tgt[n] - start[n]) for n in start)
        if SPEED > 1.0:   # 按距离定时长(原来固定 t: 已在目标处也要等满 t); 峰速/峰加速度封顶
            v = spd(1.875 * d / max(t, 1e-3), V_JOINT_MAX)
            t = max(1.875 * d / max(v, 1e-6), math.sqrt(5.77 * d / A_JOINT_MAX), 0.25)
        else:
            t = max(t, 1.875 * d / 20.0, 0.2)
        t0 = time.time()
        while True:
            self.guard()
            s = min((time.time() - t0) / t, 1.0)
            sm, dsm = smooth_profile(s)
            dsm = dsm / t if s < 1 else 0.0
            pos = {n: start[n] + (tgt[n] - start[n]) * sm for n in start}
            if self.ws:
                j1, r, z = self.tip(pos)
                self.ws.check(j1, r, z)
            self._set(pos, {n: (tgt[n] - start[n]) * dsm for n in start})
            if extra_check:
                extra_check()
            if s >= 1:
                return
            time.sleep(DT)

    def track(self, vel_fn, timeout, label):
        """笛卡尔速度跟踪: vel_fn() -> (vJ1 度/s, vr m/s, vz m/s, done)。"""
        stop_point()
        j1, r, z = self.tip()
        t0 = last = time.time()
        v = [0.0, 0.0, 0.0]
        done = stopping = False
        while True:
            self.guard()
            now = time.time()
            dt = min(now - last, 0.1)
            last = now
            if now - t0 > timeout + (1.0 if done else 0.0):
                raise Abort(f"{label} 超时 {timeout}s")
            if not done and STOP["req"] and not STOP["fired"]:
                done = stopping = True   # 喊停: 按加速度限幅减速到 0, 停稳后再抛 Abort (不能当作正常完成, 否则下压会接着夹)
            if not done:
                tv = vel_fn()
                done = tv[3]
            tgt = (0.0, 0.0, 0.0) if done else tv[:3]
            acc = acc_lims()
            v = [accel_limit(v[i], tgt[i], acc[i], dt) for i in range(3)]
            if done and max(abs(v[i]) / acc[i] for i in range(3)) < 1e-3:
                self._set(self.cmd(), {})
                if stopping:
                    stop_point()
                return
            vj1, vr, vz = v
            j1n, rn, zn = j1 + vj1 * dt, r + vr * dt, z + vz * dt
            ref = self.cmd()
            e = self.ik_rz(j1n, rn, zn, ref)
            vel = {n: (e[n] - ref[n]) / dt if dt > 0 else 0.0 for n in e}
            self._set(e, vel)
            j1, r, z = j1n, rn, zn
            time.sleep(DT)

    def cart_move(self, dr=0.0, dz=0.0, dj1=0.0, speed=0.02, j1_speed=6.0, label="move"):
        j1, r, z = self.tip()
        dist = math.hypot(dr, dz)
        speed, j1_speed = spd(speed, 0.12), spd(j1_speed, 35.0)
        # 五次曲线, 峰值速度 = 1.875 * 平均速度, 按 speed 限峰值; 峰值加速度按 acc_lims 限; 起止速度/加速度都是 0
        T = max(1.875 * dist / speed if speed else 0, 1.875 * abs(dj1) / j1_speed,
                math.sqrt(5.77 * dist / acc_lims()[1]), math.sqrt(5.77 * abs(dj1) / acc_lims()[0]),
                0.6 if SPEED <= 1.0 else 0.3)
        t0 = time.time()

        def vel():
            s = (time.time() - t0) / T
            if s >= 1.0:
                return 0, 0, 0, True
            k = smooth_profile(s)[1] / T
            return dj1 * k, dr * k, dz * k, False
        self.track(vel, T + 2.0, label)
        # 末端校正到精确目标 (通常 <1 mm); 误差可忽略时不做, 省一次停顿
        e = self.ik_rz(j1 + dj1, r + dr, z + dz, self.cmd())
        c = self.cmd()
        if SPEED <= 1.0 or max(abs(e[n] - c[n]) for n in e) > 0.05:
            self.move_joints(e, 0.5 if SPEED <= 1.0 else 0.2)

    def path_move(self, path, dt=DT, label="path"):
        """按时间回放等间隔 dt 的笛卡尔路径 [(J1, r, z)]。开始前先对全路径做 IK + 工作空间检查(任何点不合格
        则不动直接中止), 再在关节空间按时间线性插值下发位置与速度前馈。"""
        stop_point()
        E, ref = [], self.cmd()
        for q in path:
            ref = self.ik_rz(*q, ref)
            if E and max(abs(ref[n] - E[-1][n]) for n in ref) > 1.5:
                raise Abort(f"{label}: 路径相邻点关节跳变过大")
            E.append(ref)
        names = list(E[0])
        t0 = time.time()
        while True:
            self.guard()
            x = (time.time() - t0) / dt
            i = int(x)
            if i >= len(E) - 1:
                self._set(E[-1], {})
                return
            f = x - i
            pos = {n: E[i][n] + (E[i + 1][n] - E[i][n]) * f for n in names}
            vel = {n: (E[i + 1][n] - E[i][n]) / dt for n in names}
            self._set(pos, vel)
            time.sleep(DT)

    def record_tel(self):
        """记录驱动每帧(250 Hz)发给电机的 p/v/前馈力矩 与反馈 q/dq/tau, 供离线分析顿挫/颤动。"""
        self.tel = []
        for jt in self.ctl.j.values():
            orig = jt.frame

            def rec(kp, kd, p, v, t, jt=jt, orig=orig):
                self.tel.append((round(time.time(), 4), jt.name, round(p, 5), round(v, 4), round(t, 3),
                                 round(jt.q, 5), round(jt.dq, 4), round(jt.tau, 3)))
                return orig(kp, kd, p, v, t)
            jt.frame = rec

    def mark(self, name):
        if hasattr(self, "tel_marks"):
            self.tel_marks.append((round(time.time(), 4), name))

    def close(self):
        self.ctl.run = False
        self.th.join(1.0)
        self.ctl.disable()


# ---------------------------------------------------------------- 流程
def log_row(log, robot, cam, phase, extra=None):
    robot.mark(phase)
    _, _, f, _ = cam.latest() if cam else (0, 0, None, None)
    e = robot.enc()
    log.append({"t": round(time.time(), 3), "phase": phase, "enc": {k: round(v, 3) for k, v in e.items()},
                "tau7": round(robot.ctl.j["J7"].tau, 3), "feat": f, **(extra or {})})


def go_rest(robot, out=None):
    """安全回零位(折叠位), 见 rest_plan。"""
    for st in rest_plan(*robot.tip()):
        if st[0] == "lift":
            try:
                robot.cart_move(dz=st[1], speed=0.03, label="rest-up")
            except Abort as ex:
                if out is None:
                    raise
                out.append(f"rest-up 失败, 直接折叠: {ex}")
        elif st[0] == "fold":
            robot.move_joints({"J2": REST["J2"], "J3": REST["J3"]}, 5.0)
        else:
            robot.move_joints({"J1": REST["J1"]}, 4.0)


def safe_retreat(robot, out):
    """中止后: 若仍使能, 先抬高再折叠再转回。"""
    try:
        if not robot.ok():
            return
        go_rest(robot, out)
    except Abort as ex:
        out.append(f"retreat 失败: {ex}")


def grip(robot, out, contact_extra=18.0, rate=12.0, timeout=8.0):
    """J7 以 rate 度/s 收紧, 检测到接触后指令停在 接触点+contact_extra, 不再加力。返回接触角或 None。"""
    det = GripDetector()
    jt = robot.ctl.j["J7"]
    start = robot.cmd()["J7"]
    t0 = last = time.time()
    while True:
        robot.guard()
        now = time.time()
        dt = now - last
        last = now
        c = min(start + rate * (now - t0), J7_CLOSE_LIMIT)
        robot._set({"J7": c}, {"J7": rate if c < J7_CLOSE_LIMIT else 0.0})
        q = math.degrees(jt.q)
        if det.update(jt.tau, q, c, dt):
            contact = q
            # 指令从当前扫描值平滑回到 接触点+contact_extra (通常是往回退), 不再继续加力
            robot.move_joints({"J7": min(contact + contact_extra, J7_CLOSE_LIMIT)}, 0.3)
            out.append(f"夹爪接触 {contact:.1f}° tau={jt.tau:.2f}Nm, 指令定在 {contact + contact_extra:.1f}°")
            return contact
        if c >= J7_CLOSE_LIMIT and now - t0 > timeout:
            out.append("夹爪收到底未检测到接触")
            return None
        time.sleep(DT)


def find_dark_drop(robot, cam, a, out):
    """抬起状态下水平移动, 直到物体周围一圈基本无白色。返回 True 已就位; False 已回原处。"""
    j1_0, r_0, z_0 = robot.tip()

    def dark():
        vals = []
        for _ in range(4):
            time.sleep(0.12)
            v = cam.ring_white()
            if v is not None:
                vals.append(v)
        w = sum(vals) / len(vals) if vals else 1.0
        return w, w <= a.dark_white_max
    w, ok = dark()
    out.append(f"抬起位周围白色比例 {w:.2f}")
    if ok:
        return True
    cands = [("r", 0.03 * k) for k in range(1, 7)] + [("j1", d) for d in (10, -10, 20, -20, 30, -30)]
    for kind, d in cands:
        try:
            j1, r, z = robot.tip()
            tgt_j1, tgt_r = (j1_0, r_0 + d) if kind == "r" else (j1_0 + d, r_0)
            robot.cart_move(dr=tgt_r - r, dj1=tgt_j1 - j1, speed=0.03, label=f"drop-{kind}{d}")
        except Abort as ex:
            out.append(f"落点候选 {kind}{d} 不可达: {ex}")
            continue
        w, ok = dark()
        out.append(f"落点候选 {kind}{d:+}: 白色比例 {w:.2f}")
        if ok:
            # 余量: 再往同方向多走一步, 远离白纸边缘
            try:
                if kind == "r":
                    robot.cart_move(dr=0.03, speed=0.03, label="drop-margin")
                else:
                    robot.cart_move(dj1=5.0 if d > 0 else -5.0, speed=0.03, label="drop-margin")
                out.append("落点余量 +1 步")
            except Abort as ex:
                out.append(f"落点余量不可达, 留在原候选: {ex}")
            return True
    j1, r, z = robot.tip()
    robot.cart_move(dr=r_0 - r, dj1=j1_0 - j1, speed=0.03, label="drop-back")
    out.append("未找到深色落点, 放回原处")
    return False


def cmd_survey(a):
    """J3 两档 x J1 窗口内 15° 步进扫视, 记录黄色/橙色检测并存图。不夹取。"""
    os.makedirs(a.outdir, exist_ok=True)
    cam = Camera()
    robot = open_robot(a)
    out, rows = [], []
    try:
        robot.enable()
        for j3 in (a.j3_scan, a.j3_max):
            robot.move_joints(dict(REST, J3=REST["J3"] + j3), 3.0)
            js = [REST["J1"]] + scan_order(REST["J1"], a.j1_min, a.j1_max, 90.0, 15.0)
            for j1 in sorted(js):
                robot.move_joints({"J1": j1}, 1.0)
                time.sleep(0.5)
                _, _, fy, fr = cam.latest()
                fo = detect(fr, cam.cv2, cam.np, 0.002, ORANGE) if fr is not None else None
                rows.append({"J1": round(j1, 1), "J3": round(REST["J3"] + j3, 1), "yellow": fy, "orange": fo})
                cam.cv2.imwrite(os.path.join(a.outdir, f"s_j3{int(j3)}_j1{int(round(j1)):+d}.jpg"), fr)
            robot.move_joints({"J1": REST["J1"]}, 3.0)
        go_rest(robot)
    except Abort as ex:
        out.append(f"ABORT {ex}")
        safe_retreat(robot, out)
    finally:
        robot.close()
        cam.close()
        json.dump({"rows": rows, "notes": out}, open(os.path.join(a.outdir, "survey.json"), "w"), ensure_ascii=False)
        for r in rows:
            y, o = r["yellow"], r["orange"]
            print(f"J3={r['J3']:5.1f} J1={r['J1']:+6.1f}  yellow={'-' if not y else (round(y['cx'],2), round(y['cy'],2), round(y['area'],3))}"
                  f"  orange={'-' if not o else (round(o['cx'],2), round(o['cy'],2), round(o['area'],3), 'clip' if o['clipped'] else '')}")
        print("NOTES", out)
    return 0


def put_down_here(robot, ref, out, label):
    j1, r, z = robot.tip()
    robot.cart_move(dz=(ref["grasp_tip_z"] + 0.008) - z, speed=0.025, label=label)
    robot.move_joints({"J7": J7_OPEN}, 1.5)
    robot.cart_move(dz=0.06, speed=0.03, label="leave")
    out.append(f"已在 r={r:.3f} J1={j1:.1f} 处放回桌面")


def check_drop_pose(pose, ws, hover):
    """校验示教的固定投放位 {"enc":{J1,J2,J3}}: FK 得尖端 (J1, r, z), 投放位与其上方 hover 都须在工作空间内。"""
    e = pose["enc"]
    t = kin.fk(e)["tip"]
    j1, r, z = e["J1"], math.hypot(t[0], t[1]), t[2]
    if z < 0.03:
        raise ValueError(f"投放位尖端高度 {z * 1000:.0f} mm 太低(应在桶口上方)")
    if r < 0.15:
        raise ValueError(f"投放位离 J1 轴仅 {r * 1000:.0f} mm, 像是折叠位而不是桶口")
    for zz in (z, z + hover):
        try:
            ws.check(j1, r, zz)
        except Exception as ex:
            raise ValueError(f"投放位(z={zz * 1000:.0f}mm) 超出工作空间: {ex}")
    return j1, r, z


def drop_moves(cur, drop, hover):
    """持物从当前尖端 cur=(J1,r,z) 到固定投放位 drop 的笛卡尔分段: 先竖直升到安全高度,
    再在该高度平移(转 J1 + 伸缩)到投放位正上方, 最后竖直下降到投放位。返回 [(dj1, dr, dz, label)]。"""
    zs = max(drop[2] + hover, cur[2])
    return [(0.0, 0.0, zs - cur[2], "up-safe"),
            (drop[0] - cur[0], drop[1] - cur[1], 0.0, "to-drop-above"),
            (0.0, 0.0, drop[2] - zs, "down-to-drop")]


def transport_path(cur, drop, hover, d_blend=0.03, dt=DT, v_rz=0.03, v_down=0.015, v_j1=8.0,
                   a_max=0.05, a_lat=0.05, t_jerk=0.4, ds=0.001):
    """把 drop_moves 的三段(竖直升 / 同高平移 / 竖直降)合成一条圆角连续路径, 中间不停。
    路径在 (J1, r, z) 空间内(平移段仍是绕 J1 轴的弧线, 与原来一致); 拐角用二次贝塞尔倒圆, 倒圆只发生在
    安全高度 zs 下方 d_blend 以内, 末段贴近投放位的部分保持竖直慢降。速度: 每段按各轴限速
    (J1 v_j1 度/s, r/z v_rz, 下降 v_down) 与拐角向心加速度限速, 前后向加速度限幅, 再对 s(t) 做 t_jerk 滑动平均
    (加加速度有界)。返回等时间间隔 dt 的 [(J1, r, z)], 首尾精确等于 cur / drop。"""
    zs = max(drop[2] + hover, cur[2])
    k = max(cur[1], drop[1], 0.05)                       # J1 弧度 -> 米 的换算半径(取大, 速度估计偏保守)
    to_w = lambda q: (math.radians(q[0]) * k, q[1], q[2])
    to_q = lambda w: (math.degrees(w[0] / k), w[1], w[2])
    verts = [to_w(cur)]
    for q in ((cur[0], cur[1], zs), (drop[0], drop[1], zs), drop):
        w = to_w(q)
        if math.dist(w, verts[-1]) > 1e-9:
            verts.append(w)
    if len(verts) == 1:
        return [tuple(cur), tuple(drop)]

    def seg_lim(A, B):
        L = math.dist(A, B)
        u = [(B[i] - A[i]) / L for i in range(3)]
        lims = [math.radians(v_j1) * k, v_rz, v_down if u[2] < 0 else v_rz]
        return min(lims[i] / abs(u[i]) for i in range(3) if abs(u[i]) > 1e-9)
    segs = [(verts[i], verts[i + 1], seg_lim(verts[i], verts[i + 1])) for i in range(len(verts) - 1)]
    lens = [math.dist(A, B) for A, B, _ in segs]
    # 每个内部拐点的倒圆距离
    dcorner = [min(d_blend, 0.5 * lens[i], 0.5 * lens[i + 1]) for i in range(len(segs) - 1)]
    lerp = lambda A, B, s: tuple(A[i] + (B[i] - A[i]) * s for i in range(3))
    pts, lim = [], []
    for i, (A, B, vl) in enumerate(segs):
        d0 = dcorner[i - 1] if i > 0 else 0.0
        d1 = dcorner[i] if i < len(segs) - 1 else 0.0
        a0, a1 = d0 / lens[i], 1.0 - d1 / lens[i]
        n = max(1, int(math.ceil((a1 - a0) * lens[i] / ds)))
        for j in range(n + (0 if i < len(segs) - 1 else 1)):
            pts.append(lerp(A, B, a0 + (a1 - a0) * j / n)); lim.append(vl)
        if i < len(segs) - 1:                            # 拐角: 二次贝塞尔 P0 -> 控制点 B -> P2
            P0, P2 = lerp(A, B, a1), lerp(B, segs[i + 1][1], dcorner[i] / lens[i + 1])
            vc = min(vl, segs[i + 1][2])
            nb = max(8, int(math.ceil(2 * dcorner[i] / ds)))
            for j in range(nb):
                t = j / nb
                pts.append(tuple((1 - t) ** 2 * P0[c] + 2 * (1 - t) * t * B[c] + t * t * P2[c] for c in range(3)))
                lim.append(vc)
    # 曲率限速
    for i in range(1, len(pts) - 1):
        a, b, c = math.dist(pts[i - 1], pts[i]), math.dist(pts[i], pts[i + 1]), math.dist(pts[i - 1], pts[i + 1])
        cr = [pts[i][j] - pts[i - 1][j] for j in range(3)], [pts[i + 1][j] - pts[i - 1][j] for j in range(3)]
        x = cr[0][1] * cr[1][2] - cr[0][2] * cr[1][1], cr[0][2] * cr[1][0] - cr[0][0] * cr[1][2], cr[0][0] * cr[1][1] - cr[0][1] * cr[1][0]
        area2 = math.sqrt(sum(v * v for v in x))
        if a > 0 and b > 0 and c > 0 and area2 > 1e-15:
            kappa = 2 * area2 / (a * b * c)
            lim[i] = min(lim[i], math.sqrt(a_lat / kappa))
    s = [0.0]
    for i in range(1, len(pts)):
        s.append(s[-1] + math.dist(pts[i - 1], pts[i]))
    v = list(lim)
    v[0] = v[-1] = 0.0
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_max * (s[i] - s[i - 1])))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_max * (s[i + 1] - s[i])))
    t = [0.0]
    for i in range(1, len(pts)):
        dsi = s[i] - s[i - 1]
        vm = v[i - 1] + v[i]
        t.append(t[-1] + (2 * dsi / vm if vm > 1e-9 else math.sqrt(2 * dsi / a_max)))
    # 等时间采样 s(t), 再滑动平均限加加速度
    T, L = t[-1], s[-1]
    st, j = [], 0
    for kk in range(int(math.ceil(T / dt)) + 1):
        tk = min(kk * dt, T)
        while j < len(t) - 2 and t[j + 1] < tk:
            j += 1
        f = (tk - t[j]) / (t[j + 1] - t[j]) if t[j + 1] > t[j] else 0.0
        st.append(s[j] + (s[j + 1] - s[j]) * max(0.0, min(1.0, f)))
    nw = max(1, int(round(t_jerk / dt)))
    pad = [0.0] * (nw - 1) + st + [L] * (nw - 1)
    acc = sum(pad[:nw])
    sf = [acc / nw]
    for kk in range(nw, len(pad)):
        acc += pad[kk] - pad[kk - nw]
        sf.append(acc / nw)
    out, j = [], 0
    for sv in sf:
        while j < len(s) - 2 and s[j + 1] < sv:
            j += 1
        f = (sv - s[j]) / (s[j + 1] - s[j]) if s[j + 1] > s[j] else 0.0
        out.append(to_q(lerp(pts[j], pts[j + 1], max(0.0, min(1.0, f)))))
    out[0], out[-1] = tuple(cur), tuple(drop)
    return out


def drop_fixed(robot, cam, a, ref, drop, out, result):
    """固定位置投放: 靠近到示教的桶口位置再松爪, 然后竖直退出。到位前中止则就地放回桌面。"""
    result["dropped_fixed"] = False
    try:
        if getattr(a, "transport", "blend") == "blend":
            robot.path_move(transport_path(robot.tip(), drop, a.drop_hover, v_rz=spd(0.03, 0.12), v_down=spd(0.015, 0.04),
                                           v_j1=spd(8.0, 30.0), a_max=spd(0.05, 0.25), a_lat=spd(0.05, 0.25),
                                           t_jerk=0.4 if SPEED <= 1.0 else 0.3), label="transport")
        else:
            for dj1, dr, dz, label in drop_moves(robot.tip(), drop, a.drop_hover):
                sp = 0.015 if label == "down-to-drop" else 0.03
                robot.cart_move(dj1=dj1, dr=dr, dz=dz, speed=sp, j1_speed=8.0, label=label)
        cam.save(os.path.join(a.outdir, "6_at_drop.jpg"), "at drop pose")
    except Abort as ex:
        out.append(f"投放中止: {ex}")
        put_down_here(robot, ref, out, "put-down")
        raise
    robot.mark("release")
    robot.move_joints({"J7": J7_OPEN}, 1.0)
    time.sleep(wait_s(0.8, 0.3))
    result["dropped_fixed"] = True
    robot.cart_move(dz=a.drop_hover, speed=0.03, label="leave-drop")
    cam.save(os.path.join(a.outdir, "7_after_drop.jpg"), "after drop")
    out.append(f"已在固定投放位 J1/r/z={tuple(round(v, 3) for v in drop)} 松爪")


def cmd_teach_drop(a):
    """失能状态下读取当前(人手摆好的)姿态作为固定投放位。不使能、不运动。"""
    robot = open_robot(a)
    try:
        acc, n, t0 = {"J1": 0.0, "J2": 0.0, "J3": 0.0}, 0, time.time()
        while time.time() - t0 < 1.0:
            e = robot.enc()
            for k_ in acc:
                acc[k_] += e[k_]
            n += 1
            time.sleep(0.05)
    finally:
        robot.close()
    enc = {k_: round(v / n, 3) for k_, v in acc.items()}
    pose = {"enc": enc, "recorded": time.time()}
    try:
        tip = check_drop_pose(pose, robot.ws, a.drop_hover)
    except ValueError as ex:
        print("REJECT", ex, enc)
        return 2
    pose["tip_j1_r_z"] = [round(v, 4) for v in tip]
    json.dump(pose, open(a.drop_pose, "w"), ensure_ascii=False, indent=1)
    print("DROP_POSE", json.dumps(pose, ensure_ascii=False))
    return 0


def cmd_home(a):
    """使能 -> 平滑回折叠位 REST (J2 已按整圈换算, 不是回编码器 0°) -> 保持 --seconds -> 失能。J7 不动。"""
    robot = open_robot(a)
    out, res = [], {}
    try:
        res["start"] = {k_: round(v, 2) for k_, v in robot.enc().items()}
        robot.enable()
        go_rest(robot)
        t0 = time.time()
        while time.time() - t0 < min(a.seconds, 30.0):
            robot.guard()
            time.sleep(0.1)
        res["end"] = {k_: round(v, 2) for k_, v in robot.enc().items()}
        res["tau"] = {n: round(jt.tau, 2) for n, jt in robot.ctl.j.items()}
    except Abort as ex:
        out.append(f"ABORT {ex}")
    finally:
        robot.close()
    res.update(notes=out, fault=robot.ctl.fault)
    print("HOME", json.dumps(res, ensure_ascii=False))
    return 0 if not out else 3


def cmd_vision(a):
    cam = Camera()
    t0 = time.time()
    s = 0
    try:
        while time.time() - t0 < a.seconds:
            s, t, f, _ = cam.wait_new(s, 2.0)
            print(json.dumps({"t": round(t - t0, 2), "feat": f}, ensure_ascii=False))
            time.sleep(0.2)
        cam.save(a.out or "/tmp/servo_vision.jpg", "vision")
    finally:
        cam.close()


def open_robot(a):
    drv = _load("drv", a.driver)
    ws = Workspace(a.j1_min, a.j1_max, z_floor=a.z_floor, z_side=a.z_side, r_side=a.r_side)
    lock = take_arm_lock()
    try:
        robot = Robot(drv, a.can, rng=100.0, ws=ws, j1_lim=j1_driver_lims(a.j1_min, a.j1_max))
    except BaseException:
        lock.close()
        raise
    robot.arm_lock = lock   # 进程结束时随文件关闭自动释放
    return robot


def scan_order(j1_start, j1_min, j1_max, span, step):
    """以 j1_start 为中心左右交替向外, 每次 step 度, 不超过 ±span 与窗口。"""
    out, k = [], 1
    while k * step <= span + 1e-9:
        for sgn in (1, -1):
            v = min(max(j1_start + sgn * k * step, j1_min), j1_max)   # 越界点夹到窗口边缘, 保证边缘被扫到
            if all(abs(v - o) > 1e-6 for o in out) and abs(v - j1_start) > 1e-6:
                out.append(v)
        k += 1
    return out


def search(robot, cam, a, log, out, key="feat_s", raise_j3=True):
    """先抬 J3; 再小范围扫 J1; 再大范围扫 J1。找到返回特征, 否则 None。key: 用哪种检测(严格黄色/橙色)。"""
    def look(settle):
        f = cam.sample(5 if SPEED <= 1.0 else 3, settle=wait_s(settle, 0.15), key=key)
        log_row(log, robot, cam, "search")
        if not (f and f["area"] >= 0.003):
            return None
        if key != "feat_o":
            ro = cam.ring_orange(key)
            if ro is not None and ro >= IN_BOX_ORANGE:   # 被橙色包围 = 已在狗背上的框里, 不是地上的目标
                out.append(f"忽略已在橙框里的黄色物体 (J1={robot.cmd()['J1']:.1f}, 周围橙色 {ro:.2f})")
                return None
        return f
    f = look(0.5)
    while raise_j3 and f is None and robot.cmd()["J3"] < REST["J3"] + a.j3_max - 1e-6:
        robot.move_joints({"J3": min(robot.cmd()["J3"] + 5.0, REST["J3"] + a.j3_max)}, 1.0)
        f = look(0.4)
    if f:
        out.append(f"{key} 当前/抬 J3 找到 (J1={robot.cmd()['J1']:.1f} J3={robot.cmd()['J3']:.1f})")
        return f
    if raise_j3:
        robot.move_joints({"J3": REST["J3"] + a.j3_scan}, 1.5)
    j1s = robot.cmd()["J1"]
    tried = set()
    for span, step, name in ((a.scan_small, 10.0, "小范围"), (90.0, 15.0, "大范围")):
        for j1 in scan_order(j1s, a.j1_min, a.j1_max, span, step):
            if round(j1, 1) in tried:
                continue
            tried.add(round(j1, 1))
            if raise_j3:
                robot.move_joints({"J1": j1}, 1.0)
            else:   # 持物高位: 用笛卡尔 J1 转动, 保持高度
                robot.cart_move(dj1=j1 - robot.cmd()["J1"], j1_speed=10.0, label="scan-j1")
            f = look(0.4)
            if f:
                out.append(f"{name}扫 J1 找到 (J1={j1:.1f}, J3={robot.cmd()['J3']:.1f})")
                return f
    return None


def cmd_ref(a):
    g = dict(zip(("J1", "J2", "J3"), (float(x) for x in a.grasp.split(","))))
    gt = kin.fk(g)["tip"]
    above = kin.ik((gt[0], gt[1], gt[2] + a.above_dz), g)
    grasp = kin.ik((gt[0], gt[1], gt[2] + 0.003), g)
    g_r = math.hypot(gt[0], gt[1])
    os.makedirs(a.outdir, exist_ok=True)
    cam = Camera()
    robot = open_robot(a)
    out, ref = [], {}
    try:
        robot.enable()
        robot.move_joints({"J7": J7_OPEN}, 1.0)
        go_rest(robot)
        # 折叠位转 J1 -> 抬 J3 -> 保持高度伸到抓取点上方 -> 竖直下降 (不走关节插值, 避开狗身)
        robot.move_joints({"J1": g["J1"]}, 4.0)
        robot.move_joints({"J3": REST["J3"] + a.j3_start}, 3.0)
        _, r0, z0 = robot.tip()
        z_hi = max(z0, gt[2] + a.above_dz)
        robot.cart_move(dr=g_r - r0, dz=z_hi - z0, speed=0.03, label="ref-out")
        robot.cart_move(dz=gt[2] + a.above_dz - z_hi, speed=0.03, label="ref-above")
        ref["above"] = cam.sample(8, settle=0.8)
        cam.save(os.path.join(a.outdir, "ref_above.jpg"), "above")
        robot.cart_move(dz=-(a.above_dz - 0.003), speed=0.02, label="ref-down")
        ref["grasp"] = cam.sample(8, settle=0.8)
        cam.save(os.path.join(a.outdir, "ref_grasp.jpg"), "grasp")
        robot.cart_move(dz=a.above_dz - 0.003, speed=0.03, label="ref-up")
        go_rest(robot)
    except Abort as ex:
        out.append(f"ABORT {ex}")
        safe_retreat(robot, out)
    finally:
        robot.close()
        cam.close()
    ref.update(grasp_enc=g, above_enc=above, grasp_tip_z=gt[2], notes=out, recorded=time.time())
    json.dump(ref, open(os.path.join(a.outdir, "ref.json"), "w"), ensure_ascii=False, indent=1)
    print("REF", json.dumps(ref, ensure_ascii=False))
    return 0 if ref.get("above") and ref.get("grasp") and not out else 3


def cmd_run(a):
    ref = json.load(open(a.ref))
    os.makedirs(a.outdir, exist_ok=True)
    cam = Camera()
    try:
        robot = open_robot(a)
    except Abort as ex:   # 电机有故障/未失能时拒绝启动: 先关相机再退出, 否则相机线程在退出时被强杀(EXIT 134)
        cam.close()
        print("RESULT", json.dumps({"grasped": False, "notes": [f"ABORT 启动检查: {ex}"]}, ensure_ascii=False))
        return 3
    robot.tel_marks = []
    if not a.no_tel:
        robot.record_tel()
    out, log = [], []
    result = {"grasped": False, "speed": SPEED}
    t_start = time.time()
    try:
        robot.enable()
        robot.move_joints({"J7": J7_OPEN}, 1.0)
        drop = None
        if a.place == "fixed":
            try:
                drop = check_drop_pose(json.load(open(a.drop_pose)), robot.ws, a.drop_hover)
            except (OSError, ValueError, KeyError) as ex:
                raise Abort(f"固定投放位不可用: {ex}")
        # 1. 初始位: 折叠 + J3 外抬; 看不到就继续抬
        go_rest(robot)
        if a.j1_center is not None:   # 在折叠位转到搜索中轴(装狗: 右侧 -90)
            robot.move_joints({"J1": a.j1_center}, 4.0)
        robot.move_joints({"J3": REST["J3"] + a.j3_start}, 3.0)
        f = search(robot, cam, a, log, out)
        if f is None:
            raise Abort("抬 J3 与 J1 扫描均未看到黄色物体")
        cam.save(os.path.join(a.outdir, "1_found.jpg"), "found")
        out.append(f"发现目标 J3={robot.cmd()['J3']:.1f} feat={f}")
        # 2. 自动试探图像雅可比
        nfr = 6 if SPEED <= 1.0 else 4
        # 目标贴着画面上沿/被裁切时质心不准, 雅可比会算错(run4/dog4/dog8): 先保持高度往外伸, 让它完整进画面
        for _ in range(3):
            fc = cam.sample(nfr, settle=wait_s(0.3, 0.3))
            if fc is None or not (fc["cy"] < -0.38 or (fc.get("clipped") and fc["cy"] < 0)):
                break   # 只处理贴“上沿”(远处): 外伸让它往下进画面; 贴下沿时外伸只会更出画面(dog15)
            robot.cart_move(dr=0.04, speed=0.03, label="pre-center")
            out.append(f"目标贴画面上沿(cy={fc['cy']:.2f}, clipped={fc.get('clipped')}), 外伸 4 cm 再试探")
        J = None
        for attempt in range(2):
            f0 = cam.sample(nfr, settle=wait_s(0.3, 0.3))
            dj = 3.0 if robot.cmd()["J1"] + 3.0 <= a.j1_max else -3.0
            robot.cart_move(dj1=dj, label="probe-j1")
            f1 = cam.sample(nfr, settle=wait_s(0.4, 0.3))
            robot.cart_move(dj1=-dj, label="probe-j1-back")
            robot.cart_move(dr=0.02, label="probe-r")
            f2 = cam.sample(nfr, settle=wait_s(0.4, 0.3))
            robot.cart_move(dr=-0.02, label="probe-r-back")
            if None in (f0, f1, f2):
                raise Abort("试探时目标丢失")
            J = estimate_jacobian(f0, f1, f2, dj, 0.02)
            out.append(f"图像雅可比 {J}")
            if jacobian_ok(J):
                break
            out.append("雅可比异常(耦合项过大或 r 增益过小), 重新试探" if attempt == 0 else "雅可比仍异常, 按此值继续(对准限速)")
        area0 = f0["area"]
        # 3. 对准 (高度不变, J1 + 前探)
        tx, ty = ref["above"]["cx"], ref["above"]["cy"]
        state = {"lost": 0.0, "good": 0.0, "last": time.time()}

        def align():
            now = time.time()
            dt = now - state["last"]
            state["last"] = now
            _, t, f, _ = cam.latest()
            if f is None or now - t > 0.5:
                state["lost"] += dt
                if state["lost"] > 1.5:
                    raise Abort("对准时目标丢失")
                return 0, 0, 0, False
            state["lost"] = 0.0
            e = (f["cx"] - tx, f["cy"] - ty)
            g = a.gain * min(SPEED, 1.5) * math.sqrt(area0 / max(f["area"], 1e-4))
            vj1, vr = servo_velocity(J, e, g, spd(6.0, 12.0), spd(0.03, 0.06))
            state["good"] = state["good"] + dt if math.hypot(*e) < 0.03 else 0.0
            return vj1, vr, 0.0, state["good"] > wait_s(0.5, 0.25)
        robot.track(align, 30.0, "align")
        log_row(log, robot, cam, "aligned")
        cam.save(os.path.join(a.outdir, "2_aligned.jpg"), "aligned")
        drop_move = None
        if a.place == "dark":
            _, _, fA, frA = cam.latest()
            spot = plan_dark_spot(frA, fA, cam.cv2, cam.np) if fA is not None else None
            if spot:
                # 让画面中 spot 处的桌面点移到物体当前位置: J*Δ = p_obj - p_spot
                dj1, dr = solve2(J, (fA["cx"] - spot[0], fA["cy"] - spot[1]))
                if abs(dj1) <= 45 and abs(dr) <= 0.18:
                    drop_move = (dj1, dr)
                img = frA.copy()
                H, W = img.shape[:2]
                cam.cv2.circle(img, (int((spot[0] + .5) * W), int((spot[1] + .5) * H)), int(spot[2] * W / 320), (255, 0, 0), 3)
                cam.cv2.imwrite(os.path.join(a.outdir, "2b_drop_plan.jpg"), img)
            out.append(f"深色落点规划: spot={spot and tuple(round(v, 3) for v in spot)} move={drop_move}")
        if a.look_only:
            out.append(f"仅查看: 已对准, 尖端 J1/r/z={tuple(round(v, 3) for v in robot.tip())}")
            go_rest(robot)
            result["looked"] = True
            return 0
        # 4. 竖直下压, 保持对准, 面积达到参考即停
        a_stop = ref["grasp"]["area"] * a.area_frac
        z_stop = a.z_stop if a.z_stop is not None else ref["grasp_tip_z"] + 0.003
        state.update(lost=0.0, last=time.time(), k=0)

        def descend():
            now = time.time()
            dt = now - state["last"]
            state["last"] = now
            _, t, f, _ = cam.latest()
            if f is None or now - t > 0.5:
                state["lost"] += dt
                if state["lost"] > 1.0:
                    raise Abort("下压时目标丢失")
                return 0, 0, 0, False
            state["lost"] = 0.0
            if f["area"] >= a_stop or robot.tip()[2] <= z_stop:
                return 0, 0, 0, True
            txd, tyd, s = descent_target(ref, f["area"])
            e = (f["cx"] - txd, f["cy"] - tyd)
            g = a.gain * min(SPEED, 2.5) * math.sqrt(area0 / max(f["area"], 1e-4))
            vj1, vr = servo_velocity(J, e, g, spd(5.0, 15.0), spd(0.02, 0.06))
            if robot.ws and robot.tip()[1] > robot.ws.r_max - 0.006 and vr > 0:
                # dog17: 物体在 r≈0.53 m, 地面高度处 IK 最远约 0.518 m, 下压中被工作空间外沿挡住
                raise Abort(f"目标太远, 超出机械臂够得到的范围(地面处离底座最远约 {robot.ws.r_max - 0.002:.2f} m)")
            vz = descend_vz(math.hypot(*e), spd(a.descend_speed, 0.05), robot.tip()[2], z_stop,
                            slow_zone=0.03 if SPEED <= 1.0 else 0.05, min_frac=0.25 if SPEED <= 1.0 else 0.2)
            state["k"] += 1
            if state["k"] % 5 == 0:
                log_row(log, robot, cam, "descend", {"s": round(s, 3)})
            return vj1, vr, vz, False
        robot.track(descend, 40.0, "descend")
        f = cam.sample(4 if SPEED <= 1.0 else 3, settle=wait_s(0.3, 0.15))
        cam.save(os.path.join(a.outdir, "3_at_grasp.jpg"), "at grasp")
        log_row(log, robot, cam, "at_grasp")
        if f and (abs(f["cx"] - ref["grasp"]["cx"]) > 0.08 or abs(f["cy"] - ref["grasp"]["cy"]) > 0.10):
            raise Abort(f"到位时目标偏离参考过大 feat={f}")
        # 5. 夹紧, 力矩爬升即停
        contact = grip(robot, out, contact_extra=a.grip_extra, rate=spd(12.0, 20.0))
        if contact is None:
            robot.move_joints({"J7": J7_OPEN}, 1.5)
            raise Abort("未夹到物体")
        time.sleep(wait_s(0.4, 0.2))
        # 6. 抬起保持 -> 放回 -> 松开 -> 收回
        log_row(log, robot, cam, "lift")
        robot.cart_move(dz=a.lift, speed=0.025, label="lift")
        q7 = math.degrees(robot.ctl.j["J7"].q)
        t0 = time.time()
        while time.time() - t0 < wait_s(3.0, 0.6):
            robot.guard()
            time.sleep(0.05)
        q7b = math.degrees(robot.ctl.j["J7"].q)
        cam.save(os.path.join(a.outdir, "4_lifted.jpg"), "lifted")
        log_row(log, robot, cam, "lifted")
        result.update(grasped=True, j7_contact=round(contact, 2), j7_during_hold=[round(q7, 2), round(q7b, 2)],
                      tau7=round(robot.ctl.j["J7"].tau, 2))
        if a.place == "fixed":
            log_row(log, robot, cam, "transport")
            drop_fixed(robot, cam, a, ref, drop, out, result)
            log_row(log, robot, cam, "rest")
            go_rest(robot)
            log_row(log, robot, cam, "done")
            return 0
        if a.place == "dark" and drop_move:
            robot.cart_move(dr=drop_move[1], dj1=drop_move[0], speed=0.03, label="drop-planned")
            on_dark = True
            cam.save(os.path.join(a.outdir, "5_drop.jpg"), "drop planned")
            result["placed_on_dark"] = "planned"
            robot.cart_move(dz=-(a.lift - 0.008), speed=0.02, label="place")
        elif a.place == "dark":
            on_dark = find_dark_drop(robot, cam, a, out)
            cam.save(os.path.join(a.outdir, "5_drop.jpg"), "drop dark" if on_dark else "drop back")
            result["placed_on_dark"] = on_dark
            robot.cart_move(dz=-(a.lift - 0.008), speed=0.02, label="place")   # 落到比抓取高度高约 8 mm 处松开
        else:
            robot.cart_move(dz=-a.lift, speed=0.025, label="place")
        robot.move_joints({"J7": J7_OPEN}, 1.5)
        robot.cart_move(dz=a.lift, speed=0.03, label="leave")
        if a.place == "dark":
            fv = cam.sample(4, settle=0.5)
            cam.save(os.path.join(a.outdir, "6_after_place.jpg"), "after place")
            if fv:
                result["after_place_white_ring"] = round(cam.ring_white() or -1, 3)
                out.append(f"放下后物体周围白色比例 {result['after_place_white_ring']}")
        go_rest(robot)
    except Abort as ex:
        out.append(f"ABORT {ex}")
        try:
            cam.save(os.path.join(a.outdir, "abort.jpg"), f"abort: {ex}"[:60])
        except Exception:
            pass
        safe_retreat(robot, out)
    finally:
        robot.close()
        cam.close()
        result.update(notes=out, seconds=round(time.time() - t_start, 1), fault=robot.ctl.fault)
        json.dump({"result": result, "log": log}, open(os.path.join(a.outdir, "run.json"), "w"), ensure_ascii=False)
        if getattr(robot, "tel", None) is not None:
            json.dump({"tel": robot.tel, "marks": robot.tel_marks, "off": robot.off},
                      open(os.path.join(a.outdir, "tel.json"), "w"))
        print("RESULT", json.dumps(result, ensure_ascii=False))
    return 0 if result["grasped"] and not robot.ctl.fault else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("vision", "ref", "run", "survey", "teach-drop", "home"))
    ap.add_argument("--can", default="can1")
    ap.add_argument("--driver", default="touch3_keys.py")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--out")
    ap.add_argument("--outdir", default="/tmp/servo")
    ap.add_argument("--grasp", help="示教抓取点编码器 J1,J2,J3")
    ap.add_argument("--ref")
    ap.add_argument("--z-floor", type=float, default=-0.18, help="尖端最低高度(m, 相对底座); 装狗地面约 -0.167")
    ap.add_argument("--z-side", type=float, default=0.0, help="低于此高度须离 J1 轴 >= --r-side (避开狗身)")
    ap.add_argument("--r-side", type=float, default=0.22)
    ap.add_argument("--j1-center", type=float, default=-90.0, help="搜索前在折叠位转到的 J1 (装狗右侧)")
    ap.add_argument("--above-dz", type=float, default=0.25, help="ref: 上方参考拍摄高度 = 抓取点 + 此值, 应接近对准高度")
    ap.add_argument("--z-stop", type=float, help="下压停止高度(m), 默认 示教抓取点高度+3mm")
    ap.add_argument("--j3-start", type=float, default=15.0)
    ap.add_argument("--j3-max", type=float, default=50.0)
    ap.add_argument("--j3-scan", type=float, default=30.0, help="J1 扫描时的 J3 外抬量")
    ap.add_argument("--scan-small", type=float, default=40.0, help="小范围 J1 扫描半宽(度)")
    ap.add_argument("--j1-min", type=float, default=-160.0, help="装狗: 右侧为 J1 负向, 窗口 [-160, 5]")
    ap.add_argument("--j1-max", type=float, default=5.0)
    ap.add_argument("--gain", type=float, default=0.8)
    ap.add_argument("--area-frac", type=float, default=0.95)
    ap.add_argument("--descend-speed", type=float, default=0.012)
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--grip-extra", type=float, default=26.0, help="接触后指令再往里推的角度(度); 18->1.7Nm 偏松(dog3), 26 约 2.4Nm")
    ap.add_argument("--look-only", action="store_true", help="只找到并对准到物体上方拍图, 不夹取")
    ap.add_argument("--place", choices=("back", "dark", "fixed"), default="back", help="抓起后放回原处/放到非白色区域/放到示教的固定投放位")
    ap.add_argument("--drop-pose", default="drop-pose.json", help="固定投放位文件 (teach-drop 生成)")
    ap.add_argument("--drop-hover", type=float, default=0.08, help="投放位上方安全高度余量(m)")
    ap.add_argument("--speed", type=float, default=4.0, help="全局速度系数(各项封顶); 1 = dog7 及以前的节奏")
    ap.add_argument("--no-tel", action="store_true", help="不记录 250 Hz 驱动遥测 (默认记录到 outdir/tel.json)")
    ap.add_argument("--transport", choices=("blend", "seg"), default="blend",
                    help="运送: blend=升/平移/降合成一条圆角连续曲线(默认); seg=原三段各自起停")
    ap.add_argument("--dark-white-max", type=float, default=0.08, help="落点周围白色比例上限")
    a = ap.parse_args()
    global SPEED
    SPEED = max(0.5, min(a.speed, 6.0))
    import signal

    def _sig(signum, _f):
        raise SystemExit(128 + signum)
    for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _sig)
    signal.signal(signal.SIGUSR1, request_stop)   # 平稳喊停 -> 收回零位 (见 STOP)
    return {"vision": cmd_vision, "ref": cmd_ref, "run": cmd_run, "survey": cmd_survey, "teach-drop": cmd_teach_drop, "home": cmd_home}[a.mode](a) or 0


if __name__ == "__main__":
    sys.exit(main())
