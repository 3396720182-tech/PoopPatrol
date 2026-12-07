"""Touch R1 (3+1 轴改装) 正/逆运动学, 依据原厂 FastTouchV2.SLDASM.urdf + SDK motor_signs。

来源:
  legacy/startouch_sdk/src/config/FastTouchV2.SLDASM.urdf (与用户提供的 ~/Downloads/FastTouchV2.SLDASM.urdf 逐字节相同)
  legacy/startouch_sdk/src/config/robot_kinematics.yaml: motor_signs: [1, -1, -1, ...], 无零位偏移项
  -> q_urdf = sign * 编码器角; J2 编码器上电表示相差整圈(实测 274.86 = -85.14 + 360), 按 URDF 限位取模。
URDF (base_link 坐标, x 为 J1=0 时手臂所在平面的前方, z 向上):
  joint1: z 轴, 原点 (0,0,0)          限位 ±2.824 rad
  joint2: y 轴, 原点 (0.024,0,0.117)   限位 [-0.366, 3.508]  q2=0 时大臂水平指向 -x, q2 增大则抬起
  joint3: y 轴, link2 上 (-0.265,0,0)  限位 [-3.193, 0]      q3=0 为小臂完全折回(硬限位), 负向展开
改装: J4-J6 已拆, 小臂削短后直接装夹爪; J3 到接近夹爪尖约 TOOL_LEN(用户实测 310 mm),
  尖端相对 link3 x 轴的仰角 TOOL_ALPHA 未知(0 ~ atan(62/265)=13.2°), 默认 0。
"""
import math

J2_ORIGIN = (0.024, 0.117)     # (x, z) in link1 frame
L2 = 0.265                     # J2 -> J3
TOOL_LEN = 0.310               # J3 -> 接近夹爪尖 (用户实测, 距真正尖端差几 mm)
TOOL_ALPHA = 0.0               # rad, 尖端方向相对 link3 x 轴
SIGNS = {"J1": 1, "J2": -1, "J3": -1}
LIMITS = {"J1": (-2.824, 2.824), "J2": (-0.366, 3.508), "J3": (-3.193, 0.0)}


def enc_to_q(enc_deg):
    """编码器角(度) -> URDF 关节角(rad)。J2 按限位区间取模 360°。"""
    q = {}
    for n in ("J1", "J2", "J3"):
        v = math.radians(SIGNS[n] * enc_deg[n])
        if n == "J2":
            lo, hi = LIMITS["J2"]
            mid = (lo + hi) / 2
            v = v - 2 * math.pi * round((v - mid) / (2 * math.pi))
        q[n] = v
    return q


def q_to_enc(q, ref_enc_deg):
    """URDF 关节角(rad) -> 编码器角(度)。J2 选与 ref 读数同一圈的表示。"""
    out = {}
    for n in ("J1", "J2", "J3"):
        e = SIGNS[n] * math.degrees(q[n])
        if n == "J2":
            e = e + 360.0 * round((ref_enc_deg["J2"] - e) / 360.0)
        out[n] = e
    return out


def fk_q(q, tool_len=TOOL_LEN, alpha=TOOL_ALPHA):
    """返回 dict: j3 / tip 的 base 坐标 (m), 以及小臂(尖端方向)相对水平的仰角(度)。"""
    q1, q2, q3 = q["J1"], q["J2"], q["J3"]
    x2, z2 = J2_ORIGIN
    xr3 = x2 - L2 * math.cos(q2)
    z3 = z2 + L2 * math.sin(q2)
    th = q2 + q3 - alpha
    xrt = xr3 + tool_len * math.cos(th)
    zt = z3 - tool_len * math.sin(th)
    c, s = math.cos(q1), math.sin(q1)
    return {
        "j3": (xr3 * c, xr3 * s, z3),
        "tip": (xrt * c, xrt * s, zt),
        "upper_elev_deg": math.degrees(math.atan2(math.sin(q2), -math.cos(q2))),
        "tool_elev_deg": math.degrees(math.atan2(-math.sin(th), math.cos(th))),
    }


def fk(enc_deg, **kw):
    return fk_q(enc_to_q(enc_deg), **kw)


def ik(tip_xyz, ref_enc_deg, tool_len=TOOL_LEN, alpha=TOOL_ALPHA):
    """尖端位置 -> 编码器角(度)。3 自由度只解位置, 不控姿态。超限/不可达抛 ValueError。"""
    x, y, z = tip_xyz
    q1 = math.atan2(y, x)
    r = math.hypot(x, y)
    px, pz = r - J2_ORIGIN[0], z - J2_ORIGIN[1]
    d2 = px * px + pz * pz
    c = (d2 - L2 * L2 - tool_len * tool_len) / (2 * L2 * tool_len)
    if not -1.0 <= c <= 1.0:
        raise ValueError(f"不可达: J2 到目标 {math.sqrt(d2) * 1000:.0f} mm")
    delta = -math.acos(c)           # q3 in [-183°, 0] 对应 delta<=0 的唯一分支
    b2 = math.atan2(pz, px) - math.atan2(tool_len * math.sin(delta), L2 + tool_len * math.cos(delta))
    q2 = math.pi - b2
    q2 = q2 - 2 * math.pi * round((q2 - sum(LIMITS["J2"]) / 2) / (2 * math.pi))
    q3 = alpha - math.pi - delta
    q = {"J1": q1, "J2": q2, "J3": q3}
    for n, v in q.items():
        lo, hi = LIMITS[n]
        if not lo <= v <= hi:
            raise ValueError(f"{n}={math.degrees(v):.1f}° 超出 URDF 限位 [{math.degrees(lo):.1f}, {math.degrees(hi):.1f}]")
    return q_to_enc(q, ref_enc_deg)


if __name__ == "__main__":
    import json, sys
    poses = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    for name, e in poses.items():
        f = fk(e)
        print(name, {k: (tuple(round(v * 1000, 1) for v in f[k]) if isinstance(f[k], tuple) else round(f[k], 1)) for k in f})
