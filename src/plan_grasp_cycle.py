"""由“人手摆到抓取位”的编码器读数生成完整抓取循环路点, 并用 FK 沿路径检查。

用法: python3 plan_grasp_cycle.py <src目录> <out.json> '{"J1":..,"J2":..,"J3":..}' [lift_m=0.08] [grip_cmd=-40]
检查不通过时以非 0 退出且不写文件。
"""
import json, math, sys

sys.path.insert(0, sys.argv[1])
import kinematics as k

REST = {"J1": 0.30, "J2": 274.86, "J3": 0.30}
J7_OPEN = -69.0
TIP_Z_RANGE = (-0.015, 0.060)   # 人手摆位的抓取点相对 base 原点高度(示教 1 号为 18 mm)
MIN_TIP_Z = -0.015              # 轨迹上夹爪尖最低允许高度
MIN_REACH_R = 0.12              # 抓取点离 J1 轴最小水平距离


def build(cur, lift=0.08, grip=-40.0):
    g = k.fk(cur)["tip"]
    r = math.hypot(g[0], g[1])
    if not TIP_Z_RANGE[0] <= g[2] <= TIP_Z_RANGE[1]:
        raise ValueError(f"抓取点高度 {g[2] * 1000:.0f} mm 不像搭在桌面上, 拒绝")
    if r < MIN_REACH_R:
        raise ValueError(f"抓取点离 J1 轴仅 {r * 1000:.0f} mm, 太近, 拒绝")
    grasp = k.ik((g[0], g[1], g[2] + 0.003), cur)
    above = k.ik((g[0], g[1], g[2] + lift), cur)

    def P(e, j7=None, t=0, hold=0.3, note=""):
        d = {n: round(e[n], 3) for n in ("J1", "J2", "J3")}
        if j7 is not None:
            d["J7"] = j7
        d.update(t=t, hold=hold, note=note)
        return d

    pts = [
        P(above, t=3, hold=0.5, note="A 空爪竖直抬起"),
        P(REST, t=5, hold=1.5, note="B 收回折叠"),
        P(above, t=5, hold=1.0, note="D 到抓取点正上方"),
        P(grasp, t=3, hold=0.8, note="E 竖直下降"),
        P(grasp, j7=grip, t=2, hold=1.0, note=f"F 夹紧({grip})"),
        P(above, t=3, hold=3.0, note="G 竖直抬起保持3s"),
        P(grasp, t=3, hold=0.5, note="H 放回"),
        P(grasp, j7=J7_OPEN, t=2, hold=0.5, note="I 松开"),
        P(above, t=3, hold=0.5, note="J 空爪抬起"),
        P(REST, t=5, hold=1.0, note="K 收回折叠"),
    ]
    report = check(cur, pts)
    return {"max_dps": 15, "points": pts}, g, report


def check(cur, pts):
    out = []
    for alpha in (0.0, math.atan2(0.062, 0.265)):
        prev = dict(cur)
        for p in pts:
            tgt = {n: p.get(n, prev[n]) for n in ("J1", "J2", "J3")}
            zs = []
            for i in range(51):
                s = i / 50
                e = {n: prev[n] + (tgt[n] - prev[n]) * s for n in tgt}
                zs.append(k.fk(e, alpha=alpha)["tip"][2])
            if min(zs) < MIN_TIP_Z:
                raise ValueError(f"{p['note']} 夹爪尖最低 {min(zs) * 1000:.0f} mm, 低于桌面限制, 拒绝")
            out.append((round(math.degrees(alpha), 1), p["note"], round(min(zs) * 1000), round(zs[-1] * 1000)))
            prev = tgt
    return out


if __name__ == "__main__":
    cur = json.loads(sys.argv[3])
    lift = float(sys.argv[4]) if len(sys.argv) > 4 else 0.08
    grip = float(sys.argv[5]) if len(sys.argv) > 5 else -40.0
    try:
        plan, g, rep = build(cur, lift, grip)
    except ValueError as e:
        print("REJECT", e)
        sys.exit(2)
    json.dump(plan, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
    print(f"grasp tip r={math.hypot(g[0], g[1]) * 1000:.0f}mm z={g[2] * 1000:.0f}mm J1={cur['J1']:.1f}")
    for a, note, zmin, zend in rep:
        if a == 0.0:
            print(f"  {note:<14} 尖端最低 {zmin} mm, 段末 {zend} mm")
