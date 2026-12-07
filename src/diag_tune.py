#!/usr/bin/env python3
"""低速爬行(stick-slip)调参诊断: 在空中 J1 -90 / r 0.30 处, 对每组增益做同样的慢速动作并记录 250 Hz 遥测:
  竖直下降 4 cm / 上升 4 cm (12 mm/s, 与视觉下压同速) + J1 ±4° (2°/s)。
增益切换: 先 0.5 s 线性过渡, 再静止 1.5 s 检查振荡(任一关节 |dq| 均方根 > 1.5°/s 或 |p-q| > 0.6°)则恢复原增益并停止。
可选 --fric "J1=0.3,J2=0.4,J3=0.4": 加按指令速度方向的库仑摩擦前馈 (tanh(v/0.5°/s))。
用法(板端 ~/touch3/servo): python3 diag_tune.py --out /tmp/tune.json --cfg base --cfg kd5 ...
"""
import argparse, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util
spec = importlib.util.spec_from_file_location("gs", os.path.join(HERE, "grasp_servo.py"))
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)

CFGS = {   # name -> {joint: (kp, kd)}; 未列出的关节用原值
    "base": {},
    "kd5": {"J2": (120, 5.0), "J3": (120, 5.0), "J1": (60, 3.5)},
    "kp200": {"J2": (200, 5.0), "J3": (200, 5.0), "J1": (100, 4.0)},
    "kp280": {"J2": (280, 5.0), "J3": (280, 5.0), "J1": (140, 5.0)},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/tune.json")
    ap.add_argument("--cfg", action="append", default=[])
    ap.add_argument("--fric", default="", help="J1=0.3,J2=0.4 ... 库仑摩擦前馈 Nm, 对所有组生效")
    a = ap.parse_args()
    import signal

    def _sig(signum, _f):
        raise SystemExit(128 + signum)
    for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _sig)
    cfgs = a.cfg or ["base", "kd5", "kp200"]
    fric = {k: float(v) for k, v in (x.split("=") for x in a.fric.split(",") if x)}
    ns = argparse.Namespace(driver="touch3_keys.py", can="can1", j1_min=-160.0, j1_max=5.0,
                            z_floor=-0.18, z_side=0.0, r_side=0.22)
    robot = gs.open_robot(ns)
    base = {n: (jt.sp["kp"], jt.sp["kd"]) for n, jt in robot.ctl.j.items()}
    tel, marks, notes, held = [], [], [], {}

    for jt in robot.ctl.j.values():
        if jt.name == "J7":
            continue
        orig = jt.frame

        def rec(kp, kd, p, v, t, jt=jt, orig=orig):
            f = fric.get(jt.name, 0.0)
            if f:
                t = t + f * math.tanh(v / math.radians(0.3))
            tel.append((round(time.time(), 4), jt.name, round(p, 5), round(v, 4), round(t, 3),
                        round(jt.q, 5), round(jt.dq, 4), round(jt.tau, 3), kp, kd))
            return orig(kp, kd, p, v, t)
        jt.frame = rec

    def mark(name):
        marks.append((round(time.time(), 4), name))

    def set_gains(target, T=0.5):
        start = {n: (jt.sp["kp"], jt.sp["kd"]) for n, jt in robot.ctl.j.items() if n != "J7"}
        t0 = time.time()
        while True:
            robot.guard()
            s = min((time.time() - t0) / T, 1.0)
            with robot.ctl.lock:
                for n, (kp0, kd0) in start.items():
                    kp1, kd1 = target.get(n, base[n])
                    robot.ctl.j[n].sp["kp"] = kp0 + (kp1 - kp0) * s
                    robot.ctl.j[n].sp["kd"] = kd0 + (kd1 - kd0) * s
            if s >= 1:
                return
            time.sleep(0.02)

    def hold_check(sec=1.5):
        t0, sq, n, emax = time.time(), {}, 0, 0.0
        while time.time() - t0 < sec:
            robot.guard()
            for nm, jt in robot.ctl.j.items():
                if nm == "J7":
                    continue
                sq[nm] = sq.get(nm, 0.0) + math.degrees(jt.dq) ** 2
                emax = max(emax, abs(math.degrees(jt.cmd - jt.q)))
            n += 1
            time.sleep(0.01)
        rms = {k: math.sqrt(v / n) for k, v in sq.items()}
        return rms, emax

    try:
        robot.enable()
        gs.go_rest(robot)
        robot.move_joints({"J1": -90.0}, 4.0)
        robot.move_joints({"J3": gs.REST["J3"] + 15.0}, 3.0)
        _, r0, z0 = robot.tip()
        robot.cart_move(dr=0.30 - r0, dz=max(z0, 0.083) - z0, speed=0.03, label="out")
        for c in cfgs:
            mark(f"{c}:gain")
            set_gains(CFGS[c])
            rms, emax = hold_check()
            held[c] = {"dq_rms": {k: round(v, 2) for k, v in rms.items()}, "emax": round(emax, 3)}
            if max(rms.values()) > 1.5 or emax > 0.6:
                notes.append(f"{c}: 静止振荡 rms={rms} emax={emax:.2f}, 恢复原增益并停止")
                set_gains({})
                break
            mark(f"{c}:down")
            robot.cart_move(dz=-0.04, speed=0.012, label="down")
            mark(f"{c}:up")
            robot.cart_move(dz=0.04, speed=0.012, label="up")
            mark(f"{c}:j1+")
            robot.cart_move(dj1=4.0, j1_speed=2.0, label="j1+")
            mark(f"{c}:j1-")
            robot.cart_move(dj1=-4.0, j1_speed=2.0, label="j1-")
            mark(f"{c}:end")
        set_gains({})
        mark("rest_back")
        gs.go_rest(robot)
        mark("end")
    except gs.Abort as ex:
        notes.append(f"ABORT {ex}")
        try:
            set_gains({})
        except gs.Abort:
            pass
        gs.safe_retreat(robot, notes)
    finally:
        robot.close()
        json.dump({"tel": tel, "marks": marks, "notes": notes, "held": held, "fault": robot.ctl.fault,
                   "off": robot.off, "fric": fric}, open(a.out, "w"))
        print("TUNE", json.dumps({"n": len(tel), "held": held, "notes": notes, "fault": robot.ctl.fault}, ensure_ascii=False))


if __name__ == "__main__":
    main()
