#!/usr/bin/env python3
"""平顺度诊断 v2(抬起自近地 + 连续运送到投放位上方 5 cm): 在空中复现 run 的几类运动, 记录 250 Hz 驱动遥测 (发给电机的目标 p / 速度前馈 v / 积分力矩 ti
与电机反馈 q / dq / tau) 以及上层 _set 时间戳。不夹取、不触地。路径均取自 dog3~6 已走过的安全路径:
  零位 -> J1 -90 (move_joints, 用户认为顺的参照) -> 抬 J3 -> 伸出到 r 0.30 -> 空中下降 8 cm (模拟下压)
  -> 升到 0.162 (模拟抬起) -> 保持高度转 J1 并收到投放位正上方 (模拟运送平移) -> 回零位。
用法(板端 ~/touch3/servo): python3 diag_smooth.py --out /tmp/diag.json [--no-cam]
"""
import argparse, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("gs", os.path.join(HERE, "grasp_servo.py"))
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/diag.json")
    ap.add_argument("--no-cam", action="store_true")
    ap.add_argument("--z-low", type=float, default=-0.12)
    ap.add_argument("--drop-pose", default="drop-pose.json")
    a = ap.parse_args()
    import signal

    def _sig(signum, _f):
        raise SystemExit(128 + signum)
    for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _sig)
    ns = argparse.Namespace(driver="touch3_keys.py", can="can1", j1_min=-160.0, j1_max=5.0,
                            z_floor=-0.18, z_side=0.0, r_side=0.22)
    drop = json.load(open(a.drop_pose))["tip_j1_r_z"]
    cam = None if a.no_cam else gs.Camera()
    robot = gs.open_robot(ns)
    tel, sets, marks = [], [], []
    phase = ["init"]

    for jt in robot.ctl.j.values():
        orig = jt.frame

        def rec(kp, kd, p, v, t, jt=jt, orig=orig):
            tel.append((round(time.time(), 4), jt.name, round(p, 5), round(v, 4), round(t, 3),
                        round(jt.q, 5), round(jt.dq, 4), round(jt.tau, 3)))
            return orig(kp, kd, p, v, t)
        jt.frame = rec
    set_orig = robot._set

    def set_rec(tgt, vel):
        sets.append((round(time.time(), 4), phase[0]))
        return set_orig(tgt, vel)
    robot._set = set_rec

    def mark(name):
        phase[0] = name
        marks.append((round(time.time(), 4), name))

    notes = []
    try:
        robot.enable()
        mark("rest")
        gs.go_rest(robot)
        mark("hold")
        time.sleep(1.0)
        mark("j1_to_-93(move_joints)")
        robot.move_joints({"J1": -93.0}, 4.0)
        robot.move_joints({"J3": gs.REST["J3"] + 15.0}, 3.0)
        _, r0, z0 = robot.tip()
        robot.cart_move(dr=0.33 - r0, dz=max(z0, 0.083) - z0, speed=0.03, label="out")
        mark("down_low(cart)")
        _, _, z = robot.tip()
        robot.cart_move(dz=a.z_low - z, speed=0.03, label="down")
        time.sleep(1.0)
        mark("lift(cart)")
        robot.cart_move(dz=0.08, speed=0.025, label="lift")
        mark("lift_hold")
        time.sleep(3.0)
        mark("transport(path)")
        hov = (drop[0], drop[1], drop[2] + 0.05)
        robot.path_move(gs.transport_path(robot.tip(), hov, 0.03), label="transport")
        mark("at_hover")
        time.sleep(1.0)
        mark("rest_back")
        gs.go_rest(robot)
        mark("end")
    except gs.Abort as ex:
        notes.append(f"ABORT {ex}")
        gs.safe_retreat(robot, notes)
    finally:
        robot.close()
        if cam:
            cam.close()
        json.dump({"tel": tel, "sets": sets, "marks": marks, "notes": notes, "fault": robot.ctl.fault,
                   "off": robot.off}, open(a.out, "w"))
        print("DIAG", json.dumps({"n_tel": len(tel), "n_sets": len(sets), "notes": notes, "fault": robot.ctl.fault}, ensure_ascii=False))


if __name__ == "__main__":
    main()
