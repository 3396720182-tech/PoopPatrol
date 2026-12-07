#!/usr/bin/env python3
"""板端 RL 运动控制入口 (与 grasp_servo.py / touch3_keys.py / kinematics.py / vla/ / rl/ 同目录)。

--policy 取值: baseline (解析控制器, 联调用) / *.npz / *.onnx / *.bin (BPU 量化模型)
--goal  目标点 "J1度,r米,z米" (与 grasp_servo 的尖端表示一致), 负数开头须写成 --goal=-90,0.35,-0.12

子命令:
  bench   不碰电机: 推理延迟 (p50 / p99 / max); 给 --ref 浮点模型时同时报告量化误差
  sim     不碰电机: 在 ReachEnv 仿真 (域随机化) 里评估成功率 / 到点用时 / 越界次数
  ping    不使能: 读当前关节, 以 --goal 构造观测推理一次, 打印动作与安全层判定
  reach   使能 -> 起始观察位 -> RL 闭环把尖端送到 --goal (--seconds 上限) -> 回零位 -> 失能

例:
  python3 rl_run.py bench --policy rl_policy_bpu.bin --ref policy.npz
  python3 rl_run.py sim   --policy rl_policy_bpu.bin --episodes 100
  python3 rl_run.py ping  --policy rl_policy_bpu.bin --goal=-90,0.35,-0.12
  python3 rl_run.py reach --policy rl_policy_bpu.bin --goal=-90,0.35,-0.12 --outdir /tmp/rl_1

安全: 沿用 grasp_servo 的启动检查 (四电机失能且反馈新鲜)、机械臂进程锁、工作空间与驱动保护;
策略输出另经 vla.safety.ActionGuard (限速 / 限加速度 / 关节窗口 / 工作空间复核), 推理超预算按加速度上限减速。
目标点本身先过工作空间检查, 不合格不使能。鼠标左键 (SIGUSR1) 喊停 -> 减速停下后收回零位。
中止时只要驱动仍使能就先收回零位再失能; 驱动故障或进程被杀时直接失能 (同 grasp_servo)。夹爪不动。
"""
import argparse, importlib.util, json, os, signal, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _load(name, fname):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


gs = _load("grasp_servo", "grasp_servo.py")
from rl import controller, policy as policy_mod, spec  # noqa: E402
from vla import safety  # noqa: E402


def parse_goal(s):
    try:
        j1, r, z = (float(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("--goal 格式: J1度,r米,z米 (例 --goal=-90,0.35,-0.12)")
    return j1, r, z


def load_checked_policy(name):
    """加载并空跑一次推理 (维度 / 非数检查), 让模型问题在使能前暴露。"""
    pol = policy_mod.load_policy(name)
    try:
        policy_mod.check_action(pol.infer([0.0] * spec.OBS_DIM))
    except Exception as ex:
        raise policy_mod.PolicyLoadError(f"模型试推理失败: {ex}")
    return pol


def positive_vmax(s):
    v = float(s)
    if not 0.0 < v <= spec.VMAX:
        raise argparse.ArgumentTypeError(f"--vmax 须在 (0, {spec.VMAX}] 度/s 内 (策略按 {spec.VMAX}°/s 训练)")
    return v


def build_guard(a, ws):
    """与 vla_run.build_guard 同口径: J1 窗口取命令行, J2/J3 同驱动层绝对限位, 工作空间复用 grasp_servo.Workspace。"""
    def ws_check(j1, r, z):
        try:
            ws.check(j1, r, z)
        except gs.Abort as ex:
            raise safety.Unsafe(str(ex))
    lims = dict(gs.joint_abs_lims(0.0), J1=(a.j1_min, a.j1_max))
    vmax = {n: a.vmax for n in spec.JOINTS}
    return safety.ActionGuard(limits=lims, vmax=vmax, tip_fn=lambda e: spec.tip_jrz(e), ws_check=ws_check)


def make_ws(a):
    return gs.Workspace(a.j1_min, a.j1_max, z_floor=a.z_floor, z_side=a.z_side, r_side=a.r_side)


def check_goal(a, ws):
    """目标点先过工作空间, 并确认 IK 可达; 返回 base 坐标。"""
    j1, r, z = a.goal
    ws.check(j1, r, z)
    try:
        spec.kin.ik(spec.goal_from_jrz(j1, r, z), {"J1": 0.0, "J2": gs.REST["J2"], "J3": 0.0})
    except ValueError as ex:
        raise gs.Abort(f"目标不可达: {ex}")
    return spec.goal_from_jrz(j1, r, z)


def cmd_bench(a):
    from rl import export
    pol = policy_mod.load_policy(a.policy)
    obs = export.calibration_obs(a.n, a.seed)
    for o in obs[:10]:                     # 预热
        pol.infer(o.tolist())
    lat = []
    for o in obs:
        t = time.perf_counter()
        pol.infer(o.tolist())
        lat.append(time.perf_counter() - t)
    res = {"policy": a.policy, "backend": pol.name, **controller.latency_stats(lat), "n": len(lat)}
    if a.ref:
        res["vs_ref"] = export.compare(policy_mod.load_policy(a.ref), pol, obs)
    print("BENCH", json.dumps(res, ensure_ascii=False))
    return 0


def cmd_sim(a):
    from rl import env as env_mod
    res = env_mod.evaluate(policy_mod.load_policy(a.policy), a.episodes, seed=a.seed, randomize=not a.nominal)
    print("SIM", json.dumps({"policy": a.policy, **res}, ensure_ascii=False))
    return 0


def cmd_ping(a):
    res = {}
    try:
        ws = make_ws(a)
        goal = check_goal(a, ws)
        pol = load_checked_policy(a.policy)
        robot = gs.open_robot(a)            # 只读: 不使能
        try:
            enc = {n: robot.enc()[n] for n in spec.JOINTS}
            obs = spec.make_obs(enc, {}, goal, [0.0] * spec.ACT_DIM)
            t = time.perf_counter()
            act = policy_mod.check_action(pol.infer(obs))
            res.update(latency_ms=round(1000 * (time.perf_counter() - t), 3), backend=pol.name,
                       action=[round(x, 4) for x in act], vel_dps={k: round(v, 2) for k, v in spec.action_to_vel(act).items()},
                       tip=[round(x, 4) for x in spec.tip_jrz(enc)], goal=list(a.goal))
            g = build_guard(a, robot.ws)
            nxt = g.step_velocity(spec.action_to_vel(act), enc, spec.DT)
            try:
                g.check_pose(dict(robot.enc(), **nxt))
                res["guard"] = "下一拍可执行"
            except safety.Unsafe as ex:
                res["guard"] = f"拒绝: {ex}"
        finally:
            robot.close()
    except (gs.Abort, policy_mod.PolicyLoadError, ValueError) as ex:
        res["error"] = str(ex)
    print("PING", json.dumps(res, ensure_ascii=False))
    return 0 if "error" not in res else 3


def cmd_reach(a):
    os.makedirs(a.outdir, exist_ok=True)
    result, out, events = {"ok": False, "policy": a.policy, "goal": list(a.goal)}, [], []
    try:                                    # 目标、模型、驱动的问题都在使能前暴露
        ws = make_ws(a)
        goal = check_goal(a, ws)
        pol = load_checked_policy(a.policy)
        robot = gs.open_robot(a)
    except (gs.Abort, policy_mod.PolicyLoadError) as ex:
        print("RESULT", json.dumps(dict(result, notes=[f"ABORT 启动检查: {ex}"]), ensure_ascii=False))
        return 3
    t_start = time.time()
    try:
        ctl = controller.RlMotionController(
            robot, pol, build_guard(a, robot.ws), goal, should_stop=gs.stop_point,
            stop_requested=lambda: gs.STOP["req"] and not gs.STOP["fired"], tol=a.tol,
            infer_budget=a.budget_ms / 1000.0, log=events)
        robot.enable()
        gs.go_rest(robot)
        if a.j1_center is not None:
            robot.move_joints({"J1": a.j1_center}, 4.0)
        robot.move_joints({"J3": gs.REST["J3"] + a.j3_start}, 3.0)
        result.update(ctl.run(a.seconds))
        result["ok"] = result["reason"] == "reached"
        gs.go_rest(robot)
    except Exception as ex:   # 含 Abort / Unsafe 及未预期异常: 一律先收回零位再失能
        out.append(f"ABORT {ex}" if isinstance(ex, (gs.Abort, safety.Unsafe)) else f"ABORT {ex!r}")
        gs.safe_retreat(robot, out)
    finally:
        robot.close()
        result.update(notes=out, seconds=round(time.time() - t_start, 1), fault=robot.ctl.fault)
        with open(os.path.join(a.outdir, "run.json"), "w") as f:
            json.dump({"result": result, "events": events}, f, ensure_ascii=False)
        print("RESULT", json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] and not robot.ctl.fault else 3


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("bench", "sim", "ping", "reach"))
    ap.add_argument("--policy", default="baseline", help="baseline / *.npz / *.onnx / *.bin")
    ap.add_argument("--ref", help="bench: 浮点参考模型 (.npz / .onnx), 报告量化误差")
    ap.add_argument("--n", type=int, default=500, help="bench: 样本数")
    ap.add_argument("--episodes", type=int, default=100, help="sim: 回合数")
    ap.add_argument("--nominal", action="store_true", help="sim: 关闭域随机化, 用标称参数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--goal", type=parse_goal, default=(-90.0, 0.35, -0.12), help="目标 J1度,r米,z米; 负数开头写成 --goal=-90,0.35,-0.12")
    ap.add_argument("--seconds", type=float, default=8.0, help="reach: 闭环最长时间(s)")
    ap.add_argument("--tol", type=float, default=0.01, help="到点判定半径(m)")
    ap.add_argument("--budget-ms", type=float, default=15.0, help="单拍推理预算(ms), 超出则该拍减速")
    ap.add_argument("--vmax", type=positive_vmax, default=30.0, help="J1/J2/J3 限速(度/s), (0, 30]; 低于 30 会改变策略训练时的速度尺度")
    ap.add_argument("--outdir", default="/tmp/rl")
    # 以下与 grasp_servo / vla_run 同名同默认 (装狗配置)
    ap.add_argument("--can", default="can1")
    ap.add_argument("--driver", default="touch3_keys.py")
    ap.add_argument("--z-floor", type=float, default=-0.165)
    ap.add_argument("--z-side", type=float, default=0.0)
    ap.add_argument("--r-side", type=float, default=0.22)
    ap.add_argument("--j1-min", type=float, default=-160.0)
    ap.add_argument("--j1-max", type=float, default=5.0)
    ap.add_argument("--j1-center", type=float, default=-90.0)
    ap.add_argument("--j3-start", type=float, default=15.0)
    ap.add_argument("--speed", type=float, default=4.0, help="回零位/起始位等固定动作的速度系数 (同 grasp_servo)")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.mode in ("bench", "sim"):
        return {"bench": cmd_bench, "sim": cmd_sim}[a.mode](a)
    gs.SPEED = max(0.5, min(a.speed, 6.0))

    def _sig(signum, _f):
        raise SystemExit(128 + signum)
    for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _sig)
    signal.signal(signal.SIGUSR1, gs.request_stop)
    return {"ping": cmd_ping, "reach": cmd_reach}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
