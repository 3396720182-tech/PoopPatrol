#!/usr/bin/env python3
"""板端 VLA 入口 (与 grasp_servo.py / touch3_keys.py / kinematics.py / vla/ 同目录)。

子命令:
  ping    不使能电机: 取一帧 + 当前关节状态请求一次策略, 打印动作块及安全层判定
  run     使能 -> 折叠位转到搜索中轴并抬 J3 -> VLA 闭环执行 (--seconds 上限) -> 回零位 -> 失能
  record  用 grasp_servo 自动抓取流程录示教数据: vla_run.py record --root DIR --task "..." -- <grasp_servo run 参数>

例:
  python3 vla_run.py ping --server http://192.168.1.50:8000 --prompt "pick up the yellow block and put it in the orange box"
  python3 vla_run.py run  --server http://192.168.1.50:8000 --prompt "..." --seconds 60 --outdir /tmp/vla_1 --record /data/touchr1_vla
  python3 vla_run.py record --root /data/touchr1_demos --task "..." -- --ref ref.json --outdir /tmp/servo_d1 \
      --place fixed --drop-pose drop-pose.json --area-frac 1.5

安全: 沿用 grasp_servo 的启动检查 (四电机失能且反馈新鲜)、机械臂进程锁、工作空间与驱动保护;
策略输出另经 vla.safety (动作块校验 / 限速限加速度 / 夹爪接触保护)。鼠标左键 (SIGUSR1) 喊停 -> 减速停下后收回零位。
策略或程序中止时, 只要驱动仍使能就先收回零位再失能; 驱动自身故障或进程被杀时直接失能 (同 grasp_servo)。
不在高处松爪: 结束时夹爪保持当前开合, 随臂收回。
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
from vla import client, controller, recorder, safety, spec  # noqa: E402


def build_guard(a, ws):
    """J1 窗口取命令行 (装狗右侧 [-160, 5]); J2/J3 同 grasp_servo 驱动层绝对限位; 工作空间复用 grasp_servo.Workspace。"""
    def ws_check(j1, r, z):
        try:
            ws.check(j1, r, z)
        except gs.Abort as ex:
            raise safety.Unsafe(str(ex))
    lims = dict(gs.joint_abs_lims(0.0), J1=(a.j1_min, a.j1_max))
    vmax = {"J1": a.vmax, "J2": a.vmax, "J3": a.vmax}
    return safety.ActionGuard(limits=lims, vmax=vmax, tip_fn=spec.tip_of, ws_check=ws_check, max_jump_deg=a.max_jump)


def build_policy(a):
    if a.server.startswith("openpi://"):
        host, _, port = a.server[len("openpi://"):].partition(":")
        return client.OpenPIPolicyClient(host, int(port or 8000))
    return client.HttpPolicyClient(a.server, timeout=a.timeout)


def wait_frame(cam, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cam.latest()[3] is not None:
            return
        time.sleep(0.05)
    raise gs.Abort("相机 5 s 内没有画面")


def start_pose(robot, a):
    """与 grasp_servo run 相同的起始观察位: 零位 -> 张爪 -> 转到 J1 中轴 -> J3 外抬。"""
    gs.go_rest(robot)
    robot.move_joints({"J7": gs.J7_OPEN}, 1.0)
    if a.j1_center is not None:
        robot.move_joints({"J1": a.j1_center}, 4.0)
    robot.move_joints({"J3": gs.REST["J3"] + a.j3_start}, 3.0)


def cmd_ping(a):
    cam = gs.Camera()
    res = {}
    try:
        robot = gs.open_robot(a)    # 只读: 不使能
        try:
            wait_frame(cam)
            # 未使能时驱动里的指令值无效 (初值 0), 参考与当前位置一律用实测读数
            enc = robot.enc()
            state = spec.enc_to_vec(enc)
            _, _, _, frame = cam.latest()
            policy = build_policy(a)
            t0 = time.time()
            vecs = policy.infer(state, recorder.jpeg_encoder()(frame), a.prompt, command=state)
            res.update(latency=round(time.time() - t0, 3), state=[round(x, 4) for x in state], n_actions=len(vecs))
            chunk = [spec.vec_to_enc(v, enc) for v in vecs]
            res["first"] = {k: round(v, 2) for k, v in chunk[0].items()}
            res["last"] = {k: round(v, 2) for k, v in chunk[-1].items()}
            try:
                ok = build_guard(a, robot.ws).validate_chunk(chunk, current=enc)
                res["guard"] = f"可执行 {len(ok)}/{len(chunk)} 步"
            except safety.Unsafe as ex:
                res["guard"] = f"拒绝: {ex}"
        finally:
            robot.close()
    except (gs.Abort, client.PolicyError) as ex:
        res["error"] = str(ex)
    finally:
        cam.close()
    print("PING", json.dumps(res, ensure_ascii=False))
    return 0 if "error" not in res else 3


def cmd_run(a):
    os.makedirs(a.outdir, exist_ok=True)
    cam = gs.Camera()
    try:
        robot = gs.open_robot(a)
    except gs.Abort as ex:
        cam.close()
        print("RESULT", json.dumps({"ok": False, "notes": [f"ABORT 启动检查: {ex}"]}, ensure_ascii=False))
        return 3
    out, events, result = [], [], {"ok": False, "prompt": a.prompt}
    rec = writer = None
    t_start = time.time()
    try:
        # 连不上服务、录制目录不可写等问题在使能前暴露 (此时直接失能退出是安全的)
        wait_frame(cam)
        policy = build_policy(a)
        enc = recorder.jpeg_encoder()
        if a.record:
            writer = recorder.EpisodeWriter(a.record, a.prompt)
            rec = recorder.Recorder(robot, lambda: cam, writer, enc)
        ctl = controller.VlaController(
            robot, cam, policy, build_guard(a, robot.ws), safety.GripperGuard(extra_deg=a.grip_extra), a.prompt, enc,
            should_stop=gs.stop_point, stop_requested=lambda: gs.STOP["req"] and not gs.STOP["fired"],
            hold_timeout=a.hold_timeout, startup_timeout=a.startup_timeout, log=events)
        robot.enable()
        start_pose(robot, a)
        cam.save(os.path.join(a.outdir, "0_start.jpg"), "vla start")
        if rec is not None:
            rec.start()
        result.update(ctl.run(a.seconds))
        cam.save(os.path.join(a.outdir, "1_end.jpg"), "vla end")
        gs.go_rest(robot)
        result["ok"] = True
    except Exception as ex:   # 含 Abort / Unsafe / PolicyError 及未预期异常: 一律先收回零位再失能
        out.append(f"ABORT {ex!r}" if not isinstance(ex, (gs.Abort, safety.Unsafe, client.PolicyError)) else f"ABORT {ex}")
        try:
            cam.save(os.path.join(a.outdir, "abort.jpg"), f"abort: {ex}"[:60])
        except Exception:
            pass
        gs.safe_retreat(robot, out)
    finally:
        if rec is not None and rec.is_alive():
            rec.stop()
        if writer is not None:
            writer.close(success=None, notes={"source": "vla", "prompt": a.prompt, "result_ok": result["ok"]})
        robot.close()
        cam.close()
        result.update(notes=out, seconds=round(time.time() - t_start, 1), fault=robot.ctl.fault)
        with open(os.path.join(a.outdir, "run.json"), "w") as f:
            json.dump({"result": result, "events": events}, f, ensure_ascii=False)
        print("RESULT", json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] and not robot.ctl.fault else 3


def outdir_of(gs_args, default="/tmp/servo"):
    """grasp_servo 参数里的 --outdir (支持 `--outdir X` 与 `--outdir=X`)。"""
    out = default
    for i, x in enumerate(gs_args):
        if x == "--outdir" and i + 1 < len(gs_args):
            out = gs_args[i + 1]
        elif x.startswith("--outdir="):
            out = x.split("=", 1)[1]
    return out


def read_run_result(path, not_before):
    """读 grasp_servo 的 run.json -> (result, 是否成功)。文件早于本轮开始 (上一轮遗留) 或读不了一律算失败。"""
    try:
        if os.path.getmtime(path) < not_before:
            return {}, False
        with open(path) as f:
            res = json.load(f)["result"]
    except (OSError, ValueError, KeyError):
        return {}, False
    return res, bool(res.get("grasped")) and not any(n.startswith("ABORT") for n in res.get("notes", []))


def cmd_record(a, gs_args):
    """包一层 grasp_servo run: 机械臂打开后起录制线程, 结束后按 run.json 的 grasped 标记成功与否。"""
    holder = {"cam": None, "rec": None, "writer": None}
    BaseCam, base_open = gs.Camera, gs.open_robot

    class RecCam(BaseCam):
        def __init__(self, *k, **kw):
            super().__init__(*k, **kw)
            holder["cam"] = self

    def open_and_record(args):
        robot = base_open(args)
        writer = recorder.EpisodeWriter(a.root, a.task)
        phase = lambda: robot.tel_marks[-1][1] if getattr(robot, "tel_marks", None) else None
        rec = recorder.Recorder(robot, lambda: holder["cam"], writer, recorder.jpeg_encoder(), phase_fn=phase)
        rec.start()
        holder.update(rec=rec, writer=writer)
        return robot

    outdir = outdir_of(gs_args)
    t_begin = time.time()
    gs.Camera, gs.open_robot = RecCam, open_and_record
    argv = sys.argv
    sys.argv = ["grasp_servo.py", "run"] + gs_args
    try:
        rc = gs.main()
    finally:
        sys.argv = argv
        gs.Camera, gs.open_robot = BaseCam, base_open
        if holder["rec"] is not None:
            holder["rec"].stop()
    if holder["writer"] is None:
        return rc
    res, success = read_run_result(os.path.join(outdir, "run.json"), t_begin)
    path = holder["writer"].close(success=success, notes={"source": "grasp_servo", "run_outdir": outdir,
                                                          "seconds": res.get("seconds"), "record_errors": holder["rec"].errors})
    print("EPISODE", json.dumps({"dir": path, "steps": holder["writer"].n, "success": success}, ensure_ascii=False))
    return rc


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("ping", "run", "record"))
    ap.add_argument("--server", default="http://127.0.0.1:8000", help="策略服务: http://host:port 或 openpi://host:port")
    ap.add_argument("--prompt", default="pick up the yellow block and put it in the orange box")
    ap.add_argument("--timeout", type=float, default=2.0, help="单次推理请求超时(s)")
    ap.add_argument("--seconds", type=float, default=60.0, help="VLA 闭环最长时间(s)")
    ap.add_argument("--hold-timeout", type=float, default=0.6, help="运行中连续这么久没有可执行动作则中止(s)")
    ap.add_argument("--startup-timeout", type=float, default=5.0, help="第一块动作最多等这么久(s)")
    ap.add_argument("--vmax", type=float, default=30.0, help="J1/J2/J3 每拍限速(度/s)")
    ap.add_argument("--max-jump", type=float, default=20.0, help="动作块首步离当前指令的最大偏差(度)")
    ap.add_argument("--grip-extra", type=float, default=26.0, help="夹爪接触后最多再往里推的角度(度)")
    ap.add_argument("--outdir", default="/tmp/vla")
    ap.add_argument("--record", help="run 时同时录制到此目录 (vla.recorder 格式)")
    ap.add_argument("--root", help="record: 示教数据目录")
    ap.add_argument("--task", default="pick up the yellow block and put it in the orange box", help="record: 任务描述")
    # 以下与 grasp_servo 同名同默认 (装狗配置)
    ap.add_argument("--can", default="can1")
    ap.add_argument("--driver", default="touch3_keys.py")
    ap.add_argument("--z-floor", type=float, default=-0.165,
                    help="尖端最低高度(m); 装狗地面约 -0.167, 示教抓取点 -0.167 (grasp_servo 下压停在 +3 mm)")
    ap.add_argument("--z-side", type=float, default=0.0)
    ap.add_argument("--r-side", type=float, default=0.22)
    ap.add_argument("--j1-min", type=float, default=-160.0)
    ap.add_argument("--j1-max", type=float, default=5.0)
    ap.add_argument("--j1-center", type=float, default=-90.0)
    ap.add_argument("--j3-start", type=float, default=15.0)
    ap.add_argument("--speed", type=float, default=4.0, help="回零位/起始位等固定动作的速度系数 (同 grasp_servo)")
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    gs_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, gs_args = argv[:i], argv[i + 1:]
    a = parser().parse_args(argv)
    if a.mode == "record":
        if not a.root:
            parser().error("record 需要 --root")
        return cmd_record(a, gs_args)   # 信号与速度由 grasp_servo.main 设置

    gs.SPEED = max(0.5, min(a.speed, 6.0))

    def _sig(signum, _f):
        raise SystemExit(128 + signum)
    for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _sig)
    signal.signal(signal.SIGUSR1, gs.request_stop)
    return {"ping": cmd_ping, "run": cmd_run}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
