#!/usr/bin/env python3
# touch3_keys.py - 鹿明 Touch R1: J1 J2 J3 + J7 键盘控制 (达妙 MIT 模式, SocketCAN 直连电机)
# 键位: 1/2=J1 -/+  3/4=J2 -/+  5/6=J3 -/+  7/8=J7 -/+  空格=停止  [ ]=降/升速度
#       e=使能并锁定当前位置  r=清除故障并重新锁定  x=失能(臂会松)  q=退出(停止控制，须先托稳)
# 用法: python3 touch3_keys.py --info          只读,列出电机状态,不使能
#       python3 touch3_keys.py --can can1      真机, 先按 e 使能, 每个关节限制在起点 ±--range° 内(默认 90)
import argparse, math, os, select, shutil, socket, struct, sys, threading, time

KP_MAX, KD_MAX = 500.0, 5.0  # 达妙 MIT 标准量程 (假设, 真机首次运行前要核对)
SPEC = {
    "J1": dict(mid=1, keys="12", kp=140.0, kd=5.0, tau=20.0, imax=4.0, vmax=45.0, acc=300.0, fric=0.4),
    "J2": dict(mid=2, keys="34", kp=280.0, kd=5.0, tau=26.0, imax=20.0, vmax=40.0, acc=250.0, fric=0.8),
    "J3": dict(mid=3, keys="56", kp=280.0, kd=5.0, tau=26.0, imax=18.0, vmax=40.0, acc=250.0, fric=0.45),
    "J7": dict(mid=7, keys="78", kp=4.0, kd=0.2, tau=4.0, imax=0.5, vmax=90.0, acc=600.0),
}
TRACK_ERR_DEG = 3.0   # kp 提高后 3° 对应的力已大于原 kp120 时的 5°; 正常运动最大约 0.45°
# 2026-12-07 实测低速爬行(stick-slip): J3 停 0.2~0.4 s 再跳 0.2°, 约 2 Hz, 即用户说的“一顿一顿”。
# 辨识库仑摩擦 J1≈0.5 J2≈1.0 J3≈0.55 Nm (work/diag/tune1.json)。对策: kp/kd 提高 + 外部模式按指令速度方向
# 加摩擦前馈 fric*tanh(cmd_v/FRIC_V0) (取辨识值约 80%), 跟踪误差 0.43°->0.09° (tune2.json)。
FRIC_V0 = math.radians(0.3)
# 路点目标的绝对下/上限(编码器度). J3 实测 2026-12-07: 约 -0.1~-0.65° 为折叠硬限位
TARGET_LIMS = {"J3": (0.2, None)}
CMD_ENABLE = bytes([0xFF] * 7 + [0xFC])
CMD_DISABLE = bytes([0xFF] * 7 + [0xFD])


EXTRAP_MAX = 0.03   # 外部模式: 两次上层更新之间按 cmd_v 插值的最长外推时间(s); 上层卡住时最多多走这么久


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def smooth(x):
    return x * x * (3 - 2 * x)


def enc(x, lo, hi, bits):
    return int((clamp(x, lo, hi) - lo) / (hi - lo) * ((1 << bits) - 1) + 0.5)


def dec(i, lo, hi, bits):
    return i * (hi - lo) / ((1 << bits) - 1) + lo


class Bus:
    def __init__(self, ifname):
        self.s = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.s.bind((ifname,))
        self.s.setblocking(False)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", 0, 5000))

    def tx(self, cid, data):
        try:
            self.s.send(struct.pack("=IB3x8s", cid, 8, data))
            return True
        except OSError:
            return False

    def rx_all(self):
        out = []
        while True:
            try:
                f = self.s.recv(16)
            except (BlockingIOError, OSError):
                return out
            cid, dlc, d = struct.unpack("=IB3x8s", f)
            if cid != 0x7FF:
                out.append((cid & 0x1FFFFFFF, d[:dlc]))

    def reg(self, mid, rid, wait=0.08):
        self.rx_all()
        self.tx(0x7FF, bytes([mid, 0, 0x33, rid, 0, 0, 0, 0]))
        t = time.time()
        while time.time() - t < wait:
            for cid, d in self.rx_all():
                if len(d) == 8 and d[2] == 0x33 and d[3] == rid and (d[0] | d[1] << 8) == mid:
                    raw = d[4:8]
                    return struct.unpack("<f", raw)[0] if rid in (21, 22, 23) else struct.unpack("<I", raw)[0]
            time.sleep(0.002)
        return None


class Joint:
    def __init__(self, name, sp):
        self.name, self.sp = name, sp
        self.mid = sp["mid"]
        self.pmax = self.vmax_dev = self.tmax = None
        self.q = self.dq = self.tau = 0.0
        self.err = 0
        self.mos = self.coil = 0
        self.last_rx = 0.0
        self.ti = 0.0                            # 积分前馈力矩 Nm
        self.q0 = self.cmd = self.cmd_v = 0.0   # 起点, 指令位置, 指令速度(rad/s)
        self.lo = self.hi = 0.0
        self.jog = 0                             # -1/0/+1
        self.jog_until = 0.0
        self.rep = False                         # 已检测到按键重复(按住)
        self.last_key = 0.0
        self.over_t = self.trk_t = 0.0           # 力矩/跟踪超限持续时间

    def load(self, bus):
        self.pmax, self.vmax_dev, self.tmax = bus.reg(self.mid, 21), bus.reg(self.mid, 22), bus.reg(self.mid, 23)
        return None not in (self.pmax, self.vmax_dev, self.tmax)

    def feed(self, d):
        if len(d) != 8:
            return
        self.err = d[0] >> 4
        self.q = dec((d[1] << 8) | d[2], -self.pmax, self.pmax, 16)
        self.dq = dec((d[3] << 4) | (d[4] >> 4), -self.vmax_dev, self.vmax_dev, 12)
        self.tau = dec(((d[4] & 0xF) << 8) | d[5], -self.tmax, self.tmax, 12)
        self.mos, self.coil = d[6], d[7]
        self.last_rx = time.time()

    def frame(self, kp, kd, p, v, t):
        P = enc(p, -self.pmax, self.pmax, 16)
        V = enc(v, -self.vmax_dev, self.vmax_dev, 12)
        KP = enc(kp, 0, KP_MAX, 12)
        KD = enc(kd, 0, KD_MAX, 12)
        T = enc(t, -self.tmax, self.tmax, 12)
        return bytes([P >> 8, P & 0xFF, V >> 4, ((V & 0xF) << 4) | (KP >> 8), KP & 0xFF, KD >> 4,
                      ((KD & 0xF) << 4) | (T >> 8), T & 0xFF])


class Ctl:
    HZ = 250.0
    JOG_REPEAT = 0.12    # 检测到按住后, 超过这么久没收到重复字符就当松手
    RX_TIMEOUT = 0.15    # 电机反馈超时: 超过就保持

    def __init__(self, bus, joints, rng_deg, first=0.40, lims=None):
        self.bus, self.j = bus, joints
        self.rng = math.radians(rng_deg)
        self.first = first   # 首次按下后等待第一个重复字符的时间(取决于 macOS 按键重复延迟)
        self.lims = lims or {}
        self.enabled = False
        self.fault = ""
        self.speed = 0.5     # 0..1, 乘以每关节 vmax
        self.lock = threading.Lock()
        self.run = True
        self.ticks = 0
        self.t_en = 0.0
        self.hold_only = False
        self.external = False   # True: 由 run_waypoints 给定 cmd/cmd_v

    def poll(self):
        for cid, d in self.bus.rx_all():
            for jt in self.j.values():
                if cid == jt.mid + 0x10 and len(d) == 8 and (d[0] & 0x0F) == jt.mid:
                    jt.feed(d)

    def refresh(self):
        for jt in self.j.values():
            self.bus.tx(0x7FF, bytes([jt.mid, 0, 0xCC, 0, 0, 0, 0, 0]))
        time.sleep(0.03)
        self.poll()

    def enable(self):
        with self.lock:
            self.refresh()
            if any(time.time() - jt.last_rx > 0.5 for jt in self.j.values()):
                self.fault = "有电机无反馈, 未使能"
                return False
            if any(jt.err != 0 for jt in self.j.values()):
                self.fault = "使能前要求所有电机失能且无故障"
                return False
            for jt in self.j.values():
                if not math.isfinite(jt.q):
                    self.fault = "位置无效，未使能"
                    return False
                if jt.name in self.lims:
                    lo, hi = self.lims[jt.name]
                    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= jt.q <= hi):
                        self.fault = f"{jt.name} 当前位置不在指定限位内，未使能"
                        return False
            for jt in self.j.values():
                jt.q0 = jt.cmd = jt.q
                jt.cmd_v = 0.0
                jt.lo, jt.hi = jt.q0 - self.rng, jt.q0 + self.rng
                if jt.name in self.lims:
                    jt.lo, jt.hi = self.lims[jt.name]
                    jt.cmd = clamp(jt.cmd, jt.lo, jt.hi)
                jt.jog = 0
                jt.over_t = jt.trk_t = 0.0
                jt.ti = 0.0
            # Only accept feedback received after the first enable command was sent.
            sent_at = time.time()
            for jt in self.j.values():
                if not self.bus.tx(jt.mid, CMD_ENABLE):
                    self.hold_fault(f"{jt.name} 使能发送失败")
                    return False
                # 紧跟一帧原地保持指令: 缩短使能后无指令(软)窗口, 同时促使电机回反馈
                if not self.bus.tx(jt.mid, self._hold_frame(jt)):
                    self.hold_fault(f"{jt.name} 保持帧发送失败")
                    return False
            deadline = time.monotonic() + 0.15
            while time.monotonic() < deadline:
                time.sleep(0.004)
                self.poll()
                if all(jt.err == 1 and jt.last_rx >= sent_at for jt in self.j.values()):
                    break
                for jt in self.j.values():
                    if not self.bus.tx(jt.mid, self._hold_frame(jt)):
                        self.hold_fault(f"{jt.name} 保持帧发送失败")
                        return False
            else:
                self.hold_fault("使能反馈未全部确认")
                return False
            self.t_en = time.time()
            self.enabled, self.fault = True, ""   # 控制环下一拍起就以当前位置发保持指令
            return True

    @staticmethod
    def _hold_frame(jt):
        return jt.frame(jt.sp["kp"], jt.sp["kd"], jt.cmd, 0.0, 0.0)

    def disable(self):
        with self.lock:
            return self._disable_locked()

    def _disable_locked(self):
        self.enabled = False
        failed = []
        for jt in self.j.values():
            jt.jog = 0
            jt.cmd_v = jt.ti = 0.0
            if not self.bus.tx(jt.mid, CMD_DISABLE):
                failed.append(jt.name)
        if failed:
            self.fault += " 失能发送失败:" + ",".join(failed) + "；现场须断电"
        return not failed

    def clear(self):
        # 清故障: 保持使能和已学到的重力前馈, 只把指令位置重置到当前位置
        with self.lock:
            for jt in self.j.values():
                self.bus.tx(jt.mid, bytes([0xFF] * 7 + [0xFB]))
        time.sleep(0.05)
        self.refresh()
        with self.lock:
            if not self.enabled or any(jt.err == 0 for jt in self.j.values()):
                pass
            else:
                for jt in self.j.values():
                    jt.cmd, jt.cmd_v, jt.jog = jt.q, 0.0, 0
                    jt.over_t = jt.trk_t = 0.0
                self.t_en = time.time()
                self.fault = ""
                return True
        return self.enable()

    def stop(self):
        with self.lock:
            for jt in self.j.values():
                jt.jog = 0

    def jog(self, name, d):
        with self.lock:
            if self.enabled and not self.fault and not self.hold_only:
                jt, now = self.j[name], time.time()
                if jt.jog != d or now - jt.last_key > 0.25:
                    jt.rep = False
                elif now - jt.last_key < 0.2:
                    jt.rep = True            # 同方向字符间隔很短: 键被按住
                jt.jog, jt.last_key = d, now
                jt.jog_until = now + (self.JOG_REPEAT if jt.rep else self.first)

    def hold_fault(self, msg):
        # Called with the controller lock held. A send is not an ACK.
        self.fault = msg
        self._disable_locked()

    def loop(self):
        dt = 1.0 / self.HZ
        nxt = time.time()
        while self.run:
            nxt += dt
            self.poll()
            with self.lock:
                if self.enabled:
                    self.step(dt)
            self.ticks += 1
            s = nxt - time.time()
            if s > 0:
                time.sleep(s)
            else:
                nxt = time.time()

    def step(self, dt):
        now = time.time()
        for jt in self.j.values():
            if now - jt.last_rx > self.RX_TIMEOUT:
                self.hold_fault(f"{jt.name} 反馈超时")
            elif jt.err != 1:
                self.hold_fault(f"{jt.name} 驱动故障码 {jt.err:#x}")
            else:
                # 超限要持续一段时间才算故障, 单次尖峰不触发
                # 反馈力矩在 ±TMAX 附近会溢出绕回(实测 -28 -> +24.8), 阈值须明显低于 TMAX
                tau_lim = min(jt.sp["tau"], 0.8 * jt.tmax) if jt.tmax else jt.sp["tau"]
                jt.over_t = jt.over_t + dt if abs(jt.tau) > tau_lim else 0.0
                # 夹爪夹住物体时跟踪误差是正常的, 只靠力矩上限保护
                big = (jt.name != "J7" and now - self.t_en > 1.5
                       and abs(jt.q - jt.cmd) > math.radians(TRACK_ERR_DEG))
                jt.trk_t = jt.trk_t + dt if big else 0.0
                if jt.over_t > 0.25:
                    self.hold_fault(f"{jt.name} 力矩 {jt.tau:.1f}Nm 持续超过 {tau_lim:.1f}Nm")
                elif jt.trk_t > 0.3:
                    self.hold_fault(f"{jt.name} 跟踪误差 {math.degrees(jt.q - jt.cmd):.1f}° 持续超过 {TRACK_ERR_DEG}°(卡滞/碰撞)")
                elif jt.coil >= 85:
                    self.hold_fault(f"{jt.name} 线圈温度 {jt.coil}C")
            if self.fault:
                return
        if self.external:
            # 轨迹由上层写入 cmd/cmd_v, 这里只做限位和积分并发送。
            # 上层若给出时间戳 cmd_t(grasp_servo 50 Hz), 在两次更新之间按 cmd_v 线性插值, 使 250 Hz 发出的
            # 位置连续, 消除 50 Hz 台阶造成的顿挫; 外推不超过 EXTRAP_MAX, 上层卡住时停在那里。不改写 jt.cmd。
            for jt in self.j.values():
                jt.cmd = clamp(jt.cmd, jt.lo, jt.hi)
                ct = getattr(jt, "cmd_t", None)
                ahead = min(max(now - ct, 0.0), EXTRAP_MAX) if ct is not None else 0.0
                p = clamp(jt.cmd + jt.cmd_v * ahead, jt.lo, jt.hi)
                err = p - jt.q
                jt.ti = clamp(jt.ti + 2.5 * jt.sp["kp"] * err * dt, -jt.sp["imax"], jt.sp["imax"])
                tff = jt.ti + jt.sp.get("fric", 0.0) * math.tanh(jt.cmd_v / FRIC_V0)
                if not self.bus.tx(jt.mid, jt.frame(jt.sp["kp"], jt.sp["kd"], p, jt.cmd_v, tff)):
                    self.hold_fault(f"{jt.name} 控制帧发送失败")
                    return
            return
        for jt in self.j.values():
            if self.fault:
                tgt_v = 0.0
            else:
                if now > jt.jog_until:
                    jt.jog = 0
                tgt_v = jt.jog * math.radians(jt.sp["vmax"]) * self.speed
            a = math.radians(jt.sp["acc"])
            # 速度斜坡: 加速度限幅
            jt.cmd_v += clamp(tgt_v - jt.cmd_v, -a * dt, a * dt)
            # 软限位: 离边界 room 时, 允许的最大速度是 sqrt(2*a*room), 到边界刚好停住
            v_up = math.sqrt(2 * a * max(jt.hi - jt.cmd, 0.0))
            v_dn = math.sqrt(2 * a * max(jt.cmd - jt.lo, 0.0))
            jt.cmd_v = clamp(jt.cmd_v, -v_dn, v_up)
            jt.cmd = clamp(jt.cmd + jt.cmd_v * dt, jt.lo, jt.hi)
            # 积分项补偿重力下垂: 位置误差慢慢积成前馈力矩, 限幅 imax
            err = jt.cmd - jt.q
            jt.ti = clamp(jt.ti + 2.5 * jt.sp["kp"] * err * dt, -jt.sp["imax"], jt.sp["imax"])
            if not self.bus.tx(jt.mid, jt.frame(jt.sp["kp"], jt.sp["kd"], jt.cmd, jt.cmd_v, jt.ti)):
                self.hold_fault(f"{jt.name} 控制帧发送失败")
                return


def read_keys(ctl):
    import termios, tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    kmap = {}
    for name, jt in ctl.j.items():
        kmap[jt.sp["keys"][0]] = (name, -1)
        kmap[jt.sp["keys"][1]] = (name, +1)
    try:
        tty.setcbreak(fd)
        while ctl.run:
            if select.select([sys.stdin], [], [], 0.05)[0]:
                c = sys.stdin.read(1)
                if c == "":            # stdin 关闭(SSH 断开等): 退出并失能, 不能无人值守继续控制
                    ctl.fault = (ctl.fault + " 输入流关闭").strip()
                    ctl.run = False
                elif c in kmap:
                    ctl.jog(*kmap[c])
                elif c == " ":
                    ctl.stop()
                elif c == "e":
                    ctl.enable()
                elif c == "r" and not ctl.hold_only:
                    ctl.clear()
                elif c == "x":
                    ctl.disable()
                elif c == "[":
                    ctl.speed = max(0.1, ctl.speed - 0.1)
                elif c == "]":
                    ctl.speed = min(1.0, ctl.speed + 0.1)
                elif c == "q":
                    ctl.run = False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def show(ctl):
    while ctl.run:
        parts = []
        for name, jt in ctl.j.items():
            tag = "*" if jt.jog else " "
            parts.append(f"{name}{tag}{math.degrees(jt.q):8.2f}° {jt.tau:6.1f}Nm")
        st = "FAULT:" + ctl.fault if ctl.fault else ("已使能" if ctl.enabled else "未使能")
        temp = "/".join(str(jt.coil) for jt in ctl.j.values())
        line = " | ".join(parts) + f" | v={ctl.speed:.1f} | 温度{temp}C | {st}"
        w = shutil.get_terminal_size((120, 20)).columns - 1
        sys.stdout.write("\x1b[2K\r" + line[:w])
        sys.stdout.flush()
        time.sleep(0.1)


def timed_hold(ctl, seconds, log_path=None, sample_hz=50.0):
    """非交互原地保持: 使能 -> 保持 seconds 秒(故障即停) -> 由调用方 finally 失能。返回摘要。"""
    rows = []
    summary = {"enabled": False, "held_s": 0.0, "fault": "", "joints": {}}
    if not ctl.enable():
        summary["fault"] = ctl.fault
        return summary
    summary["enabled"] = True
    q0 = {n: jt.q0 for n, jt in ctl.j.items()}
    t0 = time.time()
    while time.time() - t0 < seconds:
        with ctl.lock:
            ok = ctl.enabled and not ctl.fault
            row = {"t": round(time.time() - t0, 4)}
            for n, jt in ctl.j.items():
                row[n] = (math.degrees(jt.q), jt.tau, jt.err, math.degrees(jt.cmd))
        rows.append(row)
        if not ok:
            break
        time.sleep(1.0 / sample_hz)
    summary["held_s"] = round(time.time() - t0, 3)
    summary["fault"] = ctl.fault
    for n in ctl.j:
        if rows:
            dev = max(abs(r[n][0] - math.degrees(q0[n])) for r in rows)
            tau = max(abs(r[n][1]) for r in rows)
        else:
            dev = tau = float("nan")
        summary["joints"][n] = {"q0_deg": round(math.degrees(q0[n]), 3),
                                "max_dev_deg": round(dev, 3), "max_abs_tau_nm": round(tau, 2)}
    if log_path:
        import json
        with open(log_path, "w") as f:
            json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False)
    return summary


def plan_waypoints(spec, start_deg, rng_deg, allow_end_elsewhere=False):
    """把路点 JSON 解析成绝对角度(度)段列表; 不合规直接抛 ValueError, 不做静默截断。"""
    max_dps = float(spec.get("max_dps", 20.0))
    if not 0 < max_dps <= 45:
        raise ValueError("max_dps 须在 (0,45]")
    cur = dict(start_deg)
    segs = []
    for i, p in enumerate(spec["points"]):
        tgt = dict(cur)
        for n in start_deg:
            if n in p:
                tgt[n] = (cur[n] + float(p[n])) if p.get("rel") else float(p[n])
                lo, hi = TARGET_LIMS.get(n, (None, None))
                # 起点本身可能就靠在硬限位上(断电后自然落到限位), 允许回到起点
                lo = None if lo is None else min(lo, start_deg[n]) - 0.05
                hi = None if hi is None else max(hi, start_deg[n]) + 0.05
                if (lo is not None and tgt[n] < lo) or (hi is not None and tgt[n] > hi):
                    raise ValueError(f"路点{i} {n}={tgt[n]:.2f}° 超出硬限位 {lo}..{hi}")
                if abs(tgt[n] - start_deg[n]) > rng_deg:
                    raise ValueError(f"路点{i} {n}={tgt[n]:.2f}° 超出起点±{rng_deg}°")
        for n in p:
            if n not in start_deg and n not in ("rel", "t", "hold", "note"):
                raise ValueError(f"路点{i} 含未控制关节/未知字段 {n}")
        d = max(abs(tgt[n] - cur[n]) for n in start_deg)
        t = max(float(p.get("t", 0.0)), 1.5 * d / max_dps, 0.2)   # smoothstep 峰速=1.5x 平均
        segs.append({"from": cur, "to": tgt, "t": t, "hold": float(p.get("hold", 0.3)),
                     "note": p.get("note", "")})
        cur = tgt
    if not allow_end_elsewhere:
        for n in start_deg:
            tol = 15.0 if n == "J7" else 2.0
            if abs(cur[n] - start_deg[n]) > tol:
                raise ValueError(f"最后路点 {n} 未回到起点(差 {cur[n] - start_deg[n]:.1f}°), 失能时会掉臂")
    return segs


def run_waypoints(ctl, segs, log_path=None, sample_every=5):
    """已使能前提下沿路点运动; 故障即停(由调用方 finally 失能)。返回摘要。"""
    rows, t0 = [], time.time()
    summary = {"enabled": True, "fault": "", "segments_done": 0, "max_trk_deg": {}, "max_abs_tau_nm": {}}
    for n in ctl.j:
        summary["max_trk_deg"][n] = 0.0
        summary["max_abs_tau_nm"][n] = 0.0
    with ctl.lock:
        ctl.external = True
    k = 0
    for si, sg in enumerate(segs):
        ts = time.time()
        while True:
            el = time.time() - ts
            s = min(el / sg["t"], 1.0)
            with ctl.lock:
                if not ctl.enabled or ctl.fault:
                    summary["fault"] = ctl.fault or "已失能"
                    break
                for n, jt in ctl.j.items():
                    a, b = math.radians(sg["from"][n]), math.radians(sg["to"][n])
                    jt.cmd = a + (b - a) * smooth(s)
                    jt.cmd_v = (b - a) * 6 * s * (1 - s) / sg["t"] if s < 1 else 0.0
                    summary["max_trk_deg"][n] = max(summary["max_trk_deg"][n], abs(math.degrees(jt.q - jt.cmd)))
                    summary["max_abs_tau_nm"][n] = max(summary["max_abs_tau_nm"][n], abs(jt.tau))
                if k % sample_every == 0:
                    rows.append({"t": round(time.time() - t0, 3), "seg": si,
                                 **{n: (round(math.degrees(jt.q), 3), round(math.degrees(jt.cmd), 3),
                                        round(jt.tau, 3), jt.err) for n, jt in ctl.j.items()}})
            k += 1
            if el >= sg["t"] + sg["hold"]:
                break
            time.sleep(0.004)
        if summary["fault"]:
            break
        summary["segments_done"] = si + 1
    summary["final_deg"] = {n: round(math.degrees(jt.q), 3) for n, jt in ctl.j.items()}
    for d in (summary["max_trk_deg"], summary["max_abs_tau_nm"]):
        for n in d:
            d[n] = round(d[n], 3)
    if log_path:
        import json
        with open(log_path, "w") as f:
            json.dump({"summary": summary, "segments": segs, "rows": rows}, f, ensure_ascii=False)
    return summary


def _exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)   # 走 finally -> 失能


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default="can1")
    ap.add_argument("--joint", choices=tuple(SPEC), help="只查询和控制指定关节")
    ap.add_argument("--hold-only", action="store_true", help="禁用点动和清故障键，仅允许 e 原地保持和 x 失能")
    ap.add_argument("--info", action="store_true", help="只读, 不使能")
    ap.add_argument("--range", type=float, default=90.0, help="每个关节相对使能时位置允许的活动范围(度)")
    ap.add_argument("--lim", action="append", default=[], metavar="J2=-30:120",
                    help="某关节的绝对限位(度, 用编码器读数), 覆盖 --range, 可多次使用")
    ap.add_argument("--first", type=float, default=0.40,
                    help="按下后等待第一个重复字符的秒数, 按住起步断续就调大, 点按滑行太远就调小")
    ap.add_argument("--hold-seconds", type=float, default=0.0,
                    help="非交互原地保持测试秒数(<=30), 自动隐含 --hold-only, 结束或故障即失能")
    ap.add_argument("--log", help="--hold-seconds / --waypoints 的 JSON 遥测输出路径")
    ap.add_argument("--waypoints", help="路点 JSON: {max_dps, points:[{J1:deg,...,rel,t,hold}]}, 须回到起点")
    ap.add_argument("--allow-end-elsewhere", action="store_true", help="允许最后路点不回起点(失能会掉臂)")
    a = ap.parse_args()
    if not 0.0 <= a.hold_seconds <= 30.0:
        print("--hold-seconds 须在 0..30"); return 2
    import signal
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _exit_on_signal)
    lims = {}
    for s in a.lim:
        n, r = s.split("=")
        lo, hi = r.split(":")
        lims[n.strip().upper()] = (math.radians(float(lo)), math.radians(float(hi)))
    bus = Bus(a.can)
    names = (a.joint,) if a.joint else tuple(SPEC)
    joints = {name: Joint(name, SPEC[name]) for name in names}
    for jt in joints.values():
        if not jt.load(bus):
            print(f"{jt.name} (ID {jt.mid}) 无回复, 退出"); return 1
    ctl = Ctl(bus, joints, a.range, a.first, lims)
    ctl.hold_only = a.hold_only
    ctl.refresh()
    if any(time.time() - jt.last_rx > 0.5 for jt in joints.values()):
        print("状态反馈不完整或过期，退出"); return 1
    for jt in joints.values():
        print(f"{jt.name} ID{jt.mid} PMAX={jt.pmax:.2f} VMAX={jt.vmax_dev:.1f} TMAX={jt.tmax:.1f} "
              f"角度={math.degrees(jt.q):.2f}° 状态码={jt.err:#x} MOS={jt.mos}C 线圈={jt.coil}C")
    if a.info:
        return 0
    if a.waypoints:
        import json
        ctl.hold_only = True
        start = {n: math.degrees(jt.q) for n, jt in joints.items()}
        try:
            segs = plan_waypoints(json.load(open(a.waypoints)), start, a.range, a.allow_end_elsewhere)
        except (ValueError, KeyError) as e:
            print("路点不合规, 未使能:", e); return 2
        for i, sg in enumerate(segs):
            print(f"段{i} {sg['note']} t={sg['t']:.2f}s -> " +
                  " ".join(f"{n}={v:.2f}" for n, v in sg["to"].items()))
        th = threading.Thread(target=ctl.loop, daemon=True)
        th.start()
        summary = None
        try:
            if ctl.enable():
                summary = run_waypoints(ctl, segs, a.log)
            else:
                summary = {"enabled": False, "fault": ctl.fault}
        finally:
            ctl.run = False
            th.join(1.0)
            ctl.disable()
            print("WAYPOINT_SUMMARY", summary)
            print("已尝试失能；发送成功不代表已确认失能。", ctl.fault)
        return 0 if summary and summary.get("enabled") and not summary.get("fault") else 3
    if a.hold_seconds > 0:
        ctl.hold_only = True
        th = threading.Thread(target=ctl.loop, daemon=True)
        th.start()
        summary = None
        try:
            summary = timed_hold(ctl, a.hold_seconds, a.log)
        finally:
            ctl.run = False
            th.join(1.0)
            ctl.disable()
            print("HOLD_SUMMARY", summary)
            print("已尝试失能；发送成功不代表已确认失能，须保持承托。", ctl.fault)
        return 0 if summary and summary["enabled"] and not summary["fault"] else 3
    print(f"\n范围 ±{a.range}° | e=使能并锁定当前位置 r=清故障 x=失能 空格=停 [ ]=速度 q=退出(停止控制，须先托稳)\n"
          "当前控制关节: " + ", ".join(names) + "\n")
    th = threading.Thread(target=ctl.loop, daemon=True)
    th.start()
    threading.Thread(target=show, args=(ctl,), daemon=True).start()
    try:
        read_keys(ctl)
    finally:
        ctl.run = False
        th.join(1.0)
        ctl.disable()
        print("\n退出：已尝试向所选关节发送失能，须保持承托；发送成功不代表已确认失能。")
        if ctl.fault:
            print(ctl.fault)
    return 0


if __name__ == "__main__":
    sys.exit(main())
