#!/usr/bin/env python3
"""鼠标按键触发抓取 (板端常驻, 只用 Python 标准库)。

用法场景 (用户 2026-12-07): 遥控机械狗走到黄色物体左边 (物体在狗右侧) -> 狗半蹲 -> 按 2.4G 鼠标右键 ->
机械臂自动跑一轮 grasp_servo run (找物体 -> 抓 -> 放进背上橙框 -> 回零位)。
  右键按下: 空闲时立即开始一轮; 运行中再按不理会 (不会重复启动)。
  左键按下: 运行中喊停 -> grasp_servo 在当前这段动作平稳停下后收回零位 (发 SIGUSR1, 不断电)。
接收器插在板子 USB-A 口; 本程序独占读取 (EVIOCGRAB), 桌面光标不受影响。拔插接收器会自动重新找。
每轮结果在 /tmp/servo_btn_<时间>/ (run.json / 关键帧 / tel.json / stdout.log), 汇总日志 /tmp/touchr1-trigger.log。
"""
import argparse, fcntl, os, re, select, signal, struct, subprocess, sys, time

EV_KEY, BTN_LEFT, BTN_RIGHT = 0x01, 0x110, 0x111
KEY_NAMES = {0x110: "左键", 0x111: "右键", 0x112: "中键(滚轮按下)", 0x113: "侧键1", 0x114: "侧键2"}
EVENT_FMT = "llHHi"                      # struct input_event (64 位: timeval 16 字节 + type/code/value)
EVENT_SIZE = struct.calcsize(EVENT_FMT)
EVIOCGRAB = 0x40044590                   # _IOW('E', 0x90, int)
HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ARGS = ["--place", "fixed", "--drop-pose", "drop-pose.json", "--area-frac", "1.5"]
LOG = "/tmp/touchr1-trigger.log"


# ---------------------------------------------------------------- 纯逻辑 (可离线测试)
def find_mice(devices_text):
    """解析 /proc/bus/input/devices, 返回 [(eventN 设备路径, 名字)]: Handlers 里带 mouseN 的才算鼠标。"""
    out = []
    for block in devices_text.strip().split("\n\n"):
        name = re.search(r'^N: Name="(.*)"', block, re.M)
        h = re.search(r"^H: Handlers=(.*)$", block, re.M)
        if not h:
            continue
        hs = h.group(1).split()
        ev = [x for x in hs if re.fullmatch(r"event\d+", x)]
        if ev and any(re.fullmatch(r"mouse\d+", x) for x in hs):
            out.append(("/dev/input/" + ev[0], name.group(1) if name else "?"))
    return out


def decode(buf):
    """把读到的字节切成 [(type, code, value)], 不足一帧的尾巴丢弃。"""
    n = len(buf) // EVENT_SIZE
    return [struct.unpack_from(EVENT_FMT, buf, i * EVENT_SIZE)[2:] for i in range(n)]


class Trigger:
    """按键 -> 动作。running 由外部告知; 运行结束后 cooldown 秒内的按键忽略 (防止按住/连按刚结束又启动)。"""

    def __init__(self, cooldown=1.0):
        self.cooldown = cooldown
        self.idle_since = -1e9

    def finished(self, now):
        self.idle_since = now

    def on_event(self, etype, code, value, running, now):
        if etype != EV_KEY or value != 1:          # 只认“按下”, 不认松开(0)和长按重复(2)
            return None
        if code == BTN_RIGHT and not running and now - self.idle_since >= self.cooldown:
            return "start"
        if code == BTN_LEFT and running:
            return "stop"
        return None


# ---------------------------------------------------------------- 板端运行
def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


class Mice:
    def __init__(self, grab=True):
        self.grab, self.fds, self.next_scan = grab, {}, 0.0

    def rescan(self, now):
        if now < self.next_scan:
            return
        self.next_scan = now + 2.0
        try:
            found = find_mice(open("/proc/bus/input/devices").read())
        except OSError:
            found = []
        for path, name in found:
            if path in self.fds.values():
                continue
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            except OSError as ex:
                log(f"打不开 {path} ({name}): {ex}")
                continue
            if self.grab:
                try:
                    fcntl.ioctl(fd, EVIOCGRAB, 1)
                except OSError:
                    pass
            self.fds[fd] = path
            log(f"已连接鼠标 {path} ({name})")

    def drop(self, fd):
        log(f"鼠标断开 {self.fds.pop(fd, '?')}")
        try:
            os.close(fd)
        except OSError:
            pass
        self.next_scan = 0.0

    def read(self, timeout):
        """等最多 timeout 秒, 返回这段时间收到的全部 (type, code, value)。"""
        if not self.fds:
            time.sleep(timeout)
            return []
        r, _, _ = select.select(list(self.fds), [], [], timeout)
        evs = []
        for fd in r:
            try:
                evs += decode(os.read(fd, EVENT_SIZE * 64))
            except BlockingIOError:
                pass
            except OSError:
                self.drop(fd)
        return evs


def start_run(a):
    tag = time.strftime("btn_%m%d_%H%M%S")
    outdir = f"/tmp/servo_{tag}"
    os.makedirs(outdir, exist_ok=True)
    cmd = [sys.executable, "-u", os.path.join(a.dir, "grasp_servo.py"), "run", "--driver", "touch3_keys.py",
           "--ref", "ref.json", "--outdir", outdir] + RUN_ARGS + a.extra
    out = open(os.path.join(outdir, "stdout.log"), "w")
    p = subprocess.Popen(cmd, cwd=a.dir, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    log(f"右键 -> 开始抓取 {tag} (进程 {p.pid})")
    return p, outdir, out


def result_line(outdir):
    try:
        for line in open(os.path.join(outdir, "stdout.log")):
            if line.startswith("RESULT"):
                return line.strip()[:300]
    except OSError:
        pass
    return "(无 RESULT 行)"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=HERE, help="grasp_servo.py / ref.json / drop-pose.json 所在目录")
    ap.add_argument("--no-grab", action="store_true", help="不独占鼠标 (桌面也能收到)")
    ap.add_argument("--dry", action="store_true", help="只打印按键动作, 不启动抓取 (核对按键用)")
    ap.add_argument("extra", nargs="*", help="附加给 grasp_servo run 的参数, 写在 -- 之后")
    a = ap.parse_args()

    state = {"quit": False}
    signal.signal(signal.SIGTERM, lambda *_: state.update(quit=True))
    signal.signal(signal.SIGINT, lambda *_: state.update(quit=True))
    mice, trig = Mice(grab=not a.no_grab), Trigger()
    proc = outdir = out = None
    log(f"按键触发已启动 ({'只打印, 不抓' if a.dry else '右键开始 / 左键喊停'})")
    while not state["quit"]:
        now = time.time()
        mice.rescan(now)
        if proc is not None and proc.poll() is not None:
            out.close()
            log(f"本轮结束 退出码 {proc.returncode}: {result_line(outdir)}")
            proc = None
            trig.finished(time.time())
        for etype, code, value in mice.read(0.2):
            if a.dry and etype == EV_KEY and value == 1:
                log(f"[只打印] 按下 {KEY_NAMES.get(code, hex(code))}")
            act = trig.on_event(etype, code, value, proc is not None, time.time())
            if act is None:
                continue
            if a.dry:
                log(f"[只打印] {act}")
                if act == "start":
                    trig.finished(time.time())
                continue
            if act == "start":
                proc, outdir, out = start_run(a)
            elif act == "stop":
                log("左键 -> 喊停, 平稳停下后收回零位")
                proc.send_signal(signal.SIGUSR1)
    # 服务被停止: 运行中的一轮先喊停让它收回零位, 等它自己结束 (直接杀会失能, 臂会掉)
    if proc is not None and proc.poll() is None:
        log("服务停止中: 先喊停本轮, 等收回零位")
        proc.send_signal(signal.SIGUSR1)
        try:
            proc.wait(45)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(10)
        log(f"本轮结束 退出码 {proc.returncode}: {result_line(outdir)}")
    log("按键触发已退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
