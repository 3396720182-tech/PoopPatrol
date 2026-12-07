"""示教数据录制。

每个 episode 一个目录:
  <root>/episodes/<episode_id>/
    frames/000000.jpg ...     末端相机 (spec.IMAGE_HW, JPEG)
    steps.jsonl               每行 {"i", "t", "state": [4], "action": [4], "phase"}
    meta.json                 {"task", "fps", "robot_type", "state_names", "n_steps", "success", "notes", ...}
state = 实测关节 (Robot.enc), action = 同一时刻下发的指令 (Robot.cmd), 都按 spec 换算成向量。
只在驱动处于使能状态时采样。
grasp_servo 的自动抓取流程可直接作为示教来源 (vla_run.py record), 也可用于录 VLA 自己的执行过程。
"""
import json, os, threading, time

from . import spec


class EpisodeWriter:
    def __init__(self, root, task, fps=spec.FPS, episode_id=None, robot_type=spec.ROBOT_TYPE):
        self.task, self.fps, self.robot_type = task, fps, robot_type
        self.id = episode_id or time.strftime("ep_%Y%m%d_%H%M%S")
        self.dir = os.path.join(root, "episodes", self.id)
        os.makedirs(os.path.join(self.dir, "frames"), exist_ok=False)
        self.f = open(os.path.join(self.dir, "steps.jsonl"), "w")
        self.n = 0
        self.t_start = None

    def add(self, t, state, action, jpeg, phase=None):
        if self.t_start is None:
            self.t_start = t
        with open(os.path.join(self.dir, "frames", "%06d.jpg" % self.n), "wb") as fj:
            fj.write(jpeg)
        self.f.write(json.dumps({"i": self.n, "t": round(t, 4), "state": [round(x, 6) for x in state],
                                 "action": [round(x, 6) for x in action], "phase": phase}) + "\n")
        self.n += 1

    def close(self, success, notes=None):
        self.f.close()
        meta = {"task": self.task, "fps": self.fps, "robot_type": self.robot_type,
                "state_names": list(spec.STATE_NAMES), "action_names": list(spec.ACTION_NAMES),
                "image_hw": list(spec.IMAGE_HW), "n_steps": self.n, "t_start": self.t_start,
                "success": success, "notes": notes or {}}
        with open(os.path.join(self.dir, "meta.json"), "w") as fm:
            json.dump(meta, fm, ensure_ascii=False, indent=1)
        return self.dir


def jpeg_encoder(hw=spec.IMAGE_HW, quality=90):
    """返回 frame(BGR) -> JPEG bytes, 先等比缩到 hw。板端用 OpenCV。"""
    import cv2
    h, w = hw

    def enc(frame):
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        return buf.tobytes()
    return enc


class Recorder(threading.Thread):
    """按 fps 采样 (实测状态, 指令, 画面)。cam_fn() 返回当前相机对象或 None (相机可能晚于机械臂创建)。"""

    def __init__(self, robot, cam_fn, writer, encode, fps=spec.FPS, phase_fn=None, clock=time.time):
        super().__init__(daemon=True)
        self.robot, self.cam_fn, self.w, self.encode = robot, cam_fn, writer, encode
        self.period = 1.0 / fps
        self.phase_fn = phase_fn or (lambda: None)
        self.clock = clock
        self.running = True
        self.errors = 0

    def tick(self, t):
        ctl = getattr(self.robot, "ctl", None)
        if ctl is not None and not getattr(ctl, "enabled", True):
            return   # 使能前 / 失能后 Robot.cmd() 不是有效指令 (驱动里初值为 0), 不录
        cam = self.cam_fn()
        if cam is None:
            return
        _, _, _, frame = cam.latest()
        if frame is None:
            return
        enc, cmd = self.robot.enc(), self.robot.cmd()
        self.w.add(t, spec.enc_to_vec(enc), spec.enc_to_vec(cmd), self.encode(frame), self.phase_fn())

    def run(self):
        nxt = self.clock()
        while self.running:
            try:
                self.tick(self.clock())
            except Exception:   # 录制失败不能影响抓取主流程
                self.errors += 1
            nxt += self.period
            now = self.clock()
            if nxt < now:          # 某次采样超时: 不连续补采, 从现在重新计
                nxt = now
            time.sleep(max(0.0, nxt - now))

    def stop(self):
        self.running = False
        self.join(2.0)
