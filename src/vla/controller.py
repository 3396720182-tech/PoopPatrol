"""板端 VLA 闭环。

两个循环:
  推理线程   动作块剩余覆盖时长 < request_lead 时, 取最新一帧 (超过 max_frame_age 视为相机失效) + 当前关节状态
             请求策略; 返回的动作块换算成编码器目标, 经 ActionGuard.validate_chunk 校验后放进 ChunkBuffer。
  执行循环   50 Hz (同 grasp_servo): 从 ChunkBuffer 取当前时刻的融合目标 -> 限速/限加速度 ->
             夹爪接触保护 -> 工作空间复核 -> Robot._set (位置 + 速度前馈, 驱动在 250 Hz 帧间插值)。
没有可执行目标时按加速度上限减速并停住; 第一块动作到达前最多等 startup_timeout, 之后断档超过 hold_timeout -> Unsafe,
由调用方收回零位。
喊停: stop_requested() 为真时先减速到 0, 再调用 should_stop() (板端传 grasp_servo.stop_point, 抛 Abort -> 收回零位)。
"""
import threading, time

from . import chunking, client, safety, spec

EpisodeDone = client.EpisodeDone


class VlaController:
    def __init__(self, robot, cam, policy, guard, grip_guard, prompt, encode, fps=spec.FPS, dt=0.02,
                 clock=time.time, sleep=time.sleep, should_stop=lambda: None, stop_requested=lambda: False,
                 hold_timeout=0.6, startup_timeout=5.0, max_frame_age=0.5, request_lead=0.4, retry_s=0.1,
                 threaded=True, ensemble_m=0.1, log=None):
        self.robot, self.cam, self.policy = robot, cam, policy
        self.guard, self.grip = guard, grip_guard
        self.prompt, self.encode = prompt, encode
        self.dt, self.clock, self.sleep = dt, clock, sleep
        self.should_stop, self.stop_requested = should_stop, stop_requested
        self.hold_timeout, self.startup_timeout = hold_timeout, startup_timeout
        self.max_frame_age = max_frame_age
        self.lead, self.retry_s = request_lead, retry_s
        self.threaded = threaded
        self.buf = chunking.ChunkBuffer(fps=fps, m=ensemble_m)
        self.lock = threading.Lock()
        self.log = log if log is not None else []
        self.err = None
        self.done = False
        self.n_infer = self.n_fail = 0
        self.next_try = 0.0
        self.alive = False

    # ------------------------------------------------------------ 推理
    def _observe(self):
        _, t_frame, _, frame = self.cam.latest()
        if frame is None:
            raise client.PolicyError("相机还没有画面")
        t = self.clock()
        if self.max_frame_age is not None and t - t_frame > self.max_frame_age:
            raise client.PolicyError(f"相机画面已 {t - t_frame:.2f}s 未更新")
        enc, cmd = self.robot.enc(), self.robot.cmd()
        return t, spec.enc_to_vec(enc), spec.enc_to_vec(cmd), self.encode(frame)

    def _infer_once(self):
        try:
            t_obs, state, command, jpeg = self._observe()
            vecs = self.policy.infer(state, jpeg, self.prompt, command=command)
            ref = self.robot.cmd()
            chunk = self.guard.validate_chunk([spec.vec_to_enc(v, ref) for v in vecs], current=ref)
        except client.PolicyError as ex:
            self.n_fail += 1
            self.next_try = self.clock() + self.retry_s
            self.log.append({"t": round(self.clock(), 3), "event": "policy_error", "msg": str(ex)})
            return
        except EpisodeDone:
            self.done = True
            return
        with self.lock:
            self.buf.add(t_obs, chunk)
        self.n_infer += 1
        self.log.append({"t": round(t_obs, 3), "event": "chunk", "n": len(chunk), "of": len(vecs),
                         "latency": round(self.clock() - t_obs, 3)})

    def _need_infer(self, now):
        with self.lock:
            rem = self.buf.remaining(now)
        return rem < self.lead and now >= self.next_try

    def _worker(self):
        while self.alive and self.err is None and not self.done:
            if self._need_infer(self.clock()):
                try:
                    self._infer_once()
                except safety.Unsafe as ex:
                    self.err = ex
                    return
                except Exception as ex:   # 未预期错误也交给执行循环中止, 不让线程静默死掉
                    self.err = safety.Unsafe(f"推理线程异常: {ex!r}")
                    return
            else:
                time.sleep(0.005)

    # ------------------------------------------------------------ 执行
    def _send(self, new, cmd, dt):
        self.guard.check_pose(new)
        self.robot._set(new, {n: (new[n] - cmd[n]) / dt for n in new})

    def run(self, max_seconds):
        t0 = last = self.clock()
        next_t = t0
        last_ok = None             # 最近一次有可执行目标的时刻; None = 第一块还没到
        reason = None
        th = None
        self.guard.reset()
        if self.threaded:
            self.alive = True
            th = threading.Thread(target=self._worker, daemon=True)
            th.start()
        try:
            while True:
                self.robot.guard()
                now = self.clock()
                dt = min(max(now - last, self.dt), 0.1)   # 实测周期, 用于速度前馈与限速
                last = now
                cmd = self.robot.cmd()
                if self.stop_requested():
                    if self.guard.moving():
                        self._send(self.guard.brake(cmd, dt), cmd, dt)
                    else:
                        self.robot._set(cmd, {})
                        self.should_stop()
                        reason = "stop"
                        break
                else:
                    self.should_stop()
                    if self.err is not None:
                        raise self.err
                    if self.done:
                        reason = "done"
                        break
                    if now - t0 >= max_seconds:
                        reason = "time"
                        break
                    if not self.threaded and self._need_infer(now):
                        self._infer_once()
                        if self.done:
                            continue
                    with self.lock:
                        self.buf.prune(now)
                        tgt = self.buf.action_at(now)
                    if tgt is None:
                        since = now - (t0 if last_ok is None else last_ok)
                        limit = self.startup_timeout if last_ok is None else self.hold_timeout
                        if since > limit:
                            raise safety.Unsafe(f"策略 {limit}s 内没有可执行动作 (失败 {self.n_fail} 次)")
                        self._send(self.guard.brake(cmd, dt), cmd, dt)
                    else:
                        last_ok = now
                        new = self.guard.step(tgt, cmd, dt)
                        q7 = self.robot.enc()["J7"]
                        j7 = self.grip.filter(new["J7"], q7, self.robot.ctl.j["J7"].tau, dt)
                        new["J7"] = self.guard.clip_step("J7", j7, cmd["J7"], dt)
                        self._send(new, cmd, dt)
                next_t += self.dt
                wait = next_t - self.clock()
                if wait < 0:               # 落后一拍以上: 不追赶, 从现在重新计
                    next_t, wait = self.clock(), 0.0
                self.sleep(wait)
        finally:
            self.alive = False
            if th is not None:
                th.join(2.0)
            try:                           # 清掉最后一拍的速度前馈, 驱动停在当前指令
                if getattr(self.robot, "ok", lambda: True)():
                    self.robot._set(self.robot.cmd(), {})
            except Exception:
                pass
        return {"reason": reason, "seconds": round(self.clock() - t0, 2), "inferences": self.n_infer,
                "policy_errors": self.n_fail, "grip_contact": self.grip.contact}
