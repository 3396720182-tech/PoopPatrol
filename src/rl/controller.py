"""板端 RL 运动控制闭环 (50 Hz, 单线程; BPU 推理亚毫秒级, 不需要推理线程)。

每拍:
  robot.guard() -> 实测关节角 + 当前指令速度 + 目标 -> spec.make_obs -> policy.infer (BPU)
  -> 推理超出预算: 本拍按加速度上限减速 (连续 max_miss 拍 -> Unsafe)
  -> 期望速度 -> ActionGuard.step_velocity (限速 / 限加速度 / 关节窗口) -> check_pose (工作空间) -> Robot._set
到点判定: 实测尖端离目标 < tol 且指令速度近零, 连续 settle 拍。
超时 / 策略推理失败 / 连续超预算: 不再调用策略, 按加速度上限减速到 0 后再返回或抛 Unsafe。
喊停: stop_requested() 为真时先减速到 0, 再调用 should_stop() (板端传 grasp_servo.stop_point, 抛 Abort -> 收回零位)。
策略输出非数 / 维度不对 / 推理异常 -> Unsafe, 由调用方收回零位后失能。只控 J1/J2/J3, 夹爪指令不动。
"""
import math, time

from . import policy as policy_mod, spec

from vla import safety       # 与 VLA 共用的安全层 (src/ 在 sys.path 上, 同 vla_run.py)

Unsafe = safety.Unsafe


class RlMotionController:
    def __init__(self, robot, policy, guard, goal, dt=spec.DT, clock=time.perf_counter, sleep=time.sleep,
                 should_stop=lambda: None, stop_requested=lambda: False, tol=0.01, settle=10,
                 infer_budget=0.015, max_miss=5, log=None):
        self.robot, self.policy, self.guard = robot, policy, guard
        self.goal = tuple(goal)
        self.dt, self.clock, self.sleep = dt, clock, sleep
        self.should_stop, self.stop_requested = should_stop, stop_requested
        self.tol, self.settle = tol, settle
        self.budget, self.max_miss = infer_budget, max_miss
        self.log = log if log is not None else []
        self.lat = []

    def _arm(self, d):
        return {n: d[n] for n in spec.JOINTS}

    def _send(self, new, cmd, dt):
        full = dict(self.robot.cmd())
        full.update(new)
        self.guard.check_pose(full)
        self.robot._set(new, {n: (new[n] - cmd[n]) / dt for n in new})

    def _brake_to_stop(self, max_ticks=100):
        """不再调用策略, 按加速度上限减速到 0 (超时 / 策略失效时用, 避免从最高速直接急停)。
        工作空间越界、驱动故障不走这里: 那两种情况继续沿原方向减速反而更危险, 直接停。"""
        for _ in range(max_ticks):
            if not self.guard.moving():
                return
            self.robot.guard()
            cmd = self._arm(self.robot.cmd())
            self._send(self.guard.brake(cmd, self.dt), cmd, self.dt)
            self.sleep(self.dt)

    def run(self, max_seconds):
        t0 = last = self.clock()
        next_t = t0
        prev = [0.0] * spec.ACT_DIM
        n_ok = miss = ticks = 0
        reason, dist = None, None
        self.guard.reset()
        try:
            while True:
                self.robot.guard()
                now = self.clock()
                dt = min(max(now - last, self.dt), 0.1)
                last = now
                cmd = self._arm(self.robot.cmd())
                enc = self._arm(self.robot.enc())
                dist = math.dist(spec.tip_xyz(enc), self.goal)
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
                    vel_now = {n: self.guard.v.get(n, 0.0) for n in spec.JOINTS}
                    still = max(abs(v) for v in vel_now.values()) < 2.0
                    n_ok = n_ok + 1 if (dist < self.tol and still) else 0
                    if n_ok >= self.settle:
                        reason = "reached"
                        break
                    if now - t0 >= max_seconds:
                        reason = "time"
                        self._brake_to_stop()
                        break
                    obs = spec.make_obs(enc, vel_now, self.goal, prev)
                    t_inf = self.clock()
                    try:
                        a = policy_mod.check_action(self.policy.infer(obs))
                    except Exception as ex:
                        self._brake_to_stop()
                        raise Unsafe(f"策略推理失败: {ex}")
                    lat = self.clock() - t_inf
                    self.lat.append(lat)
                    prev = a                # 与仿真一致: 观测里的"上一拍动作"是策略最近一次输出
                    if lat > self.budget:
                        miss += 1
                        self.log.append({"t": round(now - t0, 3), "event": "late", "latency": round(lat, 4)})
                        if miss >= self.max_miss:
                            self._brake_to_stop()
                            raise Unsafe(f"推理连续 {miss} 拍超出 {self.budget * 1000:.0f} ms 预算")
                        self._send(self.guard.brake(cmd, dt), cmd, dt)
                    else:
                        miss = 0
                        self._send(self.guard.step_velocity(spec.action_to_vel(a), cmd, dt), cmd, dt)
                ticks += 1
                next_t += self.dt
                wait = next_t - self.clock()
                if wait < 0:
                    next_t, wait = self.clock(), 0.0
                self.sleep(wait)
        finally:
            try:                   # 清掉最后一拍的速度前馈, 驱动停在当前指令
                if getattr(self.robot, "ok", lambda: True)():
                    self.robot._set(self._arm(self.robot.cmd()), {})
            except Exception:
                pass
        return {"reason": reason, "seconds": round(self.clock() - t0, 2), "ticks": ticks,
                "final_dist_mm": None if dist is None else round(dist * 1000, 1), **latency_stats(self.lat)}


def latency_stats(lat):
    if not lat:
        return {"infer_ms_p50": None, "infer_ms_p99": None, "infer_ms_max": None}
    s = sorted(lat)
    pick = lambda q: round(1000 * s[min(len(s) - 1, int(q * len(s)))], 3)
    return {"infer_ms_p50": pick(0.5), "infer_ms_p99": pick(0.99), "infer_ms_max": round(1000 * s[-1], 3)}
