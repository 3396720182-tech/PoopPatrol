"""策略输出的安全层: 模型给什么都不直接下发, 先过这里。

1. validate_chunk  动作块到达时整体检查:
     非数/无穷 -> Unsafe; 首步离当前指令超过 max_jump_deg -> Unsafe;
     关节越出窗口或尖端进入禁区 -> 从该步起截断 (只执行前面合格的部分), 首步就不合格 -> Unsafe;
     J7 夹到 [J7_OPEN, J7_CLOSE]。
2. step            执行循环每拍: 各关节按 vmax 限速、amax 限加速度向目标靠近 (接近目标时按可停住的速度减速),
                   并夹在关节窗口内; 单拍变化另封顶 MAX_STEP_DEG, 不触发 Robot._set 的 3° 跳变保护。
   step_velocity   速度型策略 (rl 运动策略) 每拍: 期望速度封顶 vmax、限加速度 amax, 积分并夹窗口。
   brake           没有目标或喊停时, 按 amax 减速到 0 (不急刹)。
本模块也是 rl 运动策略的安全层 (rl.controller 直接复用), 两条策略路线共用同一套限位与工作空间规则。
3. GripperGuard    夹爪接触后不再加力: 力矩持续超阈值 -> 指令封顶在 接触角 + extra_deg (同 grasp_servo.grip)。
"""
import math

from . import spec


class Unsafe(Exception):
    pass


MAX_STEP_DEG = 2.5             # 单拍上限, 低于驱动的 3° 跳变保护
# 编码器角 (度, REST 那一圈)。J1 为装狗右侧窗口; J2/J3 同 grasp_servo.joint_abs_lims(0)
DEFAULT_LIMITS = {"J1": (-160.0, 5.0), "J2": (160.0, 380.0), "J3": (-1.0, 160.0), "J7": (spec.J7_OPEN, spec.J7_CLOSE)}
DEFAULT_VMAX = {"J1": 30.0, "J2": 30.0, "J3": 30.0, "J7": 60.0}   # 度/s, 低于 grasp_servo 关节峰速 45°/s
DEFAULT_AMAX = {"J1": 150.0, "J2": 150.0, "J3": 150.0, "J7": 600.0}   # 度/s^2, 同 grasp_servo A_JOINT_MAX


class ActionGuard:
    def __init__(self, limits=None, vmax=None, amax=None, tip_fn=None, ws_check=None, max_jump_deg=20.0):
        """tip_fn(enc) -> (j1, r, z); ws_check(j1, r, z) 不合格时抛 Unsafe。两者都给才做工作空间检查。"""
        self.lims = dict(DEFAULT_LIMITS, **(limits or {}))
        self.vmax = dict(DEFAULT_VMAX, **(vmax or {}))
        self.amax = dict(DEFAULT_AMAX, **(amax or {}))
        self.tip_fn, self.ws_check = tip_fn, ws_check
        self.max_jump = max_jump_deg
        self.v = {}                # 各关节当前指令速度 (度/s), step/brake 维护

    def reset(self):
        self.v = {}

    def moving(self, eps=0.05):
        return any(abs(v) > eps for v in self.v.values())

    def _pose_ok(self, e):
        for n in ("J1", "J2", "J3"):
            lo, hi = self.lims[n]
            if not lo - 1e-9 <= e[n] <= hi + 1e-9:
                return f"{n}={e[n]:.1f}° 超出 [{lo}, {hi}]"
        if self.tip_fn and self.ws_check:
            try:
                self.ws_check(*self.tip_fn(e))
            except Unsafe as ex:
                return str(ex)
        return None

    def check_pose(self, e):
        why = self._pose_ok(e)
        if why:
            raise Unsafe(why)

    def validate_chunk(self, chunk, current):
        """chunk: [dict(J1/J2/J3/J7 度)]。返回可执行的前缀 (J7 已夹到范围内)。"""
        out = []
        for k, e in enumerate(chunk):
            if any(not math.isfinite(float(e[n])) for n in spec.JOINTS):
                raise Unsafe(f"动作块第 {k} 步含非数")
            e = dict(e)
            lo, hi = self.lims["J7"]
            e["J7"] = max(lo, min(hi, e["J7"]))
            if k == 0:
                jump = max(abs(e[n] - current[n]) for n in ("J1", "J2", "J3"))
                if jump > self.max_jump:
                    raise Unsafe(f"动作块首步离当前指令 {jump:.1f}° (> {self.max_jump}°)")
            why = self._pose_ok(e)
            if why:
                if not out:
                    raise Unsafe(f"动作块首步不合格: {why}")
                break
            out.append(e)
        if not out:
            raise Unsafe("空动作块")
        return out

    def _advance(self, n, cur, v, dt):
        """按速度 v 走一拍, 夹窗口与单拍上限; 撞窗口时速度清零。返回新位置并记下实际速度。"""
        lo, hi = self.lims.get(n, (-math.inf, math.inf))
        d = max(-MAX_STEP_DEG, min(MAX_STEP_DEG, v * dt))
        new = max(lo, min(hi, cur + d))
        self.v[n] = (new - cur) / dt if dt > 0 else 0.0
        return new

    def step(self, target, current, dt):
        """每拍: 限速 + 限加速度 + 到点前减速 + 夹窗口。返回新的指令 dict。"""
        new = {}
        for n, cur in current.items():
            lo, hi = self.lims.get(n, (-math.inf, math.inf))
            err = max(lo, min(hi, target.get(n, cur))) - cur
            a = self.amax.get(n, 150.0)
            # 离散时间下以减速度 a 恰好停在目标的最大速度: a*dt*(sqrt(2|e|/(a dt^2) + 1/4) - 1/2)
            v_stop = a * dt * (math.sqrt(2 * abs(err) / (a * dt * dt) + 0.25) - 0.5)
            v_des = math.copysign(min(self.vmax.get(n, 30.0), v_stop, abs(err) / dt), err)
            v0 = self.v.get(n, 0.0)
            v = v0 + max(-a * dt, min(a * dt, v_des - v0))
            if v * err > 0 and abs(v) * dt > abs(err):   # 离散化收尾: 最后一拍不越过目标
                v = err / dt
            new[n] = self._advance(n, cur, v, dt)
        return new

    def step_velocity(self, vel, current, dt):
        """速度型策略 (rl 运动策略) 每拍: 期望速度按 vmax 封顶、按 amax 限加速度, 积分一拍并夹窗口。
        vel 中没有的关节按 0 速度处理 (减速停住)。返回新的指令 dict。"""
        new = {}
        for n, cur in current.items():
            vm = self.vmax.get(n, 30.0)
            v_des = max(-vm, min(vm, vel.get(n, 0.0)))
            v0 = self.v.get(n, 0.0)
            dv = self.amax.get(n, 150.0) * dt
            new[n] = self._advance(n, cur, v0 + max(-dv, min(dv, v_des - v0)), dt)
        return new

    def brake(self, current, dt):
        """按 amax 减速到 0。"""
        new = {}
        for n, cur in current.items():
            v0 = self.v.get(n, 0.0)
            dv = self.amax.get(n, 150.0) * dt
            v = 0.0 if abs(v0) <= dv else v0 - math.copysign(dv, v0)
            new[n] = self._advance(n, cur, v, dt)
        return new

    def clip_step(self, n, value, cur, dt):
        """外部修改某关节指令后 (如夹爪接触封顶) 仍保证单拍不超过 MAX_STEP_DEG。"""
        new = cur + max(-MAX_STEP_DEG, min(MAX_STEP_DEG, value - cur))
        self.v[n] = (new - cur) / dt if dt > 0 else 0.0
        return new


class GripperGuard:
    """夹爪闭合方向为 J7 角度增大 (J7_OPEN -69 -> J7_CLOSE -10)。"""

    def __init__(self, tau_on=0.6, hold_s=0.15, extra_deg=26.0, release_deg=5.0):
        self.tau_on, self.hold, self.extra, self.release = tau_on, hold_s, extra_deg, release_deg
        self.t = 0.0
        self.contact = False
        self.contact_deg = None

    def filter(self, target, q, tau, dt):
        if self.contact:
            if target <= self.contact_deg - self.release:
                self.contact, self.contact_deg, self.t = False, None, 0.0
                return target
            return min(target, self.contact_deg + self.extra)
        closing = target > q + 0.5
        self.t = self.t + dt if (closing and abs(tau) >= self.tau_on) else 0.0
        if self.t >= self.hold:
            self.contact, self.contact_deg = True, q
            return min(target, q + self.extra)
        return target
