"""动作块时间融合 (temporal ensembling, 同 ACT)。

每个动作块带观测时刻 t0, 第 k 步对应 t0 + k/fps。任意时刻 t 的目标 = 所有覆盖 t 的动作块在 t 处
线性插值后的加权平均, 权重 w_i = exp(-m * i), i = 0 为最早的块 (旧块权重大, 新块逐步接管, 衔接平滑)。
没有任何块覆盖 t 时返回 None, 由控制器保持当前指令。
"""
import math


class ChunkBuffer:
    def __init__(self, fps=10, m=0.1, max_chunks=8):
        self.dt = 1.0 / fps
        self.m = m
        self.max = max_chunks
        self.chunks = []           # [(t0, [dict])], 按到达顺序

    def __len__(self):
        return len(self.chunks)

    def add(self, t0, chunk):
        if not chunk:
            raise ValueError("空动作块")
        self.chunks.append((t0, list(chunk)))
        if len(self.chunks) > self.max:
            self.chunks = self.chunks[-self.max:]

    def _end(self, c):
        return c[0] + (len(c[1]) - 1) * self.dt

    def prune(self, t):
        self.chunks = [c for c in self.chunks if self._end(c) >= t - 1e-9]

    def remaining(self, t):
        """从 t 起还能覆盖多少秒。"""
        if not self.chunks:
            return 0.0
        return max(0.0, max(self._end(c) for c in self.chunks) - t)

    @staticmethod
    def _interp(t0, steps, dt, t):
        x = (t - t0) / dt
        i = min(int(math.floor(x)), len(steps) - 1)
        if i >= len(steps) - 1:
            return dict(steps[-1])
        f = x - i
        a, b = steps[i], steps[i + 1]
        return {n: a[n] + (b[n] - a[n]) * f for n in a}

    def action_at(self, t):
        acc, wsum, i = None, 0.0, 0
        for t0, steps in self.chunks:
            if not t0 - 1e-9 <= t <= t0 + (len(steps) - 1) * self.dt + 1e-9:
                continue
            w = math.exp(-self.m * i)
            i += 1
            a = self._interp(t0, steps, self.dt, max(t, t0))
            if acc is None:
                acc = {n: 0.0 for n in a}
            for n in acc:
                acc[n] += w * a[n]
            wsum += w
        if acc is None:
            return None
        return {n: v / wsum for n, v in acc.items()}
