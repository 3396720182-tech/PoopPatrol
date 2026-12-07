"""RL 运动策略的推理后端, 统一接口 infer(obs: list[float]) -> list[float] (长度 ACT_DIM, 约 [-1, 1])。

  baseline   解析控制器 (阻尼最小二乘雅可比), 不需要模型文件; 用于链路联调和仿真基线对比
  *.npz      numpy 参考实现 (训练导出的浮点权重), 用来核对 ONNX / BPU 输出
  *.onnx     onnxruntime (工作站 / 板端 CPU)
  *.bin      地瓜 BPU: hobot_dnn.pyeasy_dnn 加载 hb_mapper 编译出的量化模型

网络结构 (三种格式一致): obs -> [Linear -> Tanh] x N -> Linear -> Clip[-1, 1]。
npz 键: W0, b0, W1, b1, ... (W 形状为 [out, in]), 可选 meta (json 字符串)。
BPU / ONNX 模型输入形状为 (1, OBS_DIM, 1, 1) 的 NCHW featuremap (见 rl.export), 输出取前 ACT_DIM 个数。
"""
import json, math, os

from . import spec


class PolicyLoadError(Exception):
    pass


def _clip_list(xs):
    """夹到 [-1, 1]。非数不能被 min/max 悄悄夹成边界值, 直接报错。"""
    xs = [float(x) for x in xs]
    if not all(math.isfinite(x) for x in xs):
        raise ValueError(f"策略输出含非数: {xs!r}")
    return [max(-1.0, min(1.0, x)) for x in xs]


class BaselinePolicy:
    name = "baseline"

    def __init__(self, gain=3.0, damping=0.002, h=0.2):
        self.gain, self.damping, self.h = gain, damping, h

    def _jacobian(self, enc):
        """尖端位置对编码器角 (度) 的数值雅可比, 3x3, 单位 m/度。"""
        p0 = spec.tip_xyz(enc)
        cols = []
        for n in spec.JOINTS:
            e = dict(enc)
            e[n] += self.h
            p = spec.tip_xyz(e)
            cols.append([(p[i] - p0[i]) / self.h for i in range(3)])
        return [[cols[j][i] for j in range(3)] for i in range(3)]

    def infer(self, obs):
        enc, err, _ = spec.decode_obs(obs)
        J = self._jacobian(enc)
        # 阻尼最小二乘: dq = J^T (J J^T + λ² I)^-1 · (k · err)
        JJt = [[sum(J[i][k] * J[j][k] for k in range(3)) + (self.damping ** 2 if i == j else 0.0) for j in range(3)]
               for i in range(3)]
        y = _solve3(JJt, [self.gain * e for e in err])
        dq = [sum(J[k][i] * y[k] for k in range(3)) for i in range(3)]   # 度/s
        a = [d / spec.VMAX for d in dq]
        m = max(1.0, max(abs(x) for x in a))      # 等比缩放, 保持方向
        return [x / m for x in a]


def _solve3(A, b):
    """3x3 线性方程 (高斯消元, 部分主元)。"""
    M = [list(A[i]) + [b[i]] for i in range(3)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            raise ZeroDivisionError("奇异")
        for r in range(3):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [M[r][k] - f * M[c][k] for k in range(4)]
    return [M[i][3] / M[i][i] for i in range(3)]


class NumpyMLPPolicy:
    name = "npz"

    def __init__(self, path=None, weights=None):
        import numpy as np
        self.np = np
        if weights is None:
            with np.load(path, allow_pickle=False) as z:
                weights = {k: z[k] for k in z.files}
        self.layers = []
        i = 0
        while f"W{i}" in weights:
            self.layers.append((np.asarray(weights[f"W{i}"], np.float32), np.asarray(weights[f"b{i}"], np.float32)))
            i += 1
        if not self.layers:
            raise PolicyLoadError("npz 里没有 W0/b0")
        for i, (W, b) in enumerate(self.layers):
            if b.shape != (W.shape[0],) or (i and W.shape[1] != self.layers[i - 1][0].shape[0]):
                raise PolicyLoadError(f"第 {i} 层权重形状不匹配: W{W.shape} b{b.shape}")
        if self.layers[0][0].shape[1] != spec.OBS_DIM or self.layers[-1][0].shape[0] != spec.ACT_DIM:
            raise PolicyLoadError(f"网络输入/输出维度 {self.layers[0][0].shape[1]}/{self.layers[-1][0].shape[0]} "
                                  f"与 spec ({spec.OBS_DIM}/{spec.ACT_DIM}) 不符")
        meta = weights.get("meta")
        self.meta = json.loads(str(meta)) if meta is not None else {}

    def weights(self):
        out = {}
        for i, (W, b) in enumerate(self.layers):
            out[f"W{i}"], out[f"b{i}"] = W, b
        return out

    def infer(self, obs):
        np = self.np
        x = np.asarray(obs, np.float32).reshape(-1)
        for i, (W, b) in enumerate(self.layers):
            x = W @ x + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return _clip_list(x)


class OnnxPolicy:
    name = "onnx"

    def __init__(self, path):
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as ex:
            raise PolicyLoadError(f"需要 onnxruntime: {ex}")
        self.np = np
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def infer(self, obs):
        x = self.np.asarray(obs, self.np.float32).reshape(1, spec.OBS_DIM, 1, 1)
        y = self.sess.run(None, {self.inp: x})[0]
        return _clip_list(self.np.asarray(y).reshape(-1)[:spec.ACT_DIM])


class BpuPolicy:
    """RDK X5 BPU 推理。hobot_dnn 随板端系统镜像提供 (from hobot_dnn import pyeasy_dnn)。"""
    name = "bpu"

    def __init__(self, path, dnn=None):
        if dnn is None:
            try:
                from hobot_dnn import pyeasy_dnn as dnn
            except ImportError as ex:
                raise PolicyLoadError(f"没有 hobot_dnn (只在 RDK 板端可用): {ex}")
        import numpy as np
        self.np = np
        models = dnn.load(path)
        if not models:
            raise PolicyLoadError(f"{path} 里没有模型")
        self.model = models[0]

    def infer(self, obs):
        x = self.np.asarray(obs, self.np.float32).reshape(1, spec.OBS_DIM, 1, 1)
        outs = self.model.forward(x)
        y = self.np.asarray(outs[0].buffer, dtype=self.np.float32).reshape(-1)
        return _clip_list(y[:spec.ACT_DIM])


def load_policy(name):
    """'baseline' 或模型文件路径 (.npz / .onnx / .bin)。"""
    if name == "baseline":
        return BaselinePolicy()
    if not os.path.exists(name):
        raise PolicyLoadError(f"找不到模型文件 {name}")
    ext = os.path.splitext(name)[1].lower()
    if ext == ".npz":
        return NumpyMLPPolicy(name)
    if ext == ".onnx":
        return OnnxPolicy(name)
    if ext == ".bin":
        return BpuPolicy(name)
    raise PolicyLoadError(f"不认识的模型格式 {ext} (支持 baseline / .npz / .onnx / .bin)")


def check_action(action):
    """推理结果检查: 维度与非数。返回 list[float], 不合格抛 ValueError。"""
    a = [float(x) for x in action]
    if len(a) != spec.ACT_DIM or not all(math.isfinite(x) for x in a):
        raise ValueError(f"策略输出不合格: {action!r}")
    return a
