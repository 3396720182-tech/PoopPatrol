"""VLA 策略服务 (工作站 / GPU 机器运行, 板端 vla_run.py 通过 HTTP 调用)。

  # 链路联调: 返回 "保持当前指令" 的动作块, 机械臂停在原处
  python3 -m vla.server --backend hold --port 8000

  # LeRobot 训练出的策略 (SmolVLA / pi0 / pi05 / ACT ..., lerobot-train 输出的 pretrained_model 目录)
  python3 -m vla.server --backend lerobot --policy-path outputs/train/touch_r1_smolvla/checkpoints/last/pretrained_model \
      --device cuda --port 8000

协议见 vla.client。请求串行处理 (一个模型一把锁)。
"""
import argparse, base64, binascii, io, json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from . import spec


class BadRequest(Exception):
    pass


class HoldBackend:
    """返回 chunk 步 "保持当前指令" 的动作 (请求没带指令时用实测状态): 用来验证
    相机 -> 网络 -> 服务 -> 安全层 -> 驱动 整条链路, 机械臂停在原处。"""
    name = "hold"

    def __init__(self, chunk=spec.CHUNK):
        self.chunk = chunk

    def reset(self):
        pass

    def infer(self, state, image, prompt, command=None):
        hold = command if command is not None else state   # 优先保持下发指令 (夹住物体时 J7 不会松到接触角)
        return [list(hold) for _ in range(self.chunk)]


class LeRobotBackend:
    """加载 lerobot-train 保存的策略目录, 每次返回一整段动作块 (predict_action_chunk)。"""
    name = "lerobot"

    def __init__(self, policy_path, device="cuda", chunk=spec.CHUNK):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.policies.utils import prepare_observation_for_inference
        self.torch, self.prepare = torch, prepare_observation_for_inference
        self.device = torch.device(device)
        cfg = PreTrainedConfig.from_pretrained(policy_path)
        cfg.device = device
        self.policy = get_policy_class(cfg.type).from_pretrained(policy_path, config=cfg)
        self.policy.to(self.device).eval()
        dev = {"device_processor": {"device": device}}   # 训练与推理设备不同时覆盖处理器里的设备
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=policy_path, preprocessor_overrides=dev)
        self.chunk = chunk

    def warmup(self):
        """加载后先空跑一次, 避免板端第一次请求撞上 CUDA 初始化/编译的冷启动延迟。"""
        import numpy as np
        h, w = spec.IMAGE_HW
        self.infer([0.0] * len(spec.STATE_NAMES), np.zeros((h, w, 3), np.uint8), "warmup")
        self.reset()

    def reset(self):
        self.policy.reset()
        for p in (self.pre, self.post):
            if hasattr(p, "reset"):
                p.reset()

    def infer(self, state, image, prompt, command=None):
        import numpy as np
        obs = {spec.STATE_KEY: np.asarray(state, dtype=np.float32), spec.IMAGE_KEY: image}
        with self.torch.inference_mode():
            batch = self.prepare(obs, self.device, task=prompt, robot_type=spec.ROBOT_TYPE)
            batch = self.pre(batch)
            acts = self.policy.predict_action_chunk(batch)
            acts = self.post(acts)
        arr = acts.squeeze(0).float().cpu().numpy()
        if arr.ndim == 1:
            arr = arr[None]
        return arr[: self.chunk].tolist()


def decode_jpeg_rgb(raw):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def health(backend):
    return {"ok": True, "backend": backend.name, "fps": spec.FPS, "chunk": backend.chunk,
            "state_names": list(spec.STATE_NAMES), "action_names": list(spec.ACTION_NAMES)}


def handle_infer(payload, backend, decode_jpeg=decode_jpeg_rgb):
    state = payload.get("state")
    if not isinstance(state, list) or len(state) != len(spec.STATE_NAMES):
        raise BadRequest(f"state 须为长度 {len(spec.STATE_NAMES)} 的数组")
    prompt = payload.get("prompt", "")
    if not isinstance(prompt, str):
        raise BadRequest("prompt 须为字符串")
    try:
        raw = base64.b64decode(payload["image_jpeg_b64"], validate=True)
    except (KeyError, TypeError, binascii.Error):
        raise BadRequest("缺少或无法解码 image_jpeg_b64")
    if (payload.get("meta") or {}).get("step") == 0:
        backend.reset()   # 新一轮: 清空策略内部的动作队列/历史
    meta = payload.get("meta") or {}
    command = meta.get("command")
    if command is not None and (not isinstance(command, list) or len(command) != len(spec.STATE_NAMES)):
        raise BadRequest("meta.command 长度不对")
    acts = backend.infer([float(x) for x in state], decode_jpeg(raw), prompt,
                         command=None if command is None else [float(x) for x in command])
    return {"actions": [[float(x) for x in row] for row in acts]}


def make_handler(backend):
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, health(backend))
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/infer":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode())
                with lock:
                    resp = handle_infer(payload, backend)
                self._send(200, resp)
            except (BadRequest, ValueError) as ex:
                self._send(400, {"error": str(ex)})
            except Exception as ex:
                self._send(500, {"error": repr(ex)})

        def log_message(self, fmt, *args):
            pass

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("hold", "lerobot"), default="hold")
    ap.add_argument("--policy-path", help="lerobot-train 输出的 pretrained_model 目录或 Hub 仓库名")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=spec.CHUNK, help="每次返回的动作步数")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    if a.backend == "lerobot":
        if not a.policy_path:
            ap.error("--backend lerobot 需要 --policy-path")
        backend = LeRobotBackend(a.policy_path, a.device, a.chunk)
        backend.warmup()
    else:
        backend = HoldBackend(a.chunk)
    srv = HTTPServer((a.host, a.port), make_handler(backend))
    print(f"VLA policy server [{backend.name}] on {a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
