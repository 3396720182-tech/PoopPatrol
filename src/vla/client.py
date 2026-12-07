"""策略服务客户端。板端只用 Python 标准库 (HttpPolicyClient); 用 openpi 的团队可换 OpenPIPolicyClient。

HTTP 协议 (vla.server 实现):
  POST <url>/infer   {"state": [4], "image_jpeg_b64": str, "prompt": str,
                      "meta": {"step": int, "robot_type": str, "command": [4] (可选, 当前指令)}}
                  -> {"actions": [[4] * H], "done": bool (可选)}
  GET  <url>/health -> {"ok": true, "fps": 10, "chunk": 10, "action_names": [...], "backend": str}
"""
import base64, json, math, urllib.request

from . import spec


class PolicyError(Exception):
    pass


class EpisodeDone(Exception):
    """服务端返回 done=true: 策略认为任务已完成。"""


MAX_CHUNK = 200


def decode_actions(resp, dim=len(spec.ACTION_NAMES), max_len=MAX_CHUNK):
    acts = resp.get("actions", resp.get("action")) if isinstance(resp, dict) else None
    if acts is None:
        raise PolicyError("响应里没有 actions")
    if acts and not isinstance(acts[0], (list, tuple)):
        acts = [acts]
    if not acts:
        raise PolicyError("空动作块")
    if len(acts) > max_len:
        raise PolicyError(f"动作块过长 {len(acts)}")
    out = []
    for row in acts:
        if len(row) < dim:
            raise PolicyError(f"动作维度 {len(row)} < {dim}")
        try:
            v = [float(x) for x in row[:dim]]
        except (TypeError, ValueError):
            raise PolicyError("动作含非数值")
        if not all(math.isfinite(x) for x in v):
            raise PolicyError("动作含非数/无穷")
        out.append(v)
    return out


def _urllib_post(url, body, timeout):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


class HttpPolicyClient:
    def __init__(self, url, timeout=2.0, post=None):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.post = post or _urllib_post
        self.step = 0

    def infer(self, state, jpeg, prompt, command=None):
        """state = 实测关节向量; command = 当前下发的指令向量 (可选, 供服务端的保持后端使用)。"""
        meta = {"step": self.step, "robot_type": spec.ROBOT_TYPE}
        if command is not None:
            meta["command"] = [float(x) for x in command]
        body = json.dumps({"state": [float(x) for x in state],
                           "image_jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
                           "prompt": prompt, "meta": meta}).encode()
        self.step += 1
        try:
            raw = self.post(self.url + "/infer", body, self.timeout)
            resp = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        except PolicyError:
            raise
        except Exception as ex:   # 网络/超时/解析错误一律视为本次推理失败, 由控制器决定保持或中止
            raise PolicyError(f"推理请求失败: {ex}")
        acts = decode_actions(resp)
        if resp.get("done"):
            raise EpisodeDone()
        return acts

    def health(self):
        with urllib.request.urlopen(self.url + "/health", timeout=self.timeout) as r:
            return json.loads(r.read().decode())


class OpenPIPolicyClient:
    """openpi websocket 策略服务 (scripts/serve_policy.py) 的客户端。
    观测键与原厂 pi0 rollout 脚本一致: state / image.{wrist} / prompt; 服务端的输入变换需按此命名。
    注意: openpi_client 构造时就会连接服务 (连不上一直重试), 其 recv 没有超时 —— 板端须在使能前构造。"""

    def __init__(self, host, port=8000, image_key="wrist", decode_jpeg=None):
        from openpi_client import websocket_client_policy   # 只在工作站/装了 openpi-client 的板子上需要
        self.policy = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        self.image_key = image_key
        self.decode_jpeg = decode_jpeg

    def infer(self, state, jpeg, prompt, command=None):
        import numpy as np
        if self.decode_jpeg is None:
            import cv2
            img = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        else:
            img = self.decode_jpeg(jpeg)
        obs = {"state": np.asarray(state, dtype=np.float32), "image": {self.image_key: img}, "prompt": prompt}
        try:
            resp = self.policy.infer(obs)
        except Exception as ex:
            raise PolicyError(f"openpi 推理失败: {ex}")
        acts = resp.get("actions", resp.get("action"))
        return decode_actions({"actions": np.asarray(acts, dtype=np.float64).tolist()})
