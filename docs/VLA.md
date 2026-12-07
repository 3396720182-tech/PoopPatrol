# VLA 策略接入

用一个视觉-语言-动作模型替代 `grasp_servo.py` 里手写的「HSV 检测 + IBVS + 下压 + 力矩判停」流程：模型看末端相机画面、读关节状态、听一句任务描述，直接输出一段关节动作。板端负责采集、安全过滤和执行，模型在局域网内的 GPU 机器上推理。

```
          RDK X5（板端，vla_run.py）                              GPU 工作站（vla.server）
┌──────────────────────────────────────────────┐         ┌──────────────────────────────┐
│ 末端相机 1280x720 ─缩放 320x180 JPEG─┐        │  HTTP   │ JPEG 解码                     │
│ 关节编码器 ─ spec.enc_to_vec ────────┼─ 推理线程 ├────────►│ LeRobot 策略                  │
│ 任务描述 prompt ─────────────────────┘        │◄────────┤ predict_action_chunk (H×4)   │
│                                               │         └──────────────────────────────┘
│ 动作块 → spec.vec_to_enc → ActionGuard.validate_chunk → ChunkBuffer（时间融合）
│ 50 Hz 执行循环：融合目标 → 每拍限速 → 夹爪接触保护 → 工作空间复核 → Robot._set
│ 驱动 touch3_keys：250 Hz 帧间插值 + 力矩/跟踪误差保护
└──────────────────────────────────────────────┘
```

## 观测与动作

| 项 | 定义 |
|---|---|
| `observation.state` | `[j1, j2, j3, gripper]`：URDF 关节角（rad，J2 已消除上电整圈差）+ 夹爪闭合程度 0~1 |
| `observation.images.wrist` | 末端相机，180×320 RGB |
| `action` | 与状态同维的绝对目标，10 Hz，一次输出 10 步（1 s） |
| `task` | 自然语言任务描述，例如 `pick up the yellow block and put it in the orange box` |

夹爪 0 = 张开（J7 −69°），1 = 最紧指令（J7 −10°）。单位换算集中在 `src/vla/spec.py`，和 `grasp_servo.Robot` 读写的编码器角互转。

## 代码

| 文件 | 作用 |
|---|---|
| `src/vla_run.py` | 板端入口：`ping` / `run` / `record` |
| `src/vla/spec.py` | 观测/动作向量定义与单位换算 |
| `src/vla/safety.py` | `ActionGuard`：动作块校验（非数、首步跳变、关节窗口、狗身禁区）+ 限速限加速度 + 减速停；`GripperGuard`：夹爪接触后不再加力 |
| `src/vla/chunking.py` | 动作块时间融合（ACT 式指数加权）与插值 |
| `src/vla/controller.py` | 推理线程 + 50 Hz 执行循环；相机画面过期、策略断档超时则中止 |
| `src/vla/client.py` | 策略客户端：HTTP（板端只用标准库）/ openpi websocket |
| `src/vla/recorder.py` | 示教数据录制（帧 + 状态 + 指令） |
| `src/vla/server.py` | 工作站策略服务：`hold`（保持当前指令，联调链路）/ `lerobot`（加载训练好的策略，启动时预热一次） |
| `src/vla/convert_lerobot.py` | 录制数据 → LeRobotDataset |

## 安全层

模型输出不直接下发，逐层过滤：

1. **动作块到达时**（`ActionGuard.validate_chunk`）：含非数，或首步离当前指令超过 `--max-jump`（默认 20°），或首步就越界 → 本轮中止并收回零位；中间某一步关节越出窗口（J1 [−160°, 5°]、J2 [160°, 380°]、J3 [−1°, 160°]）或尖端进入禁区（低于 `--z-floor`、或低于底座平面且离 J1 轴 < 0.22 m 的狗身区域）→ 从这一步截断，只执行前面合格的部分。
2. **每拍**（`ActionGuard.step`）：各关节限速 `--vmax`（默认 30°/s）、限加速度（150°/s²，同 `grasp_servo`），接近目标时提前减速；单拍不超过 2.5°（低于 `Robot._set` 的 3° 跳变保护）；下发前再用 `grasp_servo.Workspace` 复核一次。速度前馈按实测周期计算。
3. **夹爪**（`GripperGuard`）：力矩持续超过 0.6 Nm 0.15 s 判为接触，之后指令封顶在接触角 + `--grip-extra`（默认 26°，和 `grasp_servo.grip` 一致）；模型要求张开时解除。封顶后的指令同样受单拍上限约束。
4. **相机与策略断档**：画面超过 0.5 s 没更新则不送去推理；第一块动作最多等 `--startup-timeout`（默认 5 s），之后连续 `--hold-timeout`（默认 0.6 s）没有可执行动作 → 先减速停住，超时则中止并收回零位。
5. **喊停**：鼠标左键（SIGUSR1）→ 按加速度上限减速到 0 → 收回零位。
6. 沿用 `grasp_servo` 的启动检查、进程锁和驱动保护。连接策略服务、创建录制目录都在使能之前完成。程序层面的中止（含未预期异常）只要驱动仍使能，就先收回零位再失能；驱动自身报故障或进程被杀时直接失能，与 `grasp_servo` 相同。结束时夹爪保持当前开合，不在高处松爪。

## 流程

### 1. 录示教数据

`grasp_servo` 的自动抓取流程就是示教来源，每跑一轮录一个 episode，按 `run.json` 的 `grasped` 标记成败：

```bash
# 板端，~/touch3/servo 下
python3 vla_run.py record --root /data/touchr1_demos --task "pick up the yellow block and put it in the orange box" -- \
    --ref ref.json --outdir /tmp/servo_d1 --place fixed --drop-pose drop-pose.json --area-frac 1.5
```

只在电机使能期间采样。数据目录结构见 `src/vla/recorder.py`。换物体摆放位置、光照、狗的姿态多录几轮，覆盖面决定模型能泛化到哪里。

### 2. 转换并训练（工作站，Python ≥ 3.12）

```bash
pip install "lerobot[dataset,training,smolvla]"

# 默认只转 success=true 的 episode；--include-unlabeled 连失败的和 VLA 执行时录的一起转
python3 -m vla.convert_lerobot --root /data/touchr1_demos --repo-id local/touch_r1_pick_place \
    --out /data/lerobot/touch_r1_pick_place

lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
    --dataset.repo_id=local/touch_r1_pick_place --dataset.root=/data/lerobot/touch_r1_pick_place \
    --batch_size=64 --steps=20000 --output_dir=outputs/train/touch_r1_smolvla
```

从预训练模型微调时，如果它要求的相机键名和本数据集的 `observation.images.wrist` 不同，用 `lerobot-train` 的 `--rename_map` 做映射。

`vla.*` 模块在 `src/` 下，工作站上先 `cd src` 再运行，或把 `src` 加进 `PYTHONPATH`。

### 3. 起策略服务（工作站）

```bash
cd src
# 先用 hold 后端联调：返回「保持当前指令」，机械臂停在原处
python3 -m vla.server --backend hold --port 8000
# 训练好之后
python3 -m vla.server --backend lerobot --device cuda --port 8000 \
    --policy-path outputs/train/touch_r1_smolvla/checkpoints/last/pretrained_model
```

### 4. 板端执行

```bash
python3 touch3_keys.py --can can1 --info                       # 四个电机失能、反馈新鲜
python3 vla_run.py ping --server http://<工作站IP>:8000         # 不使能：一次推理 + 安全层判定
python3 vla_run.py run  --server http://<工作站IP>:8000 --seconds 60 --outdir /tmp/vla_1 \
    --record /data/touchr1_vla                                  # 同时把执行过程录下来
```

每轮输出 `run.json`（结果 + 每次推理的延迟与截断情况）、`0_start.jpg` / `1_end.jpg`，中止时另存 `abort.jpg`。

动作块默认 10 步（1 s）。网络加推理的延迟要明显小于 1 s，否则动作块到手时大部分已经过期；延迟偏大时在服务端加大 `--chunk`，模型也要按同样长度训练。

用 openpi 的服务时把 `--server` 写成 `openpi://<host>:<port>`，观测键为 `state` / `image.wrist` / `prompt`。openpi 客户端连不上会一直重试、接收也没有超时，`ping` 卡住时按 Ctrl-C 退出（`run` 在使能前构造客户端，卡住时电机还没使能）。

## 测试

```bash
python3 -m unittest discover -s tests      # 含 tests/test_vla_*.py，不需要硬件、torch 或 lerobot
```
