# RL 运动控制：仿真训练 → BPU 端侧部署

用强化学习策略接管机械臂的**运动层**：上层（规则状态机 / VLA）给出"去哪里"，RL 策略以 50 Hz 决定"怎么走过去"——每拍输出三个关节的期望速度。推理设计为跑在 RDK X5 的 BPU 上，不占 CPU，也不依赖网络。

> **当前进度**：仿真环境、训练脚本、ONNX 导出、BPU 量化编译配置、板端推理后端与闭环控制、安全层接入均已完成，并有离线单测覆盖。**策略尚未完成训练，也还没有在 BPU / 真机上实测**，下文的延迟、成功率等指标都要等真机跑完再填。

## 为什么是运动层

真机调试时我们定位到一个典型问题：关节在低速段会出现**静摩擦爬行（stick-slip）**，表现为"一顿一顿"。当时的解法是手工调 PD 增益 + 库仑摩擦前馈 + 五次速度曲线，参数靠试。这类"模型难写准、但能大量试错"的控制问题正是 RL 擅长的：

- 在仿真里把执行器滞后、静摩擦死区、推理时延、编码器噪声都做成**域随机化**，策略学会对这些不确定性鲁棒，而不是只对一组手调参数最优。
- 目标是让策略同时学会**绕开工作空间禁区**（狗身、地面）——解析控制器走直线，做不到这一点。
- 网络是 15→64→64→3 的小 MLP，int8 量化后在 BPU 上的推理开销预计远小于 20 ms 的控制周期（待板端 `bench` 实测）。

## 分层位置

```mermaid
flowchart TB
    T["任务层<br/>规则状态机 / VLA 策略<br/>给出目标点"] --> R
    subgraph EDGE["RDK X5"]
        R["运动层：RL 策略 · 50 Hz<br/>BPU int8 推理"] --> G["安全层 ActionGuard<br/>限速 · 限加速度 · 关节窗口 · 工作空间"]
        G --> D["驱动层 · 250 Hz<br/>位置 + 速度前馈插值 · 力矩/跟踪保护"]
    end
    D --> A(["Touch R1 机械臂"])
    A -. 编码器 .-> R
```

安全层与 VLA 路线**共用同一份代码**（`src/vla/safety.py`），两条学习型策略受同一套限位和工作空间规则约束，规则只写一处。

## 观测与动作

| 项 | 维度 | 定义（`src/rl/spec.py`） |
|---|---|---|
| 关节位置 | 3 | 编码器角按关节窗口归一化到 [-1, 1] |
| 关节速度 | 3 | 当前指令速度 / VMAX（30°/s） |
| 尖端误差 | 3 | (目标 − 尖端) / 0.25 m，夹到 [-1, 1] |
| 目标位置 | 3 | 目标 / 0.5 m（base 坐标） |
| 上一拍动作 | 3 | 用于学习平滑性 |
| **动作** | 3 | J1/J2/J3 期望速度，[-1, 1] × 30°/s |

观测在进网络前就已经缩放到 [-1, 1] 附近，部署时不需要额外归一化，也让 int8 量化的数值范围更友好。夹爪不归 RL 管，仍由力觉夹取流程负责。

## 仿真环境 ReachEnv

`src/rl/env.py`，纯 numpy，接口同 gymnasium。建模的是板端真实执行链路：

```
策略动作 ─[推理时延 0~2 拍]→ 限加速度 150°/s²（同安全层）→ 积分成位置指令（夹关节窗口）
        → 关节跟踪：一阶滞后 τ + 静摩擦死区 → 实测关节角（+ 编码器噪声）
```

| 域随机化参数 | 范围 |
|---|---|
| 执行器时间常数 τ | 30–120 ms |
| 静摩擦死区 | 0.05–0.3° |
| 推理时延 | 0–2 拍 |
| 速度增益 | 0.9–1.1 |

- 运动学用原厂 URDF（`src/kinematics.py`），工作空间规则直接复用 `grasp_servo.Workspace`（装狗参数），仿真和真机是同一套判定。
- 奖励：距离惩罚 + 动作变化惩罚 + 到点奖励；越出工作空间 −10 并结束回合；尖端在 10 mm 内且速度近零连续 10 拍判成功。
- 对照基线：阻尼最小二乘雅可比控制器（`BaselinePolicy`），在域随机化下仿真成功率约 85–93%，失败主要是直线路径穿过狗身禁区——这是 RL 策略要超越的下限。

## 部署流水线

```mermaid
flowchart LR
    A["ReachEnv 仿真<br/>域随机化"] --> B["PPO 训练<br/>stable-baselines3"]
    B --> C["policy.npz<br/>浮点权重"]
    C --> D["ONNX<br/>opset 11"]
    D --> E["hb_mapper<br/>int8 PTQ 量化"]
    E --> F["rl_policy_bpu.bin"]
    F --> G["RDK X5 BPU<br/>hobot_dnn 推理"]
    C -. 逐样本核对量化误差 .-> G
```

### 1. 训练（工作站）

```bash
pip install "stable-baselines3>=2.3" gymnasium onnx onnxruntime
cd src
python3 -m rl.train --steps 3000000 --envs 16 --out runs/rl_reach
```

结束时自动做两件事：把 SB3 策略导出为 `policy.npz` 并和 SB3 的确定性输出逐样本核对；在固定种子的评估集上对比 RL 与解析基线，写入 `eval.json`。

### 2. 导出 ONNX 与 BPU 编译配置（工作站）

```bash
python3 -m rl.export onnx  --npz runs/rl_reach/policy.npz --out runs/rl_reach/rl_policy.onnx
python3 -m rl.export check --npz runs/rl_reach/policy.npz --onnx runs/rl_reach/rl_policy.onnx
python3 -m rl.export bpu   --onnx runs/rl_reach/rl_policy.onnx --out runs/rl_reach/bpu_build
```

- ONNX 直接由权重构图（只用 Flatten / Gemm / Tanh / Clip，都是 BPU 支持的算子），不依赖 torch。
- `bpu` 生成 `hb_mapper` 配置（march `bayes-e`，featuremap 输入 1×15×1×1）和 200 份校准数据。**校准样本取自仿真闭环轨迹**，覆盖运行时真实的观测分布，而不是均匀随机数，量化误差更小。

### 3. 量化编译（地瓜 OpenExplorer 工具链 Docker）

```bash
cd runs/rl_reach/bpu_build
hb_mapper checker --model-type onnx --march bayes-e --model rl_policy.onnx
hb_mapper makertbin --model-type onnx --config rl_policy_bpu.yaml     # -> model_output/rl_policy_bpu.bin
```

### 4. 板端验证与运行（RDK X5，`src/` 下）

```bash
python3 rl_run.py bench --policy rl_policy_bpu.bin --ref policy.npz        # BPU 延迟 + 与浮点模型的量化误差
python3 rl_run.py sim   --policy rl_policy_bpu.bin --episodes 100          # 量化模型在仿真里的成功率
python3 rl_run.py ping  --policy rl_policy_bpu.bin --goal=-90,0.35,-0.12   # 不使能：一次推理 + 安全层判定
python3 rl_run.py reach --policy rl_policy_bpu.bin --goal=-90,0.35,-0.12 --outdir /tmp/rl_1
```

建议按 bench → sim → ping → reach 的顺序推进，前三步都不使能电机。`--policy baseline` 可以在没有模型时先把整条链路跑通。

## 安全

模型输出不直接下发，和 VLA 路线同一套原则：

1. **使能前**：目标点先过工作空间检查和 IK 可达性检查；模型加载失败、驱动启动检查不过都不使能。
2. **每拍**：推理结果必须是 3 个有限数（非数不会被悄悄夹成边界值，直接中止）；期望速度经 `ActionGuard.step_velocity` 封顶 30°/s、限加速度 150°/s²、夹关节窗口；下发前用 `grasp_servo.Workspace` 复核尖端位置；单拍变化低于驱动 3° 跳变保护。
3. **推理超预算**（默认 15 ms，控制周期 20 ms）：该拍不执行策略，按加速度上限减速；连续 5 拍超预算中止。
4. **喊停**：鼠标左键 → 减速到 0 → 收回零位。中止时只要驱动仍使能就先收回零位再失能。

## 代码

| 文件 | 作用 |
|---|---|
| `src/rl_run.py` | 板端入口：`bench` / `sim` / `ping` / `reach` |
| `src/rl/spec.py` | 观测 / 动作定义与归一化 |
| `src/rl/env.py` | ReachEnv 仿真环境（域随机化）与评估 |
| `src/rl/policy.py` | 推理后端：baseline / npz / onnx / bpu |
| `src/rl/controller.py` | 50 Hz 闭环：观测 → 推理 → 安全层 → 下发 |
| `src/rl/export.py` | ONNX 导出、BPU 编译配置与校准数据、量化误差核对 |
| `src/rl/train.py` | PPO 训练（仅工作站） |
| `src/vla/safety.py` | 与 VLA 共用的安全层（新增 `step_velocity`） |

## 测试

```bash
python3 -m unittest discover -s tests     # 含 tests/test_rl_*.py；不需要硬件、torch 或 hobot_dnn
```

装了 `onnx` + `onnxruntime` 时会额外跑 ONNX 导出与 numpy 参考实现的逐样本一致性测试（未装时跳过这 1 项）。

## 待完成

- [ ] 在工作站完成 PPO 训练，`eval.json` 中 RL 成功率超过解析基线
- [ ] OpenExplorer 编译出 `.bin`，板端 `bench` 记录 BPU 延迟与量化误差
- [ ] 真机 `reach` 测试，和现有五次曲线运送段对比平顺性与用时
- [ ] 接入 `grasp_servo` 的运送段（作为 `--motion rl` 选项）
