"""Touch R1 强化学习运动控制 (RL motion policy), 推理部署在 RDK X5 BPU 上。

在分层架构里的位置:
  任务层  grasp_servo 状态机 / VLA 策略      决定"去哪里" (目标点)
  运动层  本模块 RL 策略 (50 Hz, BPU)        决定"怎么走过去" (每拍关节速度)
  驱动层  touch3_keys (250 Hz)              位置 + 速度前馈插值, 力矩/跟踪保护
策略只输出关节速度指令, 下发前一律经过与 VLA 共用的安全层 vla.safety.ActionGuard
(限速 / 限加速度 / 关节窗口 / 工作空间复核), 模型给什么都不直接下发。

流水线:
  工作站  python3 -m rl.train         ReachEnv 仿真 (域随机化: 执行器滞后 / 库仑摩擦 / 时延 / 观测噪声) + PPO
          python3 -m rl.export onnx   权重 (.npz) -> ONNX (不依赖 torch)
          python3 -m rl.export bpu    生成 hb_mapper 量化编译配置 + 校准数据 -> 工具链编译出 .bin
  板端    rl_run.py bench / sim / ping / reach   BPU 推理延迟与量化误差、仿真评估、单次推理、真机到点

模块:
  spec        观测 / 动作定义与归一化 (和板端编码器角、URDF 运动学互转)
  env         ReachEnv: 纯 numpy 的 3 轴到点仿真环境, 训练与评估共用
  policy      推理后端: baseline (解析雅可比, 联调用) / npz (numpy 参考实现) / onnx / bpu (hobot_dnn)
  controller  板端 50 Hz 闭环: 观测 -> 推理 -> 安全层 -> Robot._set
  export      ONNX 导出与 BPU 量化编译配置
  train       PPO 训练 (stable-baselines3, 仅工作站)
"""
