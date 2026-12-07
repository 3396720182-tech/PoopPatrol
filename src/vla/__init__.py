"""Touch R1 视觉-语言-动作 (VLA) 策略接入。

板端 (RDK X5):
  vla_run.py ping / run / record      采集观测 -> 远端策略推理 -> 安全过滤 -> 驱动执行; 或录制示教数据
工作站 (GPU):
  python3 -m vla.server               HTTP 策略服务 (LeRobot 策略 / 保持不动的联调后端)
  python3 -m vla.convert_lerobot      录制数据 -> LeRobotDataset, 供 lerobot-train 微调

模块:
  spec       观测/动作的向量定义与单位换算 (编码器角 <-> URDF 关节角, J7 <-> 夹爪开合 0~1)
  safety     动作块校验 (非数/跳变/关节窗口/工作空间) + 每拍限速 + 夹爪接触力保护
  chunking   动作块时间融合 (temporal ensembling) 与插值
  client     策略服务客户端 (HTTP JSON / openpi websocket)
  controller 板端闭环: 推理线程 + 50 Hz 执行循环
  recorder   示教数据录制 (帧 + 状态 + 指令)
"""
