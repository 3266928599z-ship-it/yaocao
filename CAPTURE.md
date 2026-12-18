# Nova 2 采集与离线处理

本分支基于 main 2a4cc4f。未传 --record-dir 时默认关闭。未在实机上验证。原有标定、现场确认、停止和急停要求保持不变。历史停稳超时需要另行复核。先离线试验，不要用录制按键控制设备停止。

## 本机检测

在原项目虚拟环境安装原依赖，另装 pyarrow 和带 GUI 的 opencv-python（避免与 headless 共存）。面板还需系统 tkinter。先关闭正在占用相机的其他程序。

    python capture_panel.py

选择 Gemini 335 的彩色节点，另一路保留 external，点击预览。确认看到真实颜色，不要把深度或红外流当作第二路 RGB。若设备没有暴露 OpenCV 可读节点，请使用现有 SDK 的彩色回调。单路测试只验证画面。释放相机并关闭面板后，也可以用实际节点替换下例的 /dev/video0 检测连续 120 帧读写。测试图像自动清理。

    python camera_probe.py /dev/video0

双路可选不同的稳定设备路径并保存。默认两个 external 不打开任何设备。若复用已有界面，需在与遥操同一进程内对每帧调用 capture.image(0, bgr, host_ns, device_stamp, seq) 和 capture.image(1, ...)，索引从 0 开始。传 uint8 BGR，host_ns 取主机采集时的 time.monotonic_ns()，设备原始时钟另存。不同进程不能直接共享此接口。相机标称频率按实际修改 recording_config.json。当前测量主机时间对齐，不能证明曝光硬同步。

## 采集

在现有实机命令末尾追加参数，数据目录放在仓库外。

    --record-dir ~/nova_episodes --task T001 --operator op01

启动后会在空闲时读取夹爪标定及初始状态。右手保持有效追踪，左手先松键。X 开始，等待 REC 后操作，完成并确认停稳后 Y 结束。再次 X 成功或 Y 失败，也可同时按住双键 1.5 秒放弃。等质检结果后再开始。中途退出保留 interrupted。缺少任一路图像不能通过双路质检。每条目录含 JPEG、streams.jsonl、元信息、结果、质检和对齐成功时的 aligned.parquet。采集期间不要同时运行离线工具。

原始角度为度，TCP 为控制器原值，dq 指令为位置步长除以周期。每 50 ms 取最近图像和反馈、截至该时刻的最近已应答 ServoJ 目标（按发送时间），停止、无指令或目标超过两步则以当前关节角保持。训练向量前六项转弧度，末项为标定开度 0 闭 1 开。夹爪为初始及点动采样，空闲沿用最近反馈，grip_age_ms 标识年龄。回放检查抓取与释放时序后方可扩采。

## 离线工具

    python episodes.py check ~/nova_episodes
    python episodes.py stats ~/nova_episodes --task T001 --quality PASS
    python episodes.py review ~/nova_episodes/episode_实际编号
    python episodes.py label ~/nova_episodes/episode_实际编号 --result failed --reason missed
    python episodes.py recover ~/nova_episodes
    python -m unittest -q test_capture test_nova2_teleop test_nova2_gripper_hold

回放空格暂停，A/D 步进，V 切换速度，Q 退出。绿为实测，橙为目标。统计支持 --operator、--date YYYY-MM-DD、--result。恢复只在录制进程完全退出后运行，保留残缺原文件并生成 recovered.jsonl。恢复条目不导出。

## OpenPI

使用含 lerobot.common.datasets 的 OpenPI 锁定环境，先只转换少量成功示范。输出新本地数据集，不自动上传。

    python episodes.py export ~/nova_episodes --repo local/nova2_trial
    python nova2_policy.py local/nova2_trial

通过 image、wrist_image、state、actions 和 task 对接 pi05_libero 的字段映射。默认第二路为腕部视角，若两路均为外部视角需复核映射。nova2_policy.config 返回开启六轴增量转换的配置，夹爪保持绝对值。脚本只试读一个批次并跳过归一化。正式训练前需将配置注册到所用 OpenPI 版本，计算训练集统计量并验证正逆转换。未进行训练或部署测试。
