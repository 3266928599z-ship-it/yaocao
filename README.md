# DOBOT Nova 2 与 Quest 3 右手柄遥操

本包用于在 Ubuntu 上接收 Quest 3 右手柄的位姿和按键，预览目标，或遥操 Nova 2 和末端 PGC-140-50 夹爪。电脑通过 Wi-Fi 连 Quest，通过有线网络连机械臂控制器。以下命令均从解压后的 `Nova2_Quest3_Teleop` 目录执行。

## 1. 软件版本与通信

当前项目使用越疆官方 **TCP-IP-Python-V4**，本地 `main` 提交为 `805247ae5688caeedacd9eb7846c94c76322513e`。随包提供该提交的 `dobot_api.py` 和 MIT 许可。Windows 诊断记录中的 Nova 2 控制器固件为 `4.6.2.4-stable-d9efa2ce0-202509261512`。[对应的官方源码](https://github.com/Dobot-Arm/TCP-IP-Python-V4/tree/805247ae5688caeedacd9eb7846c94c76322513e)

| 数据方向 | 接口 | 用途 |
| --- | --- | --- |
| Quest 浏览器 → 电脑 | HTTPS / WebSocket，默认 8443 | 网页采集右手柄位姿、按键、摇杆和追踪状态 |
| Nova 2 → 电脑 | TCP 30004 | 提供实际关节角、工具位姿、运动及停止反馈 |
| 电脑 → Nova 2 | TCP 29999 | 发送关节伺服目标、停止命令，以及夹爪控制所需的 Modbus 命令 |

## 2. 安装与离线验证

原机使用 Ubuntu、Python 3.10.12、NumPy 1.26.4、websockets 15.0.1，SDK 导入时还需要 requests。网页服务调用系统的 OpenSSL 生成本机证书。在解压目录内执行以下命令。若系统提示缺少 venv 或 openssl，在 Ubuntu 安装对应的 `python3-venv` 或 `openssl` 软件包。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -q
python nova2_teleop.py --demo
python nova2_teleop_calibrate.py --demo --sweep
```

## 3. 接入 Quest，预览，再启动实机

1. **终端 A**　让 Quest 与 Ubuntu 的 Wi-Fi 处在可互访的局域网。用 `ip -br -4 addr` 确认电脑无线网卡的 IPv4 地址。下面的 `10.10.1.130` 是原机示例，换成现场电脑无线地址。

   ```bash
   source .venv/bin/activate
   python quest_webxr_server.py --host 10.10.1.130
   ```

2. **Quest 浏览器**　打开终端 A 打印的「Quest 打开」完整 HTTPS 网址，保留本次的 `?k=…`，点击「进入透视 AR」。首次连接使用该电脑刚生成的自签名证书，可核对服务打印的证书指纹。拿起右手柄，确认终端 A 的帧计数持续增加。服务重启后重新复制网址。

3. **终端 B**　在同一解压目录执行下面的命令。出现输入提示后，粘贴终端 A 打印的「电脑监视器」完整网址（含 `/monitor?k=…`），按回车。仅测试头显和按键时使用 `preview`。

   ```bash
   source .venv/bin/activate
   read -r -p '粘贴本次电脑监视器完整网址，再按回车 > ' QUEST_MONITOR
   python nova2_teleop.py --mode preview --url "$QUEST_MONITOR"
   ```

4. **方向标定与只读预览**　在终端 B 按 Ctrl+C 结束上一步，保持头显在同一 AR 会话。运行第一条命令，依头显提示按住扳机，沿本工位机器人底座的 +Y 方向（固定底座出线方向）水平单向移动手柄约 25 cm，松开扳机。第二条命令从本台机器人读取实际反馈，并在电脑上计算目标关节角，供现场核对方向和映射。控制器地址默认为 `192.168.1.101`，可用 `--ip` 指定。

   ```bash
   python nova2_teleop_calibrate.py --sweep --save --url "$QUEST_MONITOR"
   python nova2_teleop.py --mode robot-preview --url "$QUEST_MONITOR"
   ```

5. **现场实机遥操**　结束只读预览。由现场操作员使能机械臂并确认处于空闲模式 5，释放其他客户端占用的 29999。核对启动提示中的工作区、工具号与实际安装，执行以下命令并按提示输入 `LIVE`。若追踪空间已重置，程序会提示重新水平扫动。出现「实机遥操就绪」后先松开右手按键，将摇杆回中。

   ```bash
   python nova2_teleop.py --mode live --url "$QUEST_MONITOR"
   ```

## 4. 右手柄操作和当前参数

| 手柄操作 | 实机响应 |
| --- | --- |
| 按住食指扳机，移动或转动手柄 | 从按下时的实测位姿开始跟随。三轴平移和普通转腕均为 1:1 |
| 先握住中指侧键，再按住扳机 | 锁定当前 TCP 的 XYZ，按 1:1 转腕。指尖随法兰转动 |
| 松开按键，摇杆左拨 / 右拨 | J1 正转 / 反转，满杆 8°/s，回中停止 |
| 松开按键，摇杆前推 / 后拉 | 沿基座 Z 轴升高 / 降低，满杆 15 mm/s |
| 扳机松开、摇杆回中，按住 A / B | PGC 逐步闭合 / 张开。每秒最多推进约 50% 标定行程，同时受每步上限约束。松键停止更新。控制器 `.100` 的夹爪标定范围为 `0–1000` |

夹爪点动速度设定为 30%，以 50 ms 为最短更新间隔，每次等上一步反馈确认后再推进，单步最多 15 个原始位置计数。松键后夹爪可能继续走完最后一小步。闭合时检测到夹持即停止推进。完成后请释放按键再继续遥操。

按住 A 或 B 到达已标定的工作端点后，该方向停止下发夹爪位置指令。松键、摇杆回中后可反向操作或继续机械臂跟随。如果当前控制器 IP 对应的行程标定缺失、无效，或初始位置超出标定范围，程序仅拦截本次夹爪请求。每只夹爪按实际安装独立确认工作行程。

### 确认夹爪工作张开端

退出遥操，确认机械臂停稳、夹爪空载。若这只夹爪的原始闭合基准已经在现场确认是 `0`，控制器 IP 为 `192.168.1.100`，可单独启动标定。

```bash
python nova2_teleop.py --ip 192.168.1.100 --calibrate-gripper-opening 0
```

一次最多增加 100 个原始计数，每次输入目标后再输入 `OPEN`，到位后检查夹指是否仍有工作余量。接近限制时用更小的增量。选定工作开口后输入 `SAVE` 并再次确认，保存按控制器 IP 匹配的标定。直接回车退出标定菜单。

`nova2_teleop_config.json` 保存原工位参数。当前普通跟随基础关节限速为 6°/s，定点转腕固定关节速度预算为 8°/s，默认改进 QP 按手速和剩余误差自适应提速，上限 30°/s（`qp_speed_deg_s`），每次按住扳机的最大目标平移为 180 mm。以 User 0、Tool 0 的法兰中心计算，水平半径 R 为 200～550 mm，高度 Z 为 150～550 mm。增益作用于目标，日志中的「实测」来自控制柜反馈。更换机器人、工具或工位时，按新安装核对坐标、工作区和夹爪端点；夹爪标定文件按控制器 IP 查找。

## 5. 对接代码

- `quest_webxr.html` 和 `quest_webxr_server.py` 负责 Quest 网页、配对和手柄数据转发。新电脑首次启动服务会生成自己的 TLS 证书、私钥和本次配对码。
- `nova2_teleop.py` 保留原命令行入口。手柄接收、滤波、规划及主循环位于 `core/`，机械臂反馈、命令提交和夹爪任务位于 `robot/`。停止时通过 29999 发送 `Stop()` 并从 30004 确认停稳。
- `nova2_teleop_calibrate.py` 和 `nova2_kinematics.py` 分别做方向标定和基于实际关节角的局部逆解。
- `nova2_feedback_v4.py`、`nova2_ros2_ws/nova2_v4_dashboard.py` 和 `TCP-IP-Python-V4/dobot_api.py` 提供反馈与命令传输。这里直接运行 Python，无需安装 ROS 2 或启动 RViz。
- `nova2_gripper.py` 与 `data/pgc_closed_reference_192.168.1.101.json` 提供 A/B 夹爪控制和当前端点。
- 为使交接包可独立运行，包内遥操入口直接保留原控制菜单中同一组六轴角度上限，离线测试从遥操入口读取它。运行参数仍来自随包配置。

## 低倍率试用、恢复和记录

当前仅提供一套待实机验证的低倍率配置。标定、预览和实机启动均默认读取 `nova2_teleop_config.json`。实机启动仍需核对当前追踪会话。局部逆解受限后请释放扳机、将摇杆回中，再重新按下取起点。

只读预览示例（在项目目录运行）：

```bash
python nova2_teleop.py --mode robot-preview --url "$QUEST_MONITOR" --log trial-preview.jsonl
```

实机运行可传同样的配置及日志选项，日志文件名每次需选新名字。每条控制记录包含 PC 单调时钟、追踪会话、手柄帧与位姿、动作及原因、目标 TCP、逆解、已发送的关节命令和本周期采样的实际反馈。预览没有实发命令。停止请求与确认单独记录；末行 dropped 表示写盘排队时丢弃的记录数。头显实机状态由电脑通过现有 WebSocket 返回，状态过期时提示检查电脑端。

### 手柄位姿滤波试验

当前工位配置启用 `adaptive_tracking`。平移与转腕各自从原始位姿估计速度，随速度连续调整一阶滤波时间常数（75～20 ms）。在 `current` 路径中，关节侧按最新目标滚动计算 60 ms 插值的下一步，每周期结合上一指令增量平滑换速，常规指令的加速度设定为 120°/s²。反向、到达目标、速度与反馈保护的限制优先。实测关节落后或靠近边界时收回提速余量。

`velocity_following` 使用滤波后的手柄平移速度前馈和 TCP 误差生成局部目标。局部速度预算最多 100 mm/s，90 ms 窗口内最多取 9 mm，实发指令仍逐周期受关节限速与反馈约束。平移和姿态分别选择局部目标后共同逆解。关节平滑加入 1200°/s³ 的常规 jerk 限制，反向、目标边界和反馈保护优先。日志包含局部逆解步长、回退次数和当周期限幅原因。

`current` 对照档的常规上限为 20°/s。添加 `--legacy-following` 可对照旧版的局部步长与关节平滑。控制器对照只适用于普通位姿跟随。

将配置中的 `adaptive_tracking` 设为 `false` 可切回固定关节限速及原始位姿。此时给预览或遥操命令加上 `--pose-filter` 可启用时间常数 50 ms 的一阶低通：位置指数平滑，姿态沿两次朝向间的最短旋转插值。只处理扳机跟随的位姿，原始追踪跳变检查在滤波之前。每次重新握持从当前样本开始。诊断记录中的 hand_pose 为原始输入，target_tcp 为实际用于求解的目标，pose_filter 标明本次设置。

```bash
python nova2_teleop.py --mode robot-preview --pose-filter --url "$QUEST_MONITOR" --log filtered-preview.jsonl
```

先在手柄固定、慢速单轴移动、停止和重新握持四种情况下比较预览目标的波动及延迟，再决定实机设置。测试基线命令可省略该开关，并使用不同日志名。

### 约束微分 IK 对照试验

在项目目录运行，使用本次 Quest 的电脑监视器网址：

```bash
.venv/bin/python nova2_teleop.py --mode robot-preview --ip 192.168.1.100 \
    --url "$QUEST_MONITOR" --tracking-controller qp --log "qp-preview-$(date +%Y%m%d-%H%M%S).jsonl"
```

预览只读控制柜反馈并计算候选关节位置。现场确认预览和停稳条件后，将 `--mode robot-preview` 改为 `--mode live`，使用新的日志名进行实机比较。用 `--tracking-controller current` 运行同样动作作为基线。工位配置默认选改进版 `qp`。普通跟随上限为 30°/s，定点转腕固定预算为 8°/s，可用 `--qp-speed 20` 或 `--qp-speed 25` 做同算法对照；`--tracking-controller qp-baseline` 使用原始 QP 和原工位 20°/s 上限。QP 使用现有 NumPy，每拍根据手柄速度和目标误差求解，分别约束各轴的反馈余量及其恢复速度，优先减小横向速度误差；加速度设定 120°/s²，jerk 用作平滑代价。定点转腕优先保持 XYZ，并复核预测漂移。求解或发送前检查失败后，松开扳机重新接管。J1 点动、升降和夹爪仍用各自的控制路径。

建议用同起点、同手速的单轴平移、停手等待到位、往返换向和定点转腕做 A/B。`analyze_teleop_log.py` 支持选定区间，报告关节步长变化、实测 TCP 速度波动和位置误差。沿直线及横向的速度指标只用于近似直线的匀速区间。QP 日志另外包含计算时间、指令速度、反馈余量、约束边界和拒绝原因。

## 离线分析遥操日志

使用已有的 `--log` 录下两次操作，滤波分别关闭和开启，使用相同的倍率和操作模式。每次按住扳机后先保持手柄静止，再缓慢沿一个轴移动，停住并继续握持，最后松开扳机、换手位并重新接管。

```bash
python analyze_teleop_log.py raw-preview.jsonl --list
python analyze_teleop_log.py raw-preview.jsonl --segment 1 --window 1 4 --out analysis
python analyze_teleop_log.py raw-preview.jsonl --segment 1 --window 1 4 \
  --compare filtered-preview.jsonl --compare-segment 1 --compare-window 1 4 --out analysis
```

窗口起止时间相对各段的接管时刻，单位为秒。把示例的 1～4 秒换成自己的静止时段。可省略 `--window` 查看整段轨迹。终端打印静止窗口的样本数、各轴峰峰值和标准差，以及相对窗口首帧的转角波动。输出目录中的 SVG 可用浏览器打开，CSV 保存窗口指标。双日志对比会输出两份报告，并在终端显示第二份减第一份的指标差值。对比时同时看原始手柄波动，避免把两次试验的输入差异当成滤波效果。

实机报告额外绘制实测 TCP、逆解角、下发角和实测关节角。旧日志若含已下发关节指令，可推断为实机模式。预览和模式未知的旧日志只评价手柄和目标。手柄位置以 Quest 追踪空间的轴表示，TCP 位置以机器人基座轴表示。重复手柄帧和重复反馈分别按帧序号和反馈时戳去重。日志时间为电脑记录时刻，同一行的反馈早于该周期发送的指令，轨迹图用于观察波动，不能直接推算指令响应延迟。

左右摇杆控制 J1 时，程序每 30 ms 检查输入。持续同向拨杆且输入仍有效时，同一 Quest 帧可以维持点动。速度按 30°/s² 渐变，每次最多积分一个周期。回中、方向变化或追踪失效仍触发停止。日志中的 stick_x、j1_requested_deg_s、j1_filtered_deg_s 和 servo_send_monotonic 分别记录横轴、请求速度、平滑速度及主机调用 ServoJ 的时间。

定点转腕统一使用固定增益和基础关节速度预算，保留定点约束和关节保护。旧命令中的 `--simple-wrist` 仍可使用，省略时行为相同。

## 通信异常、记录与回放

实机模式只允许一条未核对应答的 ServoJ。下一控制周期开始时若仍未收到应答，程序暂停提交新目标并进入停止流程。命令通道串行使用，Stop 需要等上一条应答核对完成。等待时间受原命令 500 ms 总期限约束。若连接已失效，Stop 可能无法送达，程序会报告异常并尝试从独立反馈通道确认停稳。请立即按现场规程确认设备状态。软件提示不能替代现场急停。夹爪任务结束并释放通道后，松开按键、摇杆回中才可重新接管。

同一追踪会话内，程序以最快到达的帧为基准估计额外链路延迟。额外延迟与电脑接收后的帧龄合计超过 200 ms 时拒绝跟随。该值受两端时钟漂移影响，无法测出固定单向延迟。服务端和客户端应一起更新。

传入 `--log` 生成的第二版 JSONL 记录包含头显与手柄快照、坐标映射和反馈，请留在本地。每行 `servo_send_monotonic` 表示本次发送，`ack_ms` 对应 `ack_for_send_monotonic` 指向的上一条命令。末行 `summary` 包含各指标最近一万条有效样本的 P50、P95、P99，以及全程最大值、超期次数和 QP 状态计数。旧日志仍可用原分析工具查看。

从项目根目录执行以下命令，用第二版日志比较规划输出。输出文件名请自行区分。

```bash
python -m tools.replay trial.jsonl --controller qp > replay-qp.jsonl
python -m tools.replay trial.jsonl --controller current --filter off > replay-ik.jsonl
python -m tools.replay trial.jsonl --delay-ms 60 --drop-every 10 > replay-link.jsonl
```

回放不连接设备，按记录的输入与反馈重新计算。纯预览日志只比较目标，带完整机械臂反馈的日志可计算候选关节角。每隔 N 拍丢帧模拟该拍缺少快照。结果不代表机械臂真实响应或闭环稳定性，夹爪动作不执行。现场验证前先完成离线测试、纯预览和只读预览。
