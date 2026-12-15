"""通过 Nova 2 末端 RS485 控制 DH PGC-140-50，入口为控制菜单的 8。"""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.parse import quote


INIT, FORCE, POSITION, SPEED = 0x100, 0x101, 0x103, 0x104
INIT_STATE, GRIP_STATE, ACTUAL, DIRECTION = 0x200, 0x201, 0x202, 0x301
FAULT = 0x205  # DHGrip v2.1.4 uses this register for DHGripErrStatus.
GRIP_STATES = ("设备报运动中", "设备报到位", "设备状态码 2", "设备报物体掉落")
CALIBRATION_DIR = Path(__file__).resolve().parent / "data"
CALIBRATION_MAX_STEP_RAW = 100
WORKING_STROKE = 710 - 450  # 此台夹爪此前已标定的工作行程，单位为原始计数。
HOLD_TRAVEL_PER_S = 0.50
HOLD_UPDATE_S = 0.05
HOLD_MAX_LEAD_RAW = 15
HOLD_SPEED_PERCENT = 30
HOLD_STEP_TIMEOUT_S = 2.0


class GripperCalibrationError(ValueError):
    """A gripper request was rejected before any motion command."""


class GripperUninitialized(ValueError):
    """The device has no valid position reference."""


def working_limits(closed, stroke):
    if type(closed) is not int or type(stroke) is not int or not 0 <= closed < closed + stroke <= 1000:
        raise ValueError(f"闭合基准 {closed} 无法容纳已标定的 {stroke} 计数行程。")
    return closed, closed + stroke


def unreferenced_text(actual):
    return (f"夹爪尚未初始化（0），原始反馈 {actual}/1000，位置基准无效。"
            "请先核对齿条啮合及闭合止挡，再通过夹爪维护功能建立闭合基准。")


def opening_to_raw(opening, limits):
    """将抓取或菜单使用的千分比开度换算为设备位置目标。"""
    if not 0 <= opening <= 1000:
        raise ValueError("开度请输入 0～1000 的整数。")
    closed, opened = limits
    return closed + round(opening * (opened - closed) / 1000)


def opening_text(raw, limits):
    if limits is None:
        return f"原始反馈 {raw}/1000"
    closed, opened = limits
    if raw < closed:
        return f"原始反馈 {raw}/1000（低于全闭基准 {closed}）"
    if raw > opened:
        return f"原始反馈 {raw}/1000（高于全开基准 {opened}）"
    opening = round((raw - closed) * 1000 / (opened - closed))
    label = {closed: "，全闭基准", opened: "，全开基准"}.get(raw, "")
    return f"菜单开度 {opening}/1000（原始反馈 {raw}/1000{label}）"


@contextmanager
def tool_session(robot):
    slot = int(robot.command(29999, "ModbusCreate(127.0.0.1,60000,1,1)"))
    try:
        path = CALIBRATION_DIR / f"pgc_closed_reference_{quote(robot.ip, safe='')}.json"
        yield Gripper(robot, slot, path)
    finally:
        robot.command(29999, f"ModbusClose({slot})")


class Gripper:
    def __init__(self, robot, slot, calibration_path):
        self.robot = robot
        self.slot = slot
        self.path = calibration_path

    def limits(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            closed, opened = data["closed_raw"], data["open_raw"]
            if (data["reference"] == "closed" and type(closed) is int and 0 <= closed < 1000
                    and (opened is None or type(opened) is int and closed < opened <= 1000)):
                # An older pending file already has a physically confirmed closed endpoint.
                return working_limits(closed, WORKING_STROKE) if opened is None else (closed, opened)
        except FileNotFoundError:
            return None
        except (KeyError, TypeError, ValueError):
            pass
        raise ValueError(f"夹爪标定文件无效：{self.path}。请核对标定文件，必要时重新标定。")

    def save_reference(self, closed, stroke=WORKING_STROKE):
        closed, opened = working_limits(closed, stroke)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out = NamedTemporaryFile(dir=self.path.parent, delete=False, mode="w", encoding="utf-8")
        temp = Path(out.name)
        try:
            with out:
                json.dump(dict(reference="closed", closed_raw=closed, open_raw=opened), out)
                out.write("\n")
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)
        print(f"已保存工作范围：全闭 {closed}，全开 {opened}，行程 {stroke}。文件：{self.path}")

    def read(self, address):
        return int(self.robot.command(29999, f"GetHoldRegs({self.slot},{address},1,U16)"))

    def read_block(self, address, count):
        response = self.robot.command(29999, f"GetHoldRegs({self.slot},{address},{count},U16)")
        values = tuple(int(value) for value in response.split(","))
        if len(values) != count or any(not 0 <= value <= 65535 for value in values):
            raise ValueError(f"寄存器 0x{address:04X} 返回数据异常：{response!r}")
        return values

    def _set_register(self, address, value):
        self.robot.command(29999, f"SetHoldRegs({self.slot},{address},1,{{{value}}},U16)")

    def ready_arm(self):
        frame = self.robot.snapshot()
        if int(frame["robot_mode"]) not in (4, 5) or any(frame[field] for field in
                ("error_status", "drag_status", "running_status", "jog_status", "run_queued_cmd")):
            raise ValueError("请先确认机械臂已停止、退出拖拽且无报警。")

    def status(self):
        initialized, grip, actual = self.read_block(INIT_STATE, 3)
        # The controller can return an out-of-range position while actively homing.
        if initialized == 2 and grip == 0 and actual > 1000:
            return initialized, grip, None
        if initialized not in (0, 1, 2) or grip not in range(4) or not 0 <= actual <= 1000:
            raise ValueError(f"夹爪反馈超出预期范围：{initialized}, {grip}, {actual}")
        return initialized, grip, actual

    def show(self):
        init, grip, actual = self.status()
        if init == 0:
            print(unreferenced_text(actual))
            return
        if actual is None:
            print("夹爪正在寻位，位置反馈暂不可用。请等到停稳后再查看。")
            return
        try:
            limits = self.limits() if init == 1 and self.read(DIRECTION) == 1 else None
        except ValueError as exc:
            print(exc)
            limits = None
        position = opening_text(actual, limits)
        print(f"初始化状态 {init}（1 为完成），{GRIP_STATES[grip]}，{position}")

    def diagnose(self):
        """Compare control and feedback registers without changing device state."""
        print("数据来源：DOBOT Dashboard → 内部 60000 RS485 转发 → 从站 1。")
        feedback = self.read_block(INIT_STATE, 3)
        print(f"连续读取 0x0200～0x0202：{feedback}（初始化、夹持状态、位置反馈）")
        individual = tuple(self.read(addr) for addr in (INIT_STATE, GRIP_STATE, ACTUAL))
        print(f"逐项读取 0x0200～0x0202：{individual}")
        for address, label in (
            (INIT, "初始化过程（0 为空闲）"),
            (POSITION, "设备原始目标（0～1000）"),
            (FORCE, "力设定（%）"),
            (SPEED, "速度设定（%）"),
            (DIRECTION, "单向回零方向（0 张开，1 闭合）"),
            (0x0302, "从站 ID"),
            (0x0303, "波特率编码（0 为 115200）"),
            (0x0304, "停止位编码（0 为 1 位）"),
            (0x0305, "校验位编码（0 为无校验）"),
            (0x0402, "I/O 配置原始值（按当前夹爪版本核对模式）"),
        ):
            print(f"0x{address:04X}  {label} = {self.read(address)}")
        print(f"0x0205  夹爪故障码 = 0x{self.read(FAULT):04X}")
        print("位置反馈为内部寄存器数据，请与现场两指间距核对；设备报到位时仍需确认实际位置。")

    def idle_state(self, *, homing=False):
        self.ready_arm()
        state = self.status()
        init, grip, actual = state
        if init == 0 and not homing:
            raise GripperUninitialized(unreferenced_text(actual))
        if init == 2 or grip == 0 or self.read(INIT) != 0:
            raise ValueError("夹爪正在初始化或运动，请等到停稳。")
        fault = self.read(FAULT)
        if fault:
            raise ValueError(f"夹爪故障码 0x{fault:04X}，请先核对故障原因。")
        if not homing and self.read(DIRECTION) != 1:
            raise ValueError("当前为张开方向基准，请先通过夹爪维护功能建立闭合基准。")
        return state

    def home_closed(self, confirm):
        before = self.idle_state(homing=True)
        if self.read(0x0402) != 0:
            raise ValueError("当前 I/O 模式读数不为 0，请核对 RS485 控制模式。")
        try:
            previous = self.limits()
        except ValueError:
            previous = None
        stroke = previous[1] - previous[0] if previous else WORKING_STROKE
        if before == (1, 1, 0) and self.read(DIRECTION) == 1:
            if confirm("设备已初始化且停在原始零点。目视确认空载完全闭合、齿条啮合，记录此闭合基准"):
                if self.idle_state() != before or self.read(0x0402) != 0:
                    raise ValueError("核对期间状态变化，未记录闭合点。")
                self.save_reference(0, stroke)
            return
        if not confirm("即将向闭合止挡单向寻位。确认夹爪空载、闭合端止挡及齿条啮合正常，手和工具已离开"):
            return
        if self.idle_state(homing=True) != before:
            raise ValueError("确认期间夹爪状态已变化，请重新核对。")
        # A reset or a lost acknowledgement invalidates the old working coordinates.
        self.path.unlink(missing_ok=True)
        if self.read(DIRECTION) != 1:
            self._set_register(DIRECTION, 1)
        if self.idle_state(homing=True) != before or self.read(0x0402) != 0 or self.read(DIRECTION) != 1:
            raise ValueError("夹爪状态或闭合方向读回不符，未发送回零。")
        self._set_register(INIT, 1)
        deadline = time.monotonic() + 10
        seen_start = before[0] == 0
        last = None
        reported_missing_position = False
        while time.monotonic() < deadline:
            init, grip, actual = self.status()
            process = self.read(INIT)
            if self.read(FAULT) or self.read(DIRECTION) != 1:
                raise ValueError("寻位反馈异常，请现场核实。")
            if actual is None and not reported_missing_position:
                print("夹爪正在寻位，等待有效的闭合位置。", flush=True)
                reported_missing_position = True
            if process or init != 1 or grip == 0 or actual != before[2]:
                seen_start = True
            settled = init == 1 and process == 0 and grip in (1, 2) and actual is not None
            if seen_start and settled and actual == last:
                break
            last = actual if settled else None
            time.sleep(0.1)
        else:
            raise ValueError("已发送一次闭合寻位，未确认完整周期。请选 6 读诊断，勿连续触发。")
        working_limits(actual, stroke)
        print(f"闭合寻位完成，位置寄存器 {actual}/1000。")
        if not confirm("请目视确认两指已到预期的空载闭合位置，齿条保持啮合，将此读数作为工作全闭"):
            return
        if self.idle_state() != (1, grip, actual):
            raise ValueError("核对期间反馈变化，未记录闭合点。")
        self.save_reference(actual, stroke)

    def move_while_held(self, *, opening, still_active):
        steps = self.hold_steps(opening=opening, still_active=still_active)
        while True:
            try:
                next(steps)
            except StopIteration as finished:
                return finished.value
            time.sleep(HOLD_UPDATE_S)

    def hold_steps(self, *, opening, still_active):
        """Advance one nearby target at a time while the selected button stays held."""
        try:
            limits = self.limits()
        except ValueError as exc:
            raise GripperCalibrationError(str(exc)) from exc
        if limits is None:
            raise GripperCalibrationError(f"缺少夹爪行程标定文件：{self.path}。")
        try:
            state = self.idle_state()
        except GripperUninitialized as exc:
            raise GripperCalibrationError(str(exc)) from exc
        closed, opened = limits
        if not closed <= state[2] <= opened:
            raise GripperCalibrationError(f"夹爪原始位置 {state[2]} 超出工作范围 {closed}–{opened}。")
        endpoint = opened if opening else closed
        at_limit = f"夹爪已到工作{'张开' if opening else '闭合'}端（目标原始位置 {endpoint}）。"
        released = "夹爪点动已停止。"
        if state[2] == endpoint:
            return at_limit
        if not opening and state[1] == 2:
            return f"夹爪检测到夹持，停止继续闭合。开始前夹持状态已为 2，实际位置 {state[2]}。"
        if not still_active():
            return released
        self._set_register(FORCE, 20)
        self._set_register(SPEED, HOLD_SPEED_PERCENT)
        if self.read(FORCE) != 20 or self.read(SPEED) != HOLD_SPEED_PERCENT:
            raise ValueError("夹爪力或速度设定未获确认。")
        if self.idle_state() != state or self.limits() != limits:
            raise ValueError("设置期间夹爪状态或标定已变化。")

        direction = 1 if opening else -1
        increment = (opened - closed) * HOLD_TRAVEL_PER_S * HOLD_UPDATE_S
        remainder = 0.
        pending = None
        previous_grip = state[1]
        next_update = time.monotonic()
        held = True
        while True:
            held = held and still_active()
            if not held and pending is None:
                return released
            self.ready_arm()
            init, grip, actual = self.status()
            if init != 1 or not closed <= actual <= opened or self.read(FAULT):
                raise ValueError("夹爪反馈、初始化状态或故障状态异常。")
            if not opening and grip == 2:
                return f"夹爪检测到夹持，停止继续闭合。夹持状态 2，实际位置 {actual}。"
            if grip == 3 and previous_grip != 3 and not opening:
                raise ValueError("夹爪报告物体掉落。")
            previous_grip = grip
            now = time.monotonic()
            if pending is not None:
                if (grip == 1 or opening and grip in (2, 3)) and abs(actual - pending) <= 2:
                    if pending == endpoint:
                        return at_limit
                    pending = None
                elif now >= step_deadline:
                    raise ValueError(f"未能在限时内确认夹爪步进完成。"
                                     f"目标 {pending}，实际 {actual}，夹持状态 {grip}。")
                else:
                    yield "waiting_feedback"
                    continue
            if actual == endpoint:
                return at_limit
            if not held:
                return released
            if grip == 0:
                raise ValueError("夹爪在未下发步进时报告运动中。")
            if now >= next_update:
                next_update = now + HOLD_UPDATE_S
                remainder += increment
                step = int(remainder)
                remainder -= step
                if step == 0:
                    yield "waiting_update"
                    continue
                advance = min(step, HOLD_MAX_LEAD_RAW, abs(endpoint - actual))
                target = actual + direction * advance
                if not still_active():
                    return released
                self._set_register(POSITION, target)
                if self.read(POSITION) != target:
                    raise ValueError("夹爪步进目标未获确认。")
                pending = target
                step_deadline = time.monotonic() + HOLD_STEP_TIMEOUT_S
            yield "waiting_feedback" if pending is not None else "waiting_update"

    def calibrate_opening(self, closed):
        working_limits(closed, 1)
        print(f"闭合基准使用现场已确认的原始位置 {closed}。")

        def confirm(message):
            print(message, flush=True)
            return input("确认后输入 OPEN，其他输入取消此次试开 > ").strip() == "OPEN"

        while True:
            state = self.idle_state()
            _, grip, actual = state
            if grip != 1 or self.read(0x0402) != 0 or actual < closed:
                raise ValueError("夹爪需空载到位、处于 RS485 模式，且当前位置不得低于闭合基准。")
            upper = min(actual + CALIBRATION_MAX_STEP_RAW, 1000)
            print(f"当前原始位置 {actual}/1000。请从现场确认夹指开口和余量。", flush=True)
            step = f"输入下一目标 {actual + 1}–{upper}，" if upper > actual else "已到指令量程上限。"
            choice = input(step + "输入 SAVE 保存当前开口，直接回车退出 > ").strip()
            if not choice:
                return
            if choice == "SAVE":
                working_limits(closed, actual - closed)
                answer = input("确认此位置的实际开口、齿条啮合和工作净空均已核实，输入 SAVE 写入标定 > ")
                if answer.strip() != "SAVE":
                    continue
                if self.idle_state() != state or self.read(0x0402) != 0:
                    raise ValueError("确认期间夹爪状态已变化，未保存标定。")
                self.save_reference(closed, actual - closed)
                return
            if not choice.isascii() or not choice.isdecimal() or len(choice) > 4 or not actual < int(choice) <= upper:
                print(f"目标须高于当前位置，且每次最多增加 {CALIBRATION_MAX_STEP_RAW} 个原始计数。", flush=True)
                continue
            self.move(1000, confirm, calibration_limits=(closed, int(choice)))

    def move(self, target, confirm, *, calibration_limits=None):
        try:
            state = self.idle_state()
            limits = self.limits() if calibration_limits is None else calibration_limits
            if limits is None:
                print("尚无闭合基准。请先通过夹爪维护功能确认闭合端。")
                return
        except ValueError as exc:
            print(exc)
            return
        raw = opening_to_raw(target, limits)
        if not (limits[0] <= raw <= limits[1] and limits[0] <= state[2] <= limits[1]):
            raise ValueError(f"{opening_text(state[2], limits)}。目标或实际反馈超出工作范围。")
        if calibration_limits is not None and (state[1] != 1 or self.read(0x0402) != 0
                                               or not 0 < raw - state[2] <= CALIBRATION_MAX_STEP_RAW):
            raise ValueError("夹爪状态或试开增量超限，请重新核对当前位置。")
        if target == 0 and state[1] == 2:
            print(f"夹爪已夹持物体，{opening_text(state[2], limits)}。", flush=True)
            return
        target_text = f"菜单目标 {target}/1000（原始目标 {raw}）"
        if state[2] == raw and (state[1] == 1 or (state[1] == 2 and raw == limits[0])):
            print(f"{opening_text(raw, limits)}，寄存器已在指定开度。")
            return
        if not confirm(f"当前{opening_text(state[2], limits)}，{target_text}，力设定 20%，速度设定 10%。"
                       "确认齿条保持啮合、此次行程留有余量且夹指区无人"):
            return
        if self.idle_state() != state:
            raise ValueError("确认期间夹爪状态已变化。")
        self._set_register(FORCE, 20)
        self._set_register(SPEED, 10)
        if self.read(FORCE) != 20 or self.read(SPEED) != 10:
            raise ValueError("力或速度设定未获确认，未发送位置目标。")
        if (self.idle_state() != state or (calibration_limits is None and self.limits() != limits)
                or (calibration_limits is not None and self.read(0x0402) != 0)):
            raise ValueError("设置期间状态或标定已变化，未发送位置目标。")
        self._set_register(POSITION, raw)
        if self.read(POSITION) != raw:
            raise ValueError("目标开度未获确认，请查看状态。")
        start = time.monotonic()
        previous = None
        previous_grip = state[1]
        while time.monotonic() - start < 15:
            if calibration_limits is not None:
                self.ready_arm()
                if self.read(FAULT):
                    raise ValueError("夹爪试开期间出现故障，请现场核对。")
            init, grip, actual = self.status()
            if init != 1:
                raise ValueError("初始化状态已变化，请重新核对基准。")
            if (grip, actual) != previous:
                print(f"{time.monotonic() - start:.1f} s  {target_text}，"
                      f"{opening_text(actual, limits)}，{GRIP_STATES[grip]}。", flush=True)
                previous = (grip, actual)
            if grip == 2 and actual == raw == limits[0]:
                print("反馈已到全闭基准。")
                return
            if grip == 1 and limits[0] <= actual <= limits[1] and abs(actual - raw) <= 2:
                return
            if target == 0 and grip == 2 and previous_grip != 2 and limits[0] <= actual <= limits[1]:
                print(f"夹爪已检测到物体，{opening_text(actual, limits)}。", flush=True)
                return
            if grip in (2, 3) and grip != previous_grip:
                raise ValueError("夹持状态变化，本次未确认到位。")
            previous_grip = grip
            time.sleep(0.15)
        raise ValueError(f"未能确认到位，{target_text}，请先核对实际开度。")


def gripper_menu(robot, confirm):
    with tool_session(robot) as gripper:
        try:
            gripper.show()
        except ValueError as exc:
            print(f"{exc}。可选 6 查看原始寄存器。")
        while True:
            choice = input("夹爪  1 状态  2 建立闭合基准  3 工作全开  4 工作全闭  "
                           "5 指定菜单开度  6 只读诊断  0 返回 > ").strip()
            try:
                if choice == "0":
                    return
                if choice == "1":
                    gripper.show()
                elif choice == "2":
                    gripper.home_closed(confirm)
                elif choice == "6":
                    gripper.diagnose()
                elif choice in ("3", "4", "5"):
                    if choice == "5":
                        target = int(input("菜单开度（0 = 工作全闭，1000 = 工作全开） > "))
                    else:
                        target = 0 if choice == "4" else 1000
                    gripper.move(target, confirm)
                else:
                    print("请输入夹爪菜单上的数字。")
            except ValueError as exc:
                print(exc)
