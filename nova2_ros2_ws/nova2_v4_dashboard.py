"""V4 SDK command transport for the operator-started MoveIt driver.

No connection is opened at import. A read-only RobotMode query confirms the
session before finite joint-servo commands. The vendor transport's
automatic reconnect/replay is intentionally not used.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import socket
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'TCP-IP-Python-V4'))
from dobot_api import DobotApiDashboard


class DashboardRejected(RuntimeError):
    pass


class Dashboard(DobotApiDashboard):
    stop_reply_timeout_s = .5

    def __init__(self, ip, connect=socket.create_connection):
        self._socket = None
        self._lock = threading.Lock()
        self._reader = self._ack = None
        self.last_ack_ms = None
        self._socket = connect((ip, 29999), timeout=1.5)

    @property
    def connected(self):
        return self._socket is not None

    def require_idle(self):
        # TCP connect succeeds even when this controller then sends a busy banner.
        # Probe the very socket that will carry ServoJ before accepting a goal.
        reply = self.RobotMode()
        mode = int(reply.split('{', 1)[1].split('}', 1)[0])
        if mode != 5:
            raise ValueError(f'Dashboard 报告模式 {mode}，轨迹需要已使能、空闲（5）')

    def enable_async_ack(self):
        """Only ServoJ uses background reads. No motion writes are queued."""
        if self._reader is None:
            self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="servo-ack")

    @property
    def pending(self):
        return self._ack is not None and not self._ack.done()

    def finish_ack(self):
        with self._lock:
            if self._ack is not None:
                try:
                    self._ack.result()
                finally:
                    self._ack = None
                return self.last_ack_ms
        return None

    def close(self):
        self._disconnect()
        if self._reader is not None:
            self._reader.shutdown(wait=True)
            self._reader = None

    def _disconnect(self):
        sock, self._socket = self._socket, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def allows_command(self, command):
        return command.startswith('ServoJ(') or command in ('RobotMode()', 'Stop()')

    def sendRecvMsg(self, command):
        # Prevent accidentally invoking enable, reset, raw I/O, or alarm-clear
        # methods inherited from the general-purpose vendor SDK.
        if not self.allows_command(command):
            raise ValueError('Unsupported trajectory transport command')
        with self._lock:
            if self._ack is not None:
                raise RuntimeError("上一条 ServoJ 应答尚未核对，禁止发送下一条命令。")
            if self._socket is None:
                raise ConnectionError('Dashboard session unavailable; no command replay')
            sock = self._socket
            started = time.monotonic()
            timeout = .5
            name = command.split('(', 1)[0]
            try:
                sock.settimeout(.03 if self._reader and name == "ServoJ" else timeout)
                sock.sendall(command.encode('ascii'))
            except TimeoutError as exc:
                self._disconnect()
                raise TimeoutError(f'Dashboard 29999 {name}() 发送超时') from exc
            except (OSError, UnicodeError):
                self._disconnect()
                raise
            if self._reader is not None and name == "ServoJ":
                self._ack = self._reader.submit(self._read_reply, sock, command, started)
                return self._ack
            return self._read_reply(sock, command, started)

    def _read_reply(self, sock, command, started):
        name = command.split('(', 1)[0]
        deadline = started + (self.stop_reply_timeout_s if command == "Stop()" else .5)
        data = bytearray()
        try:
            while b';' not in data:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Dashboard reply deadline exceeded')
                sock.settimeout(remaining)
                chunk = sock.recv(4096)
                if not chunk or len(data)+len(chunk)>8192:
                    raise ConnectionError('Dashboard response interrupted or oversized')
                data.extend(chunk)
                if b'port has been occupied' in data.lower():
                    raise ConnectionError('Dashboard 29999 已被其他客户端占用，请先释放连接，再重新提交轨迹')
            reply = data.decode('ascii').strip()
            compact = re.sub(r'\s+', '',reply)
            match = re.fullmatch(r'(-?\d+),\{([^{}]*)\},(.*);',compact)
            if not match or match[3].lower() != re.sub(r'\s+', '',command).lower():
                raise ConnectionError('Dashboard response did not match the requested command')
        except TimeoutError as exc:
            self._disconnect()
            raise TimeoutError(f'Dashboard 29999 {name}() 等待应答超时（{time.monotonic()-started:.2f} 秒）') from exc
        except (OSError, UnicodeError):
            # A missing response may mean that the command executed. Do not
            # retry it, and do not permit further commands on this session.
            self._disconnect()
            raise
        if int(match[1]) != 0:
            raise DashboardRejected(f'Controller rejected command: {match[1]}')
        self.last_ack_ms = (time.monotonic() - started) * 1000.
        return reply
