import asyncio
import json
import logging
import random
from collections.abc import Awaitable, Callable, Sequence
from itertools import count
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed


DEFAULT_ARM_WS_URL = "ws://192.168.1.110:8765"
DEFAULT_WEBSOCKET_MAX_SIZE_BYTES = 32 * 1024 * 1024

StateCallback = Callable[[dict[str, Any]], None | Awaitable[None]]


class ArmWebSocketError(Exception):
    """机械臂 WebSocket 客户端基础异常。"""


class ArmCommandError(ArmWebSocketError):
    """服务端返回非 0 业务状态码时抛出。"""

    def __init__(self, code: int, message: str, response: dict[str, Any]) -> None:
        super().__init__(f"arm command failed: code={code}, message={message}")
        self.code = code
        self.message = message
        self.response = response


class ArmWebSocketClient:
    """适配 arm 工程 WebSocket 协议的异步客户端。"""

    def __init__(
        self,
        server_url: str = DEFAULT_ARM_WS_URL,
        *,
        request_timeout: float = 10.0,
        ping_interval: float = 20.0,
        ping_timeout: float = 20.0,
        max_size_bytes: int = DEFAULT_WEBSOCKET_MAX_SIZE_BYTES,
        auto_reconnect: bool = True,
        reconnect_interval: float = 1.0,
        max_reconnect_interval: float = 20.0,
        max_reconnect_attempts: int = 20,
        on_state: StateCallback | None = None,
    ) -> None:
        self.server_url = server_url
        self.request_timeout = request_timeout
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout
        self.max_size_bytes = max_size_bytes
        self.auto_reconnect = auto_reconnect
        self.reconnect_interval = reconnect_interval
        self.max_reconnect_interval = max_reconnect_interval
        self.max_reconnect_attempts = max_reconnect_attempts
        self.on_state = on_state

        self.logger = logging.getLogger(__name__)
        self.websocket: Any | None = None
        self.is_connected = False
        self.is_closing = False
        self.reconnect_count = 0
        self.last_state: dict[str, Any] | None = None

        self._receiver_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._connect_lock = asyncio.Lock()
        self._send_lock = asyncio.Lock()
        self._pending_responses: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._msg_id_counter = count(1)
        self._state_event = asyncio.Event()

    async def __aenter__(self) -> "ArmWebSocketClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        """连接机械臂 WebSocket 服务。"""
        self.is_closing = False
        async with self._connect_lock:
            if self.is_connected:
                return
            await self._connect_once()

    async def _connect_once(self) -> None:
        self.logger.info("连接机械臂 WebSocket: %s", self.server_url)
        self.websocket = await websockets.connect(
            self.server_url,
            ping_interval=self.ping_interval,
            ping_timeout=self.ping_timeout,
            max_size=self.max_size_bytes,
        )
        self.is_connected = True
        self.reconnect_count = 0
        self._receiver_task = asyncio.create_task(self._receiver_loop())

    async def close(self) -> None:
        """关闭连接并取消未完成请求。"""
        self.is_closing = True
        self.is_connected = False

        if self._reconnect_task is not None:
            self._reconnect_task.cancel()
            try:
                await self._reconnect_task
            except asyncio.CancelledError:
                pass
            self._reconnect_task = None

        if self._receiver_task is not None:
            self._receiver_task.cancel()
            try:
                await self._receiver_task
            except asyncio.CancelledError:
                pass
            self._receiver_task = None

        if self.websocket is not None:
            await self.websocket.close()
            self.websocket = None

        self._fail_pending(ArmWebSocketError("WebSocket 连接已关闭"))

    async def movej(
        self,
        target: Sequence[float],
        *,
        vel: float,
        acc: float,
    ) -> dict[str, Any]:
        """发送 movej 关节空间运动命令。"""
        target_values = self._validate_target(target, expected_len=7, field_name="target")
        return await self._request(
            "movej",
            {
                "target": target_values,
                "vel": self._validate_positive_number(vel, "vel"),
                "acc": self._validate_positive_number(acc, "acc"),
            },
        )

    async def movejs(
        self,
        targets: Sequence[Sequence[float]],
        *,
        dt: int,
    ) -> dict[str, Any]:
        """发送 movejs 多点关节轨迹命令（离线计算）。"""
        target_values = self._validate_targets(targets, expected_len=7, field_name="targets")
        return await self._request(
            "movejs",
            {
                "targets": target_values,
                "dt": self._validate_positive_int(dt, "dt"),
            },
        )

    async def move(
        self,
        targets: Sequence[float],
        *,
        max_speed: float,
    ) -> dict[str, Any]:
        """发送视觉跟随用实时关节目标命令。"""
        target_values = self._validate_target(targets, expected_len=7, field_name="targets")
        return await self._request(
            "move",
            {
                "targets": target_values,
                "max_speed": self._validate_positive_number(max_speed, "max_speed"),
            },
        )

    async def movel(
        self,
        target: Sequence[float],
        *,
        linear_vel: float,
        linear_acc: float,
        angular_vel: float,
        angular_acc: float,
    ) -> dict[str, Any]:
        """发送 movel 笛卡尔直线运动命令。"""
        target_values = self._validate_target(target, expected_len=6, field_name="target")
        return await self._request(
            "movel",
            {
                "target": target_values,
                "linear_vel": self._validate_positive_number(linear_vel, "linear_vel"),
                "linear_acc": self._validate_positive_number(linear_acc, "linear_acc"),
                "angular_vel": self._validate_positive_number(angular_vel, "angular_vel"),
                "angular_acc": self._validate_positive_number(angular_acc, "angular_acc"),
            },
        )

    async def stop_motion(self) -> dict[str, Any]:
        return await self._request("stop_motion", {})

    async def gripper_move(self, target_angle: float) -> dict[str, Any]:
        """发送夹爪舵机目标角度命令。"""
        return await self._request(
            "gripper_move",
            {
                "target_angle": self._validate_number(target_angle, "target_angle"),
            },
        )

    async def wait_state(self, timeout: float | None = None) -> dict[str, Any]:
        """等待并返回最近一帧状态推送。"""
        if self.last_state is not None:
            return self.last_state

        try:
            await asyncio.wait_for(self._state_event.wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise TimeoutError("等待机械臂状态推送超时") from exc

        assert self.last_state is not None
        return self.last_state

    async def _request(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected or self.websocket is None:
            if not self.auto_reconnect:
                raise ArmWebSocketError("WebSocket 未连接")
            await self._ensure_connected()

        msg_id = next(self._msg_id_counter)
        loop = asyncio.get_running_loop()
        response_future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_responses[msg_id] = response_future

        payload = {
            "type": "req",
            "msg_id": msg_id,
            "cmd": cmd,
            "params": params,
        }

        try:
            message = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            async with self._send_lock:
                if not self.is_connected or self.websocket is None:
                    raise ArmWebSocketError("WebSocket 未连接")
                await self.websocket.send(message)
            response = await asyncio.wait_for(response_future, timeout=self.request_timeout)
        except Exception:
            self._pending_responses.pop(msg_id, None)
            raise

        code = int(response.get("code", -1))
        if code != 0:
            raise ArmCommandError(code, str(response.get("ms", "")), response)
        return response

    async def _receiver_loop(self) -> None:
        try:
            assert self.websocket is not None
            async for raw_message in self.websocket:
                await self._handle_message(raw_message)
        except asyncio.CancelledError:
            raise
        except ConnectionClosed as exc:
            self.logger.info("机械臂 WebSocket 已断开: %s", exc)
            self._fail_pending(ArmWebSocketError("WebSocket 连接已断开"))
        except Exception as exc:
            self.logger.exception("机械臂 WebSocket 接收循环异常: %s", exc)
            self._fail_pending(ArmWebSocketError(str(exc)))
        finally:
            self.is_connected = False
            self.websocket = None
            if not self.is_closing and self.auto_reconnect:
                self._schedule_reconnect()

    def _schedule_reconnect(self) -> None:
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        self._reconnect_task = asyncio.create_task(self._reconnect_loop())

    async def _ensure_connected(self) -> None:
        if self.is_connected and self.websocket is not None:
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            await self._reconnect_task
            if self.is_connected and self.websocket is not None:
                return
        await self._reconnect_loop()
        if not self.is_connected or self.websocket is None:
            raise ArmWebSocketError("WebSocket 重连失败")

    async def _reconnect_loop(self) -> None:
        max_delay = max(0.1, min(20.0, float(self.max_reconnect_interval)))
        base_delay = min(max_delay, max(0.1, float(self.reconnect_interval)))
        attempts = max(0, int(self.max_reconnect_attempts))

        while not self.is_closing and not self.is_connected:
            if attempts > 0 and self.reconnect_count >= attempts:
                self.logger.error("达到最大重连次数，停止重连")
                return

            backoff = min(max_delay, base_delay * (2 ** min(self.reconnect_count, 6)))
            jitter = backoff * random.uniform(0.1, 0.2)
            delay = min(max_delay, backoff + jitter)
            self.logger.info("%.1fs 后尝试重连 (第 %s 次)...", delay, self.reconnect_count + 1)
            try:
                await asyncio.sleep(delay)
                async with self._connect_lock:
                    if self.is_connected or self.is_closing:
                        return
                    self.reconnect_count += 1
                    await self._connect_once()
                self.logger.info("WebSocket 重连成功")
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.warning("WebSocket 重连失败: %s", exc)

    async def _handle_message(self, raw_message: Any) -> None:
        if not isinstance(raw_message, str):
            self.logger.warning("忽略非文本 WebSocket 消息")
            return

        try:
            message = json.loads(raw_message)
        except json.JSONDecodeError:
            self.logger.warning("忽略非法 JSON 消息: %s", raw_message)
            return

        if not isinstance(message, dict):
            self.logger.warning("忽略非对象 JSON 消息: %s", raw_message)
            return

        message_type = message.get("type")
        if message_type == "rsp":
            self._handle_response(message)
        elif message_type == "state":
            await self._handle_state(message)
        else:
            self.logger.debug("忽略未知消息类型: %s", message_type)

    def _handle_response(self, response: dict[str, Any]) -> None:
        try:
            msg_id = int(response.get("msg_id", 0))
        except (TypeError, ValueError):
            self.logger.warning("忽略缺少有效 msg_id 的响应: %s", response)
            return

        future = self._pending_responses.pop(msg_id, None)
        if future is None or future.done():
            self.logger.debug("忽略未匹配请求的响应: %s", response)
            return
        future.set_result(response)

    async def _handle_state(self, state: dict[str, Any]) -> None:
        self.last_state = state
        self._state_event.set()

        if self.on_state is None:
            return

        result = self.on_state(state)
        if asyncio.iscoroutine(result):
            await result

    def _fail_pending(self, exc: Exception) -> None:
        for future in self._pending_responses.values():
            if not future.done():
                future.set_exception(exc)
        self._pending_responses.clear()

    @staticmethod
    def _validate_target(
        target: Sequence[float],
        *,
        expected_len: int,
        field_name: str,
    ) -> list[float]:
        if len(target) != expected_len:
            raise ValueError(f"{field_name} 必须包含 {expected_len} 个数字")
        return [
            ArmWebSocketClient._validate_number(value, f"{field_name}[{index}]")
            for index, value in enumerate(target)
        ]

    @staticmethod
    def _validate_targets(
        targets: Sequence[Sequence[float]],
        *,
        expected_len: int,
        field_name: str,
    ) -> list[list[float]]:
        if len(targets) == 0:
            raise ValueError(f"{field_name} 不能为空")
        return [
            ArmWebSocketClient._validate_target(target, expected_len=expected_len, field_name=f"{field_name}[{index}]")
            for index, target in enumerate(targets)
        ]

    @staticmethod
    def _validate_positive_int(value: int, field_name: str) -> int:
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError(f"{field_name} 必须是整数")
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} 必须是整数") from exc
        if parsed <= 0:
            raise ValueError(f"{field_name} 必须大于 0")
        return parsed

    @staticmethod
    def _validate_positive_number(value: float, field_name: str) -> float:
        parsed = ArmWebSocketClient._validate_number(value, field_name)
        if parsed <= 0:
            raise ValueError(f"{field_name} 必须大于 0")
        return parsed

    @staticmethod
    def _validate_number(value: float, field_name: str) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} 必须是数字") from exc
        if parsed != parsed or parsed in (float("inf"), float("-inf")):
            raise ValueError(f"{field_name} 必须是有限数字")
        return parsed


WebSocketClient = ArmWebSocketClient
