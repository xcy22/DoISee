import asyncio
import logging
from typing import Any

from client import ArmCommandError, ArmWebSocketClient


ARM_WS_URL = "ws://192.168.0.123:8765"


def build_safe_movej_target(state: dict[str, Any]) -> list[float]:
    """基于当前关节角构造一个小幅 movej 示例目标。"""
    current_angles = state.get("current_joint_angles")
    if not isinstance(current_angles, list) or len(current_angles) != 7:
        raise RuntimeError("未收到有效的 7 轴关节状态，无法构造 movej 示例目标")

    target = [float(value) for value in current_angles]
    target[0] += 1.0
    return target


def build_safe_movel_target(state: dict[str, Any]) -> list[float]:
    """基于当前末端位姿构造一个小幅 movel 示例目标。"""
    pose = state.get("pose")
    if not isinstance(pose, dict):
        raise RuntimeError("未收到有效的末端位姿，无法构造 movel 示例目标")

    required_keys = ("x", "y", "z", "rx", "ry", "rz")
    if any(pose.get(key) is None for key in required_keys):
        raise RuntimeError("末端位姿包含空值，无法构造 movel 示例目标")

    target = [float(pose[key]) for key in required_keys]
    target[0] += 1.0
    return target


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    async with ArmWebSocketClient(ARM_WS_URL, request_timeout=10.0) as client:
        state = await client.wait_state(timeout=5.0)
        print("已收到机械臂状态，开始发送示例命令")

        # 示例 1：movej，基于当前关节角让第 1 轴小幅移动 1 deg。
        # 正式联调前请确认该目标点处于机械臂安全工作空间内。
        movej_response = await client.movej(
            build_safe_movej_target(state),
            vel=10.0,
            acc=20.0,
        )
        print("movej 响应:", movej_response)

        await asyncio.sleep(120.0)

        latest_state = client.last_state or state

        # 示例 2：movel，基于当前末端位姿沿 x 方向小幅移动 1 mm。
        # 服务端要求 target 顺序为 [x, y, z, rx, ry, rz]。
        movel_response = await client.movel(
            build_safe_movel_target(latest_state),
            linear_vel=5.0,
            linear_acc=10.0,
            angular_vel=5.0,
            angular_acc=10.0,
        )
        print("movel 响应:", movel_response)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except ArmCommandError as exc:
        print(f"机械臂命令失败: code={exc.code}, ms={exc.message}")
        print("完整响应:", exc.response)
