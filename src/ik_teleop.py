from __future__ import annotations

import argparse
import asyncio
import json
import logging
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.ik_v2 import SevenDOFArmIK
from src.config import AppConfig


if TYPE_CHECKING:
    from src.client import ArmWebSocketClient
    from src.pose_calculator import PoseCalculator


DEFAULT_ARM_WS_URL = "ws://192.168.1.110:8765"
REAL_ARM_DEFAULT_JOINT_INDICES = (0, 1, 2, 3, 5, 6, 7)


def euler_zyx_to_rotation_matrix(euler_angles: Sequence[float]) -> np.ndarray:
    roll, pitch, yaw = np.array(euler_angles, dtype=float)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cr, -sr],
        [0.0, sr, cr],
    ])
    ry = np.array([
        [cp, 0.0, sp],
        [0.0, 1.0, 0.0],
        [-sp, 0.0, cp],
    ])
    rz = np.array([
        [cy, -sy, 0.0],
        [sy, cy, 0.0],
        [0.0, 0.0, 1.0],
    ])
    return rz.dot(ry).dot(rx)


def camera_point_to_robot_mm(point_m: Sequence[float], scale: float, offset_mm: Sequence[float]) -> np.ndarray:
    point = np.array(point_m, dtype=float)
    mapped_m = np.array([point[2], -point[0], -point[1]], dtype=float)
    return mapped_m * float(scale) * 1000.0 + np.array(offset_mm, dtype=float)


def build_target_transform(position_mm: Sequence[float], euler_angles: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[0:3, 0:3] = euler_zyx_to_rotation_matrix(euler_angles)
    T[0:3, 3] = np.array(position_mm, dtype=float)
    return T


def calculate_arm_angle_from_points(
    shoulder_mm: Sequence[float],
    elbow_mm: Sequence[float],
    wrist_mm: Sequence[float],
) -> float:
    p_s = np.array(shoulder_mm, dtype=float)
    p_e = np.array(elbow_mm, dtype=float)
    p_w = np.array(wrist_mm, dtype=float)

    w = p_w - p_s
    w_norm = np.linalg.norm(w)
    if w_norm < 1e-9:
        raise ValueError("shoulder and wrist points overlap")
    w_dir = w / w_norm

    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(w_dir, ref)) > 0.99:
        ref = np.array([1.0, 0.0, 0.0])

    n0 = np.cross(ref, w_dir)
    n0_norm = np.linalg.norm(n0)
    if n0_norm < 1e-9:
        raise ValueError("failed to build arm-angle reference")
    n0 = n0 / n0_norm
    v0 = np.cross(w_dir, n0)

    n_plane = np.cross(p_e - p_s, p_w - p_e)
    n_norm = np.linalg.norm(n_plane)
    if n_norm < 1e-9:
        raise ValueError("shoulder, elbow and wrist are nearly collinear")
    n_plane = n_plane / n_norm

    return float(np.arctan2(np.dot(n_plane, v0), np.dot(n_plane, n0)))


def parse_joint_indices(text: str) -> tuple[int, ...]:
    indices = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if len(indices) != 7:
        raise argparse.ArgumentTypeError("real joint index mapping must contain 7 indices")
    if any(index < 0 or index > 7 for index in indices):
        raise argparse.ArgumentTypeError("joint indices must be in [0, 7]")
    return indices


def parse_offset_mm(values: Sequence[float] | None, default: Sequence[float]) -> np.ndarray:
    if values is None:
        return np.array(default, dtype=float)
    offset = np.array(values, dtype=float)
    if offset.shape != (3,):
        raise ValueError("--target-offset-mm must contain exactly 3 values")
    return offset


@dataclass
class TeleopTarget:
    transform: np.ndarray
    arm_angle: float
    wrist_position_mm: np.ndarray


class PoseToIKAdapter:
    def __init__(self, cfg: AppConfig, offset_mm: Sequence[float]):
        self.cfg = cfg
        self.offset_mm = np.array(offset_mm, dtype=float)

    def make_target(self, calculator: PoseCalculator) -> TeleopTarget | None:
        position, euler_angles = calculator.calculate_arm_pose_6d()
        if position is None or euler_angles is None:
            return None

        points = calculator.landmark_points_3d
        required = ("L-Shoulder", "L-Elbow", "L-Wrist")
        if any(points[name] is None for name in required):
            return None

        scale = float(self.cfg.POSE_SCALING_FACTOR)
        shoulder_mm = camera_point_to_robot_mm(points["L-Shoulder"], scale, self.offset_mm)
        elbow_mm = camera_point_to_robot_mm(points["L-Elbow"], scale, self.offset_mm)
        wrist_mm = camera_point_to_robot_mm(points["L-Wrist"], scale, self.offset_mm)
        arm_angle = calculate_arm_angle_from_points(shoulder_mm, elbow_mm, wrist_mm)

        # PoseCalculator returns a wrist-relative robot-space position in meters.
        wrist_position_mm = np.array(position, dtype=float) * 1000.0 + self.offset_mm
        return TeleopTarget(
            transform=build_target_transform(wrist_position_mm, euler_angles),
            arm_angle=arm_angle,
            wrist_position_mm=wrist_position_mm,
        )


class SimulatorJointSink:
    def __init__(self, host: str, port: int, timeout: float = 0.2):
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)

    async def send(self, joints_rad: Sequence[float]) -> None:
        payload = json.dumps({"unit": "rad", "angles": list(map(float, joints_rad))}) + "\n"
        await asyncio.to_thread(self._send_blocking, payload)

    def _send_blocking(self, payload: str) -> None:
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
            sock.sendall(payload.encode("utf-8"))
            sock.settimeout(self.timeout)
            sock.recv(128)


class RealArmJointSink:
    def __init__(
        self,
        client: ArmWebSocketClient,
        joint_indices: Sequence[int],
        command: str,
        vel: float,
        acc: float,
        dt_ms: int,
        unit: str,
    ):
        self.client = client
        self.joint_indices = tuple(joint_indices)
        self.command = command
        self.vel = float(vel)
        self.acc = float(acc)
        self.dt_ms = int(dt_ms)
        self.unit = unit

    async def send(self, joints_rad: Sequence[float]) -> None:
        q = np.array(joints_rad, dtype=float)[list(self.joint_indices)]
        if self.unit == "deg":
            q = np.rad2deg(q)
        target = q.tolist()

        if self.command == "movejs":
            await self.client.movejs([target], dt=self.dt_ms)
        elif self.command == "movej":
            await self.client.movej(target, vel=self.vel, acc=self.acc)
        else:
            raise ValueError(f"unsupported real arm command: {self.command}")


def maybe_start_simulator(args) -> subprocess.Popen | None:
    if not args.start_simulator:
        return None

    script = Path(__file__).resolve().parents[1] / "lib" / "joint_angle_simulator.py"
    cmd = [
        sys.executable,
        str(script),
        "--listen",
        "--host",
        args.sim_host,
        "--port",
        str(args.sim_port),
        "--unit",
        "rad",
        "--no-loop",
    ]
    if args.clear_sim_path_on_receive:
        cmd.append("--clear-path-on-receive")
    return subprocess.Popen(cmd)


async def run_teleop(args) -> None:
    from src.camera_manager import RealSenseCamera
    from src.pose_calculator import PoseCalculator
    from src.pose_tracker import PoseTracker
    from src.visualizer import Visualizer

    cfg = AppConfig()
    cfg.POSE_SCALING_FACTOR = float(args.pose_scale)

    tracker = PoseTracker(cfg)
    visualizer = Visualizer(cfg)
    camera = None
    try:
        camera = RealSenseCamera(cfg)
        calculator = PoseCalculator(cfg, camera.intrinsics)
    except Exception:
        if camera is not None:
            camera.stop()
        tracker.close()
        raise
    ik_solver = SevenDOFArmIK()
    adapter = PoseToIKAdapter(cfg, parse_offset_mm(args.target_offset_mm, ik_solver.get_shoulder_center()))

    simulator_process = maybe_start_simulator(args)
    if simulator_process is not None:
        time.sleep(args.sim_startup_delay)

    sim_sink = SimulatorJointSink(args.sim_host, args.sim_port, timeout=args.sim_timeout)
    real_client = None
    real_sink = None

    if args.mode in ("real", "both"):
        from src.client import ArmWebSocketClient

        real_client = ArmWebSocketClient(args.arm_ws_url, request_timeout=args.request_timeout)
        await real_client.connect()
        real_sink = RealArmJointSink(
            real_client,
            args.real_joint_indices,
            args.real_command,
            args.real_vel,
            args.real_acc,
            args.real_dt_ms,
            args.real_unit,
        )

    frame_counter = 0
    prev_time = time.time()
    last_known_fps = 0.0
    latest_pose_results = None
    last_send_time = 0.0
    last_status_time = 0.0

    try:
        while True:
            success, depth_frame, color_image = camera.wait_for_frames()
            if not success:
                continue

            frame_counter += 1
            now = time.time()

            if frame_counter % cfg.PROCESS_EVERY_N_FRAMES == 0:
                elapsed = now - prev_time
                last_known_fps = 1.0 / elapsed if elapsed > 0 else 0.0
                prev_time = now

                pose_results = tracker.process_image(color_image)
                latest_pose_results = pose_results.pose_landmarks

                if latest_pose_results:
                    all_visible = calculator.update_landmarks_3d(pose_results.pose_landmarks, depth_frame)
                    if all_visible and now - last_send_time >= args.command_interval:
                        try:
                            target = adapter.make_target(calculator)
                            if target is not None:
                                joints_rad = ik_solver.solve_ik(target.transform, target.arm_angle)
                                if args.mode in ("sim", "both"):
                                    await sim_sink.send(joints_rad)
                                if real_sink is not None:
                                    await real_sink.send(joints_rad)
                                last_send_time = now

                                if now - last_status_time >= args.status_interval:
                                    q_deg = np.round(np.rad2deg(joints_rad), 2)
                                    p = np.round(target.wrist_position_mm, 2)
                                    print(f"IK ok | p_mm={p.tolist()} | arm_angle={target.arm_angle:.3f} | q_deg={q_deg.tolist()}")
                                    last_status_time = now
                        except Exception as exc:
                            if now - last_status_time >= args.status_interval:
                                print(f"IK/control skipped: {exc}")
                                last_status_time = now

            dashboard = visualizer.create_dashboard(
                color_image,
                depth_frame,
                latest_pose_results,
                calculator.landmark_points_3d,
                last_known_fps,
            )
            cv2.imshow("IK Teleoperation Dashboard", dashboard)

            key = cv2.waitKey(1)
            if key & 0xFF == ord("q") or key == 27:
                break
    finally:
        cv2.destroyAllWindows()
        if real_client is not None:
            await real_client.close()
        if camera is not None:
            camera.stop()
        if tracker is not None:
            tracker.close()
        if simulator_process is not None:
            simulator_process.terminate()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Camera pose -> arm-angle IK -> real arm or simulator teleoperation."
    )
    parser.add_argument("--mode", choices=("sim", "real", "both"), default="sim")
    parser.add_argument("--pose-scale", type=float, default=AppConfig.POSE_SCALING_FACTOR)
    parser.add_argument("--target-offset-mm", type=float, nargs=3)
    parser.add_argument("--command-interval", type=float, default=0.10)
    parser.add_argument("--status-interval", type=float, default=1.0)

    parser.add_argument("--arm-ws-url", default=DEFAULT_ARM_WS_URL)
    parser.add_argument("--request-timeout", type=float, default=10.0)
    parser.add_argument("--real-command", choices=("movejs", "movej"), default="movejs")
    parser.add_argument("--real-joint-indices", type=parse_joint_indices, default=REAL_ARM_DEFAULT_JOINT_INDICES)
    parser.add_argument("--real-unit", choices=("rad", "deg"), default="rad")
    parser.add_argument("--real-vel", type=float, default=5.0)
    parser.add_argument("--real-acc", type=float, default=10.0)
    parser.add_argument("--real-dt-ms", type=int, default=100)

    parser.add_argument("--sim-host", default="127.0.0.1")
    parser.add_argument("--sim-port", type=int, default=5005)
    parser.add_argument("--sim-timeout", type=float, default=0.2)
    parser.add_argument("--start-simulator", action="store_true")
    parser.add_argument("--sim-startup-delay", type=float, default=1.0)
    parser.add_argument("--clear-sim-path-on-receive", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_arg_parser().parse_args()
    asyncio.run(run_teleop(args))


if __name__ == "__main__":
    main()
