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

# RealSense camera frame:
#   +X image right, +Y image down, +Z forward from camera.
# Robot frame used by the IK target:
# This matrix is the rotation form of Camera(x,y,z) -> Robot(-y, -z, x).
ROBOT_FROM_CAMERA_ROTATION = np.array([
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0],
], dtype=float)

# Post rotation for aligning the hand frame to the robot tool frame.
# This maps the observed target [[0,-1,0],[1,0,0],[0,0,1]] to
# the desired tool target [[0,0,-1],[0,1,0],[1,0,0]].
HAND_TO_TOOL_ROTATION = np.array([
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
], dtype=float)


DEFAULT_ARM_COLLINEAR_THRESHOLD = 0.15


@dataclass
class ArmAngleResult:
    angle: float
    collinear_score: float
    forced_zero: bool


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
    mapped_m = ROBOT_FROM_CAMERA_ROTATION.dot(point)
    return mapped_m * float(scale) * 1000.0 + np.array(offset_mm, dtype=float)


def build_target_transform(position_mm: Sequence[float], rotation_matrix: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[0:3, 0:3] = np.array(rotation_matrix, dtype=float)
    T[0:3, 3] = np.array(position_mm, dtype=float)
    return T


def hand_rotation_to_robot_tool(rotation_camera_hand: np.ndarray) -> np.ndarray:
    return ROBOT_FROM_CAMERA_ROTATION.dot(rotation_camera_hand).dot(HAND_TO_TOOL_ROTATION)


def rotation_matrix_to_euler_zyx(rotation_matrix: np.ndarray) -> np.ndarray:
    r = np.array(rotation_matrix, dtype=float)
    sy = np.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    singular = sy < 1e-6
    if not singular:
        roll = np.arctan2(r[2, 1], r[2, 2])
        pitch = np.arctan2(-r[2, 0], sy)
        yaw = np.arctan2(r[1, 0], r[0, 0])
    else:
        roll = np.arctan2(-r[1, 2], r[1, 1])
        pitch = np.arctan2(-r[2, 0], sy)
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=float)


def calculate_arm_angle_from_points(
    shoulder_mm: Sequence[float],
    elbow_mm: Sequence[float],
    wrist_mm: Sequence[float],
    collinear_threshold: float = DEFAULT_ARM_COLLINEAR_THRESHOLD,
) -> ArmAngleResult:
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
    upper_norm = np.linalg.norm(p_e - p_s)
    forearm_norm = np.linalg.norm(p_w - p_e)
    if upper_norm < 1e-9 or forearm_norm < 1e-9:
        return ArmAngleResult(angle=0.0, collinear_score=0.0, forced_zero=True)
    collinear_score = n_norm / (upper_norm * forearm_norm)
    if collinear_score < collinear_threshold:
        return ArmAngleResult(
            angle=0.0,
            collinear_score=float(collinear_score),
            forced_zero=True,
        )
    n_plane = n_plane / n_norm

    angle = float(np.arctan2(np.dot(n_plane, v0), np.dot(n_plane, n0)))
    return ArmAngleResult(
        angle=angle,
        collinear_score=float(collinear_score),
        forced_zero=False,
    )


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


def optional_rotation_from_rpy_deg(values: Sequence[float] | None) -> np.ndarray | None:
    if values is None:
        return None
    rpy_deg = np.array(values, dtype=float)
    if rpy_deg.shape != (3,):
        raise ValueError("RPY rotation must contain exactly 3 values")
    return euler_zyx_to_rotation_matrix(np.deg2rad(rpy_deg))


@dataclass
class TeleopTarget:
    transform: np.ndarray
    arm_angle: float
    wrist_position_mm: np.ndarray
    arm_collinear_score: float
    arm_angle_forced_zero: bool
    rotation_robot_tool: np.ndarray
    euler_robot_tool: np.ndarray


class PoseToIKAdapter:
    def __init__(
        self,
        cfg: AppConfig,
        offset_mm: Sequence[float],
        arm_collinear_threshold: float,
        hand_to_tool_rotation: np.ndarray,
        fixed_target_rotation: np.ndarray | None = None,
    ):
        self.cfg = cfg
        self.offset_mm = np.array(offset_mm, dtype=float)
        self.arm_collinear_threshold = float(arm_collinear_threshold)
        self.hand_to_tool_rotation = np.array(hand_to_tool_rotation, dtype=float)
        self.fixed_target_rotation = None if fixed_target_rotation is None else np.array(fixed_target_rotation, dtype=float)

    def make_target(self, calculator: PoseCalculator) -> TeleopTarget | None:
        rotation_camera_hand = calculator.calculate_hand_rotation_matrix()
        if rotation_camera_hand is None:
            return None

        points = calculator.landmark_points_3d
        required = ("L-Shoulder", "L-Elbow", "L-Wrist")
        if any(points[name] is None for name in required):
            return None

        scale = float(self.cfg.POSE_SCALING_FACTOR)
        shoulder_mm = camera_point_to_robot_mm(points["L-Shoulder"], scale, self.offset_mm)
        elbow_mm = camera_point_to_robot_mm(points["L-Elbow"], scale, self.offset_mm)
        wrist_mm = camera_point_to_robot_mm(points["L-Wrist"], scale, self.offset_mm)
        arm_angle_result = calculate_arm_angle_from_points(
            shoulder_mm,
            elbow_mm,
            wrist_mm,
            collinear_threshold=self.arm_collinear_threshold,
        )

        wrist_relative_camera_m = (points["L-Wrist"] - points["L-Shoulder"]) * scale
        wrist_position_mm = (
            ROBOT_FROM_CAMERA_ROTATION.dot(wrist_relative_camera_m) * 1000.0
            + self.offset_mm
        )
        if self.fixed_target_rotation is None:
            rotation_robot_tool = (
                ROBOT_FROM_CAMERA_ROTATION
                .dot(rotation_camera_hand)
                .dot(self.hand_to_tool_rotation)
            )
        else:
            rotation_robot_tool = self.fixed_target_rotation
        euler_robot_tool = rotation_matrix_to_euler_zyx(rotation_robot_tool)
        return TeleopTarget(
            transform=build_target_transform(wrist_position_mm, rotation_robot_tool),
            arm_angle=arm_angle_result.angle,
            wrist_position_mm=wrist_position_mm,
            arm_collinear_score=arm_angle_result.collinear_score,
            arm_angle_forced_zero=arm_angle_result.forced_zero,
            rotation_robot_tool=rotation_robot_tool,
            euler_robot_tool=euler_robot_tool,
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
        "deg",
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
    adapter = PoseToIKAdapter(
        cfg,
        parse_offset_mm(args.target_offset_mm, ik_solver.get_shoulder_center()),
        args.arm_collinear_threshold,
        optional_rotation_from_rpy_deg(args.hand_to_tool_rpy_deg) or HAND_TO_TOOL_ROTATION,
        optional_rotation_from_rpy_deg(args.fixed_target_rpy_deg),
    )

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
    latest_target_position_mm = None
    latest_arm_angle = None
    latest_arm_collinear_score = None
    latest_arm_angle_forced_zero = False
    latest_target_euler_deg = None
    latest_target_rotation = None
    latest_ik_status = "waiting for pose"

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
                                latest_target_position_mm = target.wrist_position_mm.copy()
                                latest_arm_angle = target.arm_angle
                                latest_arm_collinear_score = target.arm_collinear_score
                                latest_arm_angle_forced_zero = target.arm_angle_forced_zero
                                latest_target_euler_deg = np.rad2deg(target.euler_robot_tool)
                                latest_target_rotation = target.rotation_robot_tool.copy()
                                if now - last_status_time >= args.status_interval:
                                    p = np.round(latest_target_position_mm, 2)
                                    euler_deg = np.round(latest_target_euler_deg, 2)
                                    print(
                                        f"Target p_mm={p.tolist()} | arm_angle={latest_arm_angle:.3f} "
                                        f"| arm_line_score={latest_arm_collinear_score:.3f} "
                                        f"| forced_zero={latest_arm_angle_forced_zero} "
                                        f"| rpy_deg={euler_deg.tolist()}"
                                    )
                                    print("Target R_robot_tool:")
                                    print(np.array2string(np.round(latest_target_rotation, 3), separator=", "))
                                joints_rad = ik_solver.solve_ik(target.transform, target.arm_angle)
                                if args.mode in ("sim", "both"):
                                    await sim_sink.send(joints_rad)
                                if real_sink is not None:
                                    await real_sink.send(joints_rad)
                                last_send_time = now

                                if now - last_status_time >= args.status_interval:
                                    q_deg = np.round(np.rad2deg(joints_rad), 2)
                                    p = np.round(target.wrist_position_mm, 2)
                                    print(
                                        f"IK ok | p_mm={p.tolist()} | arm_angle={target.arm_angle:.3f} "
                                        f"| arm_line_score={target.arm_collinear_score:.3f} "
                                        f"| forced_zero={target.arm_angle_forced_zero} | q_deg={q_deg.tolist()}"
                                    )
                                    last_status_time = now
                                latest_ik_status = "IK ok"
                        except Exception as exc:
                            latest_ik_status = f"IK skipped: {exc}"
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
            overlay_lines = [f"IK: {latest_ik_status}"]
            if latest_target_position_mm is not None:
                p = latest_target_position_mm
                overlay_lines.append(f"Target XYZ mm: {p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}")
            if latest_arm_angle is not None:
                overlay_lines.append(f"Arm angle rad: {latest_arm_angle:.3f}")
            if latest_arm_collinear_score is not None:
                overlay_lines.append(
                    f"Arm line score: {latest_arm_collinear_score:.3f} "
                    f"< {args.arm_collinear_threshold:.3f} zero={latest_arm_angle_forced_zero}"
                )
            if latest_target_euler_deg is not None:
                rpy = latest_target_euler_deg
                overlay_lines.append(f"Target RPY deg: {rpy[0]:.1f}, {rpy[1]:.1f}, {rpy[2]:.1f}")
            for line_index, text in enumerate(overlay_lines):
                y = 28 + line_index * 28
                cv2.putText(
                    dashboard,
                    text,
                    (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 0),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    dashboard,
                    text,
                    (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (80, 255, 80),
                    2,
                    cv2.LINE_AA,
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
    parser.add_argument("--arm-collinear-threshold", type=float, default=DEFAULT_ARM_COLLINEAR_THRESHOLD)
    parser.add_argument("--hand-to-tool-rpy-deg", type=float, nargs=3)
    parser.add_argument("--fixed-target-rpy-deg", type=float, nargs=3)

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
