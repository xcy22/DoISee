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


def filter_joint_target(
    raw_rad: Sequence[float],
    previous_rad: np.ndarray | None,
    *,
    alpha: float,
    deadband_deg: float,
) -> np.ndarray:
    raw = np.array(raw_rad, dtype=float)
    if previous_rad is None:
        return raw.copy()

    previous = np.array(previous_rad, dtype=float)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    deadband_rad = np.deg2rad(max(0.0, float(deadband_deg)))

    delta = raw - previous
    delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
    if float(np.max(np.abs(delta))) < deadband_rad:
        return previous.copy()
    return previous + alpha * delta


def align_joint_samples(samples_rad: Sequence[Sequence[float]], reference_rad: Sequence[float]) -> np.ndarray:
    reference = np.array(reference_rad, dtype=float)
    aligned = []
    for sample in samples_rad:
        values = np.array(sample, dtype=float)
        delta = values - reference
        values = values - 2.0 * np.pi * np.round(delta / (2.0 * np.pi))
        aligned.append(values)
    return np.vstack(aligned)


def aggregate_joint_samples(
    samples_rad: Sequence[Sequence[float]],
    *,
    method: str,
    reference_rad: Sequence[float],
) -> np.ndarray:
    aligned = align_joint_samples(samples_rad, reference_rad)
    if method == "median":
        return np.median(aligned, axis=0)
    if method == "mean":
        return np.mean(aligned, axis=0)
    raise ValueError(f"unsupported joint window method: {method}")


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


class RealArmTrajectoryStreamer:
    def __init__(
        self,
        client: ArmWebSocketClient,
        joint_indices: Sequence[int],
        unit: str,
        dt_ms: int,
        packet_points: int,
        max_speed_deg_s: float,
        max_acc_deg_s2: float,
        lookahead_s: float,
        initial_transition_s: float,
        home_wait_s: float,
        home_q_deg: Sequence[float],
        go_home: bool,
        vel: float,
        acc: float,
    ):
        self.client = client
        self.joint_indices = tuple(joint_indices)
        self.dt_ms = int(dt_ms)
        self.packet_points = max(1, int(packet_points))
        self.dt_s = max(0.001, self.dt_ms / 1000.0)
        self.max_speed_rad_s = np.deg2rad(max(0.0, float(max_speed_deg_s)))
        self.max_acc_rad_s2 = np.deg2rad(max(0.0, float(max_acc_deg_s2)))
        self.max_delta_rad = self.max_speed_rad_s * self.dt_s
        self.lookahead_s = max(self.dt_s, float(lookahead_s))
        self.initial_transition_s = max(0.0, float(initial_transition_s))
        self.home_wait_s = max(0.0, float(home_wait_s))
        self.home_q_rad = np.deg2rad(np.array(home_q_deg, dtype=float))
        if self.home_q_rad.shape != (7,):
            raise ValueError("--real-home-q-deg must contain exactly 7 values")
        self.go_home = bool(go_home)
        self.vel = float(vel)
        self.acc = float(acc)
        self.unit = unit
        self.q_cmd_rad: np.ndarray | None = None
        self.q_vel_rad_s = np.zeros(7, dtype=float)
        self.is_initialized = False

    async def start(self) -> None:
        self.q_cmd_rad = self.home_q_rad.copy()
        self.q_vel_rad_s = np.zeros_like(self.home_q_rad)
        if self.go_home:
            print("Sending real arm home movej...")
            await self._send_movej_with_conflict_recovery(self.q_cmd_rad)
            if self.home_wait_s > 0.0:
                print(f"Waiting {self.home_wait_s:.1f}s for home move to settle...")
                await asyncio.sleep(self.home_wait_s)

    async def send(self, joints_rad: Sequence[float]) -> None:
        target_rad = np.array(joints_rad, dtype=float)[list(self.joint_indices)]
        if self.q_cmd_rad is None:
            self.q_cmd_rad = self.home_q_rad.copy()

        if not self.is_initialized:
            self.is_initialized = True
            await self._send_initial_transition(target_rad)
            return

        trajectory = self._make_smooth_packet(target_rad, self.packet_points)
        if trajectory:
            await self._send_movejs(trajectory)

    def _format_for_arm(self, q_rad: Sequence[float]) -> list[float]:
        q = np.array(q_rad, dtype=float)
        if self.unit == "deg":
            q = np.rad2deg(q)
        return q.tolist()

    async def _send_initial_transition(self, target_rad: np.ndarray) -> None:
        start = self.q_cmd_rad.copy()
        delta = target_rad - start
        delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
        max_abs_delta = float(np.max(np.abs(delta)))
        speed_steps = int(np.ceil(max_abs_delta / max(self.max_delta_rad, 1e-9)))
        time_steps = int(np.ceil(self.initial_transition_s * 1000.0 / max(self.dt_ms, 1)))
        steps = max(1, speed_steps, time_steps)

        all_points = []
        for idx in range(1, steps + 1):
            s = idx / steps
            smooth_s = s * s * (3.0 - 2.0 * s)
            all_points.append(start + delta * smooth_s)
        for idx in range(0, len(all_points), self.packet_points):
            chunk = all_points[idx:idx + self.packet_points]
            await self._send_movejs(chunk)
        self.q_cmd_rad = start + delta
        self.q_vel_rad_s = np.zeros_like(self.q_cmd_rad)

    def _make_smooth_packet(self, target_rad: np.ndarray, count: int) -> list[np.ndarray]:
        points = []
        q = self.q_cmd_rad.copy()
        v = self.q_vel_rad_s.copy()
        max_dv = self.max_acc_rad_s2 * self.dt_s
        for _ in range(count):
            delta = target_rad - q
            delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
            if float(np.max(np.abs(delta))) < 1e-6 and float(np.max(np.abs(v))) < 1e-4:
                break
            target_near = q + delta
            v_des = np.clip(delta / self.lookahead_s, -self.max_speed_rad_s, self.max_speed_rad_s)
            if max_dv > 0.0:
                dv = np.clip(v_des - v, -max_dv, max_dv)
                v = v + dv
            else:
                v = v_des
            v = np.clip(v, -self.max_speed_rad_s, self.max_speed_rad_s)

            step = v * self.dt_s
            q_next = q + step
            overshoot = np.abs(step) >= np.abs(delta)
            q = np.where(overshoot, target_near, q_next)
            v = np.where(overshoot, 0.0, v)
            points.append(q.copy())
        if points:
            self.q_cmd_rad = q.copy()
            self.q_vel_rad_s = v.copy()
        return points

    async def _send_movejs(self, trajectory_rad: Sequence[Sequence[float]]) -> None:
        targets = [self._format_for_arm(q) for q in trajectory_rad]
        try:
            await self.client.movejs(targets, dt=self.dt_ms)
        except Exception as exc:
            if not self._is_motion_conflict(exc):
                raise
            print("Real arm reports an existing motion task; stopping and retrying movejs once.")
            await self._stop_motion_best_effort()
            await asyncio.sleep(0.1)
            await self.client.movejs(targets, dt=self.dt_ms)

    async def _send_movej_with_conflict_recovery(self, q_rad: Sequence[float]) -> None:
        target = self._format_for_arm(q_rad)
        try:
            await self.client.movej(target, vel=self.vel, acc=self.acc)
        except Exception as exc:
            if not self._is_motion_conflict(exc):
                raise
            print("Real arm reports an existing motion task before home; stopping and retrying movej once.")
            await self._stop_motion_best_effort()
            await asyncio.sleep(0.1)
            await self.client.movej(target, vel=self.vel, acc=self.acc)

    async def _stop_motion_best_effort(self) -> None:
        stop = getattr(self.client, "stop_motion", None)
        if stop is None:
            return
        try:
            await stop()
        except Exception as exc:
            print(f"stop_motion failed/unsupported: {exc}")

    @staticmethod
    def _is_motion_conflict(exc: Exception) -> bool:
        return int(getattr(exc, "code", -1)) == 2003 or "已有运动任务" in str(exc)


def maybe_start_simulator(args) -> subprocess.Popen | None:
    should_start = args.start_simulator or (args.mode in ("sim", "both") and not args.no_start_simulator)
    if not should_start:
        if args.mode in ("sim", "both"):
            print("Simulator auto-start disabled. Start lib/joint_angle_simulator.py --listen manually if needed.")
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
    print("Starting simulator window:", " ".join(cmd))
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
    hand_to_tool_rotation = optional_rotation_from_rpy_deg(args.hand_to_tool_rpy_deg)
    if hand_to_tool_rotation is None:
        hand_to_tool_rotation = HAND_TO_TOOL_ROTATION
    adapter = PoseToIKAdapter(
        cfg,
        parse_offset_mm(args.target_offset_mm, ik_solver.get_shoulder_center()),
        args.arm_collinear_threshold,
        hand_to_tool_rotation,
        optional_rotation_from_rpy_deg(args.fixed_target_rpy_deg),
    )

    simulator_process = maybe_start_simulator(args)
    if simulator_process is not None:
        time.sleep(args.sim_startup_delay)

    sim_sink = SimulatorJointSink(args.sim_host, args.sim_port, timeout=args.sim_timeout)
    real_client = None
    real_sink = None
    estimated_ik_period_s = max(1e-3, cfg.PROCESS_EVERY_N_FRAMES / max(float(cfg.FPS), 1.0))
    command_period_steps = max(1, int(np.ceil(float(args.command_interval) / estimated_ik_period_s)))
    estimated_command_period_s = max(
        command_period_steps * estimated_ik_period_s,
        int(args.joint_send_every) * estimated_ik_period_s,
    )
    real_packet_points = int(args.real_packet_points)
    if real_packet_points <= 0:
        real_packet_points = max(
            1,
            int(np.ceil(estimated_command_period_s * 1000.0 / max(float(args.real_dt_ms), 1.0))),
        )

    if args.mode in ("real", "both"):
        from src.client import ArmWebSocketClient

        real_client = ArmWebSocketClient(args.arm_ws_url, request_timeout=args.request_timeout)
        await real_client.connect()
        real_sink = RealArmTrajectoryStreamer(
            real_client,
            args.real_joint_indices,
            args.real_unit,
            args.real_dt_ms,
            real_packet_points,
            args.real_max_speed_deg_s,
            args.real_max_acc_deg_s2,
            args.real_lookahead_s,
            args.real_initial_transition_s,
            args.real_home_wait_s,
            args.real_home_q_deg,
            not args.real_skip_home,
            args.real_vel,
            args.real_acc,
        )
        await real_sink.start()
        print(
            "Real arm streamer ready. Waiting for camera warmup before using the first IK frame."
        )
        print(
            f"Real arm command unit={args.real_unit}, dt={args.real_dt_ms}ms, "
            f"packet_points={real_packet_points}, max_speed={args.real_max_speed_deg_s}deg/s, "
            f"max_acc={args.real_max_acc_deg_s2}deg/s^2, lookahead={args.real_lookahead_s}s."
        )
        print(
            f"Estimated IK period={estimated_ik_period_s:.3f}s, "
            f"real trajectory packet covers {real_packet_points * args.real_dt_ms / 1000.0:.3f}s."
        )
        print(
            f"Joint filter alpha={args.joint_filter_alpha}, deadband={args.joint_deadband_deg}deg."
        )
        print(
            f"Joint measurement window size={args.joint_window_size}, "
            f"method={args.joint_window_method}, send_every={args.joint_send_every}."
        )

    frame_counter = 0
    prev_time = time.time()
    last_known_fps = 0.0
    latest_pose_results = None
    last_send_time = 0.0
    last_status_time = 0.0
    last_target_log_time = 0.0
    last_control_status_log_time = 0.0
    latest_target_position_mm = None
    latest_arm_angle = None
    latest_arm_collinear_score = None
    latest_arm_angle_forced_zero = False
    latest_target_euler_deg = None
    latest_target_rotation = None
    latest_ik_status = "waiting for pose"
    filtered_joints_rad = None
    joint_window: list[np.ndarray] = []
    joint_window_counter = 0
    camera_warmup_until = time.time() + max(0.0, float(args.camera_warmup_s))
    first_frame_ready = args.mode == "sim"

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
                    if all_visible:
                        try:
                            target = adapter.make_target(calculator)
                            if target is not None:
                                latest_target_position_mm = target.wrist_position_mm.copy()
                                latest_arm_angle = target.arm_angle
                                latest_arm_collinear_score = target.arm_collinear_score
                                latest_arm_angle_forced_zero = target.arm_angle_forced_zero
                                latest_target_euler_deg = np.rad2deg(target.euler_robot_tool)
                                latest_target_rotation = target.rotation_robot_tool.copy()
                                if now - last_target_log_time >= args.status_interval:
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
                                    last_target_log_time = now
                                joints_rad_raw = ik_solver.solve_ik(target.transform, target.arm_angle)
                                joints_array_raw = np.array(joints_rad_raw, dtype=float)
                                joint_window.append(joints_array_raw)
                                if len(joint_window) > args.joint_window_size:
                                    joint_window = joint_window[-args.joint_window_size:]

                                if len(joint_window) < args.joint_window_size:
                                    latest_ik_status = (
                                        f"collecting joint window "
                                        f"{len(joint_window)}/{args.joint_window_size}"
                                    )
                                    continue

                                joint_window_counter += 1
                                send_ready_by_count = joint_window_counter >= args.joint_send_every
                                send_ready_by_time = (
                                    last_send_time <= 0.0
                                    or now - last_send_time >= args.command_interval
                                )
                                if not send_ready_by_count or not send_ready_by_time:
                                    if not send_ready_by_count:
                                        wait_reason = (
                                            f"waiting joint send interval "
                                            f"{joint_window_counter}/{args.joint_send_every}"
                                        )
                                    else:
                                        wait_reason = (
                                            f"waiting command interval "
                                            f"{args.command_interval - (now - last_send_time):.2f}s"
                                        )
                                    latest_ik_status = (
                                        wait_reason
                                    )
                                    continue
                                joint_window_counter = 0

                                reference = (
                                    filtered_joints_rad
                                    if filtered_joints_rad is not None
                                    else joint_window[-1]
                                )
                                joints_array_raw = aggregate_joint_samples(
                                    joint_window,
                                    method=args.joint_window_method,
                                    reference_rad=reference,
                                )
                                joints_array = filter_joint_target(
                                    joints_array_raw,
                                    filtered_joints_rad,
                                    alpha=args.joint_filter_alpha,
                                    deadband_deg=args.joint_deadband_deg,
                                )
                                filtered_joints_rad = joints_array.copy()
                                sim_sent = False
                                if args.mode in ("sim", "both"):
                                    await sim_sink.send(joints_array.tolist())
                                    sim_sent = True

                                if real_sink is not None and not first_frame_ready:
                                    if now < camera_warmup_until:
                                        latest_ik_status = f"camera warmup {camera_warmup_until - now:.1f}s"
                                        if now - last_control_status_log_time >= args.status_interval:
                                            print(latest_ik_status)
                                            last_control_status_log_time = now
                                        continue

                                    first_frame_ready = True
                                    latest_ik_status = "camera warmup done; sending first frame"
                                    print("camera warmup done; sending first IK frame to real arm")
                                joints_rad = joints_array.tolist()
                                if args.mode in ("sim", "both") and not sim_sent:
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
    parser.add_argument("--command-interval", type=float, default=0.12)
    parser.add_argument("--status-interval", type=float, default=1.0)
    parser.add_argument("--camera-warmup-s", type=float, default=3.0)
    parser.add_argument("--joint-window-size", type=int, default=8)
    parser.add_argument("--joint-window-method", choices=("mean", "median"), default="median")
    parser.add_argument("--joint-send-every", type=int, default=3)
    parser.add_argument("--joint-filter-alpha", type=float, default=0.08)
    parser.add_argument("--joint-deadband-deg", type=float, default=2.0)
    parser.add_argument("--arm-collinear-threshold", type=float, default=DEFAULT_ARM_COLLINEAR_THRESHOLD)
    parser.add_argument("--hand-to-tool-rpy-deg", type=float, nargs=3)
    parser.add_argument("--fixed-target-rpy-deg", type=float, nargs=3)

    parser.add_argument("--arm-ws-url", default=DEFAULT_ARM_WS_URL)
    parser.add_argument("--request-timeout", type=float, default=10.0)
    parser.add_argument("--real-joint-indices", type=parse_joint_indices, default=REAL_ARM_DEFAULT_JOINT_INDICES)
    parser.add_argument("--real-unit", choices=("rad", "deg"), default="deg")
    parser.add_argument("--real-vel", type=float, default=5.0)
    parser.add_argument("--real-acc", type=float, default=10.0)
    parser.add_argument("--real-dt-ms", type=int, default=20)
    parser.add_argument("--real-packet-points", type=int, default=0, help="0 means auto-cover the estimated target interval")
    parser.add_argument("--real-max-speed-deg-s", type=float, default=10.0)
    parser.add_argument("--real-max-acc-deg-s2", type=float, default=50.0)
    parser.add_argument("--real-lookahead-s", type=float, default=0.45)
    parser.add_argument("--real-initial-transition-s", type=float, default=3.0)
    parser.add_argument("--real-home-wait-s", type=float, default=5.0)
    parser.add_argument("--real-home-q-deg", type=float, nargs=7, default=[0.0, 0.0, 0.0, -15.0, 0.0, 0.0, 0.0])
    parser.add_argument("--real-skip-home", action="store_true")

    parser.add_argument("--sim-host", default="127.0.0.1")
    parser.add_argument("--sim-port", type=int, default=5005)
    parser.add_argument("--sim-timeout", type=float, default=0.2)
    parser.add_argument("--start-simulator", action="store_true")
    parser.add_argument("--no-start-simulator", action="store_true")
    parser.add_argument("--sim-startup-delay", type=float, default=1.0)
    parser.add_argument("--clear-sim-path-on-receive", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_arg_parser().parse_args()
    args.joint_window_size = max(1, int(args.joint_window_size))
    args.joint_send_every = max(1, int(args.joint_send_every))
    asyncio.run(run_teleop(args))


if __name__ == "__main__":
    main()
