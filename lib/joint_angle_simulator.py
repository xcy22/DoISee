import argparse
import csv
import json
import queue
import socket
import threading

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from fk import EightAxisArmFK, modified_dh_matrix


JOINT_LIMITS_DEG = np.array([
    [-180.0, 30.0],
    [-180.0, 180.0],
    [-180.0, 180.0],
    [-90.0, 0.0],
    [-90.0, 0.0],
    [-180.0, 180.0],
    [-180.0, 180.0],
    [-180.0, 180.0],
], dtype=float)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulate the 8-axis arm motion from input joint angles."
    )
    parser.add_argument(
        "--angles",
        type=float,
        nargs="+",
        help=(
            "Joint angles. Provide 8 values for one pose, or 8*N values for "
            "multiple keyframes. Example: --angles 0 0 0 -20 -20 0 0 0"
        ),
    )
    parser.add_argument(
        "--file",
        type=str,
        help=(
            "CSV file containing joint angles. Each row should contain 8 values. "
            "A header row is allowed."
        ),
    )
    parser.add_argument(
        "--unit",
        choices=("deg", "rad"),
        default="deg",
        help="Unit of the input angles. Default: deg.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="Interpolated frames between two input keyframes. Default: 40.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=25.0,
        help="Animation frame rate. Default: 25.",
    )
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Stop at the last frame instead of looping.",
    )
    parser.add_argument(
        "--no-limit-check",
        action="store_true",
        help="Disable warnings for angles outside the configured joint limits.",
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="Keep running and accept live joint angles over TCP.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="TCP host used by --listen. Use 0.0.0.0 to accept remote machines.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5005,
        help="TCP port used by --listen. Default: 5005.",
    )
    parser.add_argument(
        "--clear-path-on-receive",
        action="store_true",
        help="Clear the end-effector path every time a live command is received.",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Save the animation to a video file (e.g. output.mp4 or output.gif) instead of showing it interactively.",
    )
    return parser.parse_args()


def load_keyframes_from_csv(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        for raw_row in reader:
            if not raw_row or all(cell.strip() == "" for cell in raw_row):
                continue

            try:
                values = [float(cell.strip()) for cell in raw_row[:8]]
            except ValueError:
                continue

            if len(values) != 8:
                raise ValueError(f"CSV row must contain 8 angle values: {raw_row}")
            rows.append(values)

    if not rows:
        raise ValueError(f"No valid 8-angle rows found in {path}")
    return np.array(rows, dtype=float)


def load_keyframes(args):
    if args.file and args.angles:
        raise ValueError("Use either --file or --angles, not both.")

    if args.file:
        keyframes = load_keyframes_from_csv(args.file)
    elif args.angles:
        values = np.array(args.angles, dtype=float)
        if values.size % 8 != 0:
            raise ValueError("--angles must contain 8 values per keyframe.")
        keyframes = values.reshape((-1, 8))
    else:
        keyframes = np.array([
            [0.0, 0.0, 0.0, -15.0, -15.0, 0.0, 0.0, 0.0],
            [-35.0, 20.0, 25.0, -45.0, -45.0, 35.0, -20.0, 30.0],
            [10.0, -10.0, -40.0, -20.0, -20.0, -35.0, 35.0, -45.0],
            [0.0, 0.0, 0.0, -15.0, -15.0, 0.0, 0.0, 0.0],
        ], dtype=float)

    if args.unit == "rad":
        keyframes = np.rad2deg(keyframes)
    return keyframes


def check_joint_limits(keyframes_deg):
    warnings = []
    for frame_idx, q in enumerate(keyframes_deg):
        for joint_idx, angle in enumerate(q):
            low, high = JOINT_LIMITS_DEG[joint_idx]
            if angle < low or angle > high:
                warnings.append(
                    f"frame {frame_idx}: q{joint_idx + 1}={angle:.3f} deg "
                    f"outside [{low:.1f}, {high:.1f}]"
                )
    return warnings


def interpolate_keyframes(keyframes_deg, steps):
    if len(keyframes_deg) == 1:
        return keyframes_deg.copy()

    steps = max(int(steps), 1)
    frames = []
    for i in range(len(keyframes_deg) - 1):
        start = keyframes_deg[i]
        end = keyframes_deg[i + 1]
        for k in range(steps):
            t = k / float(steps)
            frames.append((1.0 - t) * start + t * end)
    frames.append(keyframes_deg[-1])
    return np.array(frames, dtype=float)


def parse_live_angles(line, default_unit="deg"):
    text = line.strip()
    if not text:
        return None

    unit = default_unit
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            unit = payload.get("unit", unit)
            values = payload.get("angles", payload.get("q"))
        else:
            values = payload
        angles = np.array(values, dtype=float)
    except (json.JSONDecodeError, TypeError, ValueError):
        parts = text.replace(",", " ").split()
        angles = np.array([float(part) for part in parts], dtype=float)

    if angles.size != 8:
        raise ValueError("live command must contain exactly 8 joint angles")
    if unit not in ("deg", "rad"):
        raise ValueError("unit must be 'deg' or 'rad'")
    if unit == "rad":
        angles = np.rad2deg(angles)
    return angles


class JointAngleTcpServer:
    def __init__(self, host, port, output_queue, unit="deg"):
        self.host = host
        self.port = int(port)
        self.output_queue = output_queue
        self.unit = unit
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def _serve(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((self.host, self.port))
            server.listen()
            server.settimeout(0.5)
            print(f"Listening for live joint angles on {self.host}:{self.port}")
            print("Accepted formats:")
            print("  0 0 0 -20 -20 0 0 0")
            print('  {"unit":"deg","angles":[0,0,0,-20,-20,0,0,0]}')

            while not self.stop_event.is_set():
                try:
                    conn, addr = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break

                print(f"Client connected: {addr[0]}:{addr[1]}")
                thread = threading.Thread(
                    target=self._handle_client,
                    args=(conn, addr),
                    daemon=True,
                )
                thread.start()

    def _handle_client(self, conn, addr):
        with conn:
            file_obj = conn.makefile("r", encoding="utf-8", newline="\n")
            for line in file_obj:
                if self.stop_event.is_set():
                    break
                try:
                    angles_deg = parse_live_angles(line, default_unit=self.unit)
                    if angles_deg is None:
                        continue
                    self.output_queue.put(angles_deg)
                    conn.sendall(b"ok\n")
                except Exception as exc:
                    msg = f"error: {exc}\n"
                    conn.sendall(msg.encode("utf-8"))
                    print(f"Invalid command from {addr[0]}:{addr[1]}: {exc}")
        print(f"Client disconnected: {addr[0]}:{addr[1]}")


class JointAngleSimulator:
    def __init__(
        self,
        frames_deg,
        fps=25.0,
        loop=True,
        live_queue=None,
        clear_path_on_receive=False,
    ):
        self.arm = EightAxisArmFK()
        self.frames_deg = np.array(frames_deg, dtype=float)
        self.fps = float(fps)
        self.loop = bool(loop)
        self.live_queue = live_queue
        self.clear_path_on_receive = bool(clear_path_on_receive)
        self.frame_index = 0
        self.ee_path = []
        self.live_command_count = 0
        self.last_source = "trajectory"

        self.fig = plt.figure(figsize=(12, 8))
        self.ax3d = self.fig.add_axes([0.05, 0.10, 0.65, 0.84], projection="3d")
        self.ax_info = self.fig.add_axes([0.73, 0.10, 0.25, 0.84])
        self.ax_info.axis("off")

        self.link_line = None
        self.joint_scatter = None
        self.ee_point = None
        self.path_line = None
        self.info_text = None
        self.anim = None

        self._init_plot()

    def _joint_positions(self, q_deg):
        q_rad = np.deg2rad(q_deg)
        points = [np.array([0.0, 0.0, 0.0])]
        transforms = []
        T = np.eye(4)

        for i in range(8):
            alpha, a, d, offset = self.arm.dh_params[i]
            theta = q_rad[i] + offset
            T = T.dot(modified_dh_matrix(alpha, a, d, theta))
            transforms.append(T.copy())
            points.append(T[0:3, 3].copy())

        return np.array(points), transforms[-1]

    def _init_plot(self):
        self.ax3d.set_title("8-DOF Joint Angle Simulation")
        self.ax3d.set_xlabel("X / mm")
        self.ax3d.set_ylabel("Y / mm")
        self.ax3d.set_zlabel("Z / mm")
        try:
            self.ax3d.view_init(elev=18, azim=-55, vertical_axis="x")
        except TypeError:
            self.ax3d.view_init(elev=18, azim=-55)

        span = 900.0
        self.ax3d.set_xlim(-span, span)
        self.ax3d.set_ylim(-span, span)
        self.ax3d.set_zlim(-span, span)
        self.ax3d.set_box_aspect((1.0, 1.0, 1.0))
        self.ax3d.scatter([0.0], [0.0], [0.0], c="black", s=45, label="Base")

        self.link_line, = self.ax3d.plot([], [], [], "-o", lw=2.0, c="#1f77b4", label="Links")
        self.joint_scatter = self.ax3d.scatter([], [], [], c="#1f77b4", s=32)
        self.ee_point = self.ax3d.scatter([], [], [], c="red", s=60, label="End")
        self.path_line, = self.ax3d.plot([], [], [], "--", lw=1.2, c="orange", label="End path")
        self.ax3d.legend(loc="upper left")

        self.info_text = self.ax_info.text(
            0.0,
            1.0,
            "",
            va="top",
            ha="left",
            fontsize=10,
            family="monospace",
        )

    def _update_artists(self, q_deg):
        points, T_end = self._joint_positions(q_deg)
        xs, ys, zs = points[:, 0], points[:, 1], points[:, 2]

        self.link_line.set_data(xs, ys)
        self.link_line.set_3d_properties(zs)

        self.joint_scatter.remove()
        self.joint_scatter = self.ax3d.scatter(xs[1:-1], ys[1:-1], zs[1:-1], c="#1f77b4", s=32)

        ee = points[-1]
        self.ee_point.remove()
        self.ee_point = self.ax3d.scatter([ee[0]], [ee[1]], [ee[2]], c="red", s=60)

        self.ee_path.append(ee.copy())
        if len(self.ee_path) > 3000:
            self.ee_path = self.ee_path[-3000:]
        path = np.array(self.ee_path)
        self.path_line.set_data(path[:, 0], path[:, 1])
        self.path_line.set_3d_properties(path[:, 2])

        lines = [
            f"Mode: {self.last_source}",
            f"Frame: {self.frame_index + 1}/{len(self.frames_deg)}",
            f"Live commands: {self.live_command_count}",
            "",
            "Joint angles (deg)",
            "------------------",
        ]
        lines.extend(f"q{i + 1}: {angle:9.3f}" for i, angle in enumerate(q_deg))
        lines.extend([
            "",
            "End-effector position",
            "---------------------",
            f"X: {T_end[0, 3]:9.3f}",
            f"Y: {T_end[1, 3]:9.3f}",
            f"Z: {T_end[2, 3]:9.3f}",
            "",
            "End-effector rotation",
            "---------------------",
            np.array2string(np.round(T_end[0:3, 0:3], 4), separator=" "),
        ])
        self.info_text.set_text("\n".join(lines))

    def _pop_latest_live_frame(self):
        if self.live_queue is None:
            return None

        latest = None
        while True:
            try:
                latest = self.live_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def _animate(self, _):
        live_frame = self._pop_latest_live_frame()
        if live_frame is not None:
            self.frames_deg = np.array([live_frame], dtype=float)
            self.frame_index = 0
            self.live_command_count += 1
            self.last_source = "live TCP"
            if self.clear_path_on_receive:
                self.ee_path = []
            self._update_artists(live_frame)
            return self.link_line, self.path_line, self.info_text

        self.last_source = "live TCP waiting" if self.live_queue is not None else "trajectory"
        self._update_artists(self.frames_deg[self.frame_index])

        if self.live_queue is not None:
            pass
        elif self.frame_index < len(self.frames_deg) - 1:
            self.frame_index += 1
        elif self.loop:
            self.frame_index = 0
            self.ee_path = []

        return self.link_line, self.path_line, self.info_text

    def show(self, output_file=None):
        interval_ms = 1000.0 / max(self.fps, 1.0)
        self.anim = FuncAnimation(
            self.fig,
            self._animate,
            interval=interval_ms,
            cache_frame_data=False,
            frames=len(self.frames_deg),
        )
        if output_file:
            print(f"Saving animation to {output_file} (this may take a while)...")
            try:
                # 尝试保存 mp4，如果你没有安装 ffmpeg，可以保存为 .gif
                self.anim.save(output_file, fps=self.fps)
                print(f"Successfully saved to {output_file}")
            except Exception as e:
                print(f"Failed to save video: {e}")
                print("If you are trying to save an mp4, please ensure 'ffmpeg' is installed on your system.")
        else:
            plt.show()


def main():
    args = parse_args()
    keyframes_deg = load_keyframes(args)

    if not args.no_limit_check:
        warnings = check_joint_limits(keyframes_deg)
        for warning in warnings:
            print("Joint limit warning:", warning)

    frames_deg = interpolate_keyframes(keyframes_deg, args.steps)
    print("Loaded keyframes:", len(keyframes_deg))
    print("Animation frames:", len(frames_deg))
    print("Input unit:", args.unit)
    print("Tip: close the matplotlib window to exit.")

    live_queue = None
    server = None
    if args.listen:
        live_queue = queue.Queue()
        server = JointAngleTcpServer(args.host, args.port, live_queue, unit=args.unit)
        server.start()

    simulator = JointAngleSimulator(
        frames_deg=frames_deg,
        fps=args.fps,
        loop=not args.no_loop,
        live_queue=live_queue,
        clear_path_on_receive=args.clear_path_on_receive,
    )
    try:
        simulator.show(args.output)
    finally:
        if server is not None:
            server.stop()


if __name__ == "__main__":
    main()
