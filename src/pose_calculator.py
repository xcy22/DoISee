import numpy as np
import pyrealsense2 as rs

from .config import AppConfig


class PoseCalculator:
    def __init__(self, cfg: AppConfig, camera_intrinsics):
        self.cfg = cfg
        self.intrinsics = camera_intrinsics
        self.landmark_points_3d = {name: None for name in cfg.JOINT_NAME_MAP.values()}

    def _rotation_matrix_to_euler_angles(self, rotation_matrix):
        r = np.array(rotation_matrix, dtype=float)
        sy = np.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
        singular = sy < 1e-6
        if not singular:
            x = np.arctan2(r[2, 1], r[2, 2])
            y = np.arctan2(-r[2, 0], sy)
            z = np.arctan2(r[1, 0], r[0, 0])
        else:
            x = np.arctan2(-r[1, 2], r[1, 1])
            y = np.arctan2(-r[2, 0], sy)
            z = 0.0
        return np.array([x, y, z])

    def update_landmarks_3d(self, pose_landmarks, depth_frame):
        if not pose_landmarks:
            return False

        h, w = self.cfg.HEIGHT, self.cfg.WIDTH
        all_landmarks_visible = True

        for index in self.cfg.TARGET_INDICES:
            landmark = pose_landmarks.landmark[index]
            joint_name = self.cfg.JOINT_NAME_MAP.get(index)

            if landmark.visibility >= 0.5:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                if 0 <= cx < w and 0 <= cy < h:
                    depth_m = depth_frame.get_distance(cx, cy)
                    if depth_m > 0:
                        pt3d = rs.rs2_deproject_pixel_to_point(self.intrinsics, [cx, cy], depth_m)
                        self.landmark_points_3d[joint_name] = np.array(pt3d, dtype=float)
                        continue

            self.landmark_points_3d[joint_name] = None
            all_landmarks_visible = False

        return all_landmarks_visible

    def calculate_hand_rotation_matrix(self):
        """Return the hand frame rotation in the RealSense camera frame."""
        required_points = ("L-Wrist", "L-Pinky", "L-Index")
        if any(self.landmark_points_3d[name] is None for name in required_points):
            return None

        p_wrist = self.landmark_points_3d["L-Wrist"]
        p_pinky = self.landmark_points_3d["L-Pinky"]
        p_index = self.landmark_points_3d["L-Index"]

        v1 = p_pinky - p_wrist
        v2 = p_index - p_wrist

        x_axis = np.cross(v2, v1)
        x_norm = np.linalg.norm(x_axis)
        if x_norm < 1e-9:
            return None
        x_axis = x_axis / x_norm

        y_axis = v1 + v2
        y_norm = np.linalg.norm(y_axis)
        if y_norm < 1e-9:
            return None
        y_axis = y_axis / y_norm

        z_axis = np.cross(x_axis, y_axis)
        z_norm = np.linalg.norm(z_axis)
        if z_norm < 1e-9:
            return None
        z_axis = z_axis / z_norm

        return np.column_stack([x_axis, y_axis, z_axis])

    def calculate_arm_pose_6d(self):
        required_points = ("L-Wrist", "L-Pinky", "L-Index", "L-Shoulder")
        if any(self.landmark_points_3d[name] is None for name in required_points):
            return None, None

        p_wrist = self.landmark_points_3d["L-Wrist"]
        p_shoulder = self.landmark_points_3d["L-Shoulder"]

        rotation_matrix = self.calculate_hand_rotation_matrix()
        if rotation_matrix is None:
            return None, None
        euler_angles = self._rotation_matrix_to_euler_angles(rotation_matrix)

        position_camera_m = (p_wrist - p_shoulder) * self.cfg.POSE_SCALING_FACTOR
        position_robot_m = np.array([
            position_camera_m[2],
            -position_camera_m[0],
            -position_camera_m[1],
        ])

        return position_robot_m, euler_angles
