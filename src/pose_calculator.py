import numpy as np
import pyrealsense2 as rs
from .config import AppConfig


class PoseCalculator:
    """
    负责将检测到的2D姿态地标和深度数据转换为3D空间坐标，
    并进一步计算出用于控制机械臂的6D位姿（位置+欧拉角）。
    """

    def __init__(self, cfg: AppConfig, camera_intrinsics):
        self.cfg = cfg
        self.intrinsics = camera_intrinsics
        self.landmark_points_3d = {name: None for name in cfg.JOINT_NAME_MAP.values()}

    def _rotation_matrix_to_euler_angles(self, R):
        """从旋转矩阵计算欧拉角 (ZYX顺序)"""
        sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        singular = sy < 1e-6
        if not singular:
            x = np.arctan2(R[2, 1], R[2, 2])
            y = np.arctan2(-R[2, 0], sy)
            z = np.arctan2(R[1, 0], R[0, 0])
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(-R[2, 0], sy)
            z = 0
        return np.array([x, y, z])

    def update_landmarks_3d(self, pose_landmarks, depth_frame):
        """从姿态结果和深度帧更新所有目标关节点的3D坐标"""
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
                        self.landmark_points_3d[joint_name] = np.array(pt3d)
                        continue

            # 如果任何一个关节点不可见或无深度，则标记为失败
            self.landmark_points_3d[joint_name] = None
            all_landmarks_visible = False

        return all_landmarks_visible

    def calculate_arm_pose_6d(self):
        """
        根据更新后的3D关节点坐标，计算机械臂末端的6D位姿。
        返回 (位置, 欧拉角) 的元组，如果计算失败则返回 (None, None)。
        """
        # 确保所有需要的点都已成功更新
        required_points = ["L-Wrist", "L-Pinky", "L-Index", "L-Shoulder"]
        for point_name in required_points:
            if self.landmark_points_3d[point_name] is None:
                # print(f"警告: 关节点 '{point_name}' 的3D坐标缺失，无法计算位姿。")
                return None, None

        p_wrist = self.landmark_points_3d["L-Wrist"]
        p_pinky = self.landmark_points_3d["L-Pinky"]
        p_index = self.landmark_points_3d["L-Index"]
        p_shoulder = self.landmark_points_3d["L-Shoulder"]

        # --- 坐标系变换和姿态计算 ---
        # 原始坐标系(Realsense): X向右, Y向下, Z向前
        # 机械臂坐标系(通常): X向前, Y向左, Z向上
        # 我们这里定义一个中间坐标系: X(v2xv1), Y(v1+v2), Z(YxX) - 手掌向外
        # 注意：这里的坐标系转换需要根据实际机械臂的基坐标系进行精确调整

        # 1. 计算姿态 (Orientation)
        v1 = p_pinky - p_wrist
        v2 = p_index - p_wrist

        # 定义手的姿态坐标系
        x_axis = np.cross(v2, v1)
        x_axis /= np.linalg.norm(x_axis)

        y_axis = v1 + v2
        y_axis /= np.linalg.norm(y_axis)

        z_axis = np.cross(x_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis)

        rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
        euler_angles = self._rotation_matrix_to_euler_angles(rotation_matrix)

        # 2. 计算位置 (Position)
        # 以肩部为参考原点，计算手腕的相对位置，并进行缩放
        position = (p_wrist - p_shoulder) * self.cfg.POSE_SCALING_FACTOR

        # --- 坐标系映射 ---
        # 这是一个关键步骤，需要将计算出的位姿映射到机械臂的基坐标系
        # 示例映射：(假设机械臂基座 X向前, Y向左, Z向上)
        # RealSense(x,y,z) -> Robot(z, -x, -y)
        final_position = np.array([position[2], -position[0], -position[1]])

        # 欧拉角的映射也可能需要调整，这里暂时保持不变
        final_euler_angles = euler_angles

        return final_position, final_euler_angles
