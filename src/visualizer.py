import cv2
import numpy as np
from .config import AppConfig
from .mediapipe_compat import get_pose_connections


class Visualizer:
    """负责创建和更新OpenCV可视化界面"""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.pose_connections = get_pose_connections()

    def _draw_skeleton_and_landmarks(self, image, landmarks):
        """内部方法，在图像上绘制完整的骨骼和所有关节点，并高亮目标"""
        if not landmarks:
            return

        h, w, _ = image.shape

        # 绘制全身的连接线
        for conn in self.pose_connections:
            start_lm = landmarks.landmark[conn[0]]
            end_lm = landmarks.landmark[conn[1]]
            if start_lm.visibility < 0.5 or end_lm.visibility < 0.5:
                continue
            start_pt = (int(start_lm.x * w), int(start_lm.y * h))
            end_pt = (int(end_lm.x * w), int(end_lm.y * h))
            cv2.line(image, start_pt, end_pt, self.cfg.CONNECTION_COLOR, self.cfg.CONNECTION_THICKNESS)

        # 绘制所有的关节点，并对目标进行高亮
        for index, lm in enumerate(landmarks.landmark):
            if lm.visibility < 0.5:
                continue
            cx, cy = int(lm.x * w), int(lm.y * h)

            color = self.cfg.DEFAULT_LANDMARK_COLOR
            radius = self.cfg.DEFAULT_LANDMARK_RADIUS
            if index in self.cfg.TARGET_INDICES:
                color = self.cfg.HIGHLIGHT_LANDMARK_COLOR
                radius = self.cfg.HIGHLIGHT_LANDMARK_RADIUS

            cv2.circle(image, (cx, cy), radius, color, cv2.FILLED)

    def _colorize_depth_map(self, depth_frame):
        """将深度帧转换为伪彩色图像"""
        depth_image = np.asanyarray(depth_frame.get_data())
        depth_colormap = cv2.convertScaleAbs(depth_image,
                                             alpha=255.0 / (self.cfg.DEPTH_VISUALIZATION_MAX_METERS * 1000))
        depth_colormap = cv2.applyColorMap(depth_colormap, cv2.COLORMAP_JET)
        return depth_colormap

    def _create_data_panel(self, height, landmark_data_3d, fps):
        """创建用于显示3D坐标和FPS的数据面板"""
        panel = np.full((height, self.cfg.DATA_PANEL_WIDTH, 3), self.cfg.DATA_PANEL_BG_COLOR, dtype=np.uint8)

        cv2.putText(panel, "3D Tracking Data", (10, 30), self.font, 0.9, self.cfg.DATA_HEADER_COLOR, 2)
        cv2.putText(panel, f"FPS: {int(fps)}", (self.cfg.DATA_PANEL_WIDTH - 150, 30), self.font, 0.9,
                    self.cfg.DATA_HEADER_COLOR, 2)
        cv2.line(panel, (0, 45), (self.cfg.DATA_PANEL_WIDTH, 45), self.cfg.DATA_HEADER_COLOR, 1)

        y_pos = 70
        if landmark_data_3d:
            for joint_name, coords in landmark_data_3d.items():
                if coords is not None:
                    text = f"{joint_name:<12} | X:{coords[0]:.2f} Y:{coords[1]:.2f} Z:{coords[2]:.2f}m"
                    color = self.cfg.DATA_FONT_COLOR
                else:
                    text = f"{joint_name:<12} | Not visible"
                    color = (100, 100, 100)

                cv2.putText(panel, text, (10, y_pos), self.cfg.DATA_FONT, self.cfg.DATA_FONT_SCALE, color, 1)
                y_pos += self.cfg.DATA_LINE_HEIGHT
        return panel

    def create_dashboard(self, color_image, depth_frame, landmarks, landmark_data_3d, fps):
        """创建完整的仪表盘视图"""
        rgb_display = color_image.copy()
        self._draw_skeleton_and_landmarks(rgb_display, landmarks)

        depth_display = self._colorize_depth_map(depth_frame)
        self._draw_skeleton_and_landmarks(depth_display, landmarks)

        image_stack = np.vstack((rgb_display, depth_display))
        panel_height = self.cfg.HEIGHT * 2
        data_panel = self._create_data_panel(panel_height, landmark_data_3d, fps)

        dashboard = np.hstack((image_stack, data_panel))
        return dashboard
