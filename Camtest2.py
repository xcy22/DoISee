import cv2
import mediapipe as mp
import pyrealsense2 as rs
import numpy as np
import time

from fontTools.misc.plistlib import end_data


# ==============================================================================
# 1. 配置中心 (Configuration Center)
# ==============================================================================
class AppConfig:
    """配置类，存储所有硬编码的参数"""
    # --- 关节点定义 ---
    LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST = 11, 13, 15
    LEFT_PINKY, LEFT_INDEX, LEFT_THUMB = 17, 19, 21

    # --- 追踪目标定义  ---
    TARGET_INDICES = [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_PINKY, LEFT_INDEX, LEFT_THUMB]
    # TARGET_CONNECTIONS 不再用于绘图，但保留以明确数据关联
    TARGET_CONNECTIONS = [
        (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
        (LEFT_WRIST, LEFT_PINKY), (LEFT_WRIST, LEFT_INDEX), (LEFT_WRIST, LEFT_THUMB)
    ]

    JOINT_NAME_MAP = {
        11: "L-Shoulder", 13: "L-Elbow", 15: "L-Wrist",
        17: "L-Pinky", 19: "L-Index", 21: "L-Thumb"
    }

    # --- RealSense相机配置 ---
    WIDTH, HEIGHT, FPS = 640, 480, 30

    # --- MediaPipe配置 ---
    MODEL_COMPLEXITY = 0
    MIN_DETECTION_CONFIDENCE = 0.5
    MIN_TRACKING_CONFIDENCE = 0.5

    # --- 性能配置 ---
    PROCESS_EVERY_N_FRAMES = 3

    # --- 可视化配置 ---
    # 主视图
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.8
    FONT_COLOR = (255, 255, 255)  # BGR: White
    LINE_THICKNESS = 2

    ### --- 修改点 1: 区分不同关节点的颜色和大小 --- ###
    # 高亮的关节点 (我们的目标)
    HIGHLIGHT_LANDMARK_COLOR = (0, 255, 0)  # 绿色
    HIGHLIGHT_LANDMARK_RADIUS = 6
    # 其他默认关节点
    DEFAULT_LANDMARK_COLOR = (255, 255, 255)  # 白色
    DEFAULT_LANDMARK_RADIUS = 3
    # 连接线颜色
    CONNECTION_COLOR = (200, 150, 100)  # 淡蓝色
    CONNECTION_THICKNESS = 2
    DEPTH_VISUALIZATION_MAX_METERS = 3.0

    # 数据面板
    DATA_PANEL_WIDTH = 450
    DATA_PANEL_BG_COLOR = (25, 25, 25)
    DATA_FONT = cv2.FONT_HERSHEY_PLAIN
    DATA_FONT_SCALE = 1.4
    DATA_FONT_COLOR = (240, 240, 240)
    DATA_LINE_HEIGHT = 25
    DATA_HEADER_COLOR = (100, 255, 100)


# ==============================================================================
# 2. 相机管理器 (Camera Manager) - 无需修改
# ==============================================================================
class RealSenseCamera:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, cfg.WIDTH, cfg.HEIGHT, rs.format.z16, cfg.FPS)
        config.enable_stream(rs.stream.color, cfg.WIDTH, cfg.HEIGHT, rs.format.bgr8, cfg.FPS)
        print("正在启动RealSense相机...")
        profile = self.pipeline.start(config)
        self.intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.align = rs.align(rs.stream.color)
        print("相机已启动。")

    def wait_for_frames(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            return False, None, None, None
        color_image = np.asanyarray(color_frame.get_data())
        return True, depth_frame, color_frame, color_image

    def stop(self):
        print("正在停止相机数据流...")
        self.pipeline.stop()


# ==============================================================================
# 3. 姿态追踪器 (Pose Tracker) - 无需修改
# ==============================================================================
class PoseTracker:
    def __init__(self, cfg: AppConfig):
        self.pose = mp.solutions.pose.Pose(
            model_complexity=cfg.MODEL_COMPLEXITY,
            min_detection_confidence=cfg.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.MIN_TRACKING_CONFIDENCE
        )

    def process_image(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.pose.process(image_rgb)

    def close(self):
        self.pose.close()


# ==============================================================================
# 4. 可视化工具 (Visualizer)
# ==============================================================================
class Visualizer:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    ### --- 修改点 2: 更新绘图逻辑以显示所有点和线 --- ###
    def _draw_skeleton_and_landmarks(self, image, landmarks):
        """内部方法，在图像上绘制完整的骨骼和所有关节点，并高亮目标"""
        h, w, _ = image.shape

        # 绘制全身的连接线
        # 使用MediaPipe内置的全身连接定义
        for conn in mp.solutions.pose.POSE_CONNECTIONS:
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

            # 判断当前点是否为我们需要高亮的目标点
            if index in self.cfg.TARGET_INDICES:
                color = self.cfg.HIGHLIGHT_LANDMARK_COLOR
                radius = self.cfg.HIGHLIGHT_LANDMARK_RADIUS
            else:
                color = self.cfg.DEFAULT_LANDMARK_COLOR
                radius = self.cfg.DEFAULT_LANDMARK_RADIUS

            cv2.circle(image, (cx, cy), radius, color, cv2.FILLED)

    def _colorize_depth_map(self, depth_frame):
        depth_image = np.asanyarray(depth_frame.get_data())
        depth_colormap = cv2.convertScaleAbs(depth_image, alpha=255.0 / self.cfg.DEPTH_VISUALIZATION_MAX_METERS / 1000)
        depth_colormap = cv2.applyColorMap(depth_colormap, cv2.COLORMAP_JET)
        return depth_colormap

    def _create_data_panel(self, height, landmark_data, fps):
        panel = np.full((height, self.cfg.DATA_PANEL_WIDTH, 3), self.cfg.DATA_PANEL_BG_COLOR, dtype=np.uint8)
        cv2.putText(panel, "3D Tracking Data", (10, 30), self.cfg.FONT, 0.9, self.cfg.DATA_HEADER_COLOR, 2)
        cv2.putText(panel, f"FPS: {int(fps)}", (self.cfg.DATA_PANEL_WIDTH - 150, 30), self.cfg.FONT, 0.9,
                    self.cfg.DATA_HEADER_COLOR, 2)
        cv2.line(panel, (0, 45), (self.cfg.DATA_PANEL_WIDTH, 45), self.cfg.DATA_HEADER_COLOR, 1)

        if landmark_data:
            y_pos = 70
            for line_info in landmark_data:
                cv2.putText(panel, line_info['text'], (10, y_pos), self.cfg.DATA_FONT, self.cfg.DATA_FONT_SCALE,
                            line_info['color'], 1)
                y_pos += self.cfg.DATA_LINE_HEIGHT
        return panel

    def create_dashboard(self, color_image, depth_frame, landmarks, landmark_data, fps):
        rgb_display = color_image.copy()
        if landmarks:
            self._draw_skeleton_and_landmarks(rgb_display, landmarks)

        depth_display = self._colorize_depth_map(depth_frame)
        if landmarks:
            self._draw_skeleton_and_landmarks(depth_display, landmarks)

        image_stack = np.vstack((rgb_display, depth_display))
        panel_height = self.cfg.HEIGHT * 2
        data_panel = self._create_data_panel(panel_height, landmark_data, fps)
        dashboard = np.hstack((image_stack, data_panel))
        return dashboard


# ==============================================================================
# 5. 主函数 (Main Logic) - 无需修改
# ==============================================================================
def main():
    cfg = AppConfig()
    camera = RealSenseCamera(cfg)
    tracker = PoseTracker(cfg)
    visualizer = Visualizer(cfg)

    frame_counter, last_known_fps = 0, 0
    latest_results, last_known_landmark_data = None, []
    prev_time = time.time()


    arm_info = [[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]]
    arm_info_temp = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    arm_info_flag = [0,0,0,0,0,0]
    try:
        while True:
            success, depth_frame, color_frame, color_image = camera.wait_for_frames()
            if not success: continue

            frame_counter += 1

            if frame_counter % cfg.PROCESS_EVERY_N_FRAMES == 0:
                curr_time = time.time()
                fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
                prev_time = curr_time
                last_known_fps = fps

                results = tracker.process_image(color_image)
                latest_results = results

                landmark_data_for_panel = []
                if results.pose_landmarks:
                    h, w = cfg.HEIGHT, cfg.WIDTH
                    for index in cfg.TARGET_INDICES:
                        landmark = results.pose_landmarks.landmark[index]
                        joint_name = cfg.JOINT_NAME_MAP.get(index, "Unknown")

                        text_line = f"{joint_name:<12} | Not visible"
                        color = (100, 100, 100)

                        if landmark.visibility >= 0.5:
                            cx, cy = int(landmark.x * w), int(landmark.y * h)
                            if 0 <= cx < w and 0 <= cy < h:
                                depth_m = depth_frame.get_distance(cx, cy)
                                if depth_m > 0:
                                    pt3d = rs.rs2_deproject_pixel_to_point(camera.intrinsics, [cx, cy], depth_m)
                                    if joint_name == "L-Shoulder":
                                        arm_info_temp[0] = pt3d
                                        arm_info_flag[0] = 1
                                    elif joint_name == "L-Elbow":
                                        arm_info_temp[1] = pt3d
                                        arm_info_flag[1] = 1
                                    elif joint_name == "L-Wrist":
                                        arm_info_temp[2] = pt3d
                                        arm_info_flag[2] = 1
                                    elif joint_name == "L-Pinky":
                                        arm_info_temp[3] = pt3d
                                        arm_info_flag[3] = 1
                                    elif joint_name == "L-Index":
                                        arm_info_temp[4] = pt3d
                                        arm_info_flag[4] = 1
                                    elif joint_name == "L-Thumb":
                                        arm_info_temp[5] = pt3d
                                        arm_info_flag[5] = 1


                                    #print(joint_name,type(pt3d))
                                    text_line = f"{joint_name:<12} | X:{pt3d[0]:.2f} Y:{pt3d[1]:.2f} Z:{pt3d[2]:.2f}m"
                                    color = cfg.DATA_FONT_COLOR
                                else:
                                    text_line = f"{joint_name:<12} | No depth data"
                            else:
                                text_line = f"{joint_name:<12} | Out of Bounds"

                        landmark_data_for_panel.append({'text': text_line, 'color': color})
                    last_known_landmark_data = landmark_data_for_panel
                    print(arm_info_flag)
                    if arm_info_flag == [1,1,1,1,1,1]:
                        arm_info = arm_info_temp


                        P1 = np.array([arm_info[2][0], arm_info[2][1], arm_info[2][2]])
                        P2 = np.array([arm_info[3][0], arm_info[3][1], arm_info[3][2]])
                        P3 = np.array([arm_info[4][0], arm_info[4][1], arm_info[4][2]])
                        P4 = np.array([arm_info[2][0], arm_info[2][1], arm_info[2][2]])

                        # 计算局部坐标系基向量
                        v1 = P2 - P1
                        v2 = P3 - P1
                        z_axis = v1+v2
                        z_axis /= np.linalg.norm(z_axis)  # 归一化
                        x_axis = np.cross(v1, v2)

                        x_axis = x_axis / np.linalg.norm(x_axis)
                        y_axis = np.cross(z_axis, x_axis)

                        # 构建旋转矩阵
                        R = np.column_stack([x_axis, y_axis, z_axis])

                        # 转换为欧拉角（ZYX顺序）
                        def rotation_matrix_to_euler_angles(R):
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

                        euler_angles = rotation_matrix_to_euler_angles(R)
                        print("Roll (X), Pitch (Y), Yaw (Z):", euler_angles)
                    arm_info_flag = [0,0,0,0,0,0]

            dashboard_view = visualizer.create_dashboard(
                color_image,
                depth_frame,
                latest_results.pose_landmarks if latest_results else None,
                last_known_landmark_data,
                last_known_fps
            )

            cv2.imshow('3D Pose Tracking Dashboard', dashboard_view)
            key = cv2.waitKey(1)
            if key & 0xFF == ord('q') or key == 27:
                cv2.destroyAllWindows()
                break

    finally:
        tracker.close()
        camera.stop()
        print("\n程序已结束，所有资源已释放。")


if __name__ == '__main__':
    main()