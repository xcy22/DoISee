import cv2
import mediapipe as mp
import pyrealsense2 as rs
import numpy as np
import time
import os

# --- 定义我们关心的左臂和左手关节点 ---
# ### 修改1：增加手的关节点定义 ###
LEFT_SHOULDER = 11
LEFT_ELBOW = 13
LEFT_WRIST = 15
LEFT_PINKY = 17
LEFT_INDEX = 19
LEFT_THUMB = 21

# ### 修改2：更新要处理的关节点索引列表 ###
TARGET_INDICES = [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_PINKY, LEFT_INDEX, LEFT_THUMB]

# ### 修改3：更新骨骼连接列表，加入手的连接 ###
TARGET_CONNECTIONS = [
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    # 从手腕连接到几个手指关键点
    (LEFT_WRIST, LEFT_PINKY),
    (LEFT_WRIST, LEFT_INDEX),
    (LEFT_WRIST, LEFT_THUMB)
]


# ### 修改4：重命名函数使其更通用 ###
def draw_target_landmarks(image, landmarks, connections):
    """一个自定义的函数，只绘制我们关心的点和线"""
    h, w, _ = image.shape
    # 绘制关节点
    for index in TARGET_INDICES:
        landmark = landmarks.landmark[index]
        if landmark.visibility < 0.5:
            continue
        cx, cy = int(landmark.x * w), int(landmark.y * h)
        cv2.circle(image, (cx, cy), 5, (0, 255, 0), cv2.FILLED)

    # 绘制连接线
    for connection in connections:
        start_idx, end_idx = connection[0], connection[1]
        start_landmark, end_landmark = landmarks.landmark[start_idx], landmarks.landmark[end_idx]
        if start_landmark.visibility < 0.5 or end_landmark.visibility < 0.5:
            continue
        start_point = (int(start_landmark.x * w), int(start_landmark.y * h))
        end_point = (int(end_landmark.x * w), int(end_landmark.y * h))
        cv2.line(image, start_point, end_point, (0, 255, 0), 2)


# --- 初始化 MediaPipe ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- 初始化 Intel RealSense ---
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)
intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

# --- 用于控制频率的变量 ---
frame_counter = 0
PROCESS_EVERY_N_FRAMES = 3
latest_results = None
last_known_fps = 0

try:
    while True:
        # --- 从 RealSense 获取帧 ---
        frames = pipeline.wait_for_frames()
        align = rs.align(rs.stream.color)
        frames = align.process(frames)
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue
        color_image = np.asanyarray(color_frame.get_data())
        h, w, _ = color_image.shape

        frame_counter += 1

        # --- 频率控制核心逻辑 ---
        if frame_counter % PROCESS_EVERY_N_FRAMES == 0:

            # 计算实时FPS
            curr_time = time.time()
            try:
                fps = 1 / (curr_time - prev_time)
            except NameError:
                fps = 30
            prev_time = curr_time
            last_known_fps = fps

            # 运行姿态检测
            image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)
            latest_results = results

            # 打印坐标信息
            if results.pose_landmarks:
                os.system('cls' if os.name == 'nt' else 'clear')
                print(f"--- Processing Frame #{frame_counter} (FPS: {int(last_known_fps)}) ---")

                # ### 修改5：循环使用新的索引列表，并更新关节点名称字典 ###
                for index in TARGET_INDICES:
                    landmark = results.pose_landmarks.landmark[index]
                    joint_name_map = {
                        11: "L-Shoulder", 13: "L-Elbow", 15: "L-Wrist",
                        17: "L-Pinky", 19: "L-Index", 21: "L-Thumb"
                    }
                    joint_name = joint_name_map.get(index, "Unknown")

                    if landmark.visibility < 0.5:
                        print(f"{joint_name:<12} | Not visible")
                        continue

                    cx, cy = int(landmark.x * w), int(landmark.y * h)
                    depth_m = depth_frame.get_distance(cx, cy)

                    if depth_m > 0:
                        point3D = rs.rs2_deproject_pixel_to_point(intr, [cx, cy], depth_m)
                        print(
                            f"{joint_name:<12} | Pixel(x,y): ({cx:<4}, {cy:<4}) | Space(X,Y,Z): ({point3D[0]:.3f}, {point3D[1]:.3f}, {point3D[2]:.3f})m")
                    else:
                        print(f"{joint_name:<12} | Pixel(x,y): ({cx:<4}, {cy:<4}) | Space(X,Y,Z): No depth data")

        # --- 绘图逻辑（每帧都执行）---
        if latest_results and latest_results.pose_landmarks:
            # ### 修改6：调用更新后的绘制函数 ###
            draw_target_landmarks(color_image, latest_results.pose_landmarks, TARGET_CONNECTIONS)

        cv2.putText(color_image, f"Processing FPS: {int(last_known_fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 0, 255), 2)

        cv2.imshow('Left Arm & Hand 3D Tracking', color_image)

        key = cv2.waitKey(1)
        if key & 0xFF == ord('q') or key == 27:
            cv2.destroyAllWindows()
            break

finally:
    pose.close()
    pipeline.stop()
    print("\nStream stopped.")