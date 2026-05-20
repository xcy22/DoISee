import cv2

# ==============================================================================
# 项目配置中心 (Configuration Center)
# ==============================================================================

class AppConfig:
    """配置类，存储所有硬编码的参数"""

    # --- 机械臂配置 ---
    ROBOT_ARM_IP = "192.168.1.19"
    ROBOT_ARM_PORT = 8080
    # 位姿透传(CANFD) rm_movep_canfd 的参数
    # follow: bool -> true-高跟随,false-低跟随
    # trajectory_mode: int -> 0-完全透传, 1-曲线拟合, 2-滤波
    # radio: int -> 模式1下为平滑系数(0-100), 模式2下为滤波参数(0-1000)
    ARM_CONTROL_PARAMS = {
        'follow': False,
        'trajectory_mode': 2,
        'radio': 60
    }
    # 将人手臂的运动映射到机械臂工作空间的缩放比例
    # todo；根据实际测试调整这个值，过大可能导致机械臂运动过快，过小可能无法充分利用机械臂的工作空间。
    POSE_SCALING_FACTOR = 1.3

    # --- 关节点定义 ---
    LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST = 11, 13, 15
    LEFT_PINKY, LEFT_INDEX, LEFT_THUMB = 17, 19, 21

    # --- 追踪目标定义 ---
    TARGET_INDICES = [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_PINKY, LEFT_INDEX, LEFT_THUMB]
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
    PROCESS_EVERY_N_FRAMES = 3  # 每隔3帧处理一次，降低计算压力

    # --- 可视化配置 ---
    # 主视图
    HIGHLIGHT_LANDMARK_COLOR = (0, 255, 0)
    HIGHLIGHT_LANDMARK_RADIUS = 6
    DEFAULT_LANDMARK_COLOR = (255, 255, 255)
    DEFAULT_LANDMARK_RADIUS = 3
    CONNECTION_COLOR = (200, 150, 100)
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
