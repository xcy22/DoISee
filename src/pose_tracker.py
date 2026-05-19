import cv2
from .config import AppConfig
from .mediapipe_compat import get_pose_module

class PoseTracker:
    """封装MediaPipe Pose模型，用于处理图像并返回姿态结果"""
    def __init__(self, cfg: AppConfig):
        pose_module = get_pose_module()
        self.pose = pose_module.Pose(
            model_complexity=cfg.MODEL_COMPLEXITY,
            min_detection_confidence=cfg.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.MIN_TRACKING_CONFIDENCE
        )

    def process_image(self, image):
        """处理单张图像，返回姿态地标"""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False # 提高性能
        results = self.pose.process(image_rgb)
        image_rgb.flags.writeable = True
        return results

    def close(self):
        """释放模型资源"""
        self.pose.close()
