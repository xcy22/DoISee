import pyrealsense2 as rs
import numpy as np
from .config import AppConfig


class RealSenseCamera:
    """管理Intel RealSense相机的连接和数据帧获取"""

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
        """等待并获取对齐后的颜色帧和深度帧"""
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)
            aligned_frames = self.align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                return False, None, None

            color_image = np.asanyarray(color_frame.get_data())
            return True, depth_frame, color_image
        except RuntimeError as e:
            print(f"无法从相机获取帧: {e}")
            return False, None, None

    def stop(self):
        """停止相机数据流"""
        print("正在停止相机数据流...")
        self.pipeline.stop()
