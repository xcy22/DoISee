import asyncio
import cv2
import logging
import time
import numpy as np

# 从src文件夹中导入我们重构的模块
from src.config import AppConfig
from src.camera_manager import RealSenseCamera
from src.pose_tracker import PoseTracker
from src.pose_calculator import PoseCalculator
from src.client import ArmCommandError, ArmWebSocketClient, DEFAULT_ARM_WS_URL
from src.visualizer import Visualizer


ARM_WS_URL = DEFAULT_ARM_WS_URL
REQUEST_TIMEOUT = 10.0
STATE_TIMEOUT = 5.0
LINEAR_VEL = 5.0
LINEAR_ACC = 10.0
ANGULAR_VEL = 5.0
ANGULAR_ACC = 10.0


async def main():
    """项目主函数"""
    print("正在初始化...")
    cfg = AppConfig()

    # --- 1. 初始化所有模块 ---
    camera = RealSenseCamera(cfg)
    tracker = PoseTracker(cfg)
    calculator = PoseCalculator(cfg, camera.intrinsics)
    visualizer = Visualizer(cfg)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # --- 3. 初始化循环变量 ---
    frame_counter = 0
    last_known_fps = 0
    prev_time = time.time()
    latest_pose_results = None

    print("\n初始化完成，进入主循环。按 'q' 或 'ESC' 键退出。")

    try:
        async with ArmWebSocketClient(ARM_WS_URL, request_timeout=REQUEST_TIMEOUT) as client:
            try:
                await client.wait_state(timeout=STATE_TIMEOUT)
                print("机械臂已连接，开始运行。")
            except TimeoutError:
                print("未收到机械臂状态推送，继续尝试控制。")

            while True:
                # --- a. 获取相机数据 ---
                success, depth_frame, color_image = camera.wait_for_frames()
                if not success:
                    print("获取相机数据失败，跳过此帧。")
                    continue

                frame_counter += 1

                # --- b. 姿态估计 (按设定频率) ---
                if frame_counter % cfg.PROCESS_EVERY_N_FRAMES == 0:
                    # 更新FPS
                    curr_time = time.time()
                    elapsed = curr_time - prev_time
                    last_known_fps = 1 / elapsed if elapsed > 0 else 0
                    prev_time = curr_time

                    # 处理图像获取姿态
                    pose_results = tracker.process_image(color_image)
                    latest_pose_results = pose_results.pose_landmarks

                    # --- c. 计算3D坐标和6D位姿 ---
                    if latest_pose_results:
                        # 更新所有关节点的3D坐标
                        all_visible = calculator.update_landmarks_3d(pose_results.pose_landmarks, depth_frame)

                        if all_visible:
                            # 计算最终的6D位姿
                            position, euler_angles = calculator.calculate_arm_pose_6d()

                            # --- d. 控制机械臂 ---
                            if position is not None and euler_angles is not None:
                                target = [
                                    float(position[0]),
                                    float(position[1]),
                                    float(position[2]),
                                    float(euler_angles[0]),
                                    float(euler_angles[1]),
                                    float(euler_angles[2]),
                                ]
                                # 测试阶段：暂不下发运动指令
                                # await client.movel(
                                #     target,
                                #     linear_vel=LINEAR_VEL,
                                #     linear_acc=LINEAR_ACC,
                                #     angular_vel=ANGULAR_VEL,
                                #     angular_acc=ANGULAR_ACC,
                                # )

                # --- e. 可视化 ---
                # 每帧都进行可视化，以获得流畅的视觉效果
                dashboard = visualizer.create_dashboard(
                    color_image,
                    depth_frame,
                    latest_pose_results,
                    calculator.landmark_points_3d,  # 传递最新的3D坐标用于显示
                    last_known_fps
                )
                cv2.imshow('Real-time Robot Control Dashboard', dashboard)

                key = cv2.waitKey(1)
                if key & 0xFF == ord('q') or key == 27:
                    print("\n收到退出指令。")
                    break

    except ArmCommandError as exc:
        print(f"机械臂命令失败: code={exc.code}, ms={exc.message}")
        print("完整响应:", exc.response)
    except KeyboardInterrupt:
        print("\n程序被手动中断。")
    finally:
        # --- 4. 清理和资源释放 ---
        print("正在清理资源...")
        cv2.destroyAllWindows()
        camera.stop()
        tracker.close()
        print("所有资源已释放，程序结束。")


if __name__ == '__main__':
    asyncio.run(main())
