from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
from .config import AppConfig
import time


class RobotController:
    """封装睿尔曼机械臂的控制接口"""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.arm = None
        self.is_connected = False
        self.control_params = cfg.ARM_CONTROL_PARAMS

    def connect(self):
        """连接到机械臂"""
        try:
            print(f"正在连接机械臂 at {self.cfg.ROBOT_ARM_IP}:{self.cfg.ROBOT_ARM_PORT}...")
            self.arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            handle = self.arm.rm_create_robot_arm(self.cfg.ROBOT_ARM_IP, self.cfg.ROBOT_ARM_PORT)

            # 简单延时等待连接稳定
            time.sleep(0.5)

            # 通过获取软件信息来验证连接是否成功
            software_info = self.arm.rm_get_arm_software_info()
            if software_info[0] == 0:
                print(f"机械臂连接成功! ID: {handle.id}, 型号: {software_info[1]['product_version']}")
                self.is_connected = True
                # 设定一个初始安全姿态
                # print("移动到初始姿态...")
                # self.arm.rm_movej([0, 0, 90, 0, 90, 0], 20, 0, 0, 1) # 阻塞运动
                return True
            else:
                print(f"机械臂连接失败，错误码: {software_info[0]}")
                self.arm.rm_delete_robot_arm()
                self.arm = None
                return False

        except Exception as e:
            print(f"连接机械臂时发生异常: {e}")
            return False

    def disconnect(self):
        """断开与机械臂的连接"""
        if self.arm and self.is_connected:
            print("正在断开机械臂连接...")
            self.arm.rm_delete_robot_arm()
            self.is_connected = False
            print("机械臂已断开。")

    def move_to_pose(self, position, euler_angles):
        """发送6D位姿指令到机械臂"""
        if not self.is_connected:
            # print("错误: 机械臂未连接。")
            return

        if position is not None and euler_angles is not None:
            # 组合成控制列表
            control_list = list(position) + list(euler_angles)

            # 使用位姿透传指令
            ret = self.arm.rm_movep_canfd(
                control_list,
                self.control_params['follow'],
                self.control_params['trajectory_mode'],
                self.control_params['radio']
            )
            if ret != 0:
                print(f"发送位姿指令失败，错误码: {ret}")
