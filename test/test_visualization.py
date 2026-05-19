import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_pose_6d(position, rotation_matrix, scale=0.1, title="End-Effector Pose Visualization"):
    """
    绘制3D坐标系来表示末端执行器的6D位姿（位置和姿态）。
    :param position: [x, y, z] 末端位置
    :param rotation_matrix: 3x3 旋转矩阵
    :param scale: 坐标轴的显示长度
    :param title: 图表标题
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # 绘制表示姿态的坐标系
    # 从旋转矩阵中提取每个轴的方向向量
    x_axis = rotation_matrix[:, 0]
    y_axis = rotation_matrix[:, 1]
    z_axis = rotation_matrix[:, 2]

    # 使用quiver函数在指定位置绘制向量
    ax.quiver(*position, *x_axis, color='r', length=scale, label='X-axis')
    ax.quiver(*position, *y_axis, color='g', length=scale, label='Y-axis')
    ax.quiver(*position, *z_axis, color='b', length=scale, label='Z-axis')

    # 绘制一个点表示位置
    ax.scatter(*position, color='k', s=50)

    # 设置坐标轴范围以便更好地观察
    ax.set_xlim([position[0] - scale * 1.5, position[0] + scale * 1.5])
    ax.set_ylim([position[1] - scale * 1.5, position[1] + scale * 1.5])
    ax.set_zlim([position[2] - scale * 1.5, position[2] + scale * 1.5])

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.set_title(title)
    # 设置固定的视角
    ax.view_init(elev=20., azim=-35)
    plt.show()


def euler_to_rotation_matrix(euler_angles):
    """将欧拉角 (Roll, Pitch, Yaw) 转换为旋转矩阵 (ZYX顺序)"""
    R_x = np.array([[1, 0, 0],
                    [0, np.cos(euler_angles[0]), -np.sin(euler_angles[0])],
                    [0, np.sin(euler_angles[0]), np.cos(euler_angles[0])]])

    R_y = np.array([[np.cos(euler_angles[1]), 0, np.sin(euler_angles[1])],
                    [0, 1, 0],
                    [-np.sin(euler_angles[1]), 0, np.cos(euler_angles[1])]])

    R_z = np.array([[np.cos(euler_angles[2]), -np.sin(euler_angles[2]), 0],
                    [np.sin(euler_angles[2]), np.cos(euler_angles[2]), 0],
                    [0, 0, 1]])

    return np.dot(R_z, np.dot(R_y, R_x))


if __name__ == '__main__':
    # --- 示例1: 模拟一个位姿 ---
    # 末端位置在 (0.3, -0.1, 0.5)
    example_position = np.array([0.3, -0.1, 0.5])

    # 姿态: 绕X轴旋转45度 (pi/4)，绕Z轴旋转-30度 (-pi/6)
    example_euler_angles = np.array([np.pi / 4, 0, -np.pi / 6])
    example_rotation_matrix = euler_to_rotation_matrix(example_euler_angles)

    print("示例位置:", example_position)
    print("示例欧拉角 (rad):", example_euler_angles)
    print("转换后的旋转矩阵:\n", example_rotation_matrix)

    # 调用绘图函数
    plot_pose_6d(example_position, example_rotation_matrix, scale=0.2, title="示例位姿")
