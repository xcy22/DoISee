import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_pose(position, rotation_matrix, scale=0.1):
    """
    绘制3D坐标系表示末端位姿
    :param position: [x, y, z] 末端位置
    :param rotation_matrix: 3x3 旋转矩阵
    :param scale: 坐标轴长度
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # 提取坐标轴方向
    x_axis = rotation_matrix[:, 0] * scale
    y_axis = rotation_matrix[:, 1] * scale
    z_axis = rotation_matrix[:, 2] * scale

    # 绘制坐标轴
    ax.quiver(*position, *x_axis, color='r', label='X')
    ax.quiver(*position, *y_axis, color='g', label='Y')
    ax.quiver(*position, *z_axis, color='b', label='Z')

    # 设置图形范围
    ax.set_xlim([position[0] - scale, position[0] + scale])
    ax.set_ylim([position[1] - scale, position[1] + scale])
    ax.set_zlim([position[2] - scale, position[2] + scale])

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    plt.title("End-Effector Pose Visualization")
    plt.show()

# 示例：末端在 (0.5, 0.5, 0.5)，绕X轴旋转90度
position = np.array([0.5, 0.5, 0.5])
rotation_matrix = np.array([
    [1, 0, 0],
    [0, 0, -1],
    [0, 1, 0]
])

plot_pose(position, rotation_matrix, scale=0.2)