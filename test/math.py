import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# --- 1. 创建画布和3D坐标系 ---
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

# --- 2. 绘制 2-范数单位球 (球体) ---
# 使用球坐标生成点
u = np.linspace(0, 2 * np.pi, 100)
v = np.linspace(0, np.pi, 50)
x_sphere = np.outer(np.cos(u), np.sin(v))
y_sphere = np.outer(np.sin(u), np.sin(v))
z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
ax.plot_surface(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.3, label='2-Norm (Sphere)')

# --- 3. 绘制 无穷范数单位球 (立方体) ---
# 定义立方体的顶点
vertices_cube = [
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
]
# 定义立方体的6个面
faces_cube = [
    [vertices_cube[0], vertices_cube[1], vertices_cube[2], vertices_cube[3]],
    [vertices_cube[4], vertices_cube[5], vertices_cube[6], vertices_cube[7]],
    [vertices_cube[0], vertices_cube[1], vertices_cube[5], vertices_cube[4]],
    [vertices_cube[2], vertices_cube[3], vertices_cube[7], vertices_cube[6]],
    [vertices_cube[1], vertices_cube[2], vertices_cube[6], vertices_cube[5]],
    [vertices_cube[0], vertices_cube[3], vertices_cube[7], vertices_cube[4]]
]
cube = Poly3DCollection(faces_cube, facecolors='lightcoral', linewidths=1, edgecolors='r', alpha=0.2)
ax.add_collection3d(cube)


# --- 4. 绘制 1-范数单位球 (正八面体) ---
# 定义正八面体的顶点
vertices_octa = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]
]
# 定义正八面体的8个三角形面
faces_octa = [
    [vertices_octa[0], vertices_octa[2], vertices_octa[4]],
    [vertices_octa[0], vertices_octa[2], vertices_octa[5]],
    [vertices_octa[0], vertices_octa[3], vertices_octa[4]],
    [vertices_octa[0], vertices_octa[3], vertices_octa[5]],
    [vertices_octa[1], vertices_octa[2], vertices_octa[4]],
    [vertices_octa[1], vertices_octa[2], vertices_octa[5]],
    [vertices_octa[1], vertices_octa[3], vertices_octa[4]],
    [vertices_octa[1], vertices_octa[3], vertices_octa[5]]
]
octahedron = Poly3DCollection(faces_octa, facecolors='lightgreen', linewidths=1, edgecolors='g', alpha=0.6)
ax.add_collection3d(octahedron)


# --- 5. 设置图形属性 ---
ax.set_xlabel('X axis')
ax.set_ylabel('Y axis')
ax.set_zlabel('Z axis')
ax.set_title('Unit Balls for 1, 2, and ∞ Norms in R³')

# 设置坐标轴范围
ax.set_xlim([-1.5, 1.5])
ax.set_ylim([-1.5, 1.5])
ax.set_zlim([-1.5, 1.5])

# 设置视角
ax.view_init(elev=20, azim=30)

# 添加图例
# 由于Poly3DCollection不能直接添加label，我们创建代理对象
import matplotlib.patches as mpatches
legend_patches = [
    mpatches.Patch(color='lightgreen', label='1-Norm (Octahedron)', alpha=0.6),
    mpatches.Patch(color='cyan', label='2-Norm (Sphere)', alpha=0.3),
    mpatches.Patch(color='lightcoral', label='∞-Norm (Cube)', alpha=0.2)
]
ax.legend(handles=legend_patches)


# --- 6. 显示图形 ---
plt.show()