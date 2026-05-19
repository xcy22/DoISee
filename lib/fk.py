import numpy as np


def modified_dh_matrix(alpha, a, d, theta):
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    return np.array([
        [ct, -st, 0, a],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca, d * ca],
        [0, 0, 0, 1],
    ], dtype=float)


class EightAxisArmFK:
    def __init__(self):
        self.dh_params = np.array([
            [0, 0, 117.5, 0],
            [-np.pi / 2, 0, 0, -np.pi / 2],
            [np.pi / 2, 0, 320.5, np.pi / 2],
            [np.pi / 2, 0, 0, np.pi / 2],
            [0, 60, 0, 0],
            [np.pi / 2, 267, 0, 0],
            [-np.pi / 2, 0, 0, -np.pi / 2],
            [-np.pi / 2, 0, 47, -np.pi / 2],
        ], dtype=float)

    def forward_kinematics(self, joint_angles):
        q = np.array(joint_angles, dtype=float)
        if q.shape != (8,):
            raise ValueError("joint_angles must contain exactly 8 values")

        T = np.eye(4)
        for i in range(8):
            alpha, a, d, offset = self.dh_params[i]
            T = T.dot(modified_dh_matrix(alpha, a, d, q[i] + offset))
        return T
