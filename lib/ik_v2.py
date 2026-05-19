import numpy as np

# 全解析法求解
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
    ])

def R_x(theta):
    return np.array([
        [1, 0, 0],
        [0, np.cos(theta), -np.sin(theta)],
        [0, np.sin(theta), np.cos(theta)]
    ])

def R_y(theta):
    return np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)]
    ])

def R_z(theta):
    return np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])

class SevenDOFArmIK:
    def __init__(self):
        """
        根据 fk.py 中的 MDH 参数，提炼几何长度。
        需要从正运动学中提炼出肩心到肘部、肘部到腕心的等效长度。
        """
        # 与 fk.py 保持一致的 MDH 参数
        mdh_table = [
            [0, 0, 117.5, 0],
            [-np.pi / 2, 0, 0, -np.pi / 2],
            [np.pi / 2, 0, 320.5, np.pi / 2],
            [np.pi / 2, 0, 0, np.pi / 2],
            [0, 60, 0, 0],
            [np.pi / 2, 267, 0, 0],
            [-np.pi / 2, 0, 0, -np.pi / 2],
            [-np.pi / 2, 0, 47, -np.pi / 2],
        ]
        self.dh_params = np.array(mdh_table, dtype=float)

        # 从 DH 表中提取几何尺寸，避免同一参数在多处重复维护。
        self.d1 = float(self.dh_params[0, 2])
        self.d3 = float(self.dh_params[2, 2])
        self.a5 = float(self.dh_params[4, 1])
        self.a6 = float(self.dh_params[5, 1])
        self.d8 = float(self.dh_params[7, 2]) # 手法兰前端偏移

        # 每个关节的活动范围(rad)，可按实际机械结构修改
        # 关节4/5为耦合关节，且需要保持负角，故默认上限为0。
        self.joint_limits = np.array([
            [-np.deg2rad(90.0), np.deg2rad(50.0)],  # q1
            [-np.deg2rad(30.0), np.deg2rad(90.0)],  # q2
            [-np.deg2rad(180.0), np.deg2rad(180.0)],  # q3
            [-np.deg2rad(90.0), 0.0],                # q4
            [-np.deg2rad(90.0), 0.0],                # q5
            [-np.deg2rad(50.0), np.deg2rad(50.0)],  # q6
            [-np.deg2rad(50.0), np.deg2rad(50.0)],  # q7
            [-np.deg2rad(360.0), np.deg2rad(360.0)],  # q8
        ], dtype=float)

    def set_joint_limits_deg(self, limits_deg):
        """
        设置关节活动范围(单位: 度)。
        limits_deg: 8x2 列表，每项为 [min_deg, max_deg]
        """
        if limits_deg.shape != (8, 2):
            raise ValueError("limits_deg must have shape (8, 2)")
        limits = np.deg2rad(limits_deg)

        # 确保每个关节下限<=上限
        if np.any(limits[:, 0] > limits[:, 1]):
            raise ValueError("关节范围无效：存在 min > max")

        # 强制关节4/5维持负角约束
        limits[3, 1] = min(limits[3, 1], 0.0)
        limits[4, 1] = min(limits[4, 1], 0.0)

        self.joint_limits = limits

    def _clip_joint(self, idx, val):
        return float(np.clip(val, self.joint_limits[idx, 0], self.joint_limits[idx, 1]))

    def _is_within_joint_limit(self, idx, val, eps=1e-9):
        low, high = self.joint_limits[idx]
        return low - eps <= val <= high + eps

    def _assert_joint_limits(self, q_full, eps=1e-9):
        violations = []
        for idx, val in enumerate(q_full):
            low, high = self.joint_limits[idx]
            if val < low - eps or val > high + eps:
                violations.append(
                    f"q{idx + 1}={val:.6g} not in [{low:.6g}, {high:.6g}]"
                )

        if violations:
            raise ValueError("IK解析解超出关节限位：" + "; ".join(violations))

    def _angle_variants_in_limit(self, angle, joint_idx, turns=2):
        variants = []
        bases = (float(angle), self._wrap_to_pi(float(angle)))
        for base in bases:
            for k in range(-turns, turns + 1):
                val = base + 2.0 * np.pi * k
                if self._is_within_joint_limit(joint_idx, val):
                    variants.append(float(val))

        unique = []
        for val in variants:
            if not any(abs(val - old) < 1e-9 for old in unique):
                unique.append(val)
        return unique

    def get_shoulder_center(self):
        """
        根据构型，如果没有基座移动，肩心在基座系下是固定的。
        """
        return np.array([0, 0, self.d1]) # 肩心通常由 d1 决定，d3 是肩心到肘部的距离

    def get_wrist_center(self, T_target):
        """
        由末端位姿反推腕心坐标
        P_w = P_end - R_end * [0, 0, d8]^T
        """
        R_end = T_target[0:3, 0:3]
        P_end = T_target[0:3, 3]
        
        # 假设末端 Z 轴方向为工具前向
        offset = np.array([0, 0, self.d8])
        P_w = P_end - R_end.dot(offset)
        return P_w

    def solve_elbow_angle(self, L):
        """
        传入肩心到腕心距离 L，按“等夹角三段链”求耦合关节4、5。

        几何假设（共面）：
        - 三段长度依次为 l1=d3, l2=a5, l3=a6
        - 相邻转角相等：angle(d3,a5)=angle(a5,a6)=phi
        - 关节耦合：q4=q5=-phi (负角约束)

        令 c = cos(phi)，则
            L^2 = |l1 + l2*e^{j*phi} + l3*e^{j*2phi}|^2
        可化为关于 c 的二次方程：
            A*c^2 + B*c + C = 0
        其中：
            A = 4*l1*l3
            B = 2*(l1*l2 + l2*l3)
            C = l1^2 + l2^2 + l3^2 - 2*l1*l3 - L^2
        """
        l1 = self.d3
        l2 = self.a5
        l3 = self.a6

        A = 4.0 * l1 * l3
        B = 2.0 * (l1 * l2 + l2 * l3)
        C = l1**2 + l2**2 + l3**2 - 2.0 * l1 * l3 - L**2

        # 解二次方程 A*c^2 + B*c + C = 0
        disc = B**2 - 4.0 * A * C
        if disc < -1e-9:
            raise ValueError("肩心到腕心距离超出等夹角三段链的可达范围")
        disc = max(disc, 0.0)
        sqrt_disc = np.sqrt(disc)

        c_candidates = [
            (-B + sqrt_disc) / (2.0 * A),
            (-B - sqrt_disc) / (2.0 * A),
        ]

        # 从候选解里选取物理可行解（|c|<=1），并按关节4/5限位筛选。
        q_candidates = []
        for c in c_candidates:
            if -1.0 - 1e-9 <= c <= 1.0 + 1e-9:
                phi = float(np.arccos(np.clip(c, -1.0, 1.0)))
                q4 = -phi
                q5 = q4
                if self._is_within_joint_limit(3, q4) and self._is_within_joint_limit(4, q5):
                    q_candidates.append((phi, q4, q5))

        if not q_candidates:
            raise ValueError("没有满足关节4/5限位的肘部耦合解")

        _, q4, q5 = min(q_candidates, key=lambda item: item[0])
        
        return q4, q5

    def _forward_all(self, joint_angles):
        """
        返回从基座到每个关节后的齐次变换列表（共8个）。
        """
        Ts = []
        T = np.eye(4)
        for i in range(8):
            alpha = self.dh_params[i, 0]
            a = self.dh_params[i, 1]
            d = self.dh_params[i, 2]
            theta = joint_angles[i] + self.dh_params[i, 3]
            T = T.dot(modified_dh_matrix(alpha, a, d, theta))
            Ts.append(T.copy())
        return Ts

    def _pose_residual(self, q_full, T_target):
        T_cur = self._forward_all(q_full)[-1]
        p_cur = T_cur[0:3, 3]
        p_tgt = T_target[0:3, 3]
        R_cur = T_cur[0:3, 0:3]
        R_tgt = T_target[0:3, 0:3]

        # SO(3)对数映射误差：e_rot = log(R_tgt * R_cur^T)
        R_err = R_tgt.dot(R_cur.T)
        tr = np.trace(R_err)
        cos_theta = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
        theta = np.arccos(cos_theta)

        if theta < 1e-9:
            e_rot = np.zeros(3)
        else:
            sin_theta = np.sin(theta)
            if abs(sin_theta) < 1e-7:
                # 接近pi时使用对角元素近似提取轴
                axis = np.array([
                    np.sqrt(max((R_err[0, 0] + 1.0) * 0.5, 0.0)),
                    np.sqrt(max((R_err[1, 1] + 1.0) * 0.5, 0.0)),
                    np.sqrt(max((R_err[2, 2] + 1.0) * 0.5, 0.0)),
                ])
                if np.linalg.norm(axis) < 1e-9:
                    axis = np.array([1.0, 0.0, 0.0])
                axis = axis / np.linalg.norm(axis)
                e_rot = theta * axis
            else:
                e_rot = (theta / (2.0 * sin_theta)) * np.array([
                    R_err[2, 1] - R_err[1, 2],
                    R_err[0, 2] - R_err[2, 0],
                    R_err[1, 0] - R_err[0, 1],
                ])
        return np.concatenate([p_cur - p_tgt, e_rot])

    def _pose_error_norms(self, q_full, T_target):
        residual = self._pose_residual(q_full, T_target)
        pos_err = float(np.linalg.norm(residual[0:3]))
        rot_err = float(np.linalg.norm(residual[3:6]))
        return pos_err, rot_err

    def _validate_solution(self, q_full, T_target, arm_angle, pos_tol=1e-3, rot_tol=1e-4):
        pos_err, rot_err = self._pose_error_norms(q_full, T_target)
        if pos_err > pos_tol or rot_err > rot_tol:
            actual_arm_angle = self._arm_angle_from_q(q_full)
            arm_err = self._wrap_to_pi(actual_arm_angle - arm_angle)
            raise ValueError(
                "IK求解在关节限位筛选后无法满足目标位姿："
                f"pos_err={pos_err:.6g}, rot_err={rot_err:.6g}, "
                f"arm_err={arm_err:.6g}。请调整 arm_angle 或关节限位。"
            )

    @staticmethod
    def _wrap_to_pi(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def _arm_angle_from_q(self, q_full):
        """
        通过肩-肘-腕平面法向定义臂型角。
        臂型角不是某个单独关节角，而是肩-肘-腕平面绕肩心到腕心连线的旋转角。
        0 rad 表示平面法向与参考法向 n0 一致，正方向为从 n0 转向 v0。
        肩心: 固定 [0,0,d1]
        肘点: 取第3关节后坐标系原点
        腕心: 取第7关节后坐标系原点
        """
        Ts = self._forward_all(q_full)
        P_s = self.get_shoulder_center()
        P_e = Ts[2][0:3, 3]
        P_w = Ts[6][0:3, 3]

        w = P_w - P_s
        lw = np.linalg.norm(w)
        if lw < 1e-9:
            return 0.0
        w_dir = w / lw

        ref = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(w_dir, ref)) > 0.99:
            ref = np.array([1.0, 0.0, 0.0])

        n0 = np.cross(ref, w_dir)
        n0_norm = np.linalg.norm(n0)
        if n0_norm < 1e-9:
            return 0.0
        n0 = n0 / n0_norm
        v0 = np.cross(w_dir, n0)

        n_plane = np.cross(P_e - P_s, P_w - P_e)
        n_norm = np.linalg.norm(n_plane)
        if n_norm < 1e-9:
            return 0.0
        n_plane = n_plane / n_norm

        return np.arctan2(np.dot(n_plane, v0), np.dot(n_plane, n0))

    def _pack_to_full(self, x):
        q = np.zeros(8)
        q[0] = self._clip_joint(0, x[0])
        q[1] = self._clip_joint(1, x[1])
        q[2] = self._clip_joint(2, x[2])
        q[3] = self._clip_joint(3, min(x[3], 0.0))  # 耦合肘关节，限制为非正
        q[4] = q[3]
        q[5] = self._clip_joint(5, x[4])
        q[6] = self._clip_joint(6, x[5])
        q[7] = self._clip_joint(7, x[6])
        return q

    def _residual_with_arm(self, x, T_target, arm_angle, w_pos=1.0 / 300.0, w_rot=1.0, w_arm=0.2):
        q_full = self._pack_to_full(x)
        e_pose = self._pose_residual(q_full, T_target)
        e_pose[0:3] *= w_pos
        e_pose[3:6] *= w_rot

        cur_arm = self._arm_angle_from_q(q_full)
        e_arm = self._wrap_to_pi(cur_arm - arm_angle)
        return np.concatenate([e_pose, np.array([w_arm * e_arm])])

    def _numerical_jacobian(self, x, T_target, arm_angle, eps=1e-6):
        r0 = self._residual_with_arm(x, T_target, arm_angle)
        J = np.zeros((r0.size, x.size))
        for i in range(x.size):
            x1 = x.copy()
            x1[i] += eps
            r1 = self._residual_with_arm(x1, T_target, arm_angle)
            J[:, i] = (r1 - r0) / eps
        return J, r0

    def _wrist_rotation(self, q6, q7, q8):
        R = np.eye(3)
        for joint_idx, q in zip((5, 6, 7), (q6, q7, q8)):
            alpha = self.dh_params[joint_idx, 0]
            theta = q + self.dh_params[joint_idx, 3]
            R = R.dot(R_x(alpha).dot(R_z(theta)))
        return R

    def _solve_shoulder_angles_analytic(self, R03):
        """
        按 MDH 约定求解 q1~q3，并用关节限位筛选等价分支。
        """
        R03 = np.array(R03, dtype=float)
        z3 = R03[0:3, 2]
        z3_norm = np.linalg.norm(z3)
        if z3_norm < 1e-9:
            raise ValueError("R03 的 z3 方向退化，无法求解肩部关节")
        z3 = z3 / z3_norm

        xy_norm = float(np.hypot(z3[0], z3[1]))
        base_q12 = []
        if xy_norm > 1e-9:
            base_q12.append((np.arctan2(-z3[1], -z3[0]), np.arctan2(z3[2], xy_norm)))
            base_q12.append((np.arctan2(z3[1], z3[0]), np.arctan2(z3[2], -xy_norm)))
        else:
            q2_singular = np.pi / 2 if z3[2] >= 0.0 else -np.pi / 2
            low, high = self.joint_limits[0]
            for q1_guess in (0.0, low, high, 0.5 * (low + high)):
                base_q12.append((q1_guess, q2_singular))

        candidates = []
        alpha1 = self.dh_params[0, 0]
        alpha2 = self.dh_params[1, 0]
        alpha3 = self.dh_params[2, 0]

        for q1_base, q2_base in base_q12:
            for q1 in self._angle_variants_in_limit(q1_base, 0):
                for q2 in self._angle_variants_in_limit(q2_base, 1):
                    theta1 = q1 + self.dh_params[0, 3]
                    theta2 = q2 + self.dh_params[1, 3]
                    R01 = R_x(alpha1).dot(R_z(theta1))
                    R12 = R_x(alpha2).dot(R_z(theta2))
                    R02 = R01.dot(R12)
                    R23 = R02.T.dot(R03)
                    theta3 = np.arctan2(-R23[0, 1], R23[0, 0])

                    for q3 in self._angle_variants_in_limit(theta3 - self.dh_params[2, 3], 2):
                        theta3_fit = q3 + self.dh_params[2, 3]
                        R23_fit = R_x(alpha3).dot(R_z(theta3_fit))
                        R03_fit = R02.dot(R23_fit)
                        rot_err = float(np.linalg.norm(R03_fit - R03))
                        q_fit = np.array([q1, q2, q3], dtype=float)
                        candidates.append((rot_err, float(np.linalg.norm(q_fit)), q_fit))

        if not candidates:
            raise ValueError("没有满足关节1~3限位的肩部解析解")

        best_rot_err = min(item[0] for item in candidates)
        near_best = [item for item in candidates if item[0] <= best_rot_err + 1e-9]
        _, _, best_q = min(near_best, key=lambda item: item[1])
        return best_q.copy()

    def _solve_wrist_angles_analytic(self, R58):
        """
        Analytic solution for joints 6-8.

        For the MDH convention used in fk.py:
            R58 = Rx(a6)Rz(t6) Rx(a7)Rz(t7) Rx(a8)Rz(t8)
        where:
            t6 = q6
            t7 = q7 - pi/2
            t8 = q8 - pi/2
        """
        R58 = np.array(R58, dtype=float)
        candidates = []
        eps = 1e-9

        s7_abs = float(np.hypot(R58[1, 0], R58[1, 1]))
        c7 = float(np.clip(R58[1, 2], -1.0, 1.0))

        if s7_abs > eps:
            for s7 in (s7_abs, -s7_abs):
                t7 = np.arctan2(s7, c7)
                t6 = np.arctan2(-R58[2, 2] / s7, -R58[0, 2] / s7)
                t8 = np.arctan2(-R58[1, 1] / s7, R58[1, 0] / s7)
                candidates.append(np.array([
                    t6,
                    t7 - self.dh_params[6, 3],
                    t8 - self.dh_params[7, 3],
                ], dtype=float))
        else:
            if c7 >= 0.0:
                t7 = 0.0
                t8 = np.arctan2(-R58[0, 1], R58[0, 0])
            else:
                t7 = np.pi
                t8 = np.arctan2(R58[0, 1], -R58[0, 0])
            candidates.append(np.array([
                0.0,
                t7 - self.dh_params[6, 3],
                t8 - self.dh_params[7, 3],
            ], dtype=float))

        feasible = []
        for q in candidates:
            q6_values = self._angle_variants_in_limit(q[0], 5)
            q7_values = self._angle_variants_in_limit(q[1], 6)
            q8_values = self._angle_variants_in_limit(q[2], 7)

            for q6 in q6_values:
                for q7 in q7_values:
                    for q8 in q8_values:
                        q_fit = np.array([q6, q7, q8], dtype=float)
                        R_fit = self._wrist_rotation(q_fit[0], q_fit[1], q_fit[2])
                        rot_err = float(np.linalg.norm(R_fit - R58))
                        feasible.append((rot_err, float(np.linalg.norm(q_fit)), q_fit))

        if not feasible:
            raise ValueError("没有满足关节6~8限位的腕部解析解")

        best_rot_err = min(item[0] for item in feasible)
        near_best = [item for item in feasible if item[0] <= best_rot_err + 1e-9]
        _, _, best_q = min(near_best, key=lambda item: item[1])
        return best_q.copy()

    def solve_ik(self, T_target, arm_angle=0.0, max_iter=120):
        """
        主IK求解入口
        T_target: 4x4 末端位姿矩阵
        arm_angle: 臂型角(rad)，用于选择肘部绕肩心-腕心连线的摆放方向
        """
        T_target = np.array(T_target, dtype=float)
        if T_target.shape != (4, 4):
            raise ValueError("T_target must have shape (4, 4)")
        arm_angle = float(arm_angle)

        # 1. 求腕心和肩心
        P_s = self.get_shoulder_center()
        P_w = self.get_wrist_center(T_target)
        
        # 腕肩向量与距离
        W_vec = P_w - P_s
        L_sw = np.linalg.norm(W_vec)
        if L_sw < 1e-9:
            raise ValueError("腕心与肩心重合，臂型平面不可定义")
        
        # 2. 求解耦合的肘部关节角 q4, q5
        q4, q5 = self.solve_elbow_angle(L_sw)
        phi = -q4
        
        # 3. 确定肘点 P_e (引入臂型角 arm_angle)
        # 使用与 solve_elbow_angle 一致的三段等夹角模型：
        #   W = l1*u1 + l2*u2 + l3*u3,
        #   u2 相对 u1 旋转 phi, u3 相对 u1 旋转 2phi
        # 可写成：W = A*u1 + B*v, 其中 v 是平面内与 u1 正交的向量
        l1 = self.d3
        l2 = self.a5
        l3 = self.a6
        A = l1 + l2 * np.cos(phi) + l3 * np.cos(2.0 * phi)
        B = l2 * np.sin(phi) + l3 * np.sin(2.0 * phi)
        
        # 建立参考坐标系以计算 P_e
        w_dir = W_vec / L_sw
        # 选择一个参考向量(不能与 w_dir 平行)来建立局部正交基
        ref_vec = np.array([0, 0, 1])
        if np.abs(np.dot(w_dir, ref_vec)) > 0.99:
            ref_vec = np.array([1, 0, 0])
            
        n0 = np.cross(ref_vec, w_dir)
        n0_norm = np.linalg.norm(n0)
        if n0_norm < 1e-9:
            raise ValueError("failed to build arm-angle reference plane")
        n0 = n0 / n0_norm
        v0 = np.cross(w_dir, n0)

        # 臂型角绕 w_dir 旋转，得到当前平面基向量
        n = np.cos(arm_angle) * n0 + np.sin(arm_angle) * v0
        v = -np.sin(arm_angle) * n0 + np.cos(arm_angle) * v0

        # W = A*u1 + B*v，且 W = L_sw*w_dir -> u1 为第一段(d3)的方向
        # 推得：u1 = (A/L)*w_dir + (B/L)*v
        # 为避免数值误差，最后做归一化。
        u1 = (A / L_sw) * w_dir + (B / L_sw) * v
        u1_norm = np.linalg.norm(u1)
        if u1_norm < 1e-9:
            raise ValueError("第一段方向退化，无法求解")
        e_dir_actual = u1 / u1_norm
        P_e = P_s + l1 * e_dir_actual #肘的位置
        
        # 4. 根据肘点逆解肩部前三个关节(q1, q2, q3)
        # 目标是使得前3个关节组成的末端 Z3 轴指向肘部方向 e_dir_actual
        # 坐标系 z3 与 u1 方向一致，y3 与臂平面法向 n 一致。
        z3 = e_dir_actual
        y3 = n
        x3 = np.cross(y3, z3)
        x3_norm = np.linalg.norm(x3)
        if x3_norm < 1e-9:
            raise ValueError("x3 方向退化，无法求解 q3")
        x3 = x3 / x3_norm

        # 用 R03 = [x3 y3 z3] 反解 q1~q3，并按关节限位筛选分支
        R03 = np.column_stack((x3, y3, z3))
        q1, q2, q3 = self._solve_shoulder_angles_analytic(R03)

        # 5. 保持q1~q5不变，求解腕部关节 q6~q8，使得末端旋转满足要求
        q_pre_wrist = np.array([q1, q2, q3, q4, q5, 0.0, 0.0, 0.0], dtype=float)
        R05 = self._forward_all(q_pre_wrist)[4][0:3, 0:3]
        R58 = R05.T.dot(T_target[0:3, 0:3])
        q6, q7, q8 = self._solve_wrist_angles_analytic(R58)

        q = np.array([q1, q2, q3, q4, q5, q6, q7, q8], dtype=float)
        for i in range(3):
            q[i] = self._wrap_to_pi(q[i])

        self._assert_joint_limits(q)
        self._validate_solution(q, T_target, arm_angle)
        return q.tolist()

def run_single_test(target_pos, arm_angle=0.0, target_rot=None):
    """
    单点测试：给定位姿执行 IK->FK 验证。

    参数：
    - target_pos: 目标位置 [x, y, z]
    - arm_angle: 臂型角约束(rad)
    - target_rot: 3x3 目标旋转矩阵（必须提供）
    """
    from fk import EightAxisArmFK

    ik_solver = SevenDOFArmIK()
    fk_solver = EightAxisArmFK()

    T_test = np.eye(4)
    T_test[0:3, 3] = np.array(target_pos, dtype=float)

    if target_rot is None:
        raise ValueError("target_rot 不能为空，请提供 3x3 旋转矩阵")

    R = np.array(target_rot, dtype=float)
    if R.shape != (3, 3):
        raise ValueError("target_rot 必须是 3x3 旋转矩阵")
    T_test[0:3, 0:3] = R

    joints = np.array(ik_solver.solve_ik(T_test, arm_angle=float(arm_angle)))
    T_back = fk_solver.forward_kinematics(joints)

    pos_err = np.linalg.norm(T_back[0:3, 3] - T_test[0:3, 3])
    rot_err = np.linalg.norm(T_back[0:3, 0:3] - T_test[0:3, 0:3])

    print("=== 单点测试 ===")
    print("target_pos:", np.round(T_test[0:3, 3], 4))
    print("target_rot:\n", np.round(T_test[0:3, 0:3], 6))
    print("arm_angle:", round(float(arm_angle), 4))
    print("joints(rad):", np.round(joints, 6))
    print("pos_err:", float(pos_err))
    print("rot_err_norm:", float(rot_err))


def run_batch_regression(samples=30, seed=20260425):
    """
    批量回归：随机关节 -> FK得到目标 -> IK反解 -> FK回代，统计误差。
    每个样本的臂型角由随机生成的关节角计算得到，不需要额外给定。
    """
    from fk import EightAxisArmFK

    ik_solver = SevenDOFArmIK()
    fk_solver = EightAxisArmFK()
    rng = np.random.default_rng(seed)

    pos_errs = []
    rot_errs = []

    for _ in range(samples):
        q_rand = np.zeros(8)
        for i in range(8):
            q_rand[i] = rng.uniform(ik_solver.joint_limits[i, 0], ik_solver.joint_limits[i, 1])
        # 生成可达样本时强制耦合与负角约束
        q_rand[4] = q_rand[3]
        if q_rand[3] >= 0:
            q_rand[3] = -abs(q_rand[3]) - 1e-3
            q_rand[4] = q_rand[3]

        T_goal = fk_solver.forward_kinematics(q_rand)
        solve_arm_angle = ik_solver._arm_angle_from_q(q_rand)
        q_fit = np.array(ik_solver.solve_ik(T_goal, arm_angle=solve_arm_angle))
        T_fit = fk_solver.forward_kinematics(q_fit)

        pos_errs.append(np.linalg.norm(T_fit[0:3, 3] - T_goal[0:3, 3]))
        rot_errs.append(np.linalg.norm(T_fit[0:3, 0:3] - T_goal[0:3, 0:3]))

    pos_errs = np.array(pos_errs)
    rot_errs = np.array(rot_errs)

    print("=== 批量回归 ===")
    print("samples:", int(samples), "arm_angle:", "computed from q_rand", "seed:", int(seed))
    print("pos_err mean/max:", float(pos_errs.mean()), float(pos_errs.max()))
    print("rot_err mean/max:", float(rot_errs.mean()), float(rot_errs.max()))
    print("pos_err <=1e-4 ratio:", float(np.mean(pos_errs <= 1e-4)))
    print("rot_err <=1e-4 ratio:", float(np.mean(rot_errs <= 1e-4)))


def run_error_diagnostics(samples=30, arm_angle=None, seed=20260425, pos_tol=1e-4, rot_tol=1e-4):
    """
    标记误差来源：比较解析(q1~q5)阶段与数值(q6~q8)后的误差。
    arm_angle 为 None 时使用样本自身臂型角；否则使用给定固定臂型角(rad)。
    """
    from fk import EightAxisArmFK

    ik_solver = SevenDOFArmIK()
    fk_solver = EightAxisArmFK()
    rng = np.random.default_rng(seed)

    failures = []

    for idx in range(samples):
        q_rand = np.zeros(8)
        for i in range(8):
            q_rand[i] = rng.uniform(ik_solver.joint_limits[i, 0], ik_solver.joint_limits[i, 1])
        q_rand[4] = q_rand[3]
        if q_rand[3] >= 0:
            q_rand[3] = -abs(q_rand[3]) - 1e-3
            q_rand[4] = q_rand[3]

        T_goal = fk_solver.forward_kinematics(q_rand)
        solve_arm_angle = ik_solver._arm_angle_from_q(q_rand) if arm_angle is None else float(arm_angle)

        # 解析阶段：复刻 q1~q5 和 q3 的求解
        P_s = ik_solver.get_shoulder_center()
        P_w = ik_solver.get_wrist_center(T_goal)
        W_vec = P_w - P_s
        L_sw = np.linalg.norm(W_vec)
        if L_sw < 1e-9:
            continue

        q4, q5 = ik_solver.solve_elbow_angle(L_sw)
        phi = -q4

        l1 = ik_solver.d3
        l2 = ik_solver.a5
        l3 = ik_solver.a6
        A = l1 + l2 * np.cos(phi) + l3 * np.cos(2.0 * phi)
        B = l2 * np.sin(phi) + l3 * np.sin(2.0 * phi)

        w_dir = W_vec / L_sw
        ref_vec = np.array([0, 0, 1])
        if np.abs(np.dot(w_dir, ref_vec)) > 0.99:
            ref_vec = np.array([1, 0, 0])
        n0 = np.cross(ref_vec, w_dir)
        n0 = n0 / np.linalg.norm(n0)
        v0 = np.cross(w_dir, n0)
        n = np.cos(solve_arm_angle) * n0 + np.sin(solve_arm_angle) * v0
        v = -np.sin(solve_arm_angle) * n0 + np.cos(solve_arm_angle) * v0

        u1 = (A / L_sw) * w_dir + (B / L_sw) * v
        u1 = u1 / np.linalg.norm(u1)
        z3 = u1
        y3 = n
        x3 = np.cross(y3, z3)
        x3 = x3 / np.linalg.norm(x3)
        R03 = np.column_stack((x3, y3, z3))

        q1, q2, q3 = ik_solver._solve_shoulder_angles_analytic(R03)

        q_pre_shoulder = np.array([q1, q2, q3, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        R03_fit = ik_solver._forward_all(q_pre_shoulder)[2][0:3, 0:3]
        alpha_mismatch = float(np.linalg.norm(R03_fit - R03))

        q_pre = np.array([q1, q2, q3, q4, q5, 0.0, 0.0, 0.0], dtype=float)
        T_pre = fk_solver.forward_kinematics(q_pre)
        pre_pos_err = float(np.linalg.norm(T_pre[0:3, 3] - T_goal[0:3, 3]))
        pre_rot_err = float(np.linalg.norm(T_pre[0:3, 0:3] - T_goal[0:3, 0:3]))

        q_fit = np.array(ik_solver.solve_ik(T_goal, arm_angle=solve_arm_angle))
        T_fit = fk_solver.forward_kinematics(q_fit)
        post_pos_err = float(np.linalg.norm(T_fit[0:3, 3] - T_goal[0:3, 3]))
        post_rot_err = float(np.linalg.norm(T_fit[0:3, 0:3] - T_goal[0:3, 0:3]))

        if post_pos_err > pos_tol or post_rot_err > rot_tol:
            failures.append((
                idx,
                np.round(q_rand, 6).tolist(),
                pre_pos_err,
                pre_rot_err,
                post_pos_err,
                post_rot_err,
                alpha_mismatch,
            ))

    print("=== 误差来源标记 ===")
    arm_angle_label = "sample" if arm_angle is None else round(float(arm_angle), 4)
    print("samples:", int(samples), "arm_angle:", arm_angle_label, "seed:", int(seed))
    print("failures:", int(len(failures)))
    for item in failures:
        idx, q_rand_list, pre_p, pre_r, post_p, post_r, alpha_m = item
        print(idx, q_rand_list, pre_p, pre_r, post_p, post_r, alpha_m)


if __name__ == "__main__":
    # =========================
    # 可直接修改的测试参数
    # =========================
    TEST_MODE = "single"   # "single" 或 "batch"

    # single 模式参数
    # TARGET_POS = [-508.6593+10,  -4.5962+100, 117.5+10]
    # TARGET_POS = [-362.9264,  356.4264,  117.5]
    TARGET_POS = [-200.0,  450.0,  117.5]
    ARM_ANGLE_SINGLE = 0  # 臂型角约束(rad)，影响肘部朝向（-np.pi/2 为竖直面）
    # 单点姿态：仅支持 3x3 旋转矩阵
    TARGET_ROT = [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0]
     ]
    # TARGET_ROT = [
    #     [0.0, 0.7071, -0.7071],
    #     [0.0, 0.7071, 0.7071],
    #     [1.0, 0.0, 0.0],
    # ]

    # batch 模式参数
    BATCH_SAMPLES = 200
    RNG_SEED = 7

    if TEST_MODE == "single":
        run_single_test(
            TARGET_POS,
            arm_angle=ARM_ANGLE_SINGLE,
            target_rot=TARGET_ROT,
        )
    elif TEST_MODE == "batch":
        run_batch_regression(
            samples=BATCH_SAMPLES,
            seed=RNG_SEED,
        )
        # run_error_diagnostics(
        #     samples=BATCH_SAMPLES,
        #     seed=RNG_SEED,
        # )
    else:
        raise ValueError("TEST_MODE 仅支持 'single' 或 'batch'")
