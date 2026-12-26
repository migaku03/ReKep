"""
Adapted from OmniGibson and the Lula IK solver
"""
import omnigibson.lazy as lazy
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation


def _rotvec(R):
    """Rotation vector (axis * angle) of a 3x3 rotation matrix."""
    return Rotation.from_matrix(R).as_rotvec()


@njit(cache=True)
def _rotvec_compiled(R):
    """_rotvec, compiled."""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    c = min(1.0, max(-1.0, (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0))
    angle = np.arccos(c)
    s = np.sin(angle)
    if angle < 1e-7:
        return v / 2.0
    if s > 1e-6:
        return v * (angle / (2.0 * s))
    B = (R + np.eye(3)) / 2.0  # half a turn: the axis is the largest column of (R + I) / 2
    k = 0
    for i in range(1, 3):
        if B[i, i] > B[k, k]:
            k = i
    return B[:, k] / np.sqrt(B[k, k]) * angle


@njit(cache=True)
def _dls_compiled(target, q0, lower, upper, axes, points, revolute, home, iterations, damping):
    """Damped least squares from @q0 with the analytic Jacobian. The arm is given by the screw axes
    of its joints at zero angles (@axes, a point on each in @points) and the eef pose there (@home)."""
    n = len(q0)
    q = np.minimum(np.maximum(q0, lower), upper)
    J = np.zeros((6, n))
    e = np.zeros(6)
    for it in range(iterations + 1):
        R, t = np.eye(3), np.zeros(3)      # the motion of everything up to joint i
        z, p = np.zeros((n, 3)), np.zeros((n, 3))
        for i in range(n):
            a = axes[i]
            z[i] = R @ a
            p[i] = R @ points[i] + t
            if revolute[i]:
                K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
                Ri = np.eye(3) + np.sin(q[i]) * K + (1.0 - np.cos(q[i])) * (K @ K)
                t = R @ (points[i] - Ri @ points[i]) + t
                R = R @ Ri
            else:
                t = t + z[i] * q[i]
        pos = R @ home[:3, 3] + t
        e[:3] = target[:3, 3] - pos
        e[3:] = _rotvec_compiled(target[:3, :3] @ (R @ home[:3, :3]).T)
        if it == iterations or np.sum(e * e) < 1e-8:
            break
        for i in range(n):
            if revolute[i]:
                d = pos - p[i]
                J[0, i] = z[i, 1] * d[2] - z[i, 2] * d[1]
                J[1, i] = z[i, 2] * d[0] - z[i, 0] * d[2]
                J[2, i] = z[i, 0] * d[1] - z[i, 1] * d[0]
                J[3:, i] = z[i]
            else:
                J[:3, i] = z[i]
                J[3:, i] = 0.0
        step = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        q = np.minimum(np.maximum(q + step, lower), upper)
    return q, np.sqrt(np.sum(e[:3] ** 2)), np.sqrt(np.sum(e[3:] ** 2))


class IKSolver:
    """
    Class for thinly wrapping Lula IK solver
    """

    def __init__(
        self,
        robot_description_path,
        robot_urdf_path,
        eef_name,
        reset_joint_pos,
        world2robot_homo,
    ):
        # Create robot description, kinematics, and config
        self.robot_description = lazy.lula.load_robot(robot_description_path, robot_urdf_path)
        self.kinematics = self.robot_description.kinematics()
        self.config = lazy.lula.CyclicCoordDescentIkConfig()
        self.eef_name = eef_name
        self.reset_joint_pos = reset_joint_pos
        self.world2robot_homo = world2robot_homo
        # Fixed transform from OmniGibson's eef frame to @eef_name's frame, right-multiplied onto
        # every target. The callers all hand in poses in OmniGibson's eef convention (z out of the
        # fingertips); WidowX AI's ee_gripper_link sits at the same point but with x out of the
        # fingertips, so without this the orientation part of every IK query asks for a gripper
        # rotated 90 deg from the one meant. None (Fetch, and anything not opting in) = unchanged.
        # Set by ReKepOGEnv when joint_space_execution is on, measured on the loaded robot.
        self.eef_to_link = None
        self._arm = None  # the arm's geometry for residual_compiled, read from lula on first use

    def solve_dls(self, target_pose_homo, initial_joint_pos, lower, upper,
                  max_iterations=20, damping=0.1, residual_threshold=1e-4, fd_eps=1e-4):
        """Local IK by damped least squares from @initial_joint_pos -- the algorithm of PyBullet's
        calculateInverseKinematics, which the paper's real system uses "based on current joint
        positions" (arXiv:2409.01652v2 Appendix A.2). Defaults follow PyBullet's (20 iterations,
        residual 1e-4, joint damping 0.1).

        Unlike the CCD solve() above, each step moves along the Jacobian from where the arm is,
        so the result stays on the current configuration branch: where that branch cannot reach
        the target it returns the closest pose it can, instead of jumping to another branch.
        (CCD seeded at the current joints flipped joint_5 / joint_0 by exactly pi while joint_3
        sat on its limit -- scene_checks/runs/plates_black_plate_E2.log, 2026-12-02.)

        Args:
            target_pose_homo: [4, 4] target in the world frame, OmniGibson eef convention
            initial_joint_pos, lower, upper: [N] arrays (rad)
        Returns:
            (q, position_error_m, rotation_error_rad)
        """
        T_t = target_pose_homo if self.eef_to_link is None else np.dot(target_pose_homo, self.eef_to_link)
        T_t = np.dot(self.world2robot_homo, T_t)
        q = np.clip(np.asarray(initial_joint_pos, dtype=np.float64), lower, upper)

        def err(M):
            return np.concatenate([T_t[:3, 3] - M[:3, 3], _rotvec(T_t[:3, :3] @ M[:3, :3].T)])

        M0 = self.pose_of(q)
        e = err(M0)
        n = len(q)
        for _ in range(max_iterations):
            if np.linalg.norm(e) < residual_threshold:
                break
            J = np.zeros((6, n))
            for i in range(n):
                dq = np.zeros(n)
                dq[i] = fd_eps
                Mi = self.pose_of(q + dq)
                J[:3, i] = (Mi[:3, 3] - M0[:3, 3]) / fd_eps
                J[3:, i] = _rotvec(Mi[:3, :3] @ M0[:3, :3].T) / fd_eps
            step = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(6), e)
            q = np.clip(q + step, lower, upper)
            M0 = self.pose_of(q)
            e = err(M0)
        return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

    def _arm_geometry(self):
        """Joint limits, screw axes at zero angles and the eef pose there, for residual_compiled. Taken
        from lula's own kinematics rather than the URDF, so it is the same arm as in the other
        solvers, whichever robot is loaded; checked against lula before it is used."""
        n = len(self.reset_joint_pos)
        limits = [self.kinematics.c_space_coord_limits(i) for i in range(n)]
        lower, upper = np.array([l.lower for l in limits]), np.array([l.upper for l in limits])
        home = np.array(self.pose_of(np.zeros(n)), dtype=np.float64, order='C')
        J = np.asarray(self.kinematics.jacobian(np.zeros(n), self.eef_name))
        linear, angular = J[:3].T, J[3:].T
        revolute = np.linalg.norm(angular, axis=1) > 0.5
        axes = np.ascontiguousarray(np.where(revolute[:, None], angular, linear))
        points = np.ascontiguousarray(np.where(revolute[:, None], home[:3, 3] + np.cross(angular, linear), 0.0))
        arm = (lower, upper, axes, points, revolute, home)
        rng = np.random.default_rng(0)  # its own generator: the solvers' random numbers stay as they were
        for _ in range(5):
            q = rng.uniform(lower, upper)
            _, pos_error, rot_error = _dls_compiled(np.ascontiguousarray(self.pose_of(q)), q, *arm, 0, 0.1)
            if pos_error > 1e-6 or rot_error > 1e-6:
                raise RuntimeError(f"compiled kinematics differ from lula's ({pos_error:.1e} m, {rot_error:.1e} rad); "
                                   "use --set subgoal_solver.paper.compiled=false")
        return arm

    def residual_compiled(self, target_pose_homo, initial_joint_pos, iterations=20, damping=0.1):
        """subgoal_solver._ik_residual compiled with numba: same algorithm and numbers (to rounding), about
        5x faster. Returns (joint positions, position error in m, rotation error in rad)."""
        if self._arm is None:
            self._arm = self._arm_geometry()
        target = target_pose_homo if self.eef_to_link is None else target_pose_homo @ self.eef_to_link
        target = np.ascontiguousarray(self.world2robot_homo @ target, dtype=np.float64)
        q0 = np.ascontiguousarray(initial_joint_pos, dtype=np.float64)
        return _dls_compiled(target, q0, *self._arm, iterations, damping)

    def pose_of(self, cspace_position):
        """Forward kinematics of @eef_name, robot base frame, as a 4x4 matrix."""
        p = self.kinematics.pose(np.asarray(cspace_position, dtype=np.float64), self.eef_name)
        if hasattr(p, 'matrix'):
            return np.asarray(p.matrix())
        M = np.eye(4)
        M[:3, :3] = np.asarray(p.rotation.matrix())
        M[:3, 3] = np.asarray(p.translation).reshape(3)
        return M

    def solve(
        self,
        target_pose_homo,
        position_tolerance=0.01,
        orientation_tolerance=0.05,
        position_weight=1.0,
        orientation_weight=0.05,
        max_iterations=150,
        initial_joint_pos=None,
    ):
        """
        Backs out joint positions to achieve desired @target_pos and @target_quat

        Args:
            target_pose_homo (np.ndarray): [4, 4] homogeneous transformation matrix of the target pose in world frame
            position_tolerance (float): Maximum position error (L2-norm) for a successful IK solution
            orientation_tolerance (float): Maximum orientation error (per-axis L2-norm) for a successful IK solution
            position_weight (float): Weight for the relative importance of position error during CCD
            orientation_weight (float): Weight for the relative importance of position error during CCD
            max_iterations (int): Number of iterations used for each cyclic coordinate descent.
            initial_joint_pos (None or n-array): If specified, will set the initial cspace seed when solving for joint
                positions. Otherwise, will use self.reset_joint_pos

        Returns:
            ik_results (lazy.lula.CyclicCoordDescentIkResult): IK result object containing the joint positions and other information.
        """
        if self.eef_to_link is not None:
            target_pose_homo = np.dot(target_pose_homo, self.eef_to_link)
        # convert target pose to robot base frame
        target_pose_robot = np.dot(self.world2robot_homo, target_pose_homo)
        target_pose_pos = target_pose_robot[:3, 3]
        target_pose_rot = target_pose_robot[:3, :3]
        ik_target_pose = lazy.lula.Pose3(lazy.lula.Rotation3(target_pose_rot), target_pose_pos)
        # Set the cspace seed and tolerance
        initial_joint_pos = self.reset_joint_pos if initial_joint_pos is None else np.array(initial_joint_pos)
        self.config.cspace_seeds = [initial_joint_pos]
        self.config.position_tolerance = position_tolerance
        self.config.orientation_tolerance = orientation_tolerance
        self.config.ccd_position_weight = position_weight
        self.config.ccd_orientation_weight = orientation_weight
        self.config.max_num_descents = max_iterations
        # Compute target joint positions
        ik_results = lazy.lula.compute_ik_ccd(self.kinematics, ik_target_pose, self.eef_name, self.config)
        return ik_results