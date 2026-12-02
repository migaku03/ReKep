"""
Adapted from OmniGibson and the Lula IK solver
"""
import omnigibson.lazy as lazy
import numpy as np
from scipy.spatial.transform import Rotation


def _rotvec(R):
    """Rotation vector (axis * angle) of a 3x3 rotation matrix."""
    return Rotation.from_matrix(R).as_rotvec()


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