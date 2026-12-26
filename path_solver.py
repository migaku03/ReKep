import numpy as np
from scipy.optimize import dual_annealing, minimize
from scipy.interpolate import RegularGridInterpolator
import copy
import time
import transform_utils as T
from utils import (
    farthest_point_sampling,
    get_linear_interpolation_steps,
    linear_interpolate_poses,
    normalize_vars,
    unnormalize_vars,
    get_samples_jitted,
    calculate_collision_cost,
    path_length,
    transform_keypoints,
    CompiledSDF,
)
from subgoal_solver import _ik_residual

# ====================================
# = objective function
# ====================================
def objective(opt_vars,
                og_bounds,
                start_pose,
                end_pose,
                keypoints_centered,
                keypoint_movable_mask,
                path_constraints,
                sdf_func,
                collision_points_centered,
                opt_interpolate_pos_step_size,
                opt_interpolate_rot_step_size,
                ik_solver,
                initial_joint_pos,
                reset_joint_pos,
                collision_margin=0.20,
                paper=None,
                return_debug_dict=False):
    """`paper` (dict or None): the path-cost terms of the paper's real-world system that the
    demo code leaves out (arXiv:2409.01652v2 Appendix A.9; docs/rekep_sim_vs_real.md ch.8 in
    the research repo). None = the demo's objective, unchanged. Keys:
      ignore_radius       collision is not counted for dense samples within this distance (m) of
                          the start or the target ("tends to stabilize the solution")
      table_z, table_weight
                          table clearance: penalise collision points below the table top
      prev_pos, consistency_weight
                          solution consistency: the dense path's positions stay close to the
                          previous solution's (pairwise distance of the two sets)
      ik_residual_weight  measure each control point's reachability by the residual of a local IK
                          solve instead of lula's iteration count, as in subgoal_solver. 0 = the
                          demo's iteration count
      facing_down_bounds  (read by solve) search the control points' orientation in the facing-down
                          hemisphere only, as in subgoal_solver. The start and the target are given,
                          not searched, so they may lie outside. Off unless set
      local_search        polish the first solve of a stage with SLSQP, as the paper describes; the demo
                          has it switched off here. SLSQP is run without bounds by dual_annealing and
                          tries values far outside them, whose dense samples can fill the memory, so
                          the variables are clipped to the bounds. Off unless set
      compiled            speed only, with ik_residual_weight: the residual and the collision cost as
                          numba machine code. Off unless set
    """

    debug_dict = {}
    debug_dict['num_control_points'] = len(opt_vars) // 6

    # unnormalize variables and do conversion
    if paper is not None and paper.get('local_search'):
        opt_vars = np.clip(opt_vars, -1, 1)
    unnormalized_opt_vars = unnormalize_vars(opt_vars, og_bounds)
    control_points_euler = np.concatenate([start_pose[None], unnormalized_opt_vars.reshape(-1, 6), end_pose[None]], axis=0)  # [num_control_points, 6]
    control_points_homo = T.convert_pose_euler2mat(control_points_euler)  # [num_control_points, 4, 4]
    control_points_quat = T.convert_pose_mat2quat(control_points_homo)  # [num_control_points, 7]
    # get dense samples
    poses_quat, num_poses = get_samples_jitted(control_points_homo, control_points_quat, opt_interpolate_pos_step_size, opt_interpolate_rot_step_size)
    poses_homo = T.convert_pose_quat2mat(poses_quat)
    debug_dict['num_poses'] = num_poses
    start_idx, end_idx = 1, num_poses - 1  # exclude start and goal

    cost = 0
    # collision cost
    if collision_points_centered is not None:
        inner = poses_homo[start_idx:end_idx]
        if paper is not None and paper.get('ignore_radius', 0.0) > 0 and len(inner) > 0:
            pos = inner[:, :3, 3]
            far = ((np.linalg.norm(pos - poses_homo[0, :3, 3], axis=1) > paper['ignore_radius']) &
                   (np.linalg.norm(pos - poses_homo[-1, :3, 3], axis=1) > paper['ignore_radius']))
            inner = inner[far]
        collision_cost = 0.0
        if len(inner) > 0:
            collision_cost = 0.5 * calculate_collision_cost(inner, sdf_func, collision_points_centered, collision_margin)
        debug_dict['collision_cost'] = collision_cost
        cost += collision_cost
        # table clearance (paper A.9)
        if paper is not None and paper.get('table_weight', 0.0) > 0 and len(inner) > 0:
            pts = np.einsum('nij,mj->nmi', inner[:, :3, :3], collision_points_centered) + inner[:, None, :3, 3]
            table_cost = paper['table_weight'] * float(np.sum(np.clip(paper['table_z'] - pts[..., 2], 0.0, None)))
            debug_dict['table_cost'] = table_cost
            cost += table_cost

    # solution consistency (paper A.8/A.9)
    if paper is not None and paper.get('consistency_weight', 0.0) > 0 and paper.get('prev_pos') is not None:
        cur = poses_homo[:, :3, 3]
        d = np.linalg.norm(cur[:, None, :] - paper['prev_pos'][None, :, :], axis=2)
        consistency_cost = paper['consistency_weight'] * float(d.min(axis=1).mean())
        debug_dict['consistency_cost'] = consistency_cost
        cost += consistency_cost

    # penalize path length
    pos_length, rot_length = path_length(poses_homo)
    approx_length = pos_length + rot_length * 1.0
    path_length_cost = 4.0 * approx_length
    debug_dict['path_length_cost'] = path_length_cost
    cost += path_length_cost

    # reachability cost
    ik_cost = 0
    reset_reg_cost = 0
    debug_dict['ik_pos_error'] = []
    debug_dict['ik_feasible'] = []
    max_iterations = 20
    residual_weight = paper.get('ik_residual_weight', 0.0) if paper is not None else 0.0
    ik_seed = reset_joint_pos if initial_joint_pos is None else initial_joint_pos
    for control_point_homo in control_points_homo:
        if residual_weight > 0:
            if paper.get('compiled'):
                ik_joint_pos, ik_pos_error, ik_rot_error = ik_solver.residual_compiled(control_point_homo, ik_seed)
            else:
                ik_joint_pos, ik_pos_error, ik_rot_error = _ik_residual(ik_solver, control_point_homo, ik_seed)
            ik_feasible = ik_pos_error < 0.01 and ik_rot_error < 0.05  # the tolerances of IKSolver.solve
            debug_dict['ik_pos_error'].append(ik_pos_error)
            debug_dict['ik_feasible'].append(ik_feasible)
            ik_cost += residual_weight * float(np.hypot(ik_pos_error, ik_rot_error))
            reset_reg = np.clip(np.linalg.norm(ik_joint_pos[:-1] - reset_joint_pos[:-1]), 0.0, 3.0) if ik_feasible else 3.0
            reset_reg_cost += 0.2 * reset_reg
            continue
        ik_result = ik_solver.solve(
                        control_point_homo,
                        max_iterations=max_iterations,
                        initial_joint_pos=initial_joint_pos,
                    )
        debug_dict['ik_pos_error'].append(ik_result.position_error)
        debug_dict['ik_feasible'].append(ik_result.success)
        ik_cost += 20.0 * (ik_result.num_descents / max_iterations)
        if ik_result.success:
            reset_reg = np.linalg.norm(ik_result.cspace_position[:-1] - reset_joint_pos[:-1])
            reset_reg = np.clip(reset_reg, 0.0, 3.0)
        else:
            reset_reg = 3.0
        reset_reg_cost += 0.2 * reset_reg
    debug_dict['ik_pos_error'] = np.array(debug_dict['ik_pos_error'])
    debug_dict['ik_feasible'] = np.array(debug_dict['ik_feasible'])
    debug_dict['ik_cost'] = ik_cost
    debug_dict['reset_reg_cost'] = reset_reg_cost
    cost += ik_cost

    # # path constraint violation cost
    debug_dict['path_violation'] = None
    if path_constraints is not None and len(path_constraints) > 0:
        path_constraint_cost = 0
        path_violation = []
        for pose in poses_homo[start_idx:end_idx]:
            transformed_keypoints = transform_keypoints(pose, keypoints_centered, keypoint_movable_mask)
            for constraint in path_constraints:
                violation = constraint(transformed_keypoints[0], transformed_keypoints[1:])
                path_violation.append(violation)
                path_constraint_cost += np.clip(violation, 0, np.inf)
        path_constraint_cost = 200.0*path_constraint_cost
        debug_dict['path_constraint_cost'] = path_constraint_cost
        debug_dict['path_violation'] = path_violation
        cost += path_constraint_cost

    debug_dict['total_cost'] = cost

    if return_debug_dict:
        return cost, debug_dict

    return cost


class PathSolver:
    """
    Given a goal pose and a start pose, solve for a sequence of intermediate poses for the end effector to follow.
    
    Optimization variables:
    - sequence of intermediate control points
    """

    def __init__(self, config, ik_solver, reset_joint_pos):
        self.config = config
        self.ik_solver = ik_solver
        self.reset_joint_pos = reset_joint_pos
        self.last_opt_result = None
        # warmup
        self._warmup()

    def _warmup(self):
        start_pose = np.array([0.0, 0.0, 0.3, 0, 0, 0, 1])
        end_pose = np.array([0.0, 0.0, 0.0, 0, 0, 0, 1])
        keypoints = np.random.rand(10, 3)
        keypoint_movable_mask = np.random.rand(10) > 0.5
        path_constraints = []
        sdf_voxels = np.zeros((10, 10, 10))
        collision_points = np.random.rand(100, 3)
        self.solve(start_pose, end_pose, keypoints, keypoint_movable_mask, path_constraints, sdf_voxels, collision_points, None, from_scratch=True)
        self.last_opt_result = None

    def _setup_sdf(self, sdf_voxels):
        # create callable sdf function with interpolation
        x = np.linspace(self.config['bounds_min'][0], self.config['bounds_max'][0], sdf_voxels.shape[0])
        y = np.linspace(self.config['bounds_min'][1], self.config['bounds_max'][1], sdf_voxels.shape[1])
        z = np.linspace(self.config['bounds_min'][2], self.config['bounds_max'][2], sdf_voxels.shape[2])
        paper = self.config.get('paper') or {}
        if paper.get('compiled') and paper.get('ik_residual_weight', 0.0) > 0:
            return CompiledSDF(x, y, z, sdf_voxels)
        sdf_func = RegularGridInterpolator((x, y, z), sdf_voxels, bounds_error=False, fill_value=0)
        return sdf_func

    def _check_opt_result(self, opt_result, path_quat, debug_dict, og_bounds):
        # accept the opt_result if it's only terminated due to iteration limit
        if (not opt_result.success and ('maximum' in opt_result.message.lower() or 'iteration' in opt_result.message.lower() or 'not necessarily' in opt_result.message.lower())):
            opt_result.success = True
        elif not opt_result.success:
            opt_result.message += '; invalid solution'
        # check whether path constraints are satisfied
        if debug_dict['path_violation'] is not None:
            path_violation = np.array(debug_dict['path_violation'])
            opt_result.message += f'; path_violation: {path_violation}'
            path_constraints_satisfied = all([violation <= self.config['constraint_tolerance'] for violation in path_violation])
            if not path_constraints_satisfied:
                opt_result.success = False
                opt_result.message += f'; path constraint not satisfied'
        return opt_result

    def _center_collision_points_and_keypoints(self, ee_pose, collision_points, keypoints, keypoint_movable_mask):
        ee_pose_homo = T.pose2mat([ee_pose[:3], T.euler2quat(ee_pose[3:])])
        centering_transform = np.linalg.inv(ee_pose_homo)
        collision_points_centered = np.dot(collision_points, centering_transform[:3, :3].T) + centering_transform[:3, 3]
        keypoints_centered = transform_keypoints(centering_transform, keypoints, keypoint_movable_mask)
        return collision_points_centered, keypoints_centered

    def solve(self,
            start_pose,
            end_pose,
            keypoints,
            keypoint_movable_mask,
            path_constraints,
            sdf_voxels,
            collision_points,
            initial_joint_pos,
            from_scratch=False):
        """
        Args:
            - start_pose (np.ndarray): [7], [x, y, z, qx, qy, qz, qw]
            - end_pose (np.ndarray): [7], [x, y, z, qx, qy, qz, qw]
            - keypoints (np.ndarray): [num_keypoints, 3]
            - keypoint_movable_mask (bool): whether the keypoints are on the object being grasped
            - path_constraints (List[Callable]): path constraints
            - sdf_voxels (np.ndarray): [H, W, D]
            - collision_points (np.ndarray): [num_points, 3], point cloud of the object being grasped
            - initial_joint_pos (np.ndarray): [N] initial joint positions of the robot.
            - from_scratch (bool): whether to start from scratch

        Returns:
            - opt_result (scipy.optimize.OptimizeResult): optimization opt_result
            - debug_dict (dict): debug information
        """
        # downsample collision points
        if collision_points is not None and collision_points.shape[0] > self.config['max_collision_points']:
            collision_points = farthest_point_sampling(collision_points, self.config['max_collision_points'])
        sdf_func = self._setup_sdf(sdf_voxels)

        # ====================================
        # = setup bounds
        # ====================================
        # calculate an appropriate number of control points, including start and goal
        num_control_points = get_linear_interpolation_steps(start_pose, end_pose, self.config['opt_pos_step_size'], self.config['opt_rot_step_size'])
        num_control_points = np.clip(num_control_points, 3, 6)
        # transform to euler representation
        start_pose = np.concatenate([start_pose[:3], T.quat2euler(start_pose[3:])])
        end_pose = np.concatenate([end_pose[:3], T.quat2euler(end_pose[3:])])

        # bounds for decision variables
        rot_bounds = [(-np.pi, np.pi) for _ in range(3)]
        facing_down = bool((self.config.get('paper') or {}).get('facing_down_bounds'))
        if facing_down:  # the poses whose approach axis (z) points down, see subgoal_solver.solve
            rot_bounds = [(np.pi / 2, 3 * np.pi / 2), (-np.pi / 2, np.pi / 2), (-np.pi, np.pi)]
        og_bounds = [(b_min, b_max) for b_min, b_max in zip(self.config['bounds_min'], self.config['bounds_max'])] + rot_bounds
        og_bounds *= (num_control_points - 2)
        og_bounds = np.array(og_bounds, dtype=np.float64)
        bounds = [(-1, 1)] * len(og_bounds)
        num_vars = len(bounds)

        # ====================================
        # = setup initial guess
        # ====================================
        # use previous opt_result as initial guess if available
        if not from_scratch and self.last_opt_result is not None:
            init_sol = self.last_opt_result.x
            # if there are more control points in this iter, fill the rest with the last value + small noise
            if len(init_sol) < num_vars:
                new_x0 = np.empty(num_vars)
                new_x0[:len(init_sol)] = init_sol
                for i in range(len(init_sol), num_vars, 6):
                    new_x0[i:i+6] = init_sol[-6:] + np.random.randn(6) * 0.01
                init_sol = new_x0
            # otherwise, use the last num_vars values
            else:
                init_sol = init_sol[-num_vars:]
        # initial guess as linear interpolation
        else:
            from_scratch = True
            interp_poses = linear_interpolate_poses(start_pose, end_pose, num_control_points)  # [num_control_points, 6]
            if facing_down:  # roll from [-pi, pi] to the bounds' [pi/2, 3pi/2]
                interp_poses = np.array(interp_poses)
                interp_poses[:, 3] %= 2 * np.pi
            init_sol = interp_poses[1:-1].flatten()  # [num_control_points-2, 6]
            init_sol = normalize_vars(init_sol, og_bounds)

        # clip the initial guess to be within bounds
        for i, (b_min, b_max) in enumerate(bounds):
            init_sol[i] = np.clip(init_sol[i], b_min, b_max)

        # ====================================
        # = other setup
        # ====================================
        collision_points_centered, keypoints_centered = self._center_collision_points_and_keypoints(start_pose, collision_points, keypoints, keypoint_movable_mask)
        aux_args = (og_bounds,
                    start_pose,
                    end_pose,
                    keypoints_centered,
                    keypoint_movable_mask,
                    path_constraints,
                    sdf_func,
                    collision_points_centered,
                    self.config['opt_interpolate_pos_step_size'],
                    self.config['opt_interpolate_rot_step_size'],
                    self.ik_solver,
                    initial_joint_pos,
                    self.reset_joint_pos,
                    # Gripper points closer than this to any scene surface are penalised along the
                    # path. 0.20 m is ReKep's value (Fetch, large objects); a crowded tabletop of
                    # small objects leaves no free space at that margin (main.py --path_collision_margin).
                    self.config.get('collision_margin', 0.20),
                    self._paper_terms(from_scratch))

        # ====================================
        # = solve optimization
        # ====================================
        start = time.time()
        local_search = bool((self.config.get('paper') or {}).get('local_search'))
        # use global optimization for the first iteration
        if from_scratch:
            opt_result = dual_annealing(
                func=objective,
                bounds=bounds,
                args=aux_args,
                maxfun=self.config['sampling_maxfun'],
                x0=init_sol,
                no_local_search=not local_search,
                minimizer_kwargs={
                    'method': 'SLSQP',
                    'options': self.config['minimizer_options'],
                },
            )
        # use gradient-based local optimization for the following iterations
        else:
            opt_result = minimize(
                fun=objective,
                x0=init_sol,
                args=aux_args,
                bounds=bounds,
                method='SLSQP',
                options=self.config['minimizer_options'],
            )
        solve_time = time.time() - start
        if local_search:
            opt_result.x = np.clip(opt_result.x, -1, 1)

        # ====================================
        # = post-process opt_result
        # ====================================
        if isinstance(opt_result.message, list):
            opt_result.message = opt_result.message[0]
        # rerun to get debug info
        _, debug_dict = objective(opt_result.x, *aux_args, return_debug_dict=True)
        debug_dict['sol'] = opt_result.x.reshape(-1, 6)
        debug_dict['msg'] = opt_result.message
        debug_dict['solve_time'] = solve_time
        debug_dict['from_scratch'] = from_scratch
        debug_dict['type'] = 'path_solver'
        # unnormailze
        sol = unnormalize_vars(opt_result.x, og_bounds)
        # add end pose
        poses_euler = np.concatenate([sol.reshape(-1, 6), end_pose[None]], axis=0)
        poses_quat = T.convert_pose_euler2quat(poses_euler)  # [num_control_points, 7]
        opt_result = self._check_opt_result(opt_result, poses_quat, debug_dict, og_bounds)
        # cache opt_result for future use if successful
        if opt_result.success:
            self.last_opt_result = copy.deepcopy(opt_result)
        # previous solution for the consistency cost: the dense path just returned, cached only
        # on success like last_opt_result, so a failed path never becomes the next anchor
        if opt_result.success and self.config.get('paper', {}).get('consistency_weight', 0.0) > 0:
            cps = np.concatenate([start_pose[None], sol.reshape(-1, 6), end_pose[None]], axis=0)
            cps_homo = T.convert_pose_euler2mat(cps)
            dense, _ = get_samples_jitted(cps_homo, T.convert_pose_mat2quat(cps_homo),
                                          self.config['opt_interpolate_pos_step_size'],
                                          self.config['opt_interpolate_rot_step_size'])
            self.last_dense_pos = np.asarray(dense)[:, :3]
        return poses_quat, debug_dict

    def _paper_terms(self, from_scratch):
        """The paper's extra path costs (config path_solver.paper; main.py --rekep_paper), or None
        for the demo objective. The consistency term has no previous solution at the start of a
        stage (from_scratch), as the paper's first solve of a stage is from scratch too."""
        cfg = self.config.get('paper')
        if not cfg:
            return None
        terms = dict(cfg)
        if from_scratch:  # forget the previous stage's path (see subgoal_solver._paper_terms)
            self.last_dense_pos = None
        terms['prev_pos'] = getattr(self, 'last_dense_pos', None)
        return terms