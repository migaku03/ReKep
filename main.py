import copy
import yaml
import torch
import numpy as np
import json
import os
import argparse
from environment import ReKepOGEnv
from keypoint_proposal import KeypointProposer
from constraint_generation import ConstraintGenerator
from ik_solver import IKSolver
from subgoal_solver import SubgoalSolver
from path_solver import PathSolver
from visualizer import Visualizer
import transform_utils as T
# Importing a robot class is what registers it with OmniGibson, so config.yaml can name it.
# WidowXAI lives in this repo rather than under omnigibson/robots/ so that the BEHAVIOR-1K
# checkout the Fetch baseline depends on stays untouched -- see docs/sim_platform_decision.md.
from robots.widowxai import WidowXAI  # noqa: F401  (imported for the side effect of registering)
from utils import (
    bcolors,
    get_config,
    load_functions_from_txt,
    get_linear_interpolation_steps,
    spline_interpolate_poses,
    get_callable_grasping_cost_fn,
    print_opt_debug_dict,
)

# The paper's real-world system (arXiv:2409.01652v2), where the demo code differs. Values the
# paper states are marked [paper]; the paper gives no weights for its auxiliary costs, so those
# take the demo's existing scale for the nearest term [scale].
REKEP_PAPER = {
    'subgoal_solver': {
        'collision_margin': 0.15,          # [paper] A.8 "threshold of 15cm" (HTML v2; PDF unchecked)
        'max_collision_points': 30,        # [paper] A.8 "maximum of 30 points"
        'paper': {
            'ik_residual_weight': 20.0,    # [paper] A.8 reachability = residual of an IK solve; x20 like the
                                           #   demo's iteration-count cost, which 0 brings back [scale]
            'facing_down_bounds': True,    # [paper] A.8 bound to the facing-down hemisphere
            'facing_down_weight': 200.0,   # the same bound as a penalty, for facing_down_bounds=false; a bound,
                                           #   so weighted like a constraint violation (x200) [scale]
            'consistency_weight': 1.0,     # [paper] A.8 consistency cost; x1.0 like the pose regulariser [scale]
            'resume_from_last': True,      # [paper] A.8 re-solves continue from the previous solution
            'compiled': True,              # speed only, not from the paper: the same costs as machine code (numba)
        },
    },
    'path_solver': {
        'max_collision_points': 30,        # [paper] A.8/A.9
        'paper': {
            'ignore_radius': 0.05,         # [paper] A.9 "ignore the collision ... 5cm radius near the start and the target"
            'table_z': 0.6905,             # fallback only: replaced by table_1's raycast collision surface once the scene is loaded
            'table_weight': 0.5,           # [paper] A.9 table clearance; x0.5 like path collision [scale]
            'consistency_weight': 1.0,     # [paper] A.9 consistency cost [scale]
            'ik_residual_weight': 20.0,    # [paper] reachability as in subgoal_solver [scale]
            'facing_down_bounds': True,    # [paper] orientation bound as in subgoal_solver
            'local_search': True,          # [paper] SLSQP polish of a stage's first solve
            'compiled': True,              # speed only, not from the paper: as in subgoal_solver
        },
    },
    'env': {
        'paper_execution': {'interp_pos': 0.005, 'interp_rot_deg': 1.0,  # [paper] A.2 5mm / 1 degree
                            'ik': 'dls'},  # [paper] A.2 PyBullet IK = damped least squares (ik_solver.solve_dls)
    },
}



def table_collision_top(table, n=7):
    """Median height at which rays cast straight down over the table's footprint first hit one of
    the table's own collision shapes (objects standing on it are looked through)."""
    import omnigibson as og
    lo, hi = (T.to_numpy(v) for v in table.aabb)
    zs = []
    for fx in np.linspace(0.1, 0.9, n):
        for fy in np.linspace(0.1, 0.9, n):
            hits = []

            def cb(h, hits=hits):
                if str(h.rigid_body).startswith(table.prim_path):
                    hits.append(float(h.position[2]))
                return True
            og.sim.psqi.raycast_all([float(lo[0] + fx * (hi[0] - lo[0])), float(lo[1] + fy * (hi[1] - lo[1])),
                                     float(hi[2]) + 0.5], [0.0, 0.0, -1.0], float(hi[2] - lo[2]) + 0.5, cb)
            if hits:
                zs.append(max(hits))
    return float(np.median(zs)) if zs else None

class Main:
    def __init__(self, scene_file, visualize=False, config_path="./configs/config.yaml",
                 collision_margins=(None, None), ik_max_joint_jump=None, rekep_paper=False,
                 overrides=None):
        global_config = get_config(config_path=config_path)
        # --rekep_paper: the parts of the paper's real-world system the demo code leaves out
        # (docs/rekep_sim_vs_real.md ch.8 in the research repo). Applied first, so the explicit
        # margin flags below still override the paper's sub-goal margin.
        if rekep_paper:
            for key, value in REKEP_PAPER.items():
                global_config[key].update(copy.deepcopy(value))
        # --set section.key=value (repeatable): one-off overrides for experiments, applied after
        # --rekep_paper so a sweep can vary any single value of it
        for spec in (overrides or []):
            key, value = spec.split('=', 1)
            node = global_config
            *path, leaf = key.split('.')
            for p in path:
                node = node.setdefault(p, {})
            node[leaf] = yaml.safe_load(value)
            print(f'[CONFIG] {key} = {node[leaf]!r}', flush=True)
        # --ik_max_joint_jump: see environment.py _solve_joint_target
        if ik_max_joint_jump is not None:
            global_config['env']['ik_max_joint_jump'] = ik_max_joint_jump
            if rekep_paper:
                print(f'{bcolors.WARNING}[CONFIG] --ik_max_joint_jump has no effect with --rekep_paper '
                      f'(paper execution does not use _solve_joint_target){bcolors.ENDC}', flush=True)
        # --path_collision_margin / --subgoal_collision_margin override the config for one run
        for key, margin in zip(('path_solver', 'subgoal_solver'), collision_margins):
            if margin is not None:
                global_config[key]['collision_margin'] = margin
        self.config = global_config['main']
        self.bounds_min = np.array(self.config['bounds_min'])
        self.bounds_max = np.array(self.config['bounds_max'])
        self.visualize = visualize
        # set random seed
        np.random.seed(self.config['seed'])
        torch.manual_seed(self.config['seed'])
        torch.cuda.manual_seed(self.config['seed'])
        # initialize keypoint proposer and constraint generator
        self.kp_config = global_config['keypoint_proposer']
        self.keypoint_proposer = KeypointProposer(self.kp_config)
        self.constraint_generator = ConstraintGenerator(global_config['constraint_generator'])
        # initialize environment
        self.env = ReKepOGEnv(global_config['env'], scene_file, verbose=False)
        # setup ik solver (for reachability cost)
        #
        # Which descriptor and which target link come from config.yaml rather than from a check
        # on the robot's class, so that switching robots is a config edit. The IK here only
        # produces a reachability cost for the solvers; execution goes through OmniGibson's own
        # controller, so the target link needs to be the right *link*, not a perfect eef frame.
        ik_cfg = self.config['ik']
        ik_solver = IKSolver(
            robot_description_path=os.path.join(os.path.dirname(__file__), "configs", ik_cfg['descriptor']),
            robot_urdf_path=self.env.robot.urdf_path,
            eef_name=ik_cfg['eef_name'],
            reset_joint_pos=self.env.reset_joint_pos,
            world2robot_homo=self.env.world2robot_homo,
        )
        # same eef -> IK-link correction the executor uses (environment.py
        # _setup_joint_space_execution), so the reachability cost judges the orientation that
        # will actually be commanded. Only set where measured; Fetch keeps its old behaviour.
        if getattr(self.env, 'joint_space_execution', False):
            ik_solver.eef_to_link = self.env.eef_to_ik_link
        # the path cost's table plane is the loaded scene's table top as PhysX sees it: rays cast
        # straight down onto table_1's collision shapes (0.6905 in the claw scenes). The table's
        # AABB top (0.697) is its visual mesh, 6.5 mm above the surface objects actually rest on.
        table = self.env.og_env.scene.object_registry("name", "table_1")
        paper_path = global_config['path_solver'].get('paper')
        set_keys = {spec.split('=', 1)[0] for spec in (overrides or [])}
        if (paper_path is not None and 'table_z' in paper_path and table is not None
                and 'path_solver.paper.table_z' not in set_keys):  # an explicit --set wins
            surf, src = table_collision_top(table), 'table_1 collision surface, raycast median'
            if surf is None:
                surf, src = float(T.to_numpy(table.aabb[1])[2]), 'table_1 AABB top (raycast found nothing)'
            paper_path['table_z'] = surf
            print(f"[CONFIG] path_solver.paper.table_z = {surf:.4f} ({src})", flush=True)
        self.table_z = paper_path['table_z'] if paper_path is not None and 'table_z' in paper_path else None
        # initialize solvers
        self.subgoal_solver = SubgoalSolver(global_config['subgoal_solver'], ik_solver, self.env.reset_joint_pos)
        self.path_solver = PathSolver(global_config['path_solver'], ik_solver, self.env.reset_joint_pos)
        # initialize visualizer
        if self.visualize:
            self.visualizer = Visualizer(global_config['visualizer'], self.env)

    def perform_task(self, instruction, rekep_program_dir=None, disturbance_seq=None, obj_offsets=None,
                     program_meta=None):
        """program_meta: per-task settings a person gives, merged into a VLM-generated program's
        metadata (live query only; a cached program carries its own): grasp_jaw_radial, outcome."""
        self.env.reset()
        # --obj_offset NAME:DX,DY: slide an object across the table after reset (trial-to-trial
        # variation; identical starts give identical runs). Cached keypoints inside the object's
        # starting AABB are shifted with it in _execute.
        self._obj_offsets = []
        for spec in (obj_offsets or []):
            import omnigibson as og
            import torch as th
            name, d = spec.split(':', 1)
            dx, dy = (float(v) for v in d.split(','))
            o = self.env.og_env.scene.object_registry("name", name)
            assert o is not None, f'--obj_offset: no object named {name}'
            lo, hi = (T.to_numpy(v).copy() for v in o.aabb)
            pos, quat = o.get_position_orientation()
            pos = T.to_numpy(pos).copy(); pos[0] += dx; pos[1] += dy
            o.set_position_orientation(position=th.tensor(pos, dtype=th.float32), orientation=quat)
            o.set_linear_velocity(th.zeros(3)); o.set_angular_velocity(th.zeros(3))
            for _ in range(10):
                og.sim.step()
            moved = T.to_numpy(o.get_position_orientation()[0]) - (pos - np.array([dx, dy, 0.0]))
            print(f"[OBJ OFFSET] {name} shifted by ({dx:+.3f}, {dy:+.3f}); settled displacement "
                  f"{np.round(moved, 4).tolist()}", flush=True)
            self._obj_offsets.append((name, lo, hi, np.array([dx, dy, 0.0])))
        # the pen lies flat after reset, so its longest AABB axis is its length (_report_outcome)
        _pen = self.env.og_env.scene.object_registry("name", "pen_1")
        if _pen is not None:
            _lo, _hi = (T.to_numpy(v) for v in _pen.aabb)
            self._pen_length = float(np.max(_hi - _lo))
        cam_obs = self.env.get_cam_obs()
        rgb = cam_obs[self.config['vlm_camera']]['rgb']
        points = cam_obs[self.config['vlm_camera']]['points']
        mask, ignore_ids = self.env.get_proposal_mask(cam_obs[self.config['vlm_camera']], self.kp_config)
        # ====================================
        # = keypoint proposal and constraint generation
        # ====================================
        if rekep_program_dir is None:
            keypoints, projected_img = self.keypoint_proposer.get_keypoints(rgb, points, mask, ignore_ids)
            print(f'{bcolors.HEADER}Got {len(keypoints)} proposed keypoints{bcolors.ENDC}')
            if self.visualize:
                self.visualizer.show_img(projected_img)
            metadata = {'init_keypoint_positions': keypoints, 'num_keypoints': len(keypoints)}
            metadata.update(program_meta or {})
            rekep_program_dir = self.constraint_generator.generate(projected_img, instruction, metadata)
            print(f'{bcolors.HEADER}Constraints generated{bcolors.ENDC}')
        # ====================================
        # = execute
        # ====================================
        self._execute(rekep_program_dir, disturbance_seq)

    def _report_outcome(self):
        """Say whether the pen actually ended up in the holder.

        Nothing else does. The loop above returns as soon as the last stage's action queue is
        empty, which reports "finished" for a run that dropped the pen 21 cm wide of the holder,
        and the recorded video is not a fallback -- one run came out 1037 frames of pure black.
        So measure the end state directly, from the two objects' AABBs (the same access pattern
        as the geometry check at environment.py:134-141).

        Call this after env.sleep(), so the pen has settled wherever it is going to settle.
        """
        scene = self.env.og_env.scene
        if 'outcome' in self.program_info:
            return self._report_place_outcome(self.program_info['outcome'])
        pen, holder = (scene.object_registry("name", n) for n in ('pen_1', 'pencil_holder_1'))
        if pen is None or holder is None:
            print(f"{bcolors.FAIL}[OUTCOME] cannot judge: pen_1 or pencil_holder_1 missing{bcolors.ENDC}", flush=True)
            return
        p_lo, p_hi = (T.to_numpy(v) for v in pen.aabb)
        h_lo, h_hi = (T.to_numpy(v) for v in holder.aabb)
        pen_xy = (p_lo[:2] + p_hi[:2]) / 2

        # inserted: the pen's lowest point is below the rim, i.e. it is down inside the vessel
        inserted = bool(p_lo[2] < h_hi[2])
        # centred: the pen's horizontal centre lies within the holder's footprint
        centred = bool(np.all(pen_xy >= h_lo[:2]) and np.all(pen_xy <= h_hi[:2]))
        # upright: a pen standing up spans most of its length in z; lying down only its thickness.
        # The threshold was a fixed 0.20 m, written for the Fetch scene's 24.24 cm pen -- the
        # rescaled WidowX AI scene's 18.65 cm pen could never pass it even standing perfectly
        # upright. Scale it to the pen actually loaded: 80% of its longest AABB axis at spawn
        # (lying flat, so that axis is its length) -- 0.194 m for the Fetch pen, same verdicts.
        span_z = float(p_hi[2] - p_lo[2])
        pen_len = getattr(self, '_pen_length', None) or 0.2424
        upright = bool(span_z > 0.8 * pen_len)

        print(f"[OUTCOME] pen   aabb z=[{p_lo[2]:.4f}, {p_hi[2]:.4f}] xy_centre=[{pen_xy[0]:.4f}, {pen_xy[1]:.4f}]", flush=True)
        print(f"[OUTCOME] holder aabb z=[{h_lo[2]:.4f}, {h_hi[2]:.4f}] "
              f"xy=[{h_lo[0]:.3f},{h_lo[1]:.3f}]-[{h_hi[0]:.3f},{h_hi[1]:.3f}]", flush=True)
        # how far the pen missed by, horizontally. This is the number worth watching while
        # tuning: "inserted" on its own is satisfied by a pen standing on the table beside the
        # holder, since its bottom is below the rim either way, so it only means anything
        # together with "centred".
        holder_xy = (h_lo[:2] + h_hi[:2]) / 2
        miss_cm = float(np.linalg.norm(pen_xy - holder_xy)) * 100
        print(f"[OUTCOME]   horizontal miss from holder centre: {miss_cm:.2f} cm", flush=True)
        print(f"[OUTCOME]   inserted (pen bottom {p_lo[2]:.4f} < rim {h_hi[2]:.4f}): {inserted}"
              f"   <- only meaningful with centred", flush=True)
        print(f"[OUTCOME]   centred  (xy centre inside holder footprint):           {centred}", flush=True)
        print(f"[OUTCOME]   upright  (z span {span_z * 100:.2f} cm > {80 * pen_len:.1f} cm):         {upright}", flush=True)
        ok = inserted and centred and upright
        colour = bcolors.OKGREEN if ok else bcolors.FAIL
        print(f"{colour}[OUTCOME] {'SUCCESS' if ok else 'FAILURE'}{bcolors.ENDC}", flush=True)

    def _report_place_outcome(self, spec):
        """Claw-machine tasks: did spec['object'] end up resting on spec['target']?

        Judged from the AABBs after env.sleep(): the object's horizontal centre is inside the
        target's footprint, its bottom is no more than 3 cm above the target's top (resting on
        it, not hanging in the air), and the gripper is no longer holding it.
        """
        scene = self.env.og_env.scene
        obj, target = (scene.object_registry("name", n) for n in (spec['object'], spec['target']))
        if obj is None or target is None:
            print(f"{bcolors.FAIL}[OUTCOME] cannot judge: {spec} not found{bcolors.ENDC}", flush=True)
            return
        o_lo, o_hi = (T.to_numpy(v) for v in obj.aabb)
        t_lo, t_hi = (T.to_numpy(v) for v in target.aabb)
        o_xy = (o_lo[:2] + o_hi[:2]) / 2
        t_xy = (t_lo[:2] + t_hi[:2]) / 2
        centred = bool(np.all(o_xy >= t_lo[:2]) and np.all(o_xy <= t_hi[:2]))
        resting = bool(o_lo[2] <= t_hi[2] + 0.03)
        released = not self.env.is_grasping(obj)
        print(f"[OUTCOME] {obj.name} aabb z=[{o_lo[2]:.4f}, {o_hi[2]:.4f}] xy_centre={np.round(o_xy, 4).tolist()}", flush=True)
        print(f"[OUTCOME] {target.name} aabb z=[{t_lo[2]:.4f}, {t_hi[2]:.4f}] "
              f"xy=[{t_lo[0]:.3f},{t_lo[1]:.3f}]-[{t_hi[0]:.3f},{t_hi[1]:.3f}]", flush=True)
        print(f"[OUTCOME]   horizontal miss from {target.name} centre: "
              f"{np.linalg.norm(o_xy - t_xy) * 100:.2f} cm", flush=True)
        print(f"[OUTCOME]   centred  (xy centre inside {target.name} footprint): {centred}", flush=True)
        print(f"[OUTCOME]   resting  (bottom {o_lo[2]:.4f} <= top {t_hi[2]:.4f} + 0.03): {resting}", flush=True)
        print(f"[OUTCOME]   released (not in the gripper): {released}", flush=True)
        # the target must still be where it started: G1 (2026-12-03) passed the three checks above
        # with the box stood on its end (z extent 6 cm -> 33 cm) by a cup thrown at release
        undisturbed = True
        if getattr(self, '_target_aabb0', None) is not None:
            t0_lo, t0_hi = self._target_aabb0
            moved = np.linalg.norm((t_lo + t_hi) / 2 - (t0_lo + t0_hi) / 2)
            resized = np.max(np.abs((t_hi - t_lo) - (t0_hi - t0_lo)))
            undisturbed = bool(moved <= 0.02 and resized <= 0.01)
            print(f"[OUTCOME]   undisturbed ({target.name} centre moved {moved * 100:.2f} cm <= 2, "
                  f"extent changed {resized * 100:.2f} cm <= 1): {undisturbed}", flush=True)
        ok = centred and resting and released and undisturbed
        colour = bcolors.OKGREEN if ok else bcolors.FAIL
        print(f"{colour}[OUTCOME] {'SUCCESS' if ok else 'FAILURE'}{bcolors.ENDC}", flush=True)

    def _release_goal_met(self):
        """Opt-in (config main.check_goal_before_release): only let go once this stage's subgoal
        constraints actually hold at the measured keypoints.

        Upstream releases as soon as the path's action queue is empty, whether or not the arm got
        where the path was going. On the rescaled WidowX AI scene one run (run12) finished its
        last move with the position right (0.8 mm) but the gripper 65 deg off, so the pen was
        not vertical -- and the release dropped it 17 cm wide of the holder. Every earlier
        failure that ended with the pen lying beside the holder looks the same way.
        """
        if not self.config.get('check_goal_before_release', False):
            return True
        kps = np.concatenate([[self.env.get_ee_pos()], self.env.get_keypoint_positions()], axis=0)
        violations = [float(c(kps[0], kps[1:])) for c in self.constraint_fns[self.stage]['subgoal']]
        tol = self.config['release_goal_tolerance']
        ok = all(v <= tol for v in violations)
        self._release_checks = getattr(self, '_release_checks', 0) + 1
        print(f"[RELEASE CHECK] #{self._release_checks} subgoal violations "
              f"{np.round(violations, 4).tolist()} (tol {tol}) -> {'release' if ok else 'NOT YET, re-plan'}",
              flush=True)
        return ok

    def _update_disturbance_seq(self, stage, disturbance_seq):
        if disturbance_seq is not None:
            if stage in disturbance_seq and not self.applied_disturbance[stage]:
                # set the disturbance sequence, the generator will yield and instantiate one disturbance function for each env.step until it is exhausted
                self.env.disturbance_seq = disturbance_seq[stage](self.env)
                self.applied_disturbance[stage] = True

    def _execute(self, rekep_program_dir, disturbance_seq=None):
        # load metadata
        with open(os.path.join(rekep_program_dir, 'metadata.json'), 'r') as f:
            self.program_info = json.load(f)
        self.applied_disturbance = {stage: False for stage in range(1, self.program_info['num_stages'] + 1)}
        self.env.rim_grasp = bool(self.program_info.get('grasp_jaw_radial', False))
        # register keypoints to be tracked
        kps = np.array(self.program_info['init_keypoint_positions'], dtype=float)
        for name, lo, hi, delta in getattr(self, '_obj_offsets', []):
            inside = np.all((kps >= lo - 0.015) & (kps <= hi + 0.015), axis=1)
            kps[inside] += delta
            print(f"[OBJ OFFSET] keypoints {np.flatnonzero(inside).tolist()} moved with {name}", flush=True)
        # register_keypoints snaps each keypoint to the nearest of trimesh.sample(1000) surface points,
        # and trimesh draws them from the global numpy RNG when no seed is given. Re-seed here so the
        # snapped keypoints (and hence the grasp) do not depend on how many random numbers earlier,
        # unrelated code happened to draw (a raycast for table_z shifted them by up to 1.2 cm,
        # cups_red_cup_V1 vs W1, 2026-12-04).
        np.random.seed(self.config['seed'])
        self.env.register_keypoints(kps.tolist() if getattr(self, '_obj_offsets', []) else
                                    self.program_info['init_keypoint_positions'])
        # load constraints
        self.constraint_fns = dict()
        for stage in range(1, self.program_info['num_stages'] + 1):  # stage starts with 1
            stage_dict = dict()
            for constraint_type in ['subgoal', 'path']:
                load_path = os.path.join(rekep_program_dir, f'stage{stage}_{constraint_type}_constraints.txt')
                get_grasping_cost_fn = get_callable_grasping_cost_fn(self.env)  # special grasping function for VLM to call
                stage_dict[constraint_type] = load_functions_from_txt(load_path, get_grasping_cost_fn) if os.path.exists(load_path) else []
            self.constraint_fns[stage] = stage_dict
        
        # bookkeeping of which keypoints can be moved in the optimization
        self.keypoint_movable_mask = np.zeros(self.program_info['num_keypoints'] + 1, dtype=bool)
        self.keypoint_movable_mask[0] = True  # first keypoint is always the ee, so it's movable

        # the target container's starting AABB, so the outcome can say whether it was knocked over
        spec = self.program_info.get('outcome')
        tgt = self.env.og_env.scene.object_registry("name", spec['target']) if spec else None
        self._target_aabb0 = tuple(T.to_numpy(v).copy() for v in tgt.aabb) if tgt is not None else None

        # main loop
        self.last_sim_step_counter = -np.inf
        self._update_stage(1)
        while True:
            scene_keypoints = self.env.get_keypoint_positions()
            self.keypoints = np.concatenate([[self.env.get_ee_pos()], scene_keypoints], axis=0)  # first keypoint is always the ee
            print(f"[DEBUG keypoints] stage={self.stage} ee={np.round(self.keypoints[0],4)} scene={np.round(scene_keypoints,4).tolist()} movable={self.keypoint_movable_mask.tolist()}", flush=True)
            self.curr_ee_pose = self.env.get_ee_pose()
            self.curr_joint_pos = self.env.get_arm_joint_postions()
            self.sdf_voxels = self.env.get_sdf_voxels(self.config['sdf_voxel_size'])
            self.collision_points = self.env.get_collision_points()
            # ====================================
            # = decide whether to backtrack
            # ====================================
            backtrack = False
            if self.stage > 1:
                path_constraints = self.constraint_fns[self.stage]['path']
                for constraints in path_constraints:
                    violation = constraints(self.keypoints[0], self.keypoints[1:])
                    if violation > self.config['constraint_tolerance']:
                        backtrack = True
                        break
            if backtrack:
                # determine which stage to backtrack to based on constraints
                for new_stage in range(self.stage - 1, 0, -1):
                    path_constraints = self.constraint_fns[new_stage]['path']
                    # if no constraints, we can safely backtrack
                    if len(path_constraints) == 0:
                        break
                    # otherwise, check if all constraints are satisfied
                    all_constraints_satisfied = True
                    for constraints in path_constraints:
                        violation = constraints(self.keypoints[0], self.keypoints[1:])
                        if violation > self.config['constraint_tolerance']:
                            all_constraints_satisfied = False
                            break
                    if all_constraints_satisfied:   
                        break
                print(f"{bcolors.HEADER}[stage={self.stage}] backtrack to stage {new_stage}{bcolors.ENDC}")
                self._update_stage(new_stage)
            else:
                # apply disturbance
                self._update_disturbance_seq(self.stage, disturbance_seq)
                # ====================================
                # = get optimized plan
                # ====================================
                if self.last_sim_step_counter == self.env.step_counter:
                    print(f"{bcolors.WARNING}sim did not step forward within last iteration (HINT: adjust action_steps_per_iter to be larger or the pos_threshold to be smaller){bcolors.ENDC}")
                next_subgoal = self._get_next_subgoal(from_scratch=self.first_iter)
                next_path = self._get_next_path(next_subgoal, from_scratch=self.first_iter)
                self.first_iter = False
                self.action_queue = next_path.tolist()
                self.last_sim_step_counter = self.env.step_counter

                # ====================================
                # = execute
                # ====================================
                # determine if we proceed to the next stage
                count = 0
                while len(self.action_queue) > 0 and count < self.config['action_steps_per_iter']:
                    next_action = self.action_queue.pop(0)
                    precise = len(self.action_queue) == 0
                    self.env.execute_action(next_action, precise=precise)
                    count += 1
                if len(self.action_queue) == 0:
                    if self.is_release_stage and not self._release_goal_met():
                        # re-plan from wherever the arm actually got to, instead of dropping
                        continue
                    if self.is_grasp_stage:
                        self._execute_grasp_action()
                    elif self.is_release_stage:
                        self._execute_release_action()
                    # if completed, save video and return
                    if self.stage == self.program_info['num_stages']:
                        self.env.sleep(2.0)
                        self.env.report_step_timing()  # [STEP TIMING] chapter 20, remove with ch.7
                        self._report_outcome()
                        save_path = self.env.save_video()
                        print(f"{bcolors.OKGREEN}Video saved to {save_path}\n\n{bcolors.ENDC}")
                        return
                    # progress to next stage
                    self._update_stage(self.stage + 1)

    def _get_next_subgoal(self, from_scratch):
        subgoal_constraints = self.constraint_fns[self.stage]['subgoal']
        path_constraints = self.constraint_fns[self.stage]['path']
        # opt-in (config main.grasp_across_long_axis): make the grasp close across the target
        # object's long axis -- see grasp_perp_cost in subgoal_solver.py
        grasp_obj_axis = None
        if self.is_grasp_stage and self.config.get('grasp_across_long_axis', False):
            grasp_obj = self.env.get_object_by_keypoint(self.program_info['grasp_keypoints'][self.stage - 1])
            grasp_obj_axis = self.env.get_object_long_axis(grasp_obj)
            print(f"[GRASP AXIS] {grasp_obj.name} long axis = "
                  f"{None if grasp_obj_axis is None else np.round(grasp_obj_axis, 3).tolist()}", flush=True)
        # opt-in per program (metadata "grasp_jaw_radial": true): pinch the rim of a round object
        # (plate, cup, glass) with one finger on each side of the wall. That needs the jaws to
        # close along the radius at the grasp point, i.e. across the rim's tangent -- so hand the
        # tangent to the same grasp_perp_cost the long-axis grasp uses.
        if self.is_grasp_stage and grasp_obj_axis is None and self.program_info.get('grasp_jaw_radial', False):
            kp_idx = self.program_info['grasp_keypoints'][self.stage - 1]
            grasp_obj = self.env.get_object_by_keypoint(kp_idx)
            lo, hi = (T.to_numpy(v) for v in grasp_obj.aabb)
            radial = self.keypoints[kp_idx + 1] - (lo + hi) / 2  # keypoints[0] is the eef
            radial[2] = 0.0
            if np.linalg.norm(radial) > 1e-3:
                radial /= np.linalg.norm(radial)
                grasp_obj_axis = np.cross([0.0, 0.0, 1.0], radial)
            print(f"[GRASP AXIS] {grasp_obj.name} rim grasp: radial={np.round(radial, 3).tolist()} "
                  f"tangent={None if grasp_obj_axis is None else np.round(grasp_obj_axis, 3).tolist()}",
                  flush=True)
        subgoal_pose, debug_dict = self.subgoal_solver.solve(self.curr_ee_pose,
                                                            self.keypoints,
                                                            self.keypoint_movable_mask,
                                                            subgoal_constraints,
                                                            path_constraints,
                                                            self.sdf_voxels,
                                                            self.collision_points,
                                                            self.is_grasp_stage,
                                                            self.curr_joint_pos,
                                                            from_scratch=from_scratch,
                                                            grasp_obj_axis=grasp_obj_axis)
        subgoal_pose_homo = T.convert_pose_quat2mat(subgoal_pose)
        # if grasp stage, back up a bit to leave room for grasping.
        #
        # Upstream backs off by grasp_depth/2 here and advances by grasp_depth in
        # _execute_grasp_action, so the gripper lands grasp_depth/2 PAST the pose the solver
        # actually returned. Along upstream's local X that overshoot slides along the pen's long
        # axis and is harmless (arguably deliberate: it seats the pen between the fingers). Along
        # local Z -- the real approach axis, see subgoal_solver.py:71 -- the same overshoot drives
        # the gripper into the tabletop. See config.yaml grasp_approach_axis / grasp_standoff_ratio.
        if self.is_grasp_stage:
            _col = {'x': 0, 'z': 2}[self.config.get('grasp_approach_axis', 'x')]
            _ratio = self.config.get('grasp_standoff_ratio', 0.5)
            _standoff = np.zeros(3)
            _standoff[_col] = -self.config['grasp_depth'] * _ratio
            subgoal_pose[:3] += subgoal_pose_homo[:3, :3] @ _standoff
        debug_dict['stage'] = self.stage
        print_opt_debug_dict(debug_dict)
        if self.visualize:
            self.visualizer.visualize_subgoal(subgoal_pose)
        return subgoal_pose

    def _get_next_path(self, next_subgoal, from_scratch):
        path_constraints = self.constraint_fns[self.stage]['path']
        path, debug_dict = self.path_solver.solve(self.curr_ee_pose,
                                                    next_subgoal,
                                                    self.keypoints,
                                                    self.keypoint_movable_mask,
                                                    path_constraints,
                                                    self.sdf_voxels,
                                                    self.collision_points,
                                                    self.curr_joint_pos,
                                                    from_scratch=from_scratch)
        print_opt_debug_dict(debug_dict)
        processed_path = self._process_path(path)
        if self.visualize:
            self.visualizer.visualize_path(processed_path)
        return processed_path

    def _process_path(self, path):
        # spline interpolate the path from the current ee pose
        full_control_points = np.concatenate([
            self.curr_ee_pose.reshape(1, -1),
            path,
        ], axis=0)
        num_steps = get_linear_interpolation_steps(full_control_points[0], full_control_points[-1],
                                                    self.config['interpolate_pos_step_size'],
                                                    self.config['interpolate_rot_step_size'])
        dense_path = spline_interpolate_poses(full_control_points, num_steps)
        # add gripper action
        ee_action_seq = np.zeros((dense_path.shape[0], 8))
        ee_action_seq[:, :7] = dense_path
        ee_action_seq[:, 7] = self.env.get_gripper_null_action()
        return ee_action_seq

    def _update_stage(self, stage):
        self.env.report_step_timing(tag=f'entering stage {stage}')  # [STEP TIMING] ch.20
        # update stage
        self.stage = stage
        self.is_grasp_stage = self.program_info['grasp_keypoints'][self.stage - 1] != -1
        self.is_release_stage = self.program_info['release_keypoints'][self.stage - 1] != -1
        # can only be grasp stage or release stage or none
        assert self.is_grasp_stage + self.is_release_stage <= 1, "Cannot be both grasp and release stage"
        if self.is_grasp_stage:  # ensure gripper is open for grasping stage
            self.env.open_gripper()
        # clear action queue
        self.action_queue = []
        # update keypoint movable mask
        self._update_keypoint_movable_mask()
        self.first_iter = True

    def _update_keypoint_movable_mask(self):
        for i in range(1, len(self.keypoint_movable_mask)):  # first keypoint is ee so always movable
            keypoint_object = self.env.get_object_by_keypoint(i - 1)
            self.keypoint_movable_mask[i] = self.env.is_grasping(keypoint_object)

    def _execute_grasp_action(self):
        pregrasp_pose = self.env.get_ee_pose()
        grasp_pose = pregrasp_pose.copy()
        # Local X, upstream's axis, KEPT ON PURPOSE even though it is the wrong one.
        #
        # subgoal_solver.py:71 had to move from column 0 to column 2 because in this OmniGibson
        # the eef frame's z-axis is the approach axis (chapter 11). By the same argument this
        # line and the standoff in _get_next_subgoal should use z too, and they were changed to
        # z and measured. The result:
        #
        #   - the grasp itself got strictly better: one attempt instead of three, backtracks
        #     5 -> 0, fingers closing symmetrically, ag_obj_in_hand=pen_1 on both the cached and
        #     the live constraint sets
        #   - everything after the grasp got worse: OSC pose not reached 4 -> 23 -> 87, the
        #     trunk pinned at 0.3862, Jacobian condition numbers of 2945 / 4416 / 7722, and the
        #     arm wandering to y = -0.70 with the holder at y = +0.17
        #
        # The reason is geometric. Along x the advance slides the gripper ~5 cm sideways at the
        # pregrasp height and never descends; along z it drives the gripper down onto the
        # tabletop, and holding a pen from that low, extended posture is what pushes the trunk to
        # its stop and the arm into the singularities above. fd397a5 completed this task partly
        # *because* of this bug: it kept the arm high.
        #
        # So the correct axis is known and is not used. What makes the wrong one survive is that
        # local X points along the pen's long axis, so the 5 cm slide stays on the pen -- for a
        # grasp keypoint near the middle. It fails as soon as the keypoint moves toward an end,
        # which is exactly what the live VLM query produced (keypoint 10% along the pen; the
        # slide runs off the end and knocks it away).
        #
        # Fixing this properly means retuning the execution layer, not this line: subgoal_solver's
        # ik_cost carries weight 20.0 against init_pose_cost's 1.0, so the planner will trade
        # large backward motions for slightly easier IK, and nothing corrects the drift on the
        # next iteration. Recorded rather than attempted.
        _axis = self.config.get('grasp_approach_axis', 'x')
        _col = {'x': 0, 'z': 2}[_axis]
        _advance = np.zeros(3)
        _advance[_col] = self.config['grasp_depth']
        grasp_pose[:3] += T.quat2mat(pregrasp_pose[3:]) @ _advance
        # --grasp_min_eef_z (config main.grasp_min_eef_z): never aim the eef (= fingertip, see
        # config_widowxai.yaml) below this height. The advance above is aimed through the object
        # and, for anything low, through the tabletop; the move then cannot converge and the arm
        # pushes into the table with shoulder and elbow at their 27 Nm limit for the whole 120
        # steps. Logged 2026-12-02 (scene_checks/black_plate_lift_explosion.png): that is the state
        # the lift starts from when the arm is flung up at 4 m/s. Off by default (pen unchanged).
        _min_z = self.config.get('grasp_min_eef_z')
        # --set main.grasp_table_clearance=<m> replaces that fixed height: keep the lowest finger-pad
        # point, in this grasp's orientation, <m> above the table's collision surface. The fixed
        # 0.70 let the pads reach the table (surface 0.6923; pads stop with the eef 0.9-1.5 cm
        # above it), so every grasp of the 2026-12-04 X runs ended with shoulder or elbow pressing
        # the table at their 27 Nm limit for 0.5-4.7 s.
        _clear = self.config.get('grasp_table_clearance')
        if _clear is not None and getattr(self, 'table_z', None) is not None:
            _drop = self.env.finger_drop_below_eef(grasp_pose[3:])
            _min_z = self.table_z + _drop + _clear
            print(f"[GRASP] min eef z {_min_z:.4f} = table {self.table_z:.4f} + finger drop {_drop:.4f} "
                  f"+ clearance {_clear:.4f}", flush=True)
        if _min_z is not None and grasp_pose[2] < _min_z:
            print(f"[GRASP] advance target z {grasp_pose[2]:.4f} clamped to {_min_z:.4f}", flush=True)
            grasp_pose[2] = _min_z
        # [GRASP AXES] stays: it is what settled the above, and it fires once per grasp.
        _R = T.quat2mat(pregrasp_pose[3:])
        _ratio = self.config.get('grasp_standoff_ratio', 0.5)
        print(f"[GRASP AXES] axis={_axis} standoff_ratio={_ratio} "
              f"net_overshoot={self.config['grasp_depth'] * (1.0 - _ratio):.4f} "
              f"pregrasp={np.round(pregrasp_pose[:3], 4)} "
              f"localX->world={np.round(_R[:, 0], 3)} localZ->world={np.round(_R[:, 2], 3)} "
              f"applied_delta={np.round(grasp_pose[:3] - pregrasp_pose[:3], 4)}",
              flush=True)
        grasp_action = np.concatenate([grasp_pose, [self.env.get_gripper_close_action()]])
        # precise=True is required, not merely tidy. The advance is deliberately aimed *through*
        # the object, and for a pen on a table that means through the tabletop as well, so the
        # move never converges: the gripper bottoms out at z=0.725 while the (clipped) target is
        # 0.698, and _move_to_waypoint burns its full 120 steps on a 3 cm error it cannot close.
        # That is wasteful but harmless. Relaxing it to precise=False is not: the threshold goes
        # from 3 cm to 10 cm, the 8.5 cm standoff already counts as "reached", and the gripper
        # closes in mid-air without descending at all (measured: eef z 0.7827 -> 0.7816,
        # contacts=[]). Leave the wasted steps alone unless the depth itself is reworked.
        self.env.execute_action(grasp_action, precise=True)
    
    def _execute_release_action(self):
        self.env.open_gripper()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='pen', help='task to perform')
    parser.add_argument('--use_cached_query', action='store_true', help='instead of querying the VLM, use the cached query')
    parser.add_argument('--program_dir', default=None,
                        help='directory of constraints to execute, overriding the task default. '
                             'Lets repeated runs compare two constraint sets without editing this '
                             'file between them -- which matters because run-to-run variation is '
                             'large enough that single runs cannot separate the two')
    parser.add_argument('--apply_disturbance', action='store_true', help='apply disturbance to test the robustness')
    parser.add_argument('--visualize', action='store_true', help='visualize each solution before executing (NOTE: this is blocking and needs to press "ESC" to continue)')
    parser.add_argument('--config', default='./configs/config.yaml',
                        help='config file to run with. The default is the Fetch setup every '
                             'result in chapters 1-20 was measured on; ./configs/config_widowxai.yaml '
                             'swaps in the WidowX AI. Kept as a flag rather than an edit so both '
                             'robots can be run from the same checkout without touching the baseline')
    parser.add_argument('--path_collision_margin', type=float, default=None,
                        help='metres; gripper points nearer than this to the scene are penalised '
                             'along the path (default: config, else ReKep\'s 0.20)')
    parser.add_argument('--subgoal_collision_margin', type=float, default=None,
                        help='metres; the same at the subgoal pose (default: config, else 0.10)')
    parser.add_argument('--ik_max_joint_jump', type=float, default=None,
                        help='rad; with joint-space execution, do not switch arm configuration '
                             'between waypoints when that would move a joint further than this '
                             '(default: off). No effect with --rekep_paper: paper execution solves '
                             'DLS IK from the current joints and never calls _solve_joint_target')
    parser.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE',
                        help='override one config value for this run (YAML value), e.g. '
                             '--set main.grasp_min_eef_z=0.70 --set subgoal_solver.paper.consistency_weight=5')
    parser.add_argument('--obj_offset', action='append', default=[], metavar='NAME:DX,DY',
                        help='after reset, slide object NAME by (DX, DY) m on the table; cached keypoints on it move too')
    parser.add_argument('--rekep_paper', action='store_true',
                        help="use the paper's real-world solver costs and execution (5mm/1deg "
                             "steps, IK from the current joints) where the demo code differs; "
                             "see REKEP_PAPER")
    parser.add_argument('--instruction', default=None,
                        help="override the task's instruction, e.g. 'put the blue cup in the box' "
                             "(what the VLM is asked; ignored by a cached program's constraints)")
    parser.add_argument('--outcome', default=None, metavar='OBJECT:TARGET',
                        help='live query only: object and target for the SUCCESS/FAILURE report, e.g. blue_cup:box')
    args = parser.parse_args()

    if args.apply_disturbance:
        assert args.task == 'pen' and args.use_cached_query, 'disturbance sequence is only defined for cached scenario'

    # ====================================
    # = pen task disturbance sequence
    # ====================================
    def stage1_disturbance_seq(env):
        """
        Move the pen in stage 0 when robot is trying to grasp the pen
        """
        pen = env.og_env.scene.object_registry("name", "pen_1")
        holder = env.og_env.scene.object_registry("name", "pencil_holder_1")
        # disturbance sequence
        pos0, orn0 = pen.get_position_orientation()
        pose0 = np.concatenate([pos0, orn0])
        pos1 = pos0 + np.array([-0.08, 0.0, 0.0])
        orn1 = T.quat_multiply(T.euler2quat(np.array([0, 0, np.pi/4])), orn0)
        pose1 = np.concatenate([pos1, orn1])
        pos2 = pos1 + np.array([0.10, 0.0, 0.0])
        orn2 = T.quat_multiply(T.euler2quat(np.array([0, 0, -np.pi/2])), orn1)
        pose2 = np.concatenate([pos2, orn2])
        control_points = np.array([pose0, pose1, pose2])
        pose_seq = spline_interpolate_poses(control_points, num_steps=25)
        def disturbance(counter):
            if counter < len(pose_seq):
                pose = pose_seq[counter]
                pos, orn = pose[:3], pose[3:]
                pen.set_position_orientation(pos, orn)
                counter += 1
        counter = 0
        while True:
            yield disturbance(counter)
            counter += 1
    
    def stage2_disturbance_seq(env):
        """
        Take the pen out of the gripper in stage 1 when robot is trying to reorient the pen
        """
        apply_disturbance = env.is_grasping()
        pen = env.og_env.scene.object_registry("name", "pen_1")
        holder = env.og_env.scene.object_registry("name", "pencil_holder_1")
        # disturbance sequence
        pos0, orn0 = pen.get_position_orientation()
        pose0 = np.concatenate([pos0, orn0])
        pose1 = np.array([-0.30, -0.15, 0.71, -0.7071068, 0, 0, 0.7071068])
        control_points = np.array([pose0, pose1])
        pose_seq = spline_interpolate_poses(control_points, num_steps=25)
        def disturbance(counter):
            if apply_disturbance:
                if counter < 20:
                    if counter > 15:
                        env.robot.release_grasp_immediately()  # force robot to release the pen
                    else:
                        pass  # do nothing for the other steps
                elif counter < len(pose_seq) + 20:
                    env.robot.release_grasp_immediately()  # force robot to release the pen
                    pose = pose_seq[counter - 20]
                    pos, orn = pose[:3], pose[3:]
                    pen.set_position_orientation(pos, orn)
                    counter += 1
        counter = 0
        while True:
            yield disturbance(counter)
            counter += 1
    
    def stage3_disturbance_seq(env):
        """
        Move the holder in stage 2 when robot is trying to drop the pen into the holder
        """
        pen = env.og_env.scene.object_registry("name", "pen_1")
        holder = env.og_env.scene.object_registry("name", "pencil_holder_1")
        # disturbance sequence
        pos0, orn0 = holder.get_position_orientation()
        pose0 = np.concatenate([pos0, orn0])
        pos1 = pos0 + np.array([-0.02, -0.15, 0.0])
        orn1 = orn0
        pose1 = np.concatenate([pos1, orn1])
        control_points = np.array([pose0, pose1])
        pose_seq = spline_interpolate_poses(control_points, num_steps=5)
        def disturbance(counter):
            if counter < len(pose_seq):
                pose = pose_seq[counter]
                pos, orn = pose[:3], pose[3:]
                holder.set_position_orientation(pos, orn)
                counter += 1
        counter = 0
        while True:
            yield disturbance(counter)
            counter += 1

    task_list = {
        'pen': {
            'scene_file': './configs/og_scene_file_pen.json',
            'instruction': 'reorient the white pen and drop it upright into the black pen holder',
            'rekep_program_dir': './vlm_query/pen',  # the author's 2024 cached query
            'disturbance_seq': {1: stage1_disturbance_seq, 2: stage2_disturbance_seq, 3: stage3_disturbance_seq},
            },
        # Same task, but pen_1/pencil_holder_1/table_1 rescaled to realistic real-world sizes
        # (docs/widowxai_bringup_status.md, "Object and robot scale, measured") instead of the
        # Fetch-era oversized ones -- og_scene_file_pen.json is left untouched so Fetch keeps
        # working on the fat pen its assisted-grasp geometry actually needs (see the scale
        # comment in og_scene_file_pen_widowxai.json's derivation, docs/widowxai_bringup_status.md).
        'pen_widowxai': {
            'scene_file': './configs/og_scene_file_pen_widowxai.json',
            'instruction': 'reorient the white pen and drop it upright into the black pen holder',
            'rekep_program_dir': './vlm_query/pen_widowxai',
            },
        # Claw-machine scenes (configs/claw_scenes.yaml). The instruction is per trial, so pass
        # --program_dir for a hand-written program (vlm_query/tableware_<object>, written by
        # tools/make_tableware_programs.py) or let the VLM generate one from the instruction.
        'tableware': {
            'scene_file': './configs/og_scene_file_claw_tableware.json',
            'instruction': 'put the red cup on the tray',
            # round objects: pinch the rim (main.py _get_next_subgoal); given to VLM-generated
            # programs too, so a VLM-vs-hand comparison does not also change the grasp
            'program_meta': {'grasp_jaw_radial': True},
            'rekep_program_dir': './vlm_query/tableware_red_cup',
            },
        # tableware split in two (configs/claw_scenes.yaml); programs from tools/make_claw_programs.py
        'cups': {
            'scene_file': './configs/og_scene_file_claw_cups.json',
            'instruction': 'put the red cup in the box',
            # round objects: pinch the rim (main.py _get_next_subgoal); given to VLM-generated
            # programs too, so a VLM-vs-hand comparison does not also change the grasp
            'program_meta': {'grasp_jaw_radial': True},
            'rekep_program_dir': './vlm_query/cups_red_cup',
            },
        'plates': {
            'scene_file': './configs/og_scene_file_claw_plates.json',
            'instruction': 'put the black plate on the tray',
            # round objects: pinch the rim (main.py _get_next_subgoal); given to VLM-generated
            # programs too, so a VLM-vs-hand comparison does not also change the grasp
            'program_meta': {'grasp_jaw_radial': True},
            'rekep_program_dir': './vlm_query/plates_black_plate',
            },
        # fruit and vegetables into a low bowl: solid, no rim, so the default top-down grasp (no grasp_jaw_radial)
        'basic': {
            'scene_file': './configs/og_scene_file_claw_basic.json',
            'instruction': 'put the red pepper in the bowl',
            'rekep_program_dir': './vlm_query/basic_red_pepper',
            },
        # toys: letter blocks and balls into the toy box, top-down grasp like 'basic'
        'toys': {
            'scene_file': './configs/og_scene_file_claw_toys.json',
            'instruction': 'put the red block in the box',
            'rekep_program_dir': './vlm_query/toys_red_block',
            },
    }
    task = task_list[args.task]
    scene_file = task['scene_file']
    instruction = args.instruction or task['instruction']
    program_meta = dict(task.get('program_meta', {}), instruction=instruction)
    if args.outcome:
        _obj, _target = args.outcome.split(':', 1)
        program_meta['outcome'] = {'object': _obj, 'target': _target}
    main = Main(scene_file, visualize=args.visualize, config_path=args.config,
                collision_margins=(args.path_collision_margin, args.subgoal_collision_margin),
                ik_max_joint_jump=args.ik_max_joint_jump, rekep_paper=args.rekep_paper,
                overrides=args.set)
    main.perform_task(instruction,
                    rekep_program_dir=(args.program_dir or task['rekep_program_dir']) if args.use_cached_query else None,
                    disturbance_seq=task.get('disturbance_seq', None) if args.apply_disturbance else None,
                    obj_offsets=args.obj_offset, program_meta=program_meta)