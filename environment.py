import time
import atexit
import json
import numpy as np
import torch as th
import os
import datetime
import xml.etree.ElementTree as ET
import transform_utils as T
import trimesh
import open3d as o3d
import imageio
import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.macros import gm
from omnigibson.utils.usd_utils import PoseAPI, mesh_prim_mesh_to_trimesh_mesh, mesh_prim_shape_to_trimesh_mesh
from omnigibson.robots.fetch import Fetch
from omnigibson.controllers import IsGraspingState
from og_utils import OGCamera
from utils import (
    bcolors,
    get_clock_time,
    angle_between_rotmat,
    angle_between_quats,
    get_linear_interpolation_steps,
    linear_interpolate_poses,
    split_joint_step,
)
from omnigibson.robots.manipulation_robot import ManipulationRobot
from omnigibson.controllers.controller_base import ControlType, BaseController

# Don't use GPU dynamics and use flatcache for performance boost
gm.USE_GPU_DYNAMICS = True
# REKEP_GPU_DYNAMICS=0 runs PhysX on the CPU instead (OmniGibson's own default; GPU dynamics is only
# needed for particles / cloth, which no ReKep task here uses). Simulation-only workaround, off by
# default: on this laptop (RTX 5070 Laptop, driver 580.88) GPU PhysX intermittently dies mid-run with
# CUDA error 700 and an nvlddmkm "Graphics Exception" (Xid 13) -- 4 runs 11/30-12/03, 4 runs on 12/06.
if os.environ.get('REKEP_GPU_DYNAMICS', '1') == '0':
    gm.USE_GPU_DYNAMICS = False
    print('[environment.py] REKEP_GPU_DYNAMICS=0: PhysX on the CPU (simulation-only workaround)', flush=True)
gm.ENABLE_FLATCACHE = False

# some customization to the OG functions
def custom_clip_control(self, control):
    """
    Clips the inputted @control signal based on @control_limits.

    Args:
        control (Array[float]): control signal to clip

    Returns:
        Array[float]: Clipped control signal
    """
    clipped_control = control.clip(
        self._control_limits[self.control_type][0][self.dof_idx],
        self._control_limits[self.control_type][1][self.dof_idx],
    )
    idx = (
        self._dof_has_limits[self.dof_idx]
        if self.control_type == ControlType.POSITION
        else [True] * self.control_dim
    )
    if len(control) > 1:
        control[idx] = clipped_control[idx]
    return control

Fetch._initialize = ManipulationRobot._initialize
BaseController.clip_control = custom_clip_control

# Deliberate appearance overrides, applied after the scene loads. Maps object name to the
# multiplicative diffuse tint to force onto every material the object owns.
#
# pencil_holder_1 renders as a pale beige vessel, but the demo -- and the cached VLM
# constraints, which talk about "the black pen holder" -- were written against a black one.
# The model id (pencil_holder/muqeud) and scale still match upstream, so this is the asset
# having been re-authored underneath us rather than anything being applied wrongly: the
# diffuse and normal maps share one UV layout and agree with each other, i.e. the mesh really
# does map its outer wall onto the beige part of the atlas now. Nothing to repair here, and
# nothing repairable anyway -- the model ships as muqeud.encrypted.usd and the 2024 asset
# package is gone. Substituting one of the other ten pencil_holder models is worse: their
# diffuse maps are flat light grey, so they are not black either, and moving the mesh would
# strand the cached keypoints that sit on this one.
#
# So state the colour the demo assumes, explicitly, as a scene override.
#
# Tinting alone left the inside of the holder looking like brushed metal. That is a second,
# separate defect in the same asset: muqeud's reflection map is baked against a different UV
# layout than its diffuse and normal maps (which do agree with each other), so it scatters
# bright highlights into the wrong places. omnigibson_vray_mtl.mdl wires the material's
# Reflection straight to reflection_texture's tint and reflection_metalness to
# metalness_texture's mono channel, so pointing both at a black image zeroes the reflection
# lobe outright. Hence 'matte'.
#
# What this still does not fix: the silhouette stays crumpled rather than cylindrical. That
# is mesh geometry, inside the encrypted USD, and out of reach from here.
BLACK_TEXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'black.png')

APPEARANCE_OVERRIDES = {
    'pencil_holder_1': dict(diffuse_tint=(0.06, 0.06, 0.06), matte=True),
}

class ReKepOGEnv:
    def __init__(self, config, scene_file, verbose=False):
        self.video_cache = []
        # [STEP TIMING] investigation-only instrumentation (chapter 20; listed for deletion in
        # chapter 7). Three disjoint segments cover every microsecond from the first _step()
        # entry to the last _step() exit, so their sum is a checksum against the wall clock:
        #   sim -- og_env.step()/og.sim.step(): physics + rendering. Budget 1/action_frequency.
        #   cam -- get_cam_obs() + video_cache: the per-step GPU->CPU readback, which upstream
        #          runs on EVERY step and which is not part of the simulator's own cost.
        #   gap -- the interval between two _step() calls, i.e. everything OUTSIDE the sim.
        #          The subgoal/path solvers live here; the sim is not advancing at all.
        # Nothing below touches control flow, the action, or the call order.
        self._t_sim, self._t_cam, self._t_gap = [], [], []
        self._t_step_exit = None
        self._t_first_enter = None
        self._t_timing_reported = False
        atexit.register(self.report_step_timing)
        self.config = config
        self.verbose = verbose
        self.config['scene']['scene_file'] = scene_file
        # Per-scene colour overrides (tools/make_claw_scene.py writes them under this top-level
        # key; OmniGibson itself only reads 'objects_info' and 'state' and ignores it). Merged
        # over the module-level APPEARANCE_OVERRIDES, which only names objects of the pen scene.
        with open(scene_file) as f:
            scene_overrides = json.load(f).get('appearance_overrides', {})
        self.appearance_overrides = {**APPEARANCE_OVERRIDES, **scene_overrides}
        self.bounds_min = np.array(self.config['bounds_min'])
        self.bounds_max = np.array(self.config['bounds_max'])
        self.interpolate_pos_step_size = self.config['interpolate_pos_step_size']
        self.interpolate_rot_step_size = self.config['interpolate_rot_step_size']
        # create omnigibson environment
        self.step_counter = 0
        self.og_env = og.Environment(dict(scene=self.config['scene'], robots=[self.config['robot']['robot_config']], env=self.config['og_sim']))
        # before anything is stepped or rendered, so the scene is never shown in the wrong
        # colours and no recorded frame catches the transition
        self._apply_appearance_overrides()
        self._zero_object_velocities()
        # let the table drop onto the floor and everything come to rest before snapshotting
        # the initial state, so that reset() restores a settled scene rather than a falling one
        for _ in range(30): og.sim.step()
        self._zero_object_velocities()
        self.og_env.scene.update_initial_file()
        for _ in range(10): og.sim.step()
        # robot vars
        self.robot = self.og_env.robots[0]
        dof_idx = self._planning_dof_idx()
        reset_joint_pos = self.robot.reset_joint_pos[dof_idx]
        self.reset_joint_pos = reset_joint_pos.detach().cpu().numpy() if hasattr(reset_joint_pos, "detach") else np.asarray(reset_joint_pos)
        self.world2robot_homo = T.pose_inv(T.pose2mat(self.robot.get_position_orientation()))
        # action vector layout. ReKep originally hardcoded the indices for the arm/gripper
        # commands, but OmniGibson has since added a separate "trunk" controller to Fetch,
        # which shifts every controller after it by one slot. The total action dim happens to
        # stay 12, so the mismatch is silent -- query the mapping from the robot instead.
        action_idx = self.robot.controller_action_idx
        self.arm_action_idx = T.to_numpy(action_idx[f'arm_{self.robot.default_arm}']).astype(int)
        self.gripper_action_idx = T.to_numpy(action_idx[f'gripper_{self.robot.default_arm}']).astype(int)
        assert len(self.arm_action_idx) == 6, f"expected a 6-DOF arm controller, got {len(self.arm_action_idx)}"
        print(f"[environment.py] action_dim={self.robot.action_dim} layout=" +
              str({k: T.to_numpy(v).tolist() for k, v in action_idx.items()}), flush=True)
        # geometry sanity check. The scene file was authored against the 2024 asset package;
        # the table model has since been swapped and the pen mesh's canonical axes rotated, so
        # the placements were recomputed from the current assets' metadata. Verify them.
        for _name in ('table_1', 'pen_1', 'pencil_holder_1'):
            _obj = self.og_env.scene.object_registry("name", _name)
            if _obj is None:
                print(f"[environment.py] AABB {_name}: NOT FOUND", flush=True)
                continue
            _lo, _hi = (T.to_numpy(_v) for _v in _obj.aabb)
            print(f"[environment.py] AABB {_name}: z=[{_lo[2]:.4f}, {_hi[2]:.4f}] "
                  f"xy=[{_lo[0]:.3f},{_lo[1]:.3f}]-[{_hi[0]:.3f},{_hi[1]:.3f}]", flush=True)
        # initialize cameras
        self._initialize_cameras(self.config['camera'])
        self.last_og_gripper_action = 1.0
        self._setup_joint_space_execution()

    def _setup_joint_space_execution(self):
        """Opt-in (env config `joint_space_execution: true`): execute waypoints as joint targets
        from a global IK solve, instead of stepping OmniGibson's InverseKinematicsController.

        That controller is one damped-least-squares step through the Jacobian followed by a clip
        to the joint limits (omnigibson/controllers/ik_controller.py). Once a joint reaches its
        stop there is nothing that moves it back off, so a target that needs the arm to *unfold*
        is unreachable from a folded configuration even though a perfectly good configuration
        for it exists elsewhere. On the WidowX AI that is exactly how the pen task stalled, twice:
        joint_2 on its upper stop and joint_3 on its lower stop, eef not moving (Stage 4 attempt 5
        in stage 2, and the rescaled scene's first run in stage 3 -- whose target, 20 cm above
        the holder, tools/reach_check_widowxai.py shows reachable with a 1.09 rad limit margin).
        Lula IK searches configuration space from several seeds, so it is not trapped that way.

        The arm controller must then be a JointController taking absolute positions
        (config_widowxai.yaml). Fetch does not set the flag and runs exactly as before.
        """
        self.joint_space_execution = bool(self.config.get('joint_space_execution', False))
        self._q_cmd = None
        # main.py --rekep_paper: the paper's execution scheme on top of this (see _execute_paper)
        self.paper_execution = bool(self.config.get('paper_execution'))
        if self.paper_execution and not self.joint_space_execution:
            raise ValueError("paper_execution needs joint_space_execution (a JointController arm)")
        if not self.joint_space_execution:
            return
        from ik_solver import IKSolver
        ik_cfg = self.config['ik']
        self.exec_ik = IKSolver(
            robot_description_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', ik_cfg['descriptor']),
            robot_urdf_path=self.robot.urdf_path,
            eef_name=ik_cfg['eef_name'],
            reset_joint_pos=self.reset_joint_pos,
            world2robot_homo=self.world2robot_homo,
        )
        # eef -> IK link, measured rather than assumed: FK of the IK link at the current joints
        # against where OmniGibson says its eef is at those same joints, both in the base frame.
        q = self.get_arm_joint_postions()
        T_link = self.exec_ik.pose_of(q)
        T_eef = T.pose2mat((T.to_numpy(self.robot.get_relative_eef_position()),
                            T.to_numpy(self.robot.get_relative_eef_orientation())))
        self.eef_to_ik_link = np.dot(T.pose_inv(T_eef), T_link)
        self.exec_ik.eef_to_link = self.eef_to_ik_link
        lo = T.to_numpy(self.robot.joint_lower_limits)[self._planning_dof_idx()]
        hi = T.to_numpy(self.robot.joint_upper_limits)[self._planning_dof_idx()]
        self._arm_limits = (lo, hi)
        # Opt-in (env config `max_joint_speed`, a fraction of the URDF's joint velocity limits): slow
        # the arm down where a small motion of the hand needs a large one of the joints, i.e. near a
        # wrist singularity (gripper horizontal: 6.5 of 7.0 rad/s on the pen task, 2026-12-26). A
        # safety limit for the real arm, not part of the paper. Used by _command_ik_local only.
        self._max_joint_step = None
        ratio = self.config.get('max_joint_speed')
        if ratio:
            if not (self.paper_execution and 0 < ratio <= 1):
                raise ValueError(f"max_joint_speed={ratio} must be in (0, 1] and needs paper_execution (--rekep_paper)")
            limits = {j.get('name'): float(j.find('limit').get('velocity'))
                      for j in ET.parse(self.robot.urdf_path).getroot().iter('joint') if j.find('limit') is not None}
            names = [list(self.robot.joints.keys())[i] for i in self._planning_dof_idx()]
            speed = ratio * np.array([limits[name] for name in names])
            self._max_joint_step = speed / float(self.config['og_sim']['action_frequency'])
            print(f"[environment.py] joint speed limit: {dict(zip(names, np.round(speed, 2).tolist()))} rad/s", flush=True)
        print(f"[environment.py] joint-space execution on; eef->{ik_cfg['eef_name']} offset: "
              f"t={np.round(self.eef_to_ik_link[:3, 3], 4).tolist()} "
              f"R={np.round(self.eef_to_ik_link[:3, :3], 3).tolist()}", flush=True)

    def _solve_joint_target(self, target_pose_world):
        """Global IK for one waypoint. Several seeds; of the solutions that meet tolerance, the
        one nearest the current joints (so the arm does not flip branches between waypoints).
        If none does, the best-effort result with the smallest position error."""
        q_cur = self.get_arm_joint_postions()
        lo, hi = self._arm_limits
        seeds = [q_cur, self.reset_joint_pos]
        if self._q_cmd is not None:
            seeds.insert(1, self._q_cmd)
        rng = np.random.default_rng(self.step_counter)
        seeds += [rng.uniform(lo, hi) for _ in range(6)]
        target_homo = T.convert_pose_quat2mat(target_pose_world)
        best_ok, best_any, local = None, None, None
        for i, seed in enumerate(seeds):
            r = self.exec_ik.solve(target_homo, position_tolerance=0.005, orientation_tolerance=0.05,
                                   orientation_weight=0.5, max_iterations=200, initial_joint_pos=seed)
            q = np.clip(np.asarray(r.cspace_position, dtype=float), lo, hi)
            ori_err = max(float(getattr(r, f'{a}_axis_orientation_error', 0.0)) for a in 'xyz')
            if i == 0:   # seeded from the current joints: the continuous branch
                local = (float(r.position_error), ori_err, q)
            if r.success:
                d = float(np.linalg.norm(q - q_cur))
                if best_ok is None or d < best_ok[0]:
                    best_ok = (d, q)
            err = float(r.position_error) + 0.1 * ori_err
            if best_any is None or err < best_any[0]:
                best_any = (err, q)
        # Opt-in (env config `ik_max_joint_jump`, rad; main.py --ik_max_joint_jump): refuse to
        # switch arm configuration between waypoints. When the nearest in-tolerance solution
        # needs some joint to move further than this, the arm would swing through joint space
        # to get there -- in the tableware runs (2026-11-24/30) that swing threw the carried cup
        # up against the joint limits and knocked the tray off the table. Take the solution
        # seeded from the current joints instead, if it is within LOCAL_POS_TOL of the target,
        # and accept its error: the next waypoint or the re-plan corrects it.
        max_jump = self.config.get('ik_max_joint_jump', None)
        if max_jump is not None and local is not None:
            chosen = best_ok[1] if best_ok is not None else best_any[1]
            jump = float(np.max(np.abs(chosen - q_cur)))
            LOCAL_POS_TOL = 0.02
            if jump > max_jump and local[0] <= LOCAL_POS_TOL:
                self._branch_switches_refused = getattr(self, '_branch_switches_refused', 0) + 1
                print(f"[WP] branch switch refused: nearest solution moves a joint {jump:.2f} rad "
                      f"(> {max_jump}); using the local one (pos err {local[0] * 100:.1f} cm, "
                      f"ori err {local[1]:.3f})", flush=True)
                return local[2], local[0] <= 0.005
        if best_ok is not None:
            return best_ok[1], True
        return best_any[1], False

    def _zero_object_velocities(self):
        """
        Restoring a saved scene puts every object back in place but does NOT restore its
        velocity, so whatever an object picked up while the scene was being assembled
        survives the restore. The pen holder in particular starts out with ~5 m/s upward
        and ~76 rad/s of spin and immediately launches itself off the table -- the scene
        file records zero velocity for it. Clear the leftover motion before the sim runs.
        """
        zero = th.zeros(3, dtype=th.float32)
        for obj in self.og_env.scene.objects:
            # walls/floors/ceilings are kinematic: the entity exposes set_linear_velocity
            # but its root link does not implement it, so check the link itself
            root = getattr(obj, "root_link", None)
            if root is None or not hasattr(root, "set_linear_velocity"):
                continue
            obj.set_linear_velocity(zero)
            obj.set_angular_velocity(zero)

    def _apply_appearance_overrides(self):
        """Apply the scene overrides listed in APPEARANCE_OVERRIDES.

        diffuse_tint multiplies the sampled albedo, so it darkens the whole surface while
        keeping its shading, which is what we want here -- albedo_add would just flatten it.
        Only the V-Ray and OmniPBR material classes implement the setter; the base
        MaterialPrim's is a no-op, so read the value back and report what actually stuck
        rather than assuming it applied.
        """
        black = lazy.pxr.Sdf.AssetPath(BLACK_TEXTURE)
        for name, spec in self.appearance_overrides.items():
            obj = self.og_env.scene.object_registry("name", name)
            if obj is None:
                if name in APPEARANCE_OVERRIDES:  # pen-scene names: absent from other scenes
                    continue
                print(f"[environment.py] appearance {name}: NOT FOUND", flush=True)
                continue
            tint = spec.get('diffuse_tint', (1.0, 1.0, 1.0))
            # VRayMaterialPrim.diffuse_tint's setter calls color.tolist(), so it needs a
            # tensor rather than a plain tuple
            tint_t = th.tensor(tint, dtype=th.float32)
            # Optional replacement texture (path relative to this repo), e.g. assets/white.png so
            # that a coloured model takes any tint: the tint multiplies the texture, so blue over
            # a red texture would come out black.
            texture = spec.get('diffuse_texture')
            if texture:
                texture = lazy.pxr.Sdf.AssetPath(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), texture))
            applied = 0
            for material in obj.materials:
                if texture:
                    try:
                        material.set_input(inp='diffuse_texture', val=texture)
                    except Exception as e:
                        print(f"[environment.py] appearance {name}: could not replace "
                              f"diffuse_texture: {type(e).__name__}: {e}", flush=True)
                material.diffuse_tint = tint_t
                readback = material.diffuse_tint
                if readback is not None and np.allclose(T.to_numpy(readback), tint, atol=1e-4):
                    applied += 1
                else:
                    print(f"[environment.py] appearance {name}: {type(material).__name__} at "
                          f"{material.prim_path} did not take the tint (read back "
                          f"{readback})", flush=True)
                if spec.get('matte'):
                    for inp in ('reflection_texture', 'metalness_texture'):
                        try:
                            material.set_input(inp=inp, val=black)
                        except Exception as e:
                            print(f"[environment.py] appearance {name}: could not blank "
                                  f"{inp}: {type(e).__name__}: {e}", flush=True)
            print(f"[environment.py] appearance {name}: tint {tint} applied to {applied}/"
                  f"{len(obj.materials)} materials"
                  f"{', reflection blanked' if spec.get('matte') else ''}"
                  f"{', texture ' + spec['diffuse_texture'] if spec.get('diffuse_texture') else ''}",
                  flush=True)

    def _empty_action(self):
        """Zero action vector sized to the robot's actual action space.

        Zero means "hold" only for a delta controller. Under joint_space_execution the arm takes
        absolute joint positions, where zero would fling the arm to its all-zeros pose on every
        gripper open/close -- so hold the last commanded (or, before any, the current) joints.
        """
        action = np.zeros(self.robot.action_dim)
        if getattr(self, 'joint_space_execution', False):
            action[self.arm_action_idx] = self._q_cmd if self._q_cmd is not None else self.get_arm_joint_postions()
        return action

    def _planning_dof_idx(self):
        """DOF indices of the joints ReKep plans over: the trunk, if there is one, plus the arm.

        Fetch lifts its whole torso, and that lift is a planning DOF -- the IK descriptor lists
        torso_lift_joint first, and chapter 12 traced a stall to planning 8 DOF while executing 7.
        Robots that are bolted down have no trunk at all: `trunk_control_idx` comes from
        ArticulatedTrunkRobot, and asking a WidowX AI for it is an AttributeError. Ask for it only
        when the robot actually is one.
        """
        from omnigibson.robots.articulated_trunk_robot import ArticulatedTrunkRobot

        arm_idx = T.to_numpy(self.robot.arm_control_idx[self.robot.default_arm]).astype(int)
        if isinstance(self.robot, ArticulatedTrunkRobot):
            trunk_idx = T.to_numpy(self.robot.trunk_control_idx).astype(int)
            return np.concatenate([trunk_idx, arm_idx])
        return arm_idx

    # ======================================
    # = exposed functions
    # ======================================
    def get_sdf_voxels(self, resolution, exclude_robot=True, exclude_obj_in_hand=True):
        """
        open3d-based SDF computation
        1. recursively get all usd prim and get their vertices and faces
        2. compute SDF using open3d
        """
        start = time.time()
        exclude_names = ['wall', 'floor', 'ceiling']
        # The robot is excluded by identity, not by name. It used to be matched with the
        # substrings 'fetch'/'robot', which worked only because config.yaml happens to name the
        # robot "Fetch". Rename it -- as swapping in the WidowX AI does -- and the match silently
        # stops firing, putting the arm itself into the scene SDF as an obstacle it must avoid.
        # Nothing raises; the solver just starts refusing poses near the robot's own body.
        if exclude_obj_in_hand:
            assert self.config['robot']['robot_config']['grasping_mode'] in ['assisted', 'sticky'], "Currently only supported for assisted or sticky grasping"
            in_hand_obj = self.robot._ag_obj_in_hand[self.robot.default_arm]
            if in_hand_obj is not None:
                exclude_names.append(in_hand_obj.name.lower())
        trimesh_objects = []
        for obj in self.og_env.scene.objects:
            if exclude_robot and obj is self.robot:
                continue
            if any([name in obj.name.lower() for name in exclude_names]):
                continue
            for link in obj.links.values():
                for mesh in link.collision_meshes.values():
                    mesh_type = mesh.prim.GetPrimTypeInfo().GetTypeName()
                    if mesh_type == 'Mesh':
                        trimesh_object = mesh_prim_mesh_to_trimesh_mesh(mesh.prim)
                    else:
                        trimesh_object = mesh_prim_shape_to_trimesh_mesh(mesh.prim)
                    world_pose_w_scale = PoseAPI.get_world_pose_with_scale(mesh.prim_path)
                    trimesh_object.apply_transform(world_pose_w_scale)
                    trimesh_objects.append(trimesh_object)
        # chain trimesh objects
        scene_mesh = trimesh.util.concatenate(trimesh_objects)
        # Create a scene and add the triangle mesh
        scene = o3d.t.geometry.RaycastingScene()
        vertex_positions = scene_mesh.vertices
        triangle_indices = scene_mesh.faces
        vertex_positions = o3d.core.Tensor(vertex_positions, dtype=o3d.core.Dtype.Float32)
        triangle_indices = o3d.core.Tensor(triangle_indices, dtype=o3d.core.Dtype.UInt32)
        _ = scene.add_triangles(vertex_positions, triangle_indices)  # we do not need the geometry ID for mesh
        # create a grid
        shape = np.ceil((self.bounds_max - self.bounds_min) / resolution).astype(int)
        steps = (self.bounds_max - self.bounds_min) / shape
        grid = np.mgrid[self.bounds_min[0]:self.bounds_max[0]:steps[0],
                        self.bounds_min[1]:self.bounds_max[1]:steps[1],
                        self.bounds_min[2]:self.bounds_max[2]:steps[2]]
        grid = grid.reshape(3, -1).T
        # compute SDF
        sdf_voxels = scene.compute_signed_distance(grid.astype(np.float32))
        # convert back to np array
        sdf_voxels = sdf_voxels.cpu().numpy()
        # open3d has flipped sign from our convention
        sdf_voxels = -sdf_voxels
        sdf_voxels = sdf_voxels.reshape(shape)
        self.verbose and print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}] SDF voxels computed in {time.time() - start:.4f} seconds{bcolors.ENDC}')
        return sdf_voxels

    def get_cam_obs(self):
        self.last_cam_obs = dict()
        for cam_id in self.cams:
            self.last_cam_obs[cam_id] = self.cams[cam_id].get_obs()  # each containing rgb, depth, points, seg
        return self.last_cam_obs
    
    def get_proposal_mask(self, obs, kp_config):
        """Segmentation for KeypointProposer and the segment ids it should skip.

        Upstream hands the proposer seg_semantic, one id per *category*. Its pen scene has one
        object per category, so that equals per-object masks; the claw scenes do not (red_cup and
        blue_cup are both "teacup", and so on), and a shared mask spreads one object's candidates
        over two. The paper's real system takes masks from SAM, which separates objects, so
        keypoint_proposer.segmentation=instance is the closer match (needs seg_instance: true on
        the VLM camera). exclude_robot drops the robot's segment: upstream's Fetch sits outside the
        workspace bounds and never yields candidates, but this WidowX stands on the table inside
        them. That exclusion is a simulation-side correction; the paper does not say how its real
        system keeps the arm out of the proposal.
        """
        segmentation = kp_config.get('segmentation', 'semantic')
        exclude_robot = kp_config.get('exclude_robot', False)
        if segmentation == 'semantic':
            ignore = ()
            if exclude_robot:
                from omnigibson.utils.constants import semantic_class_name_to_id
                ignore = (semantic_class_name_to_id()[self.robot.category],)
            return obs['seg'], ignore
        if segmentation != 'instance':
            raise ValueError(f"keypoint_proposer.segmentation must be semantic or instance, got {segmentation!r}")
        if 'seg_instance' not in obs:
            raise ValueError("keypoint_proposer.segmentation=instance needs seg_instance: true "
                             "on the VLM camera in env.camera")
        labels = obs['seg_instance_labels']
        # exclude_segments: name fragments of scene structure to skip, matched the way
        # register_keypoints matches its exclude_names. Upstream needs no such list because its
        # table fills more than max_mask_ratio of the VLM image and is skipped for that; here the
        # table is ~37% and would otherwise yield candidates on bare table.
        drop = [n.lower() for n in kp_config.get('exclude_segments', [])]
        ignore = tuple(i for i, name in labels.items()
                       if (exclude_robot and name == self.robot.name)
                       or any(d in str(name).lower() for d in drop))
        return obs['seg_instance'], ignore

    def register_keypoints(self, keypoints):
        """
        Args:
            keypoints (np.ndarray): keypoints in the world frame of shape (N, 3)
        Returns:
            None
        Given a set of keypoints in the world frame, this function registers them so that their newest positions can be accessed later.
        """
        if not isinstance(keypoints, np.ndarray):
            keypoints = np.array(keypoints)
        self.keypoints = keypoints
        self._keypoint_registry = dict()
        self._keypoint2object = dict()
        # As in get_sdf_voxels: the robot is skipped by identity rather than by name matching,
        # so that renaming the robot cannot quietly turn it into a keypoint-attachment candidate.
        exclude_names = ['wall', 'floor', 'ceiling', 'table']
        for idx, keypoint in enumerate(keypoints):
            closest_distance = np.inf
            for obj in self.og_env.scene.objects:
                if obj is self.robot:
                    continue
                if any([name in obj.name.lower() for name in exclude_names]):
                    continue
                for link in obj.links.values():
                    for mesh in link.visual_meshes.values():
                        mesh_prim_path = mesh.prim_path
                        mesh_type = mesh.prim.GetPrimTypeInfo().GetTypeName()
                        if mesh_type == 'Mesh':
                            trimesh_object = mesh_prim_mesh_to_trimesh_mesh(mesh.prim)
                        else:
                            trimesh_object = mesh_prim_shape_to_trimesh_mesh(mesh.prim)
                        world_pose_w_scale = PoseAPI.get_world_pose_with_scale(mesh.prim_path)
                        trimesh_object.apply_transform(world_pose_w_scale)
                        points_transformed = trimesh_object.sample(1000)
                        
                        # find closest point
                        dists = np.linalg.norm(points_transformed - keypoint, axis=1)
                        point = points_transformed[np.argmin(dists)]
                        distance = np.linalg.norm(point - keypoint)
                        if distance < closest_distance:
                            closest_distance = distance
                            closest_prim_path = mesh_prim_path
                            closest_point = point
                            closest_obj = obj
            self._keypoint_registry[idx] = (closest_prim_path, PoseAPI.get_world_pose(closest_prim_path))
            self._keypoint2object[idx] = closest_obj
            # overwrite the keypoint with the closest point
            self.keypoints[idx] = closest_point

    def get_keypoint_positions(self):
        """
        Args:
            None
        Returns:
            np.ndarray: keypoints in the world frame of shape (N, 3)
        Given the registered keypoints, this function returns their current positions in the world frame.
        """
        assert hasattr(self, '_keypoint_registry') and self._keypoint_registry is not None, "Keypoints have not been registered yet."
        keypoint_positions = []
        for idx, (prim_path, init_pose) in self._keypoint_registry.items():
            init_pose = T.pose2mat(init_pose)
            centering_transform = T.pose_inv(init_pose)
            keypoint_centered = np.dot(centering_transform, np.append(self.keypoints[idx], 1))[:3]
            curr_pose = T.pose2mat(PoseAPI.get_world_pose(prim_path))
            keypoint = np.dot(curr_pose, np.append(keypoint_centered, 1))[:3]
            keypoint_positions.append(keypoint)
        return np.array(keypoint_positions)

    def get_object_by_keypoint(self, keypoint_idx):
        """
        Args:
            keypoint_idx (int): the index of the keypoint
        Returns:
            pointer: the object that the keypoint is associated with
        Given the keypoint index, this function returns the name of the object that the keypoint is associated with.
        """
        assert hasattr(self, '_keypoint2object') and self._keypoint2object is not None, "Keypoints have not been registered yet."
        return self._keypoint2object[keypoint_idx]

    def get_collision_points(self, noise=True):
        """
        Get the points of the gripper and any object in hand.
        """
        # add gripper collision points
        #
        # The robot used to be located by testing obj.name for the substring 'fetch'. That worked
        # only because config.yaml names the robot "Fetch", and it fails *silently* for any other
        # robot: the loop finds nothing, collision_points stays empty, and np.concatenate below
        # raises on a zero-length list. Locate the robot by identity instead.
        #
        # Which of its links count as "the gripper" is still the original name heuristic, kept
        # deliberately so Fetch selects the same five links it always did (gripper_link,
        # l/r_gripper_finger_link, wrist_flex_link, wrist_roll_link) and the solver sees the same
        # geometry as every run in chapters 1-20. The union with the robot's declared finger
        # links is what makes it work elsewhere: the WidowX AI's pads are named gripper_left /
        # gripper_right, so they match anyway, but a robot whose fingers are named differently
        # would still contribute its contact geometry rather than none at all.
        collision_points = []
        arm = self.robot.default_arm
        gripper_links = {
            link.body_name: link
            for name, link in self.robot.links.items()
            if 'gripper' in name.lower() or 'wrist' in name.lower()
        }
        for link in self.robot.finger_links[arm]:
            gripper_links.setdefault(link.body_name, link)
        for link in gripper_links.values():
            for collision_mesh in link.collision_meshes.values():
                mesh_prim_path = collision_mesh.prim_path
                mesh_type = collision_mesh.prim.GetPrimTypeInfo().GetTypeName()
                if mesh_type == 'Mesh':
                    trimesh_object = mesh_prim_mesh_to_trimesh_mesh(collision_mesh.prim)
                else:
                    trimesh_object = mesh_prim_shape_to_trimesh_mesh(collision_mesh.prim)
                world_pose_w_scale = PoseAPI.get_world_pose_with_scale(mesh_prim_path)
                trimesh_object.apply_transform(world_pose_w_scale)
                points_transformed = trimesh_object.sample(1000)
                # add to collision points
                collision_points.append(points_transformed)
        # add object in hand collision points
        in_hand_obj = self.robot._ag_obj_in_hand[self.robot.default_arm]
        if in_hand_obj is not None:
            for link in in_hand_obj.links.values():
                for collision_mesh in link.collision_meshes.values():
                    mesh_type = collision_mesh.prim.GetPrimTypeInfo().GetTypeName()
                    if mesh_type == 'Mesh':
                        trimesh_object = mesh_prim_mesh_to_trimesh_mesh(collision_mesh.prim)
                    else:
                        trimesh_object = mesh_prim_shape_to_trimesh_mesh(collision_mesh.prim)
                    world_pose_w_scale = PoseAPI.get_world_pose_with_scale(collision_mesh.prim_path)
                    trimesh_object.apply_transform(world_pose_w_scale)
                    points_transformed = trimesh_object.sample(1000)
                    # add to collision points
                    collision_points.append(points_transformed)
        collision_points = np.concatenate(collision_points, axis=0)
        return collision_points

    def _object_surface_points(self, obj, n_per_mesh=1000):
        """World-frame points sampled on @obj's collision meshes, or None if it has none."""
        pts = []
        for link in obj.links.values():
            for mesh in link.collision_meshes.values():
                if mesh.prim.GetPrimTypeInfo().GetTypeName() == 'Mesh':
                    tm = mesh_prim_mesh_to_trimesh_mesh(mesh.prim)
                else:
                    tm = mesh_prim_shape_to_trimesh_mesh(mesh.prim)
                tm.apply_transform(PoseAPI.get_world_pose_with_scale(mesh.prim_path))
                pts.append(tm.sample(n_per_mesh))
        return np.concatenate(pts, axis=0) if pts else None

    def _reject_impossible_grasp(self):
        """Opt-in (env config `max_jaw_gap`, metres): undo an assisted grasp the jaws could not
        physically make. Assisted grasping latches onto anything a finger ray hits while a finger
        touches it, so it will "hold" a pen whose length runs between the fingers -- which no
        real parallel gripper can. Measure the object's extent along the finger-separation axis
        (eef y) and release it if that is wider than the jaws open."""
        max_gap = self.config.get('max_jaw_gap')
        arm = self.robot.default_arm
        obj = self.robot._ag_obj_in_hand[arm]
        if max_gap is None or obj is None:
            return
        # A rim pinch (main.py, program metadata grasp_jaw_radial) only puts the wall between the
        # fingers, so the whole object's extent across the jaws says nothing about it: the first
        # red-cup run was rejected at "9.6 cm" (its width including the handle) for a grasp on a
        # wall a few millimetres thick. Set by main.py per program.
        if getattr(self, 'rim_grasp', False):
            print(f"[GRASP] {obj.name}: rim pinch, jaw-gap check skipped", flush=True)
            return
        pts = self._object_surface_points(obj)
        if pts is None:
            return
        sep_axis = T.quat2mat(self.get_ee_quat())[:, 1]
        proj = pts @ sep_axis
        width = float(proj.max() - proj.min())
        if width > max_gap:
            print(f"[GRASP] REJECTED {obj.name}: {width * 100:.1f} cm across the jaws > max jaw gap "
                  f"{max_gap * 100:.1f} cm -- not a physically possible grasp, releasing", flush=True)
            # arm must be named: the default "default" is not a key of WidowXAI's AG dicts
            self.robot.release_grasp_immediately(arm=arm)
        else:
            print(f"[GRASP] {obj.name}: {width * 100:.1f} cm across the jaws (max {max_gap * 100:.1f} cm) ok", flush=True)

    def get_object_long_axis(self, obj, min_elongation=2.0):
        """World-frame unit vector along @obj's longest principal axis (PCA of its collision
        mesh surface), or None if it is not clearly elongated (longest/second spread below
        @min_elongation) -- a cup or a box has no single axis the jaws must close across."""
        pts = self._object_surface_points(obj)
        if pts is None:
            return None
        evals, evecs = np.linalg.eigh(np.cov((pts - pts.mean(axis=0)).T))
        if np.sqrt(evals[-1] / max(evals[-2], 1e-12)) < min_elongation:
            return None
        return evecs[:, -1]

    def reset(self):
        self.og_env.reset()
        self._zero_object_velocities()  # og_env.reset() restores poses but not velocities
        self.robot.reset()
        self._q_cmd = None  # hold wherever reset put the arm, not the pre-reset command
        self._dq = None
        for _ in range(5): self._step()
        self.open_gripper()
        # moving arm to the side to unblock view 
        ee_pose = self.get_ee_pose()
        # [0, -0.2, -0.1] is upstream's, sized for Fetch. On the WidowX AI the reset eef is only
        # ~10 cm above the table, so the -0.1 drove the fingertips down to the tabletop (eef
        # z=0.705) before the task had even started. Configurable; default = upstream.
        ee_pose[:3] += np.array(self.config.get('reset_ee_offset', [0.0, -0.2, -0.1]))
        action = np.concatenate([ee_pose, [self.get_gripper_null_action()]])
        self.execute_action(action, precise=True)
        self.video_cache = []
        print(f'{bcolors.HEADER}Reset done.{bcolors.ENDC}')

    def is_grasping(self, candidate_obj=None):
        return self.robot.is_grasping(candidate_obj=candidate_obj) == IsGraspingState.TRUE

    def get_ee_pose(self):
        ee_pos, ee_xyzw = (T.to_numpy(self.robot.get_eef_position()), T.to_numpy(self.robot.get_eef_orientation()))
        ee_pose = np.concatenate([ee_pos, ee_xyzw])  # [7]
        return ee_pose

    def get_ee_pos(self):
        return self.get_ee_pose()[:3]

    def _finger_vertices(self):
        """(mesh prim path, vertices in that mesh's own frame) for the finger pads' collision
        meshes. Vertices, not trimesh.sample(): sampling would draw from the global numpy RNG."""
        if getattr(self, '_finger_verts', None) is None:
            self._finger_verts = []
            for link in self.robot.finger_links[self.robot.default_arm]:
                for mesh in link.collision_meshes.values():
                    if mesh.prim.GetPrimTypeInfo().GetTypeName() == 'Mesh':
                        tm = mesh_prim_mesh_to_trimesh_mesh(mesh.prim)
                    else:
                        tm = mesh_prim_shape_to_trimesh_mesh(mesh.prim)
                    self._finger_verts.append((mesh.prim_path, np.asarray(tm.vertices, dtype=float)))
        return self._finger_verts

    def finger_points_world(self):
        """World-frame collision vertices of the finger pads, as they are now."""
        pts = []
        for prim_path, v in self._finger_vertices():
            M = np.asarray(PoseAPI.get_world_pose_with_scale(prim_path), dtype=float)
            pts.append(v @ M[:3, :3].T + M[:3, 3])
        return np.concatenate(pts, axis=0)

    def finger_drop_below_eef(self, quat_xyzw):
        """How far the lowest finger-pad point would sit below the eef if the eef had orientation
        @quat_xyzw (fingers as they are now, normally fully open before a grasp). The eef is not
        the fingertip: pads stopped on the table with the eef 0.9-1.5 cm above its collision surface
        (cups_/plates_*_X runs, 2026-12-04), depending on the approach tilt."""
        ee_pos = T.to_numpy(self.robot.get_eef_position())
        R_now = T.quat2mat(T.to_numpy(self.robot.get_eef_orientation()))
        local = (self.finger_points_world() - ee_pos) @ R_now      # rows: R_now^T (p - ee)
        world_rel = local @ T.quat2mat(np.asarray(quat_xyzw, dtype=float)).T
        return float(max(0.0, -world_rel[:, 2].min()))

    def get_ee_quat(self):
        return self.get_ee_pose()[3:]
    
    def get_arm_joint_postions(self):
        # These positions are the seed the IK solver descends from, so they must line up with the
        # `cspace` list in the robot's Lula descriptor yaml -- same joints, same order. The assert
        # below is that agreement, not a claim about which robot is allowed.
        dof_idx = self._planning_dof_idx()
        arm_joint_pos = T.to_numpy(self.robot.get_joint_positions())[dof_idx]
        assert len(arm_joint_pos) == len(self.reset_joint_pos), (
            f"planning DOF count {len(arm_joint_pos)} does not match the reset pose "
            f"({len(self.reset_joint_pos)}); the IK descriptor's cspace is out of step with the robot"
        )
        return arm_joint_pos

    def close_gripper(self):
        """
        Exposed interface: 1.0 for closed, -1.0 for open, 0.0 for no change
        Internal OG interface: 1.0 for open, 0.0 for closed
        """
        if self.last_og_gripper_action == 0.0:
            return
        action = self._empty_action()
        action[self.gripper_action_idx] = 0.0  # gripper: float. 0. for closed, 1. for open.
        for _ in range(30):
            self._step(action)
        self.last_og_gripper_action = 0.0
        self._dq = None  # the arm held still while the jaws moved
        self._report_grasp_state()
        self._reject_impossible_grasp()

    def _report_grasp_state(self):
        """Temporary diagnostic: why does assisted grasping not latch onto the pen?"""
        arm = self.robot.default_arm
        try:
            finger_names = self.robot.finger_joint_names[arm]
            jpos = T.to_numpy(self.robot.get_joint_positions())
            jidx = {n: i for i, n in enumerate(self.robot.joints.keys())}
            fingers = {n: round(float(jpos[jidx[n]]), 5) for n in finger_names if n in jidx}
            candidates, contact_links = self.robot._find_gripper_contacts(arm=arm)
            finger_prims = {l.prim_path for l in self.robot.finger_links[arm]}
            per_obj = {c: sorted(p.split('/')[-1] for p in finger_prims.intersection(contact_links.get(c, set())))
                       for c in candidates}
            raycast = self.robot._find_gripper_raycast_collisions(arm=arm)
            in_hand = self.robot._ag_obj_in_hand[arm]
            print(f"[GRASP] fingers={fingers}", flush=True)
            print(f"[GRASP] contacts={sorted(candidates)}", flush=True)
            print(f"[GRASP] fingers_touching_per_obj={per_obj}", flush=True)
            print(f"[GRASP] raycast_hits={sorted(raycast)}", flush=True)
            print(f"[GRASP] ag_obj_in_hand={in_hand.name if in_hand is not None else None}", flush=True)
        except Exception as e:
            print(f"[GRASP] diagnostic failed: {type(e).__name__}: {e}", flush=True)

    def _report_stall(self, target_pose_world, tag=""):
        """Temporary diagnostic: why does the arm stop short of a waypoint?

        The OSC emits *torques*, so a stall can come from four different places and they are
        not distinguishable from the eef error alone:
          - a joint sitting on its position limit           -> look at the limit margins
          - the commanded torque clipped by the motor limit -> look at effort vs effort limit
          - something physically blocking the arm           -> look at the contact list
          - a kinematic singularity (Jacobian rank loss)    -> look at the singular values
        Dump all four at once.
        """
        try:
            robot = self.robot
            arm = robot.default_arm
            names = list(robot.joints.keys())
            dof_idx = self._planning_dof_idx()

            q = T.to_numpy(robot.get_joint_positions())
            qd = T.to_numpy(robot.get_joint_velocities())
            lo = T.to_numpy(robot.joint_lower_limits)
            hi = T.to_numpy(robot.joint_upper_limits)
            eff = T.to_numpy(robot.get_joint_efforts())
            eff_norm = T.to_numpy(robot.get_joint_efforts(normalized=True))

            _planned = "trunk + arm" if len(dof_idx) > len(robot.arm_control_idx[arm]) else "arm"
            print(f"[STALL{tag}] ---- joint state ({_planned}) ----", flush=True)
            print(f"[STALL{tag}] {'joint':<22}{'pos':>9}{'lo':>9}{'hi':>9}"
                  f"{'margin':>9}{'vel':>9}{'effort':>10}{'eff_norm':>10}", flush=True)
            for i in dof_idx:
                n = names[i]
                m_lo, m_hi = q[i] - lo[i], hi[i] - q[i]
                flag = ""
                if min(m_lo, m_hi) < np.deg2rad(2.0):
                    flag += "  <== AT POSITION LIMIT"
                if abs(eff_norm[i]) > 0.98:
                    flag += "  <== TORQUE SATURATED"
                print(f"[STALL{tag}] {n:<22}{q[i]:>9.4f}{lo[i]:>9.4f}{hi[i]:>9.4f}"
                      f"{min(m_lo, m_hi):>9.4f}{qd[i]:>9.4f}{eff[i]:>10.3f}{eff_norm[i]:>10.3f}{flag}",
                      flush=True)

            # --- arm Jacobian conditioning, in the robot base frame -------------------
            # index exactly the way controllable_object.py builds the OSC's jacobian entry:
            # rows are counted from the end, columns skip the 6 floating-base DOFs
            jac = T.to_numpy(robot.get_relative_jacobian())
            link_idx = robot._articulation_view.get_body_index(robot.eef_link_names[arm])
            start = 0 if robot.fixed_base else 6
            j_full = jac[-(robot.n_links - link_idx), :, start:start + robot.n_joints]
            arm_idx = T.to_numpy(robot.arm_control_idx[arm]).astype(int)
            j_eef = j_full[:, arm_idx]  # only the joints the arm controller actuates
            sv = np.linalg.svd(j_eef, compute_uv=False)
            print(f"[STALL{tag}] jacobian singular values = {np.round(sv, 5).tolist()}", flush=True)
            print(f"[STALL{tag}] condition number = {sv[0] / max(sv[-1], 1e-12):.1f} "
                  f"(>1e3 means near-singular)", flush=True)

            # --- what is touching the robot / the grasped object ---------------------
            def contacts_of(entity, label):
                pairs = set()
                for link_name, link in entity.links.items():
                    for c in link.contact_list():
                        other = c.body1 if str(c.body0).startswith(entity.prim_path) else c.body0
                        if str(other).startswith(entity.prim_path):
                            continue  # self-contact between adjacent links, ignore
                        pairs.add(f"{link_name} <-> {str(other)}")
                print(f"[STALL{tag}] contacts[{label}] = {sorted(pairs) if pairs else 'NONE'}",
                      flush=True)

            contacts_of(robot, "robot")
            in_hand = robot._ag_obj_in_hand[arm]
            if in_hand is not None:
                contacts_of(in_hand, in_hand.name)
                lo_b, hi_b = (T.to_numpy(v) for v in in_hand.aabb)
                print(f"[STALL{tag}] {in_hand.name} aabb z=[{lo_b[2]:.4f},{hi_b[2]:.4f}] "
                      f"(tabletop is 0.6970)", flush=True)
            else:
                print(f"[STALL{tag}] contacts[in_hand] = NOTHING GRASPED", flush=True)

            # --- how far the eef actually is, in the robot frame ---------------------
            tgt_robot = np.dot(self.world2robot_homo, T.convert_pose_quat2mat(target_pose_world))
            cur = T.to_numpy(robot.get_relative_eef_position())
            print(f"[STALL{tag}] eef_robot={np.round(cur, 4).tolist()} "
                  f"target_robot={np.round(tgt_robot[:3, 3], 4).tolist()} "
                  f"delta={np.round(tgt_robot[:3, 3] - cur, 4).tolist()}", flush=True)
            print(f"[STALL{tag}] ----------------------------------", flush=True)
        except Exception as e:
            import traceback
            print(f"[STALL{tag}] diagnostic failed: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()

    def open_gripper(self):
        if self.last_og_gripper_action == 1.0:
            return
        action = self._empty_action()
        action[self.gripper_action_idx] = 1.0  # gripper: float. 0. for closed, 1. for open.
        for _ in range(30):
            self._step(action)
        self.last_og_gripper_action = 1.0
        self._dq = None  # the arm held still while the jaws moved

    def get_last_og_gripper_action(self):
        return self.last_og_gripper_action
    
    def get_gripper_open_action(self):
        return -1.0
    
    def get_gripper_close_action(self):
        return 1.0
    
    def get_gripper_null_action(self):
        return 0.0
    
    def compute_target_delta_ee(self, target_pose):
        target_pos, target_xyzw = target_pose[:3], target_pose[3:]
        ee_pose = self.get_ee_pose()
        ee_pos, ee_xyzw = ee_pose[:3], ee_pose[3:]
        pos_diff = np.linalg.norm(ee_pos - target_pos)
        rot_diff = angle_between_quats(ee_xyzw, target_xyzw)
        return pos_diff, rot_diff

    def execute_action(
            self,
            action,
            precise=True,
        ):
            """
            Moves the robot gripper to a target pose by specifying the absolute pose in the world frame and executes gripper action.

            Args:
                action (x, y, z, qx, qy, qz, qw, gripper_action): absolute target pose in the world frame + gripper action.
                precise (bool): whether to use small position and rotation thresholds for precise movement (robot would move slower).
            Returns:
                tuple: A tuple containing the position and rotation errors after reaching the target pose.
            """
            if precise:
                pos_threshold = 0.03
                rot_threshold = 3.0
            else:
                pos_threshold = 0.10
                rot_threshold = 5.0
            action = np.array(action).copy()
            assert action.shape == (8,)
            target_pose = action[:7]
            gripper_action = action[7]

            # ======================================
            # = status and safety check
            # ======================================
            if np.any(target_pose[:3] < self.bounds_min) \
                 or np.any(target_pose[:3] > self.bounds_max):
                print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}] Target position is out of bounds, clipping to workspace bounds{bcolors.ENDC}')
                target_pose[:3] = np.clip(target_pose[:3], self.bounds_min, self.bounds_max)

            if getattr(self, 'paper_execution', False):
                self._execute_paper(target_pose, pos_threshold, rot_threshold,
                                    max_steps=20 if not precise else 120)
                self._apply_gripper_action(gripper_action)
                return self.compute_target_delta_ee(target_pose)

            # ======================================
            # = interpolation
            # ======================================
            current_pose = self.get_ee_pose()
            pos_diff = np.linalg.norm(current_pose[:3] - target_pose[:3])
            rot_diff = angle_between_quats(current_pose[3:7], target_pose[3:7])
            pos_is_close = pos_diff < self.interpolate_pos_step_size
            rot_is_close = rot_diff < self.interpolate_rot_step_size
            if pos_is_close and rot_is_close:
                self.verbose and print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}] Skipping interpolation{bcolors.ENDC}')
                pose_seq = np.array([target_pose])
            else:
                num_steps = get_linear_interpolation_steps(current_pose, target_pose, self.interpolate_pos_step_size, self.interpolate_rot_step_size)
                pose_seq = linear_interpolate_poses(current_pose, target_pose, num_steps)
                self.verbose and print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}] Interpolating for {num_steps} steps{bcolors.ENDC}')

            # ======================================
            # = move to target pose
            # ======================================
            # move faster for intermediate poses
            intermediate_pos_threshold = 0.10
            intermediate_rot_threshold = 5.0
            for pose in pose_seq[:-1]:
                self._move_to_waypoint(pose, intermediate_pos_threshold, intermediate_rot_threshold)
            # move to the final pose with required precision
            pose = pose_seq[-1]
            self._move_to_waypoint(pose, pos_threshold, rot_threshold, max_steps=20 if not precise else 120)
            # compute error
            pos_error, rot_error = self.compute_target_delta_ee(target_pose)
            self.verbose and print(f'\n{bcolors.BOLD}[environment.py | {get_clock_time()}] Move to pose completed (pos_error: {pos_error}, rot_error: {np.rad2deg(rot_error)}){bcolors.ENDC}\n')

            # ======================================
            # = apply gripper action
            # ======================================
            self._apply_gripper_action(gripper_action)
            return pos_error, rot_error

    def _apply_gripper_action(self, gripper_action):
        if gripper_action == self.get_gripper_open_action():
            self.open_gripper()
        elif gripper_action == self.get_gripper_close_action():
            self.close_gripper()
        elif gripper_action == self.get_gripper_null_action():
            pass
        else:
            raise ValueError(f"Invalid gripper action: {gripper_action}")

    def _execute_paper(self, target_pose, pos_threshold, rot_threshold, max_steps):
        """Execute one target pose the way the paper's real system does (arXiv:2409.01652v2
        Appendix A.2): linearly interpolate from the current pose with a step of 5 mm / 1 degree,
        and for each interpolated pose "calculate inverse kinematics to obtain the target joint
        positions based on current joint positions", sent to a joint position controller at the
        fixed control rate (one interpolated pose per 20 Hz step). Opt-in: env config
        `paper_execution` (main.py --rekep_paper); needs joint_space_execution.

        This replaces, for this mode, the per-waypoint global IK of _solve_joint_target (several
        seeds incl. random ones), which can pick a far configuration branch and swing the arm
        (docs/widowxai_bringup_status.md, 2026-09-30; tableware runs 2026-11-30). Seeding only
        from the current joints keeps consecutive solutions on one branch, as on the real robot;
        where that branch cannot reach, the arm falls short instead (the real system's failure
        mode too). The IK result is sent even when not within tolerance, as PyBullet's IK has no
        success flag either.
        """
        cfg = self.config['paper_execution']
        step_pos = float(cfg.get('interp_pos', 0.005))
        step_rot = np.deg2rad(float(cfg.get('interp_rot_deg', 1.0)))
        current_pose = self.get_ee_pose()
        num_steps = get_linear_interpolation_steps(current_pose, target_pose, step_pos, step_rot)
        pose_seq = linear_interpolate_poses(current_pose, target_pose, num_steps) if num_steps > 1 \
            else np.array([target_pose])
        for pose in pose_seq:
            self._command_ik_local(pose)
        # hold the final joint target until the pose is reached (precise) or the budget runs out
        reached = False
        for _ in range(max_steps):
            reached, pos_error, rot_error = self._check_reached_ee(
                target_pose[:3], target_pose[3:7], pos_threshold, rot_threshold)
            if reached:
                break
            action = self._empty_action()
            action[self.gripper_action_idx] = self.last_og_gripper_action
            self._step(action=action)
        if not reached:
            print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}] pose not reached after '
                  f'{max_steps} steps (pos_error: {pos_error.round(4)}, rot_error: '
                  f'{np.rad2deg(rot_error).round(4)}) [paper execution: DLS IK joint targets, not OSC]{bcolors.ENDC}', flush=True)

    def _command_ik_local(self, pose):
        """One control step: IK seeded from the current joints, sent as the joint target."""
        q_cur = self.get_arm_joint_postions()
        lo, hi = self._arm_limits
        if self.config['paper_execution'].get('ik', 'dls') == 'dls':
            # PyBullet's algorithm (damped least squares from the current joints) -- the paper's
            q, pos_err, rot_err = self.exec_ik.solve_dls(T.convert_pose_quat2mat(pose), q_cur, lo, hi)
            self._paper_ik_err = (pos_err, rot_err)
        else:
            # Lula CCD seeded at the current joints (first version; jumps branches, see solve_dls)
            r = self.exec_ik.solve(T.convert_pose_quat2mat(pose), position_tolerance=0.005,
                                   orientation_tolerance=0.05, orientation_weight=0.5,
                                   max_iterations=200, initial_joint_pos=q_cur)
            q = np.clip(np.asarray(r.cspace_position, dtype=float), lo, hi)
            pos_err = float(r.position_error)
        jump = float(np.max(np.abs(q - q_cur)))
        if jump > 0.5:   # diagnostic only: count how often even the local IK jumps
            self._paper_big_steps = getattr(self, '_paper_big_steps', 0) + 1
            j = int(np.argmax(np.abs(q - q_cur)))
            print(f"[PAPER IK] joint step {jump:.2f} rad in one control step "
                  f"(pos err {pos_err * 100:.1f} cm) joint_{j}: "
                  f"{q_cur[j]:.2f} -> {q[j]:.2f} (limits {lo[j]:.2f}..{hi[j]:.2f}) "
                  f"q_cur={np.round(q_cur, 2).tolist()}", flush=True)
        self._dq = None
        steps = [q]
        if self._max_joint_step is not None:
            steps = split_joint_step(self._q_cmd if self._q_cmd is not None else q_cur, q, self._max_joint_step)
        for self._q_cmd in steps:
            action = self._empty_action()
            action[self.gripper_action_idx] = self.last_og_gripper_action
            self._step(action=action)

    def sleep(self, seconds):
        start = time.time()
        while time.time() - start < seconds:
            self._step()
    
    def save_video(self, save_path=None):
        save_dir = os.path.join(os.path.dirname(__file__), 'videos')
        os.makedirs(save_dir, exist_ok=True)
        if save_path is None:
            save_path = os.path.join(save_dir, f'{datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")}.mp4')
        video_writer = imageio.get_writer(save_path, fps=30)
        for rgb in self.video_cache:
            video_writer.append_data(rgb)
        video_writer.close()
        return save_path

    # ======================================
    # = internal functions
    # ======================================
    def _check_reached_ee(self, target_pos, target_xyzw, pos_threshold, rot_threshold):
        """
        this is supposed to be for true ee pose (franka hand) in robot frame
        """
        current_pos = T.to_numpy(self.robot.get_eef_position())
        current_xyzw = T.to_numpy(self.robot.get_eef_orientation())
        current_rotmat = T.quat2mat(current_xyzw)
        target_rotmat = T.quat2mat(target_xyzw)
        # calculate position delta
        pos_diff = (target_pos - current_pos).flatten()
        pos_error = np.linalg.norm(pos_diff)
        # calculate rotation delta
        rot_error = angle_between_rotmat(current_rotmat, target_rotmat)
        # print status
        self.verbose and print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}]  Curr pose: {current_pos}, {current_xyzw} (pos_error: {pos_error.round(4)}, rot_error: {np.rad2deg(rot_error).round(4)}){bcolors.ENDC}')
        self.verbose and print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}]  Goal pose: {target_pos}, {target_xyzw} (pos_thres: {pos_threshold}, rot_thres: {rot_threshold}){bcolors.ENDC}')
        if pos_error < pos_threshold and rot_error < np.deg2rad(rot_threshold):
            self.verbose and print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}] OSC pose reached (pos_error: {pos_error.round(4)}, rot_error: {np.rad2deg(rot_error).round(4)}){bcolors.ENDC}')
            return True, pos_error, rot_error
        return False, pos_error, rot_error

    def _move_to_waypoint(self, target_pose_world, pos_threshold=0.02, rot_threshold=3.0, max_steps=10):
        pos_errors = []
        rot_errors = []
        count = 0
        start_eef = T.to_numpy(self.robot.get_relative_eef_position())
        if getattr(self, 'joint_space_execution', False):
            q_target, ik_ok = self._solve_joint_target(target_pose_world)
            if not ik_ok:
                print(f"[WP] IK found no in-tolerance solution for "
                      f"{np.round(target_pose_world[:3], 4).tolist()}; using best effort", flush=True)
        while count < max_steps:
            reached, pos_error, rot_error = self._check_reached_ee(target_pose_world[:3], target_pose_world[3:7], pos_threshold, rot_threshold)
            pos_errors.append(pos_error)
            rot_errors.append(rot_error)
            if reached:
                break
            # convert world pose to robot pose
            target_pose_robot = np.dot(self.world2robot_homo, T.convert_pose_quat2mat(target_pose_world))
            # convert to relative pose to be used with the underlying controller
            rel_eef_pos = T.to_numpy(self.robot.get_relative_eef_position())
            rel_eef_quat = T.to_numpy(self.robot.get_relative_eef_orientation())
            target_quat_robot = T.mat2quat(target_pose_robot[:3, :3])
            relative_position = target_pose_robot[:3, 3] - rel_eef_pos
            relative_quat = T.quat_distance(target_quat_robot, rel_eef_quat)
            relative_axisangle = T.quat2axisangle(relative_quat)
            if count % 10 == 0:
                print(f"[WP {count:>3}] eef_robot={np.round(rel_eef_pos,4).tolist()} "
                      f"cmd_dpos={np.round(relative_position,4).tolist()} "
                      f"pos_err={pos_error:.4f} rot_err={np.rad2deg(rot_error):.2f}deg", flush=True)
            # The command below is (dx, dy, dz, dax, day, daz) in the robot frame. Fetch consumes
            # it as an OSC delta; the WidowX AI consumes it as an InverseKinematicsController
            # delta in its default "pose_delta_ori" mode. Same six numbers, same meaning, so the
            # indices are queried from the robot in __init__ rather than assumed here. What must
            # hold either way is that the arm controller takes exactly six -- that is asserted
            # once, at construction.
            if getattr(self, 'joint_space_execution', False):
                # Walk the commanded joints toward the IK solution with a per-joint trapezoidal
                # profile. A plain speed cap (the first version, 0.06 rad/step) still jumped from
                # rest to full speed in one step and looked like a lurch (user, GUI run). Now:
                # speed <= V (rad/step), change of speed <= A per step, and speed <= sqrt(2*A*d)
                # so each joint decelerates into its target. V=0.04 -> 0.8 rad/s at 20 Hz; A=0.004
                # -> 0.5 s to full speed. The velocity carries over between waypoints, so a dense
                # path is followed without stopping at every point.
                V, A = 0.04, 0.004
                base = self._q_cmd if self._q_cmd is not None else self.get_arm_joint_postions()
                dq_prev = self._dq if getattr(self, '_dq', None) is not None else np.zeros_like(base)
                d = q_target - base
                v_des = np.sign(d) * np.minimum(np.minimum(np.abs(d), V), np.sqrt(2 * A * np.abs(d)))
                self._dq = np.clip(v_des, dq_prev - A, dq_prev + A)
                self._q_cmd = base + self._dq
                action = self._empty_action()
                action[self.gripper_action_idx] = self.last_og_gripper_action
                _ = self._step(action=action)
                count += 1
                continue
            action = self._empty_action()  # anything that is not arm or gripper stays at zero
            action[self.arm_action_idx[:3]] = relative_position
            action[self.arm_action_idx[3:]] = relative_axisangle
            action[self.gripper_action_idx] = self.last_og_gripper_action
            # step the action
            _ = self._step(action=action)
            count += 1
        if count == max_steps:
            print(f'{bcolors.WARNING}[environment.py | {get_clock_time()}] OSC pose not reached after {max_steps} steps (pos_error: {pos_errors[-1].round(4)}, rot_error: {np.rad2deg(rot_errors[-1]).round(4)}){bcolors.ENDC}')
            # a real stall is "the arm barely moved at all", not just "ran out of steps":
            # the intermediate waypoints are deliberately cut off early while still moving
            travelled = float(np.linalg.norm(
                T.to_numpy(self.robot.get_relative_eef_position()) - start_eef))
            print(f'{bcolors.WARNING}[environment.py] eef travelled {travelled * 100:.2f} cm '
                  f'over those {max_steps} steps{bcolors.ENDC}', flush=True)
            if travelled < 0.02 or max_steps >= 60:
                self._report_stall(target_pose_world, tag=f" {max_steps}st")
            if getattr(self, 'joint_space_execution', False):
                # was the IK answer itself wrong, or did the arm fail to get to a right answer?
                T_goal = np.dot(np.dot(self.world2robot_homo, T.convert_pose_quat2mat(target_pose_world)),
                                self.eef_to_ik_link)
                T_fk = self.exec_ik.pose_of(q_target)
                fk_rot = np.rad2deg(angle_between_rotmat(T_fk[:3, :3], T_goal[:3, :3]))
                q_now = self.get_arm_joint_postions()
                print(f"[WP] ik_ok={ik_ok} IK-solution error vs target: pos {np.linalg.norm(T_fk[:3, 3] - T_goal[:3, 3]):.4f} m "
                      f"rot {fk_rot:.1f} deg | joints now-vs-target max {np.abs(q_now - q_target).max():.3f} rad "
                      f"q_target={np.round(q_target, 3).tolist()} q_now={np.round(q_now, 3).tolist()}", flush=True)

    # Redraws after a simulation restart (rendering does not advance the physics). One already
    # shows the right poses; the rest let the denoiser clear the ghost of the reset pose.
    RESTART_RENDERS = 8

    def _step(self, action=None):
        _t_enter = time.perf_counter()  # [STEP TIMING]
        if self._t_step_exit is None:
            self._t_first_enter = _t_enter
        else:
            self._t_gap.append(_t_enter - self._t_step_exit)
        if hasattr(self, 'disturbance_seq') and self.disturbance_seq is not None:
            next(self.disturbance_seq)
        _t0 = time.perf_counter()  # [STEP TIMING]
        if action is not None:
            self.og_env.step(action)
        else:
            og.sim.step()
        _t1 = time.perf_counter()  # [STEP TIMING]
        if getattr(self, '_stale_render', False):
            # First step after _sync_grasp_collision_filter() restarted the simulation: this step's
            # image was drawn from the poses play() left behind (the robot in its reset pose), so
            # draw again now that the physics step has pushed the real poses to the renderer.
            for _ in range(self.RESTART_RENDERS):
                og.sim.render()
            self._stale_render = False
        # Tier 1 cam-readback fix (docs/behavior1k_rekep_setup.md 20.11): _step() only ever
        # needs cam_1's rgb for the video cache, but get_cam_obs() unconditionally computes
        # rgb/depth/points/seg for BOTH cameras every step. get_rgb_obs() fetches just this.
        rgb = self.cams[1].get_rgb_obs()
        if len(self.video_cache) < self.config['video_cache_size']:
            self.video_cache.append(rgb)
        else:
            self.video_cache.pop(0)
            self.video_cache.append(rgb)
        self.step_counter += 1
        self._sync_grasp_collision_filter()
        self._log_trajectory()
        _t2 = time.perf_counter()  # [STEP TIMING]
        self._t_sim.append(_t1 - _t0)
        self._t_cam.append(_t2 - _t1)
        self._t_step_exit = _t2

    def _sync_grasp_collision_filter(self):
        """Opt-in (env config `filter_grasp_collisions`; main.py --set env.filter_grasp_collisions=true):
        while an object is held by assisted grasping, ignore collisions between it and the
        finger links.

        Assisted grasping welds the object to the eef link with a fixed joint at the moment the
        fingers touch it (OmniGibson manipulation_robot.py _establish_grasp_rigid; the matching
        filtered-collision code there is commented out). For a rim pinch the fingers are pressed
        into the rim's collision hull by then (65-75 N), so the weld holds the penetration and the
        contact solver keeps pushing the fingers out -- with nothing left to give way but the arm.
        Logged 2026-12-02 (scene_checks/runs/plates_black_plate_E1): the eef moved 21 cm in the
        2 steps after the weld, shoulder/elbow/wrist efforts 2-8x their limits, only fingers <->
        plate in contact. A real gripper never interpenetrates, so this removes a simulator
        artefact rather than changing the method."""
        if not self.config.get('filter_grasp_collisions'):
            return
        arm = self.robot.default_arm
        held = self.robot._ag_obj_in_hand[arm]
        prev = getattr(self, '_filtered_obj', None)
        if os.environ.get('REKEP_FILTER_DEBUG') and prev is not None and (
                self.step_counter % 5 == 0 or held is None or os.environ.get('REKEP_FILTER_DEBUG') == '2'):
            # Does the filter take effect? A filtered pair must not report contacts. Also what
            # else the filtered (held / just released) object touches, and where it is.
            hits, other = set(), set()
            for fl in self.robot.finger_links[arm]:
                for c in fl.contact_list():
                    for b in (str(c.body0), str(c.body1)):
                        if b.startswith(prev.prim_path):
                            hits.add(f"{fl.prim_path.split('/')[-1]}<->{b.split('/')[-1]}")
            for link in prev.links.values():
                for c in link.contact_list():
                    for b in (str(c.body0), str(c.body1)):
                        if not b.startswith(prev.prim_path):
                            other.add('/'.join(b.split('/')[-2:]))
            lo, hi = (T.to_numpy(v) for v in prev.aabb)
            vl = T.to_numpy(prev.get_linear_velocity()); va = T.to_numpy(prev.get_angular_velocity())
            print(f"[FILTER DEBUG step {self.step_counter}] |v|={np.linalg.norm(vl):.2f} v={np.round(vl, 2).tolist()} "
                  f"|w|={np.linalg.norm(va):.1f} rad/s held={held.name if held is not None else '-'} "
                  f"filtered={prev.name} finger<->filtered contacts={sorted(hits) if hits else 'NONE'} "
                  f"{prev.name} contacts={sorted(other) if other else 'NONE'} "
                  f"aabb lo={np.round(lo, 3).tolist()} hi={np.round(hi, 3).tolist()}",
                  flush=True)
        if prev is not None and held is None and not getattr(self, '_release_pose_logged', False):
            # the released object's state on its first free step, so a drop can be replayed
            # without the robot (tools/check_drop.py --replay)
            self._release_pose_logged = True
            pq = [T.to_numpy(v) for v in prev.get_position_orientation()]
            print(f"[RELEASE POSE] step {self.step_counter} {prev.name} pos={np.round(pq[0], 5).tolist()} "
                  f"quat={np.round(pq[1], 5).tolist()} v={np.round(T.to_numpy(prev.get_linear_velocity()), 4).tolist()} "
                  f"w={np.round(T.to_numpy(prev.get_angular_velocity()), 4).tolist()}", flush=True)
        if held is not None:
            self._release_pose_logged = False
        if held is prev:
            return
        fingers = list(self.robot.finger_links[arm])
        if prev is not None:
            # Released: restore only once the fingers are clear of it. Restoring at the moment of
            # release, with the fingers still inside its collision hull, flung the cup off the
            # table onto the floor 82 cm away (scene_checks/runs/cups_red_cup_E5, 2026-12-02).
            # The eef point alone is not enough: J1 (2026-12-03) restored with the eef 1.3 cm off
            # the bouncing cup's AABB and the finger bodies still in it -- the arm jumped 4 cm and
            # the cup was thrown 1.9 m. Require every finger link's AABB to be clear of it.
            if held is None:
                ee = T.to_numpy(self.robot.get_eef_position())
                lo, hi = (T.to_numpy(v) for v in prev.aabb)
                gap_ee = float(np.linalg.norm(np.maximum(np.maximum(lo - ee, ee - hi), 0.0)))
                gap_f = min(float(np.linalg.norm(np.maximum(np.maximum(lo - T.to_numpy(fl.aabb[1]),
                                                                       T.to_numpy(fl.aabb[0]) - hi), 0.0)))
                            for fl in fingers)
                if gap_ee < 0.05 or gap_f < 0.02:
                    return   # still too close; check again next step
                print(f"[GRASP FILTER] step {self.step_counter}: clear of {prev.name} "
                      f"(eef gap {gap_ee * 100:.1f} cm, finger AABB gap {gap_f * 100:.1f} cm)", flush=True)
        # PhysX reads collision filter pairs only when the simulation (re)starts, so editing the
        # USD FilteredPairsAPI while playing changes nothing. OmniGibson's own AttachedTo state
        # does the same edit as dump_state -> stop -> edit -> play -> load_state
        # (omnigibson/object_states/attached_to.py _disable_collision_between_child_and_parent);
        # follow it. Without this, finger<->cup contacts were still reported while "filtered"
        # (scene_checks/runs/cups_red_cup_G2 step 629, 2026-12-03).
        restart = self.config.get('filter_restart_sim', True) and og.sim.is_playing()
        if restart:
            state = og.sim.dump_state()
            og.sim.stop()
        if prev is not None:
            for fl in fingers:
                for link in prev.links.values():
                    fl.remove_filtered_collision_pair(prim=link)
            print(f"[GRASP FILTER] step {self.step_counter}: collisions fingers<->{prev.name} restored", flush=True)
        if held is not None:
            for fl in fingers:
                for link in held.links.values():
                    fl.add_filtered_collision_pair(prim=link)
            print(f"[GRASP FILTER] step {self.step_counter}: collisions fingers<->{held.name} filtered", flush=True)
        if restart:
            og.sim.play()
            og.sim.load_state(state)
            # The physics state is back, but the renderer only gets it with the next physics step
            # (rendering here, any number of times, still shows the reset pose): _step() redraws.
            self._stale_render = True
        self._filtered_obj = held

    def _log_trajectory(self):
        """Per-step trajectory for judging *how* the arm moved, not just whether the task ended
        well (opt-in: env var REKEP_TRAJ_LOG=<csv path>). One row per sim step: step, eef
        position (world), arm joint positions, commanded arm joints. Flushed every row so a run
        killed by a timeout still leaves its trajectory."""
        path = os.environ.get('REKEP_TRAJ_LOG')
        if not path:
            return
        arm_ = self.robot.default_arm
        aidx = T.to_numpy(self.robot.arm_control_idx[arm_]).astype(int)
        gidx = T.to_numpy(self.robot.gripper_control_idx[arm_]).astype(int)
        if getattr(self, '_traj_file', None) is None:
            self._traj_file = open(path, 'w')
            # also track the task objects and containers, to tell when a container was pushed
            self._traj_objs = [o for o in self.og_env.scene.objects
                               if o.name in ('box', 'tray', 'red_cup', 'black_plate', 'large_plate')]
            n = len(aidx)
            self._traj_file.write('step,ee_x,ee_y,ee_z,' + ','.join(f'q{i}' for i in range(n)) + ','
                                  + ','.join(f'qcmd{i}' for i in range(n)) + ','
                                  + ','.join(f'eff{i}' for i in range(n)) + ','
                                  + ','.join(f'finger{i}' for i in range(len(gidx))) + ','
                                  + ','.join(f'finger_eff{i}' for i in range(len(gidx))) + ',held'
                                  + ''.join(f',{o.name}_{c}' for o in self._traj_objs for c in 'xyz')
                                  + ',finger_min_z,n_finger_obj,imp_finger_obj,n_gripper_table\n')
        # Direct evidence for the grasp collision filter and for pressing on the table: contacts
        # of the finger pads with the held object (or the one just released and still filtered)
        # and with the table, as PhysX reports them this step.
        # Before a grasp (nothing held or filtered) count the pads' contacts with any task object
        # or container instead, so pressing on the object before the weld shows up too. Table
        # contacts are counted for every gripper link (carriages and housing as well as pads).
        obj_ = self.robot._ag_obj_in_hand[arm_] or getattr(self, '_filtered_obj', None)
        obj_paths = [obj_.prim_path] if obj_ is not None else [o.prim_path for o in self._traj_objs]
        finger_paths = {fl.prim_path for fl in self.robot.finger_links[arm_]}
        if getattr(self, '_gripper_links', None) is None:
            self._gripper_links = [l for n, l in self.robot.links.items()
                                   if any(k in n.lower() for k in ('gripper', 'carriage'))]
        n_fo, imp_fo, n_ft = 0, 0.0, 0
        for gl in self._gripper_links:
            for c in gl.contact_list():
                other_ = str(c.body1) if str(c.body0).startswith(gl.prim_path) else str(c.body0)
                if gl.prim_path in finger_paths and any(other_.startswith(p) for p in obj_paths):
                    n_fo += 1
                    # impulse is a structured (x, y, z) float32 record, not a plain array
                    imp = np.asarray(c.impulse)
                    comps = ([float(imp[n]) for n in imp.dtype.names] if imp.dtype.names
                             else imp.astype(float).ravel().tolist())
                    imp_fo += float(np.sqrt(sum(v * v for v in comps)))
                elif 'table' in other_.lower():
                    n_ft += 1
        ee = T.to_numpy(self.robot.get_eef_position())
        q = self.get_arm_joint_postions()
        qc = self._q_cmd if getattr(self, '_q_cmd', None) is not None else np.full(len(q), np.nan)
        allq = T.to_numpy(self.robot.get_joint_positions())
        alle = T.to_numpy(self.robot.get_joint_efforts())
        held_ = 1.0 if self.robot._ag_obj_in_hand[arm_] is not None else 0.0
        self._traj_file.write(','.join(str(round(float(v), 5)) for v in
                                       [self.step_counter, *ee, *q, *qc, *alle[aidx], *allq[gidx],
                                        *alle[gidx], held_,
                                        *[v for o in self._traj_objs
                                          for v in T.to_numpy(o.get_position_orientation()[0])],
                                        self.finger_points_world()[:, 2].min(), n_fo, imp_fo, n_ft]) + '\n')
        self._traj_file.flush()
        # When the arm leaves its command (|cmd - actual| > 0.3 rad on some joint), say what is
        # pushing it: joint efforts vs limits and every contact on the robot and the held object.
        gap = np.abs(qc - q)
        if np.nanmax(gap, initial=0.0) > 0.3 and getattr(self, '_diverge_reports', 0) < 12:
            self._diverge_reports = getattr(self, '_diverge_reports', 0) + 1
            arm = self.robot.default_arm
            idx = T.to_numpy(self.robot.arm_control_idx[arm]).astype(int)
            eff = T.to_numpy(self.robot.get_joint_efforts())[idx]
            effn = T.to_numpy(self.robot.get_joint_efforts(normalized=True))[idx]
            def contacts(entity):
                pairs = set()
                for name, link in entity.links.items():
                    for c in link.contact_list():
                        other = c.body1 if str(c.body0).startswith(entity.prim_path) else c.body0
                        if not str(other).startswith(entity.prim_path):
                            pairs.add(f"{name}<->{str(other).split('/')[-2]}/{str(other).split('/')[-1]}")
                return sorted(pairs)
            held = self.robot._ag_obj_in_hand[arm]
            print(f"[DIVERGE step {self.step_counter}] gap={np.round(gap, 2).tolist()} "
                  f"effort={np.round(eff, 2).tolist()} eff_norm={np.round(effn, 2).tolist()} "
                  f"contacts[robot]={contacts(self.robot)} "
                  f"contacts[{held.name if held is not None else '-'}]="
                  f"{contacts(held) if held is not None else '-'}", flush=True)

    def report_step_timing(self, tag='final'):
        """[STEP TIMING] cumulative summary of where the wall clock went. See __init__.

        Investigation-only. Called at every stage transition as well as at the end, because the
        4-minute cap kills the process outright and atexit does not run then -- a killed run
        must still leave usable data. Safe with no steps recorded, and the 'final' report is
        emitted at most once so the atexit hook cannot duplicate it.
        """
        if not self._t_sim:
            return
        if tag == 'final':
            if getattr(self, '_t_timing_reported', True):
                return
            self._t_timing_reported = True
        budget = 1.0 / float(self.config['og_sim']['action_frequency'])
        print(f'{bcolors.OKBLUE}[STEP TIMING] ---- cumulative @ {tag} ----{bcolors.ENDC}',
              flush=True)
        print(f'[STEP TIMING] sim budget = {budget * 1000:.1f} ms '
              f'(action_frequency {self.config["og_sim"]["action_frequency"]} Hz)', flush=True)
        for label, xs in (('sim', self._t_sim), ('cam', self._t_cam), ('gap', self._t_gap)):
            if not xs:
                continue
            a = np.asarray(xs, dtype=float)
            print(f'[STEP TIMING] {label:<4} n={a.size:<6d} total={a.sum():8.2f}s  '
                  f'med={np.median(a) * 1000:8.2f}ms  p95={np.percentile(a, 95) * 1000:9.2f}ms  '
                  f'max={a.max() * 1000:10.2f}ms', flush=True)
        sim = np.asarray(self._t_sim, dtype=float)
        over = sim > budget
        print(f'[STEP TIMING] sim over budget: {int(over.sum())} / {sim.size} steps '
              f'({100.0 * over.mean():.1f}%), excess total={float((sim[over] - budget).sum()):.2f}s',
              flush=True)
        if self._t_gap:
            gap = np.asarray(self._t_gap, dtype=float)
            big = gap > 1.0
            print(f'[STEP TIMING] gap > 1.0 s: {int(big.sum())} times, '
                  f'total={float(gap[big].sum()):.2f}s  (this is the frozen-sim time)', flush=True)
        total = sim.sum() + float(np.sum(self._t_cam)) + float(np.sum(self._t_gap))
        covered = self._t_step_exit - self._t_first_enter
        print(f'[STEP TIMING] checksum: segments={total:.2f}s vs first-enter..last-exit='
              f'{covered:.2f}s  (diff {abs(total - covered):.3f}s)', flush=True)

    def _initialize_cameras(self, cam_config):
        """
        ::param poses: list of tuples of (position, orientation) of the cameras
        """
        self.cams = dict()
        for cam_id in cam_config:
            cam_id = int(cam_id)
            self.cams[cam_id] = OGCamera(self.og_env, cam_config[cam_id])
        # NOTE: do not warm the sensors with og.sim.step() here. Stepping advances physics,
        # and this runs after the settled scene has been snapshotted, so the extra steps
        # leave the robot and the objects somewhere the rest of the pipeline does not expect
        # -- measured: 374 unreached waypoints and 51 joint-limit hits versus 0 of each.
        for _ in range(10): og.sim.render()