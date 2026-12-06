"""Write hand-written ReKep programs (condition B) for the claw-machine scenes: pick one object,
lift it clear, and drop it into / onto the target.

    python tools/make_claw_programs.py                 # every scene in SCENES
    python tools/make_claw_programs.py --scene cups    # -> vlm_query/cups_<object>/
    python main.py --task cups --use_cached_query --program_dir ./vlm_query/cups_red_cup \
        --config ./configs/config_widowxai.yaml

Three keypoints:
  0  a rim point (GRASP_DIR side of the object's centre) -- grasped, released
  1  the rim point opposite it -- moves with the object, gives its centre
  2  the centre of the target (box / tray)
Three stages:
  1  grasp: end effector on keypoint 0, jaws closing across the rim (metadata "grasp_jaw_radial")
  2  lift: straight up, the object's centre still over where it stood, its bottom LIFT above
     the target's top -- so the move in stage 3 cannot clip the target's wall or a neighbour
  3  over the target: the object's centre over keypoint 2, its bottom DROP above the target's
     top; keep holding until there, then release (it falls the last few cm)

tools/make_tableware_programs.py wrote the earlier two-stage version (grasp, then straight to the
tray). In those runs the object was dragged low across the table and the tray was knocked off
it (2026-11-24/30), which is what the lift stage is for.

Heights are absolute (from the bbox and the measured table top), not relative to keypoint 2:
register_keypoints snaps keypoint 2 to the target's floor, which is not its wall top.
"""
import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_claw_scene as mcs  # noqa: E402

TABLE_TOP = 0.697   # measured (tools/check_claw_scene.py)
DROP = 0.02         # object bottom this far above the target's top when released
LIFT = 0.04         # ... and this far above it after the lift
SCENES = {
    # target, objects
    "cups": ("box", ["red_cup", "blue_cup", "mug", "glass"]),
    "plates": ("tray", ["large_plate", "white_plate", "black_plate"]),
    "basic": ("bowl", ["yellow_pepper", "red_pepper", "red_apple", "lemon"]),
    "toys": ("box", ["red_block", "yellow_block", "tennis_ball", "baseball"]),
}
# Solid objects (fruit, vegetables) have no rim: grasp them from above at the top centre, with the
# jaws free to turn (no "grasp_jaw_radial"). Two keypoints: 0 the top centre (grasped, released),
# 1 the target centre.
TOP_GRASP_SCENES = {"basic", "toys"}
# Which side of the rim to grasp (unit xy from the object's centre); default +x, the side facing
# the robot. The open jaws reach ~4 cm outside the rim on that side, so it must be clear:
#   blue_cup: +x is 7 cm from the box wall -> -y (the mug is 10 cm away on that side)
#   white_plate: +x is 7 cm from the tray -> -y
#   large_plate: +x put the gripper 4 cm inside the tray's robot-side wall at the drop, with the
#     wrist over that wall: link_6 hit the tray and the wrist could not reach the drop pose
#     (Z runs, 2026-12-04, 2 failures in 5) -> +y, which leaves the gripper over the tray's far
#     half and the forearm clear of its walls (2026-12-06)
GRASP_DIR = {"blue_cup": (0.0, -1.0), "white_plate": (0.0, -1.0), "large_plate": (0.0, 1.0)}
LABELS = {"red_cup": "the red cup", "blue_cup": "the blue cup", "mug": "the mug",
          "glass": "the glass", "large_plate": "the large plate",
          "white_plate": "the white plate", "black_plate": "the black plate",
          "box": "the box", "tray": "the tray", "bowl": "the bowl",
          "yellow_pepper": "the yellow pepper", "red_pepper": "the red pepper",
          "red_apple": "the red apple", "lemon": "the lemon",
          "red_block": "the red block", "yellow_block": "the yellow block",
          "tennis_ball": "the tennis ball", "baseball": "the baseball"}

STAGE1 = '''def stage1_subgoal_constraint1(end_effector, keypoints):
    """Put the end-effector on the rim of {label} at keypoint 0."""
    return np.linalg.norm(end_effector - keypoints[0])
'''

STAGE2_PATH = '''def stage2_path_constraint1(end_effector, keypoints):
    """The robot must still be grasping {label} (keypoint 0)."""
    return get_grasping_cost_by_keypoint_idx(0)
'''

STAGE2_SUBGOAL = '''def stage2_subgoal_constraint1(end_effector, keypoints):
    """Lift {label} straight up: its centre (midpoint of rim keypoints 0 and 1) stays over where it stood."""
    centre = (keypoints[0] + keypoints[1]) / 2
    return np.linalg.norm(centre[:2] - np.array([{cx:.4f}, {cy:.4f}]))

def stage2_subgoal_constraint2(end_effector, keypoints):
    """The rim of {label} is at z = {z:.4f} m, i.e. its bottom {lift_cm:.0f} cm above the top of {target}."""
    return abs(keypoints[0][2] - {z:.4f})
'''

STAGE3_PATH = '''def stage3_path_constraint1(end_effector, keypoints):
    """The robot must still be grasping {label} (keypoint 0)."""
    return get_grasping_cost_by_keypoint_idx(0)
'''

STAGE3_SUBGOAL = '''def stage3_subgoal_constraint1(end_effector, keypoints):
    """The centre of {label} (midpoint of rim keypoints 0 and 1) is over the centre of {target} (keypoint 2)."""
    centre = (keypoints[0] + keypoints[1]) / 2
    return np.linalg.norm(centre[:2] - keypoints[2][:2])

def stage3_subgoal_constraint2(end_effector, keypoints):
    """The rim of {label} is at z = {z:.4f} m, i.e. its bottom {drop_cm:.0f} cm above the top of {target}; it is dropped from there."""
    return abs(keypoints[0][2] - {z:.4f})
'''


TOP_STAGE1 = '''def stage1_subgoal_constraint1(end_effector, keypoints):
    """Put the end-effector on the top centre of {label} at keypoint 0."""
    return np.linalg.norm(end_effector - keypoints[0])
'''

TOP_STAGE2_SUBGOAL = '''def stage2_subgoal_constraint1(end_effector, keypoints):
    """Lift {label} straight up: its top centre (keypoint 0) stays over where it stood."""
    return np.linalg.norm(keypoints[0][:2] - np.array([{cx:.4f}, {cy:.4f}]))

def stage2_subgoal_constraint2(end_effector, keypoints):
    """The top of {label} is at z = {z:.4f} m, i.e. its bottom {lift_cm:.0f} cm above the top of {target}."""
    return abs(keypoints[0][2] - {z:.4f})
'''

TOP_STAGE3_SUBGOAL = '''def stage3_subgoal_constraint1(end_effector, keypoints):
    """{label_cap} (its top centre, keypoint 0) is over the centre of {target} (keypoint 1)."""
    return np.linalg.norm(keypoints[0][:2] - keypoints[1][:2])

def stage3_subgoal_constraint2(end_effector, keypoints):
    """The top of {label} is at z = {z:.4f} m, i.e. its bottom {drop_cm:.0f} cm above the top of {target}; it is dropped from there."""
    return abs(keypoints[0][2] - {z:.4f})
'''


def size_of(objects_dir, o):
    scale = o.get("scale", [1.0, 1.0, 1.0])
    return [d * s for d, s in zip(mcs.bbox_size(objects_dir, o["category"], o["model"]), scale)]


def write_scene(scene_name, spec, objects_dir):
    target_name, names = SCENES[scene_name]
    objs = {o["name"]: o for o in spec["scenes"][scene_name]["objects"]}
    target = objs[target_name]
    target_top = TABLE_TOP + size_of(objects_dir, target)[2]
    target_kp = [target["xy"][0], target["xy"][1], TABLE_TOP]
    tlabel = LABELS[target_name]
    for name in names:
        o = objs[name]
        sx, sy, sz = size_of(objects_dir, o)
        radius = min(sx, sy) / 2   # body radius; a handle only lengthens the other axis
        top = TABLE_TOP + sz
        cx, cy = o["xy"]
        top_grasp = scene_name in TOP_GRASP_SCENES
        dx, dy = GRASP_DIR.get(name, (1.0, 0.0))
        if top_grasp:
            keypoints = [[round(cx, 4), round(cy, 4), round(top, 4)], target_kp]
        else:
            keypoints = [[round(cx + dx * radius, 4), round(cy + dy * radius, 4), round(top, 4)],
                         [round(cx - dx * radius, 4), round(cy - dy * radius, 4), round(top, 4)],
                         target_kp]
        z_lift = target_top + LIFT + sz
        z_drop = target_top + DROP + sz
        label = LABELS[name]
        out = os.path.join(ROOT, "vlm_query", f"{scene_name}_{name}")
        os.makedirs(out, exist_ok=True)
        meta = {
            "init_keypoint_positions": keypoints,
            "num_keypoints": len(keypoints),
            "num_stages": 3,
            "grasp_keypoints": [0, -1, -1],
            "release_keypoints": [-1, -1, 0],
            "outcome": {"object": name, "target": target_name},
            "instruction": f"put {label} in {tlabel}" if target_name in ("box", "bowl") else f"put {label} on {tlabel}",
            "note": "hand-written (condition B), tools/make_claw_programs.py",
        }
        if not top_grasp:
            meta["grasp_jaw_radial"] = True
        with open(os.path.join(out, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=1)
        files = {
            "stage1_subgoal_constraints.txt": (TOP_STAGE1 if top_grasp else STAGE1).format(label=label),
            "stage2_path_constraints.txt": STAGE2_PATH.format(label=label),
            "stage2_subgoal_constraints.txt": (TOP_STAGE2_SUBGOAL if top_grasp else STAGE2_SUBGOAL).format(
                label=label, cx=cx, cy=cy, z=z_lift, lift_cm=LIFT * 100, target=tlabel),
            "stage3_path_constraints.txt": STAGE3_PATH.format(label=label),
            "stage3_subgoal_constraints.txt": (TOP_STAGE3_SUBGOAL if top_grasp else STAGE3_SUBGOAL).format(
                label=label, label_cap=label[0].upper() + label[1:], z=z_drop, drop_cm=DROP * 100,
                target=tlabel),
        }
        for fname, text in files.items():
            with open(os.path.join(out, fname), "w") as f:
                f.write(text)
        print(f"{scene_name}/{name:12s} radius={radius * 100:.1f} cm height={sz * 100:.1f} cm "
              f"rim z lift={z_lift:.3f} drop={z_drop:.3f} -> {os.path.relpath(out, ROOT)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", choices=sorted(SCENES), default=None)
    args = p.parse_args()
    with open(os.path.join(ROOT, "configs", "claw_scenes.yaml"), encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    objects_dir = mcs.dataset_objects_dir()
    for scene_name in ([args.scene] if args.scene else sorted(SCENES)):
        write_scene(scene_name, spec, objects_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
