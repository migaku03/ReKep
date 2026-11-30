"""Write hand-written ReKep programs (condition B) that put each tableware object on the tray.

    python tools/make_tableware_programs.py          # -> vlm_query/tableware_<object>/
    python main.py --task tableware --use_cached_query --program_dir ./vlm_query/tableware_red_cup \
        --config ./configs/config_widowxai.yaml

Every program is the same two stages, on three keypoints:
  0  a rim point, by default the one nearest the robot (+x side; GRASP_DIR) -- grasped, released
  1  the rim point opposite it                     -- moves with the object, gives its centre
  2  the centre of the tray floor
  stage 1  grasp: the end effector on keypoint 0, jaws closing across the rim (metadata
           "grasp_jaw_radial", see main.py _get_next_subgoal)
  stage 2  place: the object's centre (midpoint of 0 and 1) over the tray centre, its rim at
           the object's height + 1.5 cm above the tray floor; keep holding until there, release

Keypoint positions come from configs/claw_scenes.yaml (x, y) and the model's bbox (radius and
height); environment.register_keypoints snaps each one onto the nearest mesh surface at run time.
"""
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_claw_scene as mcs  # noqa: E402

TABLE_TOP = 0.697      # measured (tools/check_claw_scene.py)
CLEARANCE = 0.015      # object bottom this far above the tray floor when released
OBJECTS = ["large_plate", "small_plate", "red_cup", "blue_cup", "mug", "glass"]
# Which side of the rim to grasp (unit xy, from the object's centre). +x faces the robot and is
# the default. The jaws open 8.5 cm across the rim, so the outer finger lands ~4 cm outside it:
# that side must be clear. The large plate's +x rim is 3 cm from the mug, and the first run's
# outer finger closed on the mug instead (2026-11-24), so it is taken from the -y side.
GRASP_DIR = {"large_plate": (0.0, -1.0)}
LABELS = {"large_plate": "the large plate", "small_plate": "the small plate",
          "red_cup": "the red cup", "blue_cup": "the blue cup", "mug": "the mug",
          "glass": "the glass"}

STAGE1 = '''def stage1_subgoal_constraint1(end_effector, keypoints):
    """Put the end-effector on the rim of {label} at keypoint 0."""
    return np.linalg.norm(end_effector - keypoints[0])
'''

STAGE2_PATH = '''def stage2_path_constraint1(end_effector, keypoints):
    """The robot must still be grasping {label} (keypoint 0)."""
    return get_grasping_cost_by_keypoint_idx(0)
'''

STAGE2_SUBGOAL = '''def stage2_subgoal_constraint1(end_effector, keypoints):
    """The centre of {label} (midpoint of its rim keypoints 0 and 1) is over the tray centre (keypoint 2)."""
    centre = (keypoints[0] + keypoints[1]) / 2
    return np.linalg.norm(centre[:2] - keypoints[2][:2])

def stage2_subgoal_constraint2(end_effector, keypoints):
    """The rim of {label} is {height_cm:.1f} cm above the tray floor, i.e. its bottom {clear_cm:.1f} cm above it."""
    return abs(keypoints[0][2] - (keypoints[2][2] + {height:.4f}))
'''


def main():
    with open(os.path.join(ROOT, "configs", "claw_scenes.yaml"), encoding="utf-8") as f:
        scene = {o["name"]: o for o in yaml.safe_load(f)["scenes"]["tableware"]["objects"]}
    objects_dir = mcs.dataset_objects_dir()
    tray = scene["tray"]
    tray_kp = [tray["xy"][0], tray["xy"][1], TABLE_TOP]

    for name in OBJECTS:
        o = scene[name]
        scale = o.get("scale", [1.0, 1.0, 1.0])
        sx, sy, sz = [d * s for d, s in zip(mcs.bbox_size(objects_dir, o["category"], o["model"]), scale)]
        radius = min(sx, sy) / 2   # body radius; a handle only lengthens the other axis
        top = TABLE_TOP + sz
        cx, cy = o["xy"]
        dx, dy = GRASP_DIR.get(name, (1.0, 0.0))
        keypoints = [[round(cx + dx * radius, 4), round(cy + dy * radius, 4), round(top, 4)],
                     [round(cx - dx * radius, 4), round(cy - dy * radius, 4), round(top, 4)],
                     tray_kp]
        label = LABELS[name]
        out = os.path.join(ROOT, "vlm_query", f"tableware_{name}")
        os.makedirs(out, exist_ok=True)
        meta = {
            "init_keypoint_positions": keypoints,
            "num_keypoints": 3,
            "num_stages": 2,
            "grasp_keypoints": [0, -1],
            "release_keypoints": [-1, 0],
            "grasp_jaw_radial": True,
            "outcome": {"object": name, "target": "tray"},
            "instruction": f"put {label} on the tray",
            "note": "hand-written (condition B), tools/make_tableware_programs.py",
        }
        with open(os.path.join(out, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=1)
        files = {
            "stage1_subgoal_constraints.txt": STAGE1.format(label=label),
            "stage2_path_constraints.txt": STAGE2_PATH.format(label=label),
            "stage2_subgoal_constraints.txt": STAGE2_SUBGOAL.format(
                label=label, height=sz + CLEARANCE, height_cm=(sz + CLEARANCE) * 100,
                clear_cm=CLEARANCE * 100),
        }
        for fname, text in files.items():
            with open(os.path.join(out, fname), "w") as f:
                f.write(text)
        print(f"{name:12s} radius={radius * 100:.1f} cm height={sz * 100:.1f} cm "
              f"keypoints={keypoints} -> {os.path.relpath(out, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
